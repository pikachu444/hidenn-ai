"""Small oblique impact test. Copper cube, finite J2, rigid plane, Coulomb friction.
Units mm, N, s. General FEM fields come only from OpenCourant.
"""

import itertools
from pathlib import Path
from time import perf_counter

import numpy as np
from nonlinear3d import WORK, write_json

from hidennbench import CHiDeNN, Discretization, Mesh
from hidennbench.materials import J2Plasticity
from hidennbench.references import opencourant as oc
from hidennbench.references.planestrain import _vtk_time

MAT = J2Plasticity(E=117000.0, nu=0.35, sigma_y=400.0, H=100.0, rho=8.93e-9)
L = 4.0
V = np.array([50000.0, -100000.0, 0.0])
END = 1.8e-6


def grid(n):
    nodes = np.array(list(itertools.product(range(n + 1), repeat=3)), float) * L / n
    ids = np.arange(len(nodes)).reshape((n + 1,) * 3)
    cells = []
    for i, j, k in itertools.product(range(n), repeat=3):
        cells.append(
            [
                ids[i + a, j + b, k + c]
                for a, b, c in [
                    (0, 0, 0),
                    (1, 0, 0),
                    (1, 1, 0),
                    (0, 1, 0),
                    (0, 0, 1),
                    (1, 0, 1),
                    (1, 1, 1),
                    (0, 1, 1),
                ]
            ]
        )
    return nodes, np.array(cells)


def metrics(tag, n, mu, x, u, ep, wall, **kwargs):
    if not (np.isfinite(u).all() and np.isfinite(ep).all() and ep.max() > 0):
        raise ValueError("Invalid impact fields")
    np.savez(WORK / (tag + ".npz"), x=x, u=u, ep=ep)
    write_json(
        tag,
        dict(
            n=n,
            mu=mu,
            wall_s=wall,
            dof=x.size,
            mean_ux_mm=float(u[:, 0].mean()),
            height_mm=float(np.ptp((x + u)[:, 1])),
            ep_max=float(ep.max()),
            y_min_mm=float((x + u)[:, 1].min()),
            **kwargs,
        ),
    )


def impact_oc(n, mu):
    tag = f"impact_oc_{n}_{mu:g}"
    wd = WORK / (tag + "_bracket")
    wd.mkdir(exist_ok=True, parents=True)
    x, e = grid(n)
    m = MAT

    def card(*args):
        return "".join(f"{a:10.3e}" for a in args)

    lines = [
        "*KEYWORD",
        "*TITLE",
        "Oblique copper cube",
        "*CONTROL_TERMINATION",
        f"{END + 0.45e-6:10.4e}",
        "*CONTROL_TIMESTEP",
        card(0.0, 0.4),
        "*DATABASE_BINARY_D3PLOT",
        f"{END / 30:10.4e}",
        "*PART",
        "Copper",
        "         1         1         1",
        "*SECTION_SOLID",
        "         1         2",
        "*MAT_PLASTIC_KINEMATIC",
        f"{1:10d}" + card(m.rho, m.E, m.nu, m.sigma_y, m.E * m.H / (m.E + m.H), 1.0),
        card(0.0, 0.0, 0.0),
        "*NODE",
    ]
    lines += [f"{i:8d}{a:16.9f}{b:16.9f}{c:16.9f}       0       0" for i, (a, b, c) in enumerate(x, 1)]
    lines += ["*ELEMENT_SOLID"]
    lines += [f"{i:8d}{1:8d}" + "".join(f"{j + 1:8d}" for j in elem) for i, elem in enumerate(e, 1)]
    lines += ["*SET_NODE_LIST", "         1"]
    lines += ["".join(f"{i + 1:10d}" for i in range(j, min(j + 8, len(x)))) for j in range(0, len(x), 8)]
    lines += [
        "*INITIAL_VELOCITY",
        "         1",
        card(*V),
        "*RIGIDWALL_PLANAR",
        "         1         0         0",
        card(0, 0, 0, 0, 1, 0, mu),
        "*END",
    ]
    deck = wd / "cube.k"
    deck.write_text("\n".join(lines) + "\n")
    res = oc.run(deck, wd, nt=1, timeout=600)
    if not res.ok:
        raise RuntimeError(f"OpenCourant failed in {wd}, starter errors {res.starter_errors}")
    impact_fields(n, mu, res.anim, res.wall_time)


def impact_fields(n, mu, anims, wall):
    import meshio

    tag = f"impact_oc_{n}_{mu:g}"
    x, e = grid(n)
    # The engine writes complete steps only. Interpolate bracketing frames.
    samples = []
    for anim in reversed(anims):
        oc.anim_points(anim)
        vtk = Path(anim).with_suffix(".vtk")
        t = _vtk_time(vtk)
        out = meshio.read(vtk)
        ids = out.point_data["NODE_ID"].ravel().astype(int)
        # Rigid-wall visualization adds nodes and faces with ID zero.
        order = np.argsort(ids)
        order = order[ids[order] > 0]
        np.testing.assert_equal(ids[order], np.arange(1, len(x) + 1))
        u = out.point_data["Displacement"][order].astype(float)
        ep = np.concatenate(out.cell_data["3DELEM_Plastic_Strain"]).ravel().astype(float)
        key = np.concatenate(out.cell_data["ELEMENT_ID"]).ravel().astype(int)
        np.testing.assert_equal(np.sort(key[key > 0]), np.arange(1, len(e) + 1))
        ep = ep[np.argsort(key)[-len(e) :]]
        assert len(ep) == len(e)
        samples.append((t, u, ep))
        if t <= END:
            break
    (t1, u1, p1), (t0, u0, p0) = samples[-2:]
    assert t0 <= END <= t1 and t0 < t1
    a = (END - t0) / (t1 - t0)
    metrics(
        tag,
        n,
        mu,
        x,
        u0 * (1 - a) + u1 * a,
        p0 * (1 - a) + p1 * a,
        wall,
        final_time_s=END,
        n_elems=len(e),
        bracket_s=[t0, t1],
    )


def wall_step(y, v, dt, mu):
    """Project normal velocity onto the unilateral constraint, tangential
    impulse onto the Coulomb disk. Positive gap permits flight up to the wall.
    """
    import jax.numpy as jnp

    dv = jnp.maximum(-y / dt - v[:, 1], 0.0)
    vt = v.at[:, 1].set(0.0)
    scale = jnp.minimum(mu * dv / jnp.maximum(jnp.linalg.norm(vt, axis=1), 1e-20), 1.0)
    return v.at[:, 1].add(dv) - vt * scale[:, None]


def impact_ch(n=3, steps=120):
    import jax
    import jax.numpy as jnp

    t0 = perf_counter()
    x, cells = grid(n)
    pattern = np.array([[0, j, k, 6] for j, k in [(1, 2), (2, 3), (3, 7), (7, 4), (4, 5), (5, 1)]])
    mesh = Mesh(x, cells[:, pattern].reshape(-1, 4))
    it = CHiDeNN(mesh, s=1, p=1, a=1, support="patch")
    d = Discretization(it, MAT, quad_degree=2)
    mass = jnp.asarray(d.lumped_mass()[:, None])
    np.testing.assert_allclose(mass.sum(), L**3 * MAT.rho, rtol=1.0e-10, atol=0)
    dt = END / steps
    nq = d.qd.n_pts
    be, ep = MAT.init_state(nq)
    init = (
        jnp.zeros_like(x),
        jnp.broadcast_to(jnp.asarray(V), x.shape),
        jnp.tile(jnp.eye(3), (nq, 1, 1)),
        be,
        ep,
    )
    # Initialize JAX constants outside the compiled loop.
    _ = d._idx, d._dN, d._w

    @jax.jit
    def run(mu):
        def advance(carry, unused):
            u, v, old, b, e = carry
            F = d.deformation_gradient(u)
            P, b, e, _tau = jax.vmap(MAT.update)(F, old, b, e)
            v = v - dt * d.force_from_stress(P) / mass
            v = wall_step(x[:, 1] + u[:, 1], v, dt, mu)
            return (u + dt * v, v, F, b, e), jnp.min(jnp.linalg.det(F))

        (u, v, old, b, e), j = jax.lax.scan(advance, init, None, length=steps)
        F = d.deformation_gradient(u)
        _, _, e, _ = jax.vmap(MAT.update)(F, old, b, e)
        return u, e, jnp.minimum(j.min(), jnp.linalg.det(F).min()), (v * mass).sum(0) / mass.sum()

    compiled = run.lower(0.0).compile()
    setup = perf_counter() - t0
    for mu in (0.0, 0.2):
        start = perf_counter()
        u, ep, minj, velocity = map(np.asarray, compiled(mu))
        wall = perf_counter() - start
        if not minj > 0 or (x + u)[:, 1].min() < -1e-9:
            raise ValueError("Inversion or penetration")
        if mu == 0:
            np.testing.assert_allclose(velocity[0], V[0], rtol=1.0e-9)
        metrics(
            f"impact_ch_{n}_{mu:g}_{steps}",
            n,
            mu,
            x,
            u,
            ep,
            wall,
            steps=steps,
            setup_s=setup,
            final_time_s=END,
            min_J=float(minj),
            velocity_mm_s=velocity.tolist(),
            n_elems=len(mesh.elems),
        )


def compare_impact():
    """Compare full fields at matching nodes. No averaging over mesh sizes."""
    rows = []
    for n in (3, 6):
        for mu in (0.0, 0.2):
            with (
                np.load(WORK / f"impact_oc_{n}_{mu:g}.npz") as ref,
                np.load(WORK / f"impact_ch_{n}_{mu:g}_{80 * n}.npz") as test,
            ):
                np.testing.assert_equal(test["x"], ref["x"])

                def rel(a, b):
                    return float(abs(a / b - 1))

                rows.append(
                    dict(
                        n=n,
                        mu=mu,
                        displacement_rel_L2=float(
                            np.linalg.norm(test["u"] - ref["u"]) / np.linalg.norm(ref["u"])
                        ),
                        mean_ux_error=rel(test["u"][:, 0].mean(), ref["u"][:, 0].mean()),
                        ep_max_error=rel(test["ep"].max(), ref["ep"].max()),
                    )
                )
    write_json("impact_comparison", dict(rows=rows))


if __name__ == "__main__":
    for n in (3, 6):
        for mu in (0.0, 0.2):
            impact_oc(n, mu)
    for steps in (120, 240):
        impact_ch(steps=steps)
    impact_ch(6, 480)
    compare_impact()
