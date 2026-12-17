"""3D Taylor cylinder and two-block impact, mm, s, N. One core per process."""

import itertools
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from impact3d import MAT, grid, wall_step

from hidennbench import CHiDeNN, Discretization, Mesh
from hidennbench.references import opencourant as oc
from hidennbench.references.planestrain import _vtk_time

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work" / "follow"
OUT = ROOT / "reports" / "followup"


def model(case, n):
    if case == "taylor":
        axial = 5 * n
        x = np.array(list(itertools.product(range(n + 1), range(axial + 1), range(n + 1))), float)
        a, b = x[:, 0] * 2 / n - 1, x[:, 2] * 2 / n - 1
        x[:, 0] = 3.2 * a * np.sqrt(1 - b * b / 2)
        x[:, 2] = 3.2 * b * np.sqrt(1 - a * a / 2)
        x[:, 1] *= 32.4 / axial
        ids = np.arange(len(x)).reshape(n + 1, axial + 1, n + 1)
        e = np.array(
            [
                [
                    ids[i + di, j + dj, k + dk]
                    for di, dj, dk in (
                        (0, 0, 0),
                        (1, 0, 0),
                        (1, 1, 0),
                        (0, 1, 0),
                        (0, 0, 1),
                        (1, 0, 1),
                        (1, 1, 1),
                        (0, 1, 1),
                    )
                ]
                for i, j, k in itertools.product(range(n), range(axial), range(n))
            ]
        )
        return x, e, [[0, -227000, 0]], 80e-6
    x, e = grid(n)
    return (
        np.vstack((x, x + [0.0, 4.05, 0.0])),
        np.vstack((e, e + len(x))),
        [[-25000, 50000, 0], [25000, -50000, 0]],
        2.3e-6,
    )


def save(name, x, u, ep, wall, parts, **extra):
    final = x + u
    if not (np.isfinite(final).all() and np.isfinite(ep).all() and ep.max() > 0):
        raise ValueError("Invalid solution")
    row = dict(wall_s=wall, dof=x.size, ep_max=float(ep.max()), **extra)
    if parts == 1:
        row.update(
            length_mm=float(np.ptp(final[:, 1])),
            radius_mm=float(np.linalg.norm(final[:, [0, 2]], axis=1).max()),
            min_y=float(final[:, 1].min()),
        )
    else:
        a, b = np.split(u, 2)
        row.update(slip_mm=float((b - a)[:, 0].mean()), closure_mm=float((a - b)[:, 1].mean()))
    print(name, row, flush=True)
    np.savez(WORK / (name + ".npz"), x=x, u=u, ep=ep)
    (OUT / (name + ".json")).write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")


def run_oc(case, n, mu=0.0):
    import meshio

    name = f"{case}_oc_{n}_{mu:g}"
    folder = WORK / name
    folder.mkdir(parents=True, exist_ok=True)
    x, e, vel, end = model(case, n)

    def card(*args):
        return "".join(f"{v:10.3e}" for v in args)

    m = MAT
    lines = [
        "*KEYWORD",
        "*TITLE",
        case,
        "*CONTROL_TERMINATION",
        f"{end * 1.1:10.4e}",
        "*CONTROL_TIMESTEP",
        card(0, 0.4),
        "*DATABASE_BINARY_D3PLOT",
        f"{end / 20:10.4e}",
    ]
    for k in range(1, len(vel) + 1):
        lines += ["*PART", "Copper", f"{k:10d}         1         1"]
    lines += [
        "*SECTION_SOLID",
        "         1         2",
        "*MAT_PLASTIC_KINEMATIC",
        f"{1:10d}" + card(m.rho, m.E, m.nu, m.sigma_y, m.E * m.H / (m.E + m.H), 1.0),
        card(0, 0, 0),
        "*NODE",
    ]
    lines += [f"{i:8d}{a:16.9f}{b:16.9f}{c:16.9f}       0       0" for i, (a, b, c) in enumerate(x, 1)]
    lines += ["*ELEMENT_SOLID"]
    lines += [
        f"{i + 1:8d}{1 + i // (len(e) // len(vel)):8d}" + "".join(f"{j + 1:8d}" for j in elem)
        for i, elem in enumerate(e)
    ]
    for i, (nodes, v) in enumerate(zip(np.array_split(np.arange(len(x)) + 1, len(vel)), vel), 1):
        lines += ["*SET_NODE_LIST", f"{i:10d}"]
        lines += ["".join(f"{j:10d}" for j in nodes[k : k + 8]) for k in range(0, len(nodes), 8)]
        lines += ["*INITIAL_VELOCITY", f"{i:10d}", card(*v)]
    if case == "taylor":
        lines += ["*RIGIDWALL_PLANAR", "         1         0         0", card(0, 0, 0, 0, 1, 0, 0)]
    else:
        lines += [
            "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE",
            "         1         2         3         3",
            card(mu, mu, 0, 0, 0, 0, 0, 1.0e20),
            card(1, 1),
        ]
    deck = folder / "job.k"
    deck.write_text("\n".join(lines + ["*END"]) + "\n")
    r = oc.run(deck, folder, nt=1, timeout=3600)
    if not r.ok:
        raise RuntimeError((name, r.starter_errors))
    samples = []
    for p in reversed(r.anim):
        oc.anim_points(p)
        vtk = Path(p).with_suffix(".vtk")
        mm = meshio.read(vtk)
        t = _vtk_time(vtk)
        ids = mm.point_data["NODE_ID"].ravel().astype(int)
        kk = np.concatenate(mm.cell_data["ELEMENT_ID"]).ravel().astype(int)

        def order(a, count):
            loc = np.argsort(a)[-count:]
            np.testing.assert_array_equal(a[loc], np.arange(1, count + 1))
            return loc

        u = mm.point_data["Displacement"][order(ids, len(x))].astype(float)
        ep = np.concatenate(mm.cell_data["3DELEM_Plastic_Strain"]).ravel()[order(kk, len(e))].astype(float)
        samples.append((t, u, ep))
        if t <= end:
            break
    (t1, u1, p1), (t0, u0, p0) = samples[-2:]
    assert t0 <= end <= t1 and t1 > t0
    a = (end - t0) / (t1 - t0)
    save(
        name,
        x,
        u0 * (1 - a) + u1 * a,
        p0 * (1 - a) + p1 * a,
        r.wall_time,
        len(vel),
        bracket_s=[t0, t1],
        end_s=end,
        elements=len(e),
    )


def run_ch(case, n, steps, mus=(0.0,)):
    import jax
    import jax.numpy as jnp

    x, e, vel, end = model(case, n)
    pattern = np.array([[0, j, k, 6] for j, k in [(1, 2), (2, 3), (3, 7), (7, 4), (4, 5), (5, 1)]])
    mesh = Mesh(x, e[:, pattern].reshape(-1, 4))
    t = perf_counter()
    d = Discretization(CHiDeNN(mesh, s=1, p=1, a=1, support="patch"), MAT, quad_degree=2)
    mass = jnp.asarray(d.lumped_mass()[:, None])
    np.testing.assert_allclose(float(mass.sum()), mesh.signed_volumes().sum() * MAT.rho, rtol=1e-9)
    v0 = jnp.repeat(jnp.asarray(vel, dtype=float), len(x) // len(vel), axis=0)
    nq = d.qd.n_pts
    dt = end / steps
    init = (jnp.zeros_like(x), v0, jnp.tile(jnp.eye(3), (nq, 1, 1)), *MAT.init_state(nq))
    _ = d._idx, d._dN, d._w
    if case == "pair":
        lo = np.where(np.isclose(x[:, 1], 4.0))[0]
        hi = np.where(np.isclose(x[:, 1], 4.05))[0]
        np.testing.assert_array_equal(x[lo][:, [0, 2]], x[hi][:, [0, 2]])
        reduced = mass[lo] * mass[hi] / (mass[lo] + mass[hi])

    @jax.jit
    def run(mu):
        def advance(state, _):
            u, v, old, b, ep = state
            F = d.deformation_gradient(u)
            P, b, ep, _tau = jax.vmap(MAT.update)(F, old, b, ep)
            v = v - dt * d.force_from_stress(P) / mass
            pos = x + u
            if case == "taylor":
                v = wall_step(pos[:, 1], v, dt, mu)
            else:
                # Matching faces, small slip. Impulses are equal and opposite.
                rel = v[hi] - v[lo]
                gap = pos[hi, 1] - pos[lo, 1]
                impulse = reduced * (wall_step(gap, rel, dt, mu) - rel)
                v = v.at[hi].add(impulse / mass[hi]).at[lo].add(-impulse / mass[lo])
            return (u + dt * v, v, F, b, ep), jnp.min(jnp.linalg.det(F))

        (u, v, old, b, ep), j = jax.lax.scan(advance, init, None, length=steps)
        F = d.deformation_gradient(u)
        _, _, ep, _ = jax.vmap(MAT.update)(F, old, b, ep)
        return u, ep, jnp.minimum(j.min(), jnp.linalg.det(F).min()), (mass * (v - v0)).sum(0) / mass.sum()

    fn = run.lower(0.0).compile()
    setup = perf_counter() - t
    print("prepared", case, n, setup, steps, nq, flush=True)
    for mu in mus:
        start = perf_counter()
        u, ep, minj, dv = map(np.asarray, fn(mu))
        wall = perf_counter() - start
        if not minj > 0:
            raise ValueError(("inverted", minj))
        if case == "pair":
            assert np.linalg.norm(dv) < 1.0e-5
            assert (x[hi, 1] + u[hi, 1] - x[lo, 1] - u[lo, 1]).min() > -1e-8
        else:
            assert (x + u)[:, 1].min() > -1e-8
        save(
            f"{case}_ch_{n}_{mu:g}_{steps}",
            x,
            u,
            ep,
            wall,
            len(vel),
            setup_s=setup,
            min_J=float(minj),
            steps=steps,
            end_s=end,
            elements=mesh.n_elems,
        )


CASES = [("taylor", 3, 2400, [0.0]), ("taylor", 4, 3600, [0.0]), ("pair", 3, 300, [0.0, 0.2])]


def compare():
    rows = {}
    for case, n, steps, mus in CASES:
        for mu in mus:
            a = f"{case}_oc_{n}_{mu:g}"
            b = f"{case}_ch_{n}_{mu:g}_{steps}"
            ref, trial = [json.loads((OUT / (name + ".json")).read_text()) for name in (a, b)]
            assert ref["end_s"] == trial["end_s"] and ref["dof"] == trial["dof"]
            with np.load(WORK / (a + ".npz")) as one, np.load(WORK / (b + ".npz")) as two:
                np.testing.assert_array_equal(one["x"], two["x"])
                diff = two["u"] - one["u"]
                err = np.linalg.norm(diff) / np.linalg.norm(one["u"])
            keys = ["length_mm", "radius_mm"] if case == "taylor" else ["slip_mm", "closure_mm"]
            rows[b] = dict(
                displacement_rel_L2=err,
                **{k + "_rel": abs(trial[k] / ref[k] - 1) for k in keys + ["ep_max"]},
            )
    (OUT / "impact_errors.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["oc", "ch", "compare"])
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.task == "compare":
        compare()
    for case, n, steps, mus in CASES:
        if args.task == "ch":
            run_ch(case, n, steps, mus)
        elif args.task == "oc":
            for mu in mus:
                run_oc(case, n, mu)
