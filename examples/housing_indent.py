"""Displacement-controlled patch on the E10 housing. Small-strain J2, mm and N."""

import argparse
import json
from time import perf_counter

import e10_element_study as model
import numpy as np
from follow_impact import OUT, ROOT, WORK
from nonlinear3d import run_ccx

from hidennbench.references import calculix

E, NU, Y, H = 2400.0, 0.38, 20.0, 150.0
STEPS = 4
DEPTH = 1.0


def geometry(kind, h=3.2):
    cache = ROOT / f"work/nl/housing_t{kind}_{h:g}/fields.npz"
    if cache.exists():
        with np.load(cache) as d:
            x, e = d["x"], d["e"]
    else:
        x, e, _, _ = model.tet_model(h, 1 if kind == 4 else 2)
    (cx, cy), r = model.S.load_discs()[0]
    ids = np.flatnonzero((abs(x[:, 2]) < 1e-9) & (np.hypot(x[:, 0] - cx, x[:, 1] - cy) <= r + 1e-7))
    return x, e, ids, model.fixed_nodes(x)


def save(tag, x, u, ids, history, wall, **extra):
    if not np.isfinite(u).all() or history[-1]["peeq_max"] <= 0:
        raise ValueError("check plastic response")
    np.testing.assert_allclose(u[ids, 2], DEPTH, atol=1e-7)
    np.savez(WORK / (tag + ".npz"), x=x, u=u)
    data = dict(history=history, dof=x.size, patch_nodes=len(ids), wall_s=wall, **extra)
    (OUT / (tag + ".json")).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(tag, data, flush=True)


def fem(kind, h=3.2):
    tag = f"indent_t{kind}" + (f"_{h:g}" if h != 3.2 else "")
    folder = WORK / tag
    folder.mkdir(parents=True, exist_ok=True)
    x, e, ids, bc = geometry(kind, h)
    calculix.write_inp(
        folder / "base.inp",
        x,
        e,
        f"C3D{kind}",
        0,
        0,
        bc,
        None,
        material_cards=["*ELASTIC", f"{E},{NU}", "*PLASTIC", f"{Y},0.", f"{Y + H},1."],
    )
    base = (folder / "base.inp").read_text().split("*STEP")[0]
    patch = ["*NSET, NSET=PUNCH"] + [
        ",".join(map(str, ids[i : i + 12] + 1)) for i in range(0, len(ids), 12)
    ]
    deck = (
        base
        + "\n".join(
            patch
            + [
                "*STEP,INC=50",
                "*STATIC,DIRECT",
                f"{1 / STEPS},1.",
                "*BOUNDARY",
                "FIX0,1,1",
                "FIX1,2,2",
                "FIX2,3,3",
                f"PUNCH,3,3,{DEPTH}",
                "*NODE PRINT,NSET=NALL",
                "U",
                "*NODE PRINT,NSET=PUNCH",
                "RF",
                "*EL PRINT,ELSET=EALL",
                "PEEQ",
                "*END STEP",
            ]
        )
        + "\n"
    )
    wall = run_ccx(folder, deck)
    blocks = (folder / "job.dat").read_text().strip().split("displacements (")[1:]
    history = []
    for block in blocks:
        values, force, plastic = block.split("\n\n")[1::2][:3]
        a = np.loadtxt(values.splitlines())
        u = a[np.argsort(a[:, 0]), 1:4]
        r = np.loadtxt(force.splitlines())
        ep = np.loadtxt(plastic.splitlines())
        assert len(u) == len(x) and len(r) == len(ids)
        history.append(
            {
                "depth_mm": float(u[ids, 2].mean()),
                "reaction_N": float(r[:, 3].sum()),
                "peeq_max": float(ep[:, 2].max()),
            }
        )
    assert len(history) == STEPS
    save(tag, x, u, ids, history, wall)


def radial_return(strain, plastic, ep):
    """Incremental potential and its stress gradient. No state changes on trial evaluations."""
    mu = E / (2 * (1 + NU))
    bulk = E / (3 * (1 - 2 * NU))
    eye = np.eye(3)
    trial = strain - plastic
    tr = np.trace(trial, axis1=-2, axis2=-1)
    dev = trial - tr[:, None, None] * eye / 3
    norm2 = np.einsum("qij,qij->q", dev, dev)
    q = mu * np.sqrt(6 * norm2)
    dg = np.maximum(q - Y - H * ep, 0) / (3 * mu + H)
    density = bulk / 2 * tr**2 + mu * norm2 - 0.5 * (3 * mu + H) * dg**2
    dp = dev * (3 * mu * dg / np.maximum(q, Y))[:, None, None]
    stress = 2 * mu * (dev - dp) + bulk * tr[:, None, None] * eye
    return density, stress, dp, dg


class Plasticity:
    def __init__(self, blocks, n):
        import scipy.sparse as sp

        mats = []
        weights = []
        for idx, g, w in blocks:
            _ne, nq, width, _ = g.shape
            a = g.transpose(0, 1, 3, 2).reshape(-1, width)
            cols = np.repeat(idx, nq * 3, axis=0)
            mats.append(
                sp.csr_matrix((a.ravel(), cols.ravel(), np.arange(0, a.size + 1, width)), shape=(len(a), n))
            )
            weights.append(w.ravel())
        self.G = sp.vstack(mats, format="csr")
        self.w = np.concatenate(weights)
        self.ep = np.zeros(len(self.w))
        self.p = np.zeros((len(self.w), 3, 3))

    def integrate(self, u, commit=False):
        gu = (self.G @ u).reshape(-1, 3, 3)
        strain = 0.5 * (gu + gu.swapaxes(1, 2))
        density, stress, dp, dg = radial_return(strain, self.p, self.ep)
        if commit:
            self.p += dp
            self.ep += dg
        f = self.G.T @ (stress * self.w[:, None, None]).reshape(-1, 3)
        return f, float(self.w @ density)

    def lift(self, base):
        self.base = base.copy()
        self.f, self.energy = self.integrate(base)

    def evaluate(self, z):
        f, energy = self.integrate(self.base + z)
        return f - self.f, energy - self.energy - np.sum(self.f * z), 1.0


def chidenn():
    from scipy.sparse.linalg import splu

    from hidennbench import CHiDeNN, Discretization, Mesh
    from hidennbench.materials import LinearElastic
    from hidennbench.solvers.neo3d import equilibrium

    x, e, ids, bc = geometry(4)
    fixed = np.concatenate([3 * nodes + k for k, nodes in bc.items()] + [3 * ids + 2])
    free = np.setdiff1d(np.arange(x.size), fixed)
    start = perf_counter()
    it = CHiDeNN(Mesh(x, e), 1, 2, 2.5, "patch")
    disc = Discretization(it, LinearElastic(E, NU), quad_degree=2)
    blocks = list(it.gradient_blocks(2))
    print("gradients", perf_counter() - start, flush=True)
    K = disc._linear_chidenn_3d(blocks)
    print("assembly", perf_counter() - start, flush=True)
    kernel = Plasticity(blocks, len(x))
    factor = splu(
        K[free][:, free].tocsc(),
        permc_spec="MMD_AT_PLUS_A",
        diag_pivot_thresh=0.0,
        options={"SymmetricMode": True},
    )
    setup = perf_counter() - start
    print("setup", setup, flush=True)
    history = []
    u = np.zeros_like(x)
    # Lift by the elastic solution, keeping the initial residual on the scale of
    # the plastic correction. Local imposed displacements alone cause huge trial forces.
    direction = np.zeros_like(u)
    direction[ids, 2] = 1.0
    direction.ravel()[free] = factor.solve(-(K @ direction.ravel())[free])
    for depth in np.linspace(0, DEPTH, STEPS + 1)[1:]:
        u += direction * (DEPTH / STEPS)
        kernel.lift(u)
        initial = np.linalg.norm(kernel.f.ravel()[free])
        info = {"iterations": 0}
        if initial > 1e-8:
            z, info = next(equilibrium(kernel, fixed, -kernel.f, factor.solve, steps=1, tol=1e-8 / initial))
            u += z
        f, _ = kernel.integrate(u, True)
        reaction = f[ids, 2].sum()
        balance = np.linalg.norm(f.ravel()[free]) / abs(reaction)
        print("checks", initial, reaction, balance, f[:, 2].sum(), flush=True)
        assert balance < 1e-5 and abs(f[:, 2].sum()) < 1.0e-6
        history.append(
            {
                "depth_mm": depth,
                "reaction_N": reaction,
                "peeq_max": kernel.ep.max(),
                "residual_over_reaction": balance,
                "iterations": info["iterations"],
            }
        )
        print(history[-1], perf_counter() - start, flush=True)
    save("indent_ch", x, u, ids, history, perf_counter() - start, setup_s=setup)


def interpolate_t10(x, xr, er, u):
    """Invert the curved C3D10 geometry before applying its displacement basis.
    Ignore points actually outside the reference surface. Never extrapolate.
    """
    from scipy.spatial import cKDTree

    from hidennbench.simplex import barycentric, edges_of

    tree = cKDTree(xr[er[:, :4]].mean(1))
    result = np.zeros_like(x)
    todo = np.arange(len(x))
    pairs = edges_of(3)

    def basis(b):
        return np.column_stack([b * (2 * b - 1)] + [4 * b[:, i] * b[:, j] for i, j in pairs])

    for count in (12, 64):
        if not len(todo):
            break
        candidates = tree.query(x[todo], k=min(count, len(er)))[1].reshape(len(todo), -1)
        nodes = er[candidates.ravel()]
        X = xr[nodes]
        target = x[todo].repeat(candidates.shape[1], axis=0)
        b = barycentric(X[:, :4], target)
        # Use three independent barycentric coordinates with L0=1-L1-L2-L3.
        for _ in range(7):
            diff = target - np.einsum("bi,bij->bj", basis(b), X)
            active = (np.linalg.norm(diff, axis=1) > 1e-10) & (abs(b).max(1) < 2.0)
            if not active.any():
                break
            z = b[active]
            v = X[active]
            jac = (4 * z - 1)[:, :, None] * v[:, :4]
            for k, (i, j) in enumerate(pairs):
                jac[:, i] += 4 * z[:, j, None] * v[:, k + 4]
                jac[:, j] += 4 * z[:, i, None] * v[:, k + 4]
            step = np.linalg.solve((jac[:, 1:] - jac[:, :1]).transpose(0, 2, 1), diff[active, :, None])[
                ..., 0
            ]
            b[active, 1:] += step
            b[active, 0] -= step.sum(1)
        N = basis(b)
        err = np.linalg.norm(np.einsum("bi,bij->bj", N, X) - target, axis=1)
        rank = np.where(err < 1.0e-7, b.min(1), -np.inf).reshape(candidates.shape)
        valid = rank.max(1) >= -1.0e-8
        select = (np.arange(len(todo)) * rank.shape[1] + rank.argmax(1))[valid]
        result[todo[valid]] = np.einsum("bi,bij->bj", N[select], u[nodes[select]])
        todo = todo[~valid]
    keep = np.ones(len(x), dtype=bool)
    keep[todo] = False
    return result[keep], keep


def compare():
    from scipy.spatial import cKDTree

    ref_tag = "indent_t10_1.6"

    def load(tag):
        return json.loads((OUT / f"{tag}.json").read_text())

    x = np.load(WORK / "indent_t4.npz")["x"]
    xr, er, _, _ = geometry(10, 1.6)
    ref = np.load(WORK / f"{ref_tag}.npz")
    np.testing.assert_allclose(xr, ref["x"])
    ur, keep = interpolate_t10(x, xr, er, ref["u"])
    assert keep.sum() > 0.9 * len(x)
    result = {"points": int(keep.sum()), "excluded": int((~keep).sum()), "reference": ref_tag}
    for tag in ["indent_t4", "indent_ch", "indent_t10"]:
        d = np.load(WORK / f"{tag}.npz")
        dist, idx = cKDTree(d["x"]).query(x[keep])
        assert dist.max() < 1.0e-8
        diff = d["u"][idx] - ur
        result[tag] = {
            "rel_L2": np.linalg.norm(diff) / np.linalg.norm(ur),
            "max_mm": np.linalg.norm(diff, axis=1).max(),
            "reaction_rel": abs(
                load(tag)["history"][-1]["reaction_N"] / load(ref_tag)["history"][-1]["reaction_N"] - 1
            ),
        }
    print(result)
    (OUT / "indent_errors.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["t4", "t10", "ref", "ch", "compare"])
    task = p.parse_args().task
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    if task == "ref":
        fem(10, 1.6)
    elif task == "ch":
        chidenn()
    elif task == "compare":
        compare()
    else:
        fem(int(task[1:]))
