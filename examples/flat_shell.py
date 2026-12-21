"""Five-DOF flat Reissner-Mindlin C-HiDeNN, plus independent CalculiX shell cases."""

import json
from time import perf_counter

import numpy as np
import scipy.sparse as sp
from follow_impact import OUT, WORK
from nonlinear3d import run_ccx
from scipy.sparse.linalg import splu

from hidennbench import CHiDeNN, rectangle

E, NU, T = 2400.0, 0.3, 2.0


def geometry(n):
    nx = 3 * n
    mesh = rectangle(60.0, 20.0, nx, n)
    idx = np.arange(len(mesh.nodes)).reshape(n + 1, nx + 1)
    e = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], -1).reshape(-1, 4)
    # Two fixed nodal patterns. Same five physical end points on all grids.
    ids = idx[:: n // 4, -1]
    f = np.zeros((len(mesh.nodes), 2))
    f[ids, 0] = np.array([1.0, 2, 2, 2, 1]) * 0.1 / 8
    f[ids, 1] = np.array([-1.0, -1, 0, 1, 1]) * 0.1 / 4
    return mesh, e, f


def shell_matrix(it):
    """Static small-strain plane stress, bending and transverse shear.
    Local unknowns u, v, w, beta_x, beta_y with u(z)=u+z*beta_x.
    """
    p = it.quadrature(4)
    N = p.N
    dx, dy = p.dN.transpose(2, 0, 1)
    C = E / (1 - NU**2) * np.array([[1, NU, 0], [NU, 1, 0], [0, 0, (1 - NU) / 2]])
    D = sp.block_diag(
        [sp.csr_matrix(T * C), T**3 / 12 * C, 5 / 6 * T * E / (2 * (1 + NU)) * np.eye(2)]
    ).toarray()
    # Sparse gradient operator keeps all columns associated with the patch.
    rows = np.arange(len(p.w))

    def mat(data):
        a = sp.coo_matrix(
            (data.ravel(), (rows.repeat(N.shape[1]), p.idx.ravel())), shape=(len(rows), it.n_nodes)
        ).tocsr()
        a.eliminate_zeros()
        return a

    X, Y, V = map(mat, (dx, dy, N))
    B = sp.bmat(
        [
            [X, None, None, None, None],
            [None, Y, None, None, None],
            [Y, X, None, None, None],
            [None, None, None, X, None],
            [None, None, None, None, Y],
            [None, None, None, Y, X],
            [None, None, X, V, None],
            [None, None, Y, None, V],
        ],
        format="csr",
    )
    return (B.T @ sp.kron(D, sp.diags(p.w), format="csr") @ B).tocsc()


def shell_ch(n):
    mesh, _, f = geometry(n)
    t = perf_counter()
    it = CHiDeNN(mesh, 1, 2, 2.5, "patch")
    K = shell_matrix(it)
    nd = mesh.n_nodes
    F = np.zeros((5 * nd, 2))
    F[2 * nd : 3 * nd] = f
    free = np.flatnonzero(np.tile(mesh.nodes[:, 0] > 0, 5))
    factor = splu(K[free][:, free].tocsc())
    build = perf_counter() - t
    tt = perf_counter()
    u = np.zeros_like(F)
    u[free] = factor.solve(F[free])
    solve = perf_counter() - tt
    residual = np.linalg.norm((K @ u - F)[free]) / np.linalg.norm(F)
    if residual > 1e-7:
        raise ArithmeticError(residual)
    return u[2 * nd : 3 * nd], {
        "assembly_s": build,
        "solve_pair_s": solve,
        "residual": residual,
        "dof": 5 * nd,
    }


def ccx_shell(n, kind, forces, key):
    mesh, e, f = geometry(n)
    nodes = list(mesh.nodes)
    if kind == "S8R":
        mids = {}
        for i, j in ((0, 1), (1, 2), (2, 3), (3, 0)):
            col = []
            for a, b in e[:, [i, j]]:
                edge = tuple(sorted((a, b)))
                if edge not in mids:
                    mids[edge] = len(nodes)
                    nodes.append((mesh.nodes[a] + mesh.nodes[b]) * 0.5)
                col.append(mids[edge])
            e = np.c_[e, col]
    lines = ["*HEADING", "Shell benchmark", "*NODE,NSET=ALLN"]
    lines += [f"{i},{x:.10f},{y:.10f},0." for i, (x, y) in enumerate(nodes, 1)]
    lines += ["*ELEMENT,TYPE=" + kind + ",ELSET=P"]
    lines += [str(i) + "," + ",".join(map(str, elem + 1)) for i, elem in enumerate(e, 1)]
    lines += [
        "*MATERIAL,NAME=EL",
        "*ELASTIC",
        f"{E},{NU}",
        "*SHELL SECTION,ELSET=P,MATERIAL=EL",
        str(T),
        "*BOUNDARY",
    ]
    lines += [f"{i},1,6" for i, (x, y) in enumerate(nodes, 1) if abs(x) < 1e-9]
    lines += ["*STEP", "*STATIC", "*CLOAD"]
    lines += [f"{i},3,{val:.12e}" for i, val in enumerate(f @ forces, 1) if val != 0]
    lines += ["*NODE PRINT,NSET=ALLN", "U", "*END STEP"]
    folder = WORK / f"shell_{kind}_{n}_{key}"
    t = run_ccx(folder, "\n".join(lines) + "\n")
    u = np.full(len(nodes), np.nan)
    for line in (folder / "job.dat").read_text().splitlines():
        p = line.split()
        if len(p) == 4 and p[0].isdigit() and 0 < int(p[0]) <= len(nodes):
            u[int(p[0]) - 1] = float(p[3])
    if not np.isfinite(u).all() or max(abs(u)) == 0:
        raise ValueError(folder)
    return u[: mesh.n_nodes], t


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    # Fixed, disjoint load pairs for training, validation and blind testing.
    rng = np.random.default_rng(1712)
    coeff = rng.uniform([0.2, -1.0], [1.0, 1.0], (64, 2))
    mesh, e, _ = geometry(4)
    results = {}
    fields = {}
    for n, kind in [(16, "S8R"), (8, "S8R"), (4, "S4"), (4, "CH"), (8, "CH")]:
        if kind == "CH":
            w, info = shell_ch(n)
        else:
            runs = [ccx_shell(n, kind, load, i) for i, load in enumerate(np.eye(2))]
            w = np.stack([r[0] for r in runs], 1)
            info = {"solve_pair_s": sum(t for _, t in runs)}
        w = w.reshape(n + 1, 3 * n + 1, 2)[:: n // 4, :: n // 4].reshape(-1, 2)
        tag = f"{kind}_{n}"
        if kind == "S8R" and n == 16:
            ref = w
            check, _ = ccx_shell(n, kind, coeff[-1], "check")
            np.testing.assert_allclose(
                check.reshape(n + 1, -1)[::4, ::4].ravel(), ref @ coeff[-1], rtol=5e-5, atol=1e-7
            )
        err = np.linalg.norm(coeff[48:] @ (w - ref).T, axis=1) / np.linalg.norm(coeff[48:] @ ref.T, axis=1)
        results[tag] = dict(
            **info, tip_uniform_mm=w[2 * 13 + 12, 0], test_mean=float(err.mean()), test_max=float(err.max())
        )
        fields[tag] = w
        print(tag, results[tag], flush=True)
    np.savez(WORK / "shell.npz", x=mesh.nodes, quads=e, coeff=coeff, **fields)
    (OUT / "shell.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
