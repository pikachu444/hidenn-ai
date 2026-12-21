"""Single-core check on a 3x3x3 subdivided cube. Exclude meshing for both paths."""

from time import perf_counter

import numpy as np
from impact3d import grid
from nonlinear3d import WORK, write_json
from scipy.sparse.linalg import splu

from hidennbench import CHiDeNN, Dirichlet, Discretization, Mesh
from hidennbench.materials import LinearElastic, NeoHookeanUncoupled
from hidennbench.solvers.neo3d import Neo3D, equilibrium
from hidennbench.solvers.static import solve_newton


def main():
    x, cells = grid(3)
    pattern = np.array([[0, j, k, 6] for j, k in [(1, 2), (2, 3), (3, 7), (7, 4), (4, 5), (5, 1)]])
    mesh = Mesh(x, cells[:, pattern].reshape(-1, 4))
    mat = NeoHookeanUncoupled(2400.0, 0.38)
    left = np.where(x[:, 0] == 0)[0]
    bc = Dirichlet()
    for i in range(3):
        bc.add(left, i)
    f = np.zeros_like(x)
    f[x[:, 0] == 4, 2] = -4.0
    fixed = bc.dofs_values(dim=3)[0]
    free = np.setdiff1d(np.arange(x.size), fixed)
    start = perf_counter()
    d = Discretization(CHiDeNN(mesh, 1, 2, 2.5, "patch"), mat, 4)
    result = solve_newton(d, bc, f, n_steps=2, tol=1e-6)
    old = perf_counter() - start
    assert result.converged
    print("Newton", old, result.history, flush=True)
    start = perf_counter()
    it = CHiDeNN(mesh, 1, 2, 2.5, "patch")
    k = Neo3D(it, *mat.constants(), WORK)
    linear = Discretization(it, LinearElastic(mat.E, mat.nu), 4)
    K = linear._linear_chidenn_3d(k.blocks)
    factor = splu(
        K[free][:, free].tocsc(),
        permc_spec="MMD_AT_PLUS_A",
        diag_pivot_thresh=0.0,
        options={"SymmetricMode": True},
    )
    sol = list(equilibrium(k, fixed, f, factor.solve, steps=2))
    new = perf_counter() - start
    u = sol[-1][0]
    residual = np.linalg.norm((d.internal_force(u) - f).ravel()[free]) / np.linalg.norm(f)
    rel = np.linalg.norm(u - result.u) / np.linalg.norm(result.u)

    def timed(fn):
        times = []
        for _ in range(11):
            t = perf_counter()
            fn()
            times.append(perf_counter() - t)
        return float(np.median(times[1:]))

    force = k.evaluate(u)[0]
    exact = d.internal_force(u)
    diff = np.linalg.norm(force - exact) / np.linalg.norm(exact)
    assert residual < 1.0e-6 and rel < 1.0e-5 and diff < 1.0e-9
    write_json(
        "optimization",
        dict(
            n_elems=mesh.n_elems,
            dof=x.size,
            newton_s=old,
            bfgs_s=new,
            ratio=old / new,
            autodiff_residual=residual,
            u_relative=rel,
            force_relative=diff,
            old_force_s=timed(lambda: d.internal_force(u)),
            new_force_s=timed(lambda: k.evaluate(u)),
        ),
    )


if __name__ == "__main__":
    main()
