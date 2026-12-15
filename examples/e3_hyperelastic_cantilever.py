"""E3 - nonlinear static: neo-Hookean cantilever under a large tip load.

Plane strain beam 10 x 1, clamped at x = 0, uniform shear traction on the
free end, increased in 10 Newton load steps to a tip deflection of about 40 %
of the length (geometric and material nonlinearity). Reference: T6 on a
160 x 16 mesh. Coarse models on the same 20 x 2 vertex mesh: T3, C-HiDeNN;
plus T6 on 10 x 1 (same number of unknowns).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from hidennbench import CHiDeNN, Dirichlet, Discretization, LinearFEM, rectangle
from hidennbench.compare import field_errors
from hidennbench.interp.fem import QuadraticFEM
from hidennbench.materials import NeoHookean
from hidennbench.solvers.static import solve_newton

LX, LY, E, NU, Q = 10.0, 1.0, 1000.0, 0.3, 4.0      # traction (force / length) on the end face
OUT = Path(__file__).resolve().parents[1] / "reports" / "e3"


def make(kind, nx, ny):
    if kind == "FEM-T6":
        m = rectangle(LX, LY, nx // 2, max(ny // 2, 1))
        return QuadraticFEM(m)
    m = rectangle(LX, LY, nx, ny)
    if kind == "FEM-T3":
        return LinearFEM(m)
    _, s, p, a = kind.split("_")
    return CHiDeNN(m, int(s), int(p), float(a), support="patch")


def solve(it, n_steps=10):
    d = Discretization(it, NeoHookean(E, NU), quad_degree=6)
    left = it.nodes_where(lambda x: np.abs(x[:, 0]) < 1e-9)
    bc = Dirichlet().add(left, 0).add(left, 1)
    f = d.traction_load(it.mesh.edge_sets["right"], lambda xy, n: np.tile([0.0, -Q], (len(xy), 1)))
    r = solve_newton(d, bc, f, n_steps=n_steps)
    return d, r


def tip(it, u):
    pd = it.at_points(np.array([[LX - 1e-9, LY / 2]]))
    return pd.interpolate(u)[0]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ref_it = make("FEM-T6", 320, 32)
    _, rr = solve(ref_it)
    t_ref = tip(ref_it, rr.u)
    print("reference tip", t_ref, "time", rr.wall_time, flush=True)
    rows = []
    for nx, ny in ((20, 2), (40, 4)):
        for kind in ("FEM-T3", "FEM-T6", "CH_1_2_2.5", "CH_2_3_2.5"):
            it = make(kind, nx, ny)
            d, r = solve(it)
            tp = tip(it, r.u)
            fe = field_errors(ref_it, rr.u, it.nodes, r.u)
            row = dict(example="E3", method=kind, mesh=f"{nx}x{ny}", dof=2 * it.n_nodes,
                       nnz=int(d.linear_stiffness().nnz), converged=r.converged, newton_iters=r.n_iter,
                       tip_uy=float(tp[1]), tip_err=float(abs(tp[1] - t_ref[1]) / abs(t_ref[1])),
                       wall_s=r.wall_time, **fe)
            rows.append(row)
            np.savez(OUT / f"{kind}_{nx}x{ny}.npz", X=it.nodes, u=r.u, elems=it.mesh.elems)
            print(json.dumps(row), flush=True)
    np.savez(OUT / "reference.npz", X=ref_it.nodes, u=rr.u, elems=ref_it.mesh.elems)
    (OUT / "results.json").write_text(json.dumps(dict(ref_tip=t_ref.tolist(), ref_time=rr.wall_time, rows=rows), indent=1))


if __name__ == "__main__":
    main()
