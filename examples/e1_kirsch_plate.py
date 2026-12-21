"""E1 - linear static: plate with a circular hole (Kirsch problem).

Why this example: it has a closed-form solution, a stress concentration
(sigma_xx = 3 sigma_0 at the hole), and is the classical way to check the
convergence order of a new element. Exact tractions are applied on the outer
edges of the finite quarter model, so the analytic solution is the exact
solution of the discrete problem's continuum.

Compared: linear FEM (T3), quadratic FEM (T6, same number of unknowns),
C-HiDeNN with several (s, p, a) settings, each C-HiDeNN with boundary
conditions imposed on nodes only (as described in the papers) and with
Nitsche's method.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from hidennbench import CHiDeNN, Dirichlet, Discretization, LinearFEM, quarter_plate_with_hole
from hidennbench.analytic import kirsch
from hidennbench.interp.fem import QuadraticFEM
from hidennbench.materials import LinearElastic
from hidennbench.solvers.static import solve_linear

A, B, S0, E, NU = 1.0, 5.0, 100.0, 210000.0, 0.3
OUT = Path(__file__).resolve().parents[1] / "reports" / "e1"


def build(kind: str, n: int):
    """Return (interp, mesh cells per side) for a method and refinement level n."""
    if kind == "FEM-T6":
        m = quarter_plate_with_hole(A, B, max(n // 2, 1), max(n // 2, 1), grading=3.0)
        return QuadraticFEM(m)
    m = quarter_plate_with_hole(A, B, n, n, grading=3.0)
    if kind == "FEM-T3":
        return LinearFEM(m)
    _, s, p, a = kind.split("_")
    return CHiDeNN(m, s=int(s), p=int(p), a=float(a), support="patch")


def run(kind: str, n: int, bc_mode: str, interp=None) -> dict:
    t0 = time.perf_counter()
    it = build(kind, n) if interp is None else interp
    m = it.mesh
    mat = LinearElastic(E, NU, "strain")
    disc = Discretization(it, mat, quad_degree=6)
    traction = lambda xy, nrm: np.einsum("pij,pj->pi", kirsch(xy, A, S0, E, NU)[1], nrm)
    f = disc.traction_load(m.edge_sets["outer_right"], traction) + disc.traction_load(m.edge_sets["outer_top"], traction)
    sym_x = m.edges_on(lambda x: np.abs(x[:, 1]) < 1e-9)
    sym_y = m.edges_on(lambda x: np.abs(x[:, 0]) < 1e-9)
    if bc_mode == "nitsche" and kind.startswith("CH"):
        bc, nit = Dirichlet(), [(sym_x, 1, None), (sym_y, 0, None)]
    else:
        bc = Dirichlet().add(it.nodes_where(lambda x: np.abs(x[:, 1]) < 1e-9), 1) \
                        .add(it.nodes_where(lambda x: np.abs(x[:, 0]) < 1e-9), 0)
        nit = None
    t_setup = time.perf_counter() - t0
    res = solve_linear(disc, bc, f, nitsche=nit)
    u = res.u
    # errors at the quadrature points
    qd = disc.qd
    u_ex, s_ex = kirsch(qd.xy, A, S0, E, NU)
    u_h = qd.interpolate(u)
    w = qd.w
    l2 = np.sqrt(np.sum(w * np.sum((u_h - u_ex) ** 2, 1)) / np.sum(w * np.sum(u_ex ** 2, 1)))
    s_h = np.asarray(disc.stress_at(u, qd))
    comp = lambda s: (1 + NU) / E * (s - NU * (s[:, 0, 0] + s[:, 1, 1])[:, None, None] * np.eye(2))
    de = comp(s_h - s_ex)
    en_err = np.sum(w * np.einsum("pij,pij->p", s_h - s_ex, de))
    en_ref = np.sum(w * np.einsum("pij,pij->p", s_ex, comp(s_ex)))
    # stress concentration at (0, a)
    pd = it.at_points(np.array([[1e-9, A + 1e-9]]))
    scf = float(disc.stress_at(u, pd)[0, 0, 0] / S0)
    nnz = disc.linear_stiffness().nnz
    return dict(method=kind, n=n, bc=bc_mode if kind.startswith("CH") else "nodal", dof=2 * it.n_nodes,
                nnz=int(nnz), L2=float(l2), energy=float(np.sqrt(en_err / en_ref)), scf=scf,
                scf_err=abs(scf - 3.0) / 3.0, t_setup=t_setup, t_solve=res.wall_time)


def main(levels=(4, 8, 16, 32)):
    OUT.mkdir(parents=True, exist_ok=True)
    kinds = ["FEM-T3", "FEM-T6", "CH_1_2_2.5", "CH_2_3_2.5", "CH_1_1_1.5"]
    rows = []
    for kind in kinds:
        for n in levels:
            for bcm in (["nodal", "nitsche"] if kind.startswith("CH") else ["nodal"]):
                r = run(kind, n, bcm)
                rows.append(r)
                print(json.dumps(r), flush=True)
    (OUT / "results.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    lv = tuple(int(v) for v in sys.argv[1:]) or (4, 8, 16, 32)
    main(lv)
