"""E3 with CalculiX as the reference and for the FE rows.

Same cantilever, loads and meshes as e3_hyperelastic_cantilever.py, but every
method now uses the uncoupled neo-Hookean law of CalculiX (*HYPERELASTIC,
NEO HOOKE, C10 = mu/2, D1 = 2/K) so that all rows solve one model:
  * reference: CalculiX CPE6, 160 x 16 quadratic cells, NLGEOM, 10 increments
  * FE rows:   CalculiX CPE3 / CPE6 on the coarse meshes
  * C-HiDeNN:  in-house (the algorithm under study), same law and loads
Loads are the consistent nodal forces of the dead end traction.
"""
import json
from pathlib import Path

import numpy as np

from hidennbench import Dirichlet, Discretization
from hidennbench.compare import field_errors
from hidennbench.materials import NeoHookeanUncoupled
from hidennbench.references import calculix
from hidennbench.solvers.static import solve_newton

import e3_hyperelastic_cantilever as e3

OUT = Path(__file__).resolve().parents[1] / "reports" / "e3"
MAT = NeoHookeanUncoupled(e3.E, e3.NU)
C10, D1 = MAT.constants()


def loads(it):
    d = Discretization(it, MAT, quad_degree=6)
    f = d.traction_load(it.mesh.edge_sets["right"], lambda xy, n: np.tile([0.0, -e3.Q], (len(xy), 1)))
    return d, f


def ccx(kind, nx, ny, tag):
    it = e3.make(kind, nx, ny)
    _, f = loads(it)
    left = it.nodes_where(lambda x: np.abs(x[:, 0]) < 1e-9)
    X = np.column_stack([it.nodes, np.zeros(it.n_nodes)])
    conn = it.conn_q if kind == "FEM-T6" else it.mesh.elems
    u3, t = calculix.solve(f"/tmp/ccx_e3/{tag}", X, conn, "CPE6" if kind == "FEM-T6" else "CPE3", 0, 0,
                           {0: left, 1: left}, np.column_stack([f, np.zeros(len(f))]),
                           material_cards=["*HYPERELASTIC, NEO HOOKE", f"{C10:.12e}, {D1:.12e}"],
                           nlgeom=True, increments=10)
    return it, u3[:, :2], t


def main():
    ref_it, u_ref, t_ref_s = ccx("FEM-T6", 320, 32, "ref")
    t_ref = e3.tip(ref_it, u_ref)
    print("CalculiX reference tip", t_ref, t_ref_s, flush=True)
    rows = []
    for nx, ny in ((20, 2), (40, 4)):
        for kind in ("FEM-T3", "FEM-T6", "CH_1_2_2.5", "CH_2_3_2.5"):
            if kind.startswith("FEM"):
                it, u, t = ccx(kind, nx, ny, f"{kind}_{nx}x{ny}")
                solver, conv, iters = "CalculiX 2.21 " + ("CPE6" if kind == "FEM-T6" else "CPE3"), True, None
            else:
                it = e3.make(kind, nx, ny)
                d, f = loads(it)
                left = it.nodes_where(lambda x: np.abs(x[:, 0]) < 1e-9)
                r = solve_newton(d, Dirichlet().add(left, 0).add(left, 1), f, n_steps=10)
                u, t, solver, conv, iters = r.u, r.wall_time, "in-house C-HiDeNN", r.converged, r.n_iter
            tp = e3.tip(it, u)
            row = dict(example="E3", method=kind, solver=solver, mesh=f"{nx}x{ny}", dof=2 * it.n_nodes,
                       converged=conv, newton_iters=iters, tip_uy=float(tp[1]),
                       tip_err=float(abs(tp[1] - t_ref[1]) / abs(t_ref[1])), wall_s=t,
                       **field_errors(ref_it, u_ref, it.nodes, u))
            rows.append(row)
            np.savez(OUT / f"ccx_{kind}_{nx}x{ny}.npz", X=it.nodes, u=u, elems=it.mesh.elems)
            print(json.dumps(row), flush=True)
    np.savez(OUT / "reference_ccx.npz", X=ref_it.nodes, u=u_ref, elems=ref_it.mesh.elems)
    (OUT / "results_ccx.json").write_text(json.dumps(dict(reference="CalculiX CPE6 160x16 NLGEOM", ref_tip=t_ref.tolist(),
                                                         ref_time=t_ref_s, material="NEO HOOKE C10=mu/2 D1=2/K",
                                                         rows=rows), indent=1))


if __name__ == "__main__":
    main()
