"""E1 baseline rows recomputed with CalculiX (CPE3 / CPE6, plane strain).

Same meshes and the same consistent nodal loads from the exact Kirsch
tractions (CalculiX 2D elements take only normal pressure on edges, while
the Kirsch tractions also have a shear part). CalculiX solves; the error
measures are evaluated from the CalculiX nodal displacements with the
element's own shape functions, exactly as for the HiDeNN rows. Writes
reports/e1/results_ccx.json with the CalculiX rows and the difference from
the earlier in-house rows.
"""
import json
from pathlib import Path

import numpy as np

from hidennbench import Discretization
from hidennbench.analytic import kirsch
from hidennbench.materials import LinearElastic
from hidennbench.references import calculix

import e1_kirsch_plate as e1

OUT = Path(__file__).resolve().parents[1] / "reports" / "e1"


def ccx_row(kind, n):
    it = e1.build(kind, n)
    m = it.mesh
    disc = Discretization(it, LinearElastic(e1.E, e1.NU, "strain"), quad_degree=6)
    tr = lambda xy, nrm: np.einsum("pij,pj->pi", kirsch(xy, e1.A, e1.S0, e1.E, e1.NU)[1], nrm)  # noqa: E731
    f = disc.traction_load(m.edge_sets["outer_right"], tr) + disc.traction_load(m.edge_sets["outer_top"], tr)
    X = np.column_stack([it.nodes, np.zeros(it.n_nodes)])
    conn = it.conn_q if kind == "FEM-T6" else m.elems
    fixed = {1: it.nodes_where(lambda x: np.abs(x[:, 1]) < 1e-9), 0: it.nodes_where(lambda x: np.abs(x[:, 0]) < 1e-9)}
    loads = np.column_stack([f, np.zeros(len(f))])
    u3, t = calculix.solve(f"/tmp/ccx_e1/{kind}_{n}", X, conn, "CPE6" if kind == "FEM-T6" else "CPE3",
                           e1.E, e1.NU, fixed, loads)
    u = u3[:, :2]
    qd = disc.qd
    u_ex, s_ex = kirsch(qd.xy, e1.A, e1.S0, e1.E, e1.NU)
    w = qd.w
    u_h = qd.interpolate(u)
    l2 = np.sqrt(np.sum(w * np.sum((u_h - u_ex) ** 2, 1)) / np.sum(w * np.sum(u_ex ** 2, 1)))
    s_h = np.asarray(disc.stress_at(u, qd))
    comp = lambda s: (1 + e1.NU) / e1.E * (s - e1.NU * (s[:, 0, 0] + s[:, 1, 1])[:, None, None] * np.eye(2))  # noqa: E731
    en = np.sqrt(np.sum(w * np.einsum("pij,pij->p", s_h - s_ex, comp(s_h - s_ex)))
                 / np.sum(w * np.einsum("pij,pij->p", s_ex, comp(s_ex))))
    scf = float(disc.stress_at(u, it.at_points(np.array([[1e-9, e1.A + 1e-9]])))[0, 0, 0] / e1.S0)
    return dict(method=kind, solver="CalculiX 2.21 " + ("CPE6" if kind == "FEM-T6" else "CPE3"), n=n,
                dof=2 * it.n_nodes, L2=float(l2), energy=float(en), scf=scf, scf_err=abs(scf - 3) / 3, ccx_s=t)


def main():
    old = {(r["method"], r["n"]): r for r in json.loads((OUT / "results.json").read_text()) if r["method"].startswith("FEM")}
    rows = []
    for kind in ("FEM-T3", "FEM-T6"):
        for n in (4, 8, 16, 32, 64):
            r = ccx_row(kind, n)
            o = old[(kind, n)]
            r["diff_vs_inhouse"] = {k: abs(r[k] - o[k]) / abs(o[k]) for k in ("L2", "energy", "scf")}
            rows.append(r)
            print(json.dumps(r), flush=True)
    (OUT / "results_ccx.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
