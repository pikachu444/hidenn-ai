"""E1b - HiDeNN r-adaptivity on the Kirsch plate.

Interior nodes of the T3 mesh are moved by minimising the total potential
energy (the HiDeNN 'training' with trainable nodal coordinates). The adapted
mesh is then evaluated exactly like E1.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from e1_kirsch_plate import A, B, E, NU, OUT, S0, run  # noqa: E402

from hidennbench import Dirichlet, LinearFEM, quarter_plate_with_hole  # noqa: E402
from hidennbench.analytic import kirsch  # noqa: E402
from hidennbench.hidenn_r import r_adapt  # noqa: E402
from hidennbench.materials import LinearElastic  # noqa: E402


def main(levels=(4, 8, 16), n_iter=200):
    rows = []
    for n in levels:
        m = quarter_plate_with_hole(A, B, n, n, grading=3.0)
        bnd = np.unique(m.boundary_edges())
        movable = np.setdiff1d(np.arange(m.n_nodes), bnd)
        bc_fn = lambda it: Dirichlet().add(it.nodes_where(lambda x: np.abs(x[:, 1]) < 1e-9), 1) \
                                      .add(it.nodes_where(lambda x: np.abs(x[:, 0]) < 1e-9), 0)
        trac = lambda xy, nrm: np.einsum("pij,pj->pi", kirsch(xy, A, S0, E, NU)[1], nrm)
        load_fn = lambda d: d.traction_load(d.mesh.edge_sets["outer_right"], trac) + \
                            d.traction_load(d.mesh.edge_sets["outer_top"], trac)
        m2, hist = r_adapt(m, LinearElastic(E, NU), bc_fn, load_fn, movable, n_iter=n_iter, lr=0.02)
        r0 = run("FEM-T3", n, "nodal")
        r1 = run("FEM-T3", n, "nodal", interp=LinearFEM(m2))
        r1["method"] = "HiDeNN-r(T3)"
        r1["train_seconds"] = hist[-1][2]
        r1["pi_history"] = hist
        np.savez(OUT / f"r_adapt_n{n}.npz", nodes0=m.nodes, nodes=m2.nodes, elems=m.elems)
        print(json.dumps({k: r0[k] for k in ("n", "dof", "L2", "energy", "scf")}),
              json.dumps({k: r1[k] for k in ("n", "dof", "L2", "energy", "scf", "train_seconds")}), flush=True)
        rows += [r1]
    (OUT / "results_r_adapt.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
