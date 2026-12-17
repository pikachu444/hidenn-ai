"""E5 plane-strain Taylor impact with OpenCourant as the reference and for the FE rows.

Plane strain as one layer of fully integrated hexahedra (z fixed), stationary
planar rigid wall at y = 0. Same bar, material and speed as e5_taylor_impact.py.
  * reference: 32 x 324 cells (0.1 mm), the deck of tools/make_deck_stdlib.py
  * FE rows: 4 x 40 and 8 x 81 cells (same nodes as the T3 rows)
The C-HiDeNN results (the method under study, in-house solver) are read from
reports/e5/CH_*.npz and scored against the OpenCourant reference.

    python e5_opencourant.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from hidennbench import LinearFEM
from hidennbench.compare import field_errors
from hidennbench.mesh import Mesh, rectangle
from hidennbench.references.planestrain import J2, PlaneStrainModel, grid_quads, quads_to_tris

import e5_taylor_impact as e5

DZ = 0.1
MAT = J2(117e3, 0.35, 400.0, 100.0, 8.93e-9)          # same as e5.MAT
OUT = Path(__file__).resolve().parents[1] / "reports" / "e5"
WORK = Path(os.environ.get("HIDENN_WORK_DIR", "/tmp")) / "oc_e5b"
TIMEOUT = float(os.environ.get("HIDENN_E5_TIMEOUT_S", 4 * 3600)) or None  # 0 disables the timeout


def run(nx, ny):
    m = rectangle(e5.W, e5.L, nx, ny)
    q = grid_quads(nx, ny)
    M = PlaneStrainModel(dz=DZ, t_end=e5.T_END, n_frames=40, title=f"E5 Taylor impact {nx}x{ny}")
    p = M.add_part("bar", m.nodes, q, MAT)
    M.fix(p, np.where(np.abs(m.nodes[:, 0]) < 1e-9)[0], "x")
    M.velocity(p, (0.0, -e5.V0))
    M.rigid_wall((0.0, 0.0), (0.0, 1.0))
    r = M.run(WORK / f"{nx}x{ny}", nt=2, timeout=TIMEOUT)
    assert r.ok
    _, (U,) = M.frames(r)
    ep = M.plastic_strain(r)[0]
    x = m.nodes + U[-1]
    return dict(X=m.nodes, quads=q, u=U[-1], ep=ep, final_length=float(x[:, 1].max()),
                max_halfwidth=float(x[:, 0].max()), wall=r.wall_time)


def main():
    R = run(32, 324)
    mref = LinearFEM(Mesh(R["X"], quads_to_tris(R["quads"])))
    print("OpenCourant ref", R["final_length"], R["max_halfwidth"], R["wall"], flush=True)
    np.savez(OUT / "reference_oc.npz", **{k: v for k, v in R.items() if k != "wall"})

    def score(method, solver, mesh, X, u, final_length, max_halfwidth, wall, dof, ep_max):
        return dict(example="E5", method=method, solver=solver, mesh=mesh, dof=dof, wall_s=wall,
                    **field_errors(mref, R["u"], X, u), final_length=final_length, max_halfwidth=max_halfwidth,
                    length_err=abs(final_length - R["final_length"]) / (e5.L - R["final_length"]),
                    spread_err=abs(max_halfwidth - R["max_halfwidth"]) / (R["max_halfwidth"] - e5.W),
                    ep_max=ep_max)

    old_rows = json.loads((OUT / "results.json").read_text())["rows"]
    rows = []
    for nx, ny in ((4, 40), (8, 81)):
        d = run(nx, ny)
        rows.append(score("FEM-HEX8", "OpenCourant (1-layer hex, ELFORM 2)", f"{nx}x{ny}", d["X"], d["u"],
                          d["final_length"], d["max_halfwidth"], d["wall"], 2 * len(d["X"]), float(d["ep"].max())))
        np.savez(OUT / f"oc_HEX8_{nx}x{ny}.npz", **{k: v for k, v in d.items() if k != "wall"})
        print(json.dumps(rows[-1]), flush=True)
        f = np.load(OUT / f"CH_1_2_2.5_{nx}x{ny}.npz")
        old = next(r for r in old_rows if r["method"] == "CH_1_2_2.5" and r["mesh"] == f"{nx}x{ny}")
        x = f["X"] + f["u"]
        rows.append(score("CH_1_2_2.5", "in-house C-HiDeNN explicit", f"{nx}x{ny}", f["X"], f["u"],
                          float(x[:, 1].max()), float(x[:, 0].max()), old["wall_s"], old["dof"],
                          float(np.max(f["ep"]))))
        print(json.dumps(rows[-1]), flush=True)
    (OUT / "results_oc.json").write_text(json.dumps(dict(
        reference="OpenCourant latest-20261011, 1-layer hex plane strain, 32 x 324 cells",
        ref=dict(final_length=R["final_length"], max_halfwidth=R["max_halfwidth"], wall_s=R["wall"],
                 ep_max=float(R["ep"].max())), rows=rows), indent=1))


if __name__ == "__main__":
    main()
