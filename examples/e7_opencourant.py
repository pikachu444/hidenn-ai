"""E7 ring crush with OpenCourant as the reference and for the FE rows.

The finite element rows of the first E7 run came from the in-house explicit
solver. Here every FE result comes from OpenCourant (plane strain as one layer
of fully integrated hexahedra, z fixed, moving planar rigid wall):
  * reference: 16 cells through the wall
  * FE rows: 2 and 4 cells through the wall (same nodes as the T3 rows)
The C-HiDeNN results (the method under study, in-house solver) are read from
reports/e7/CH_*.npz and scored against the OpenCourant reference.

    python e7_opencourant.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from hidennbench import LinearFEM
from hidennbench.compare import field_errors, history_error
from hidennbench.mesh import Mesh, annulus
from hidennbench.references.planestrain import J2, PlaneStrainModel, grid_quads, quads_to_tris, time_history

import e7_ring_crush as e7

DZ = 0.1
MAT = J2(200e3, 0.3, 300.0, 1000.0, 7.85e-9)          # same as e7.MAT
OUT = Path(__file__).resolve().parents[1] / "reports" / "e7"
WORK = Path(os.environ.get("HIDENN_WORK_DIR", "/tmp")) / "oc_e7"


def ring(n_r):
    nt = int(round(np.pi / 2 * (e7.RO - e7.T / 2) / (e7.T / n_r)))
    m = annulus(e7.RO - e7.T, e7.RO, n_r, nt, 0.0, np.pi / 2)
    return m.nodes, grid_quads(nt, n_r)[:, ::-1]          # annulus order is clockwise in (theta, r)


def run(n_r):
    X, q = ring(n_r)
    M = PlaneStrainModel(dz=DZ, t_end=e7.T_END, n_frames=60, title=f"E7 ring crush n_r={n_r}")
    p = M.add_part("ring", X, q, MAT)
    M.fix(p, np.where(np.abs(X[:, 1]) < 1e-9)[0], "y")
    M.fix(p, np.where(np.abs(X[:, 0]) < 1e-9)[0], "x")
    M.rigid_wall((0.0, e7.RO), (0.0, -1.0), velocity=e7.VP, mass=1.0)   # 1 t >> ring (4e-8 t)
    wd = WORK / f"nr{n_r}"
    r = M.run(wd, nt=2)
    assert r.ok, wd
    th = time_history(wd)
    t = th["time"]
    fy = th[next(k for k in th if k.startswith("TH-RWALL") and k.endswith("FNY"))]
    force = np.abs(fy) / DZ * 2                     # per unit depth, both x-halves
    disp = 2 * e7.VP * t                            # full-ring crush distance
    _, U = M.frames(r)
    ep = M.plastic_strain(r)[0]
    cycles = int(np.round(e7.T_END / th["TIME STEP"][1:].mean())) if "TIME STEP" in th else -1
    return X, q, U[0][-1], disp, force, r.wall_time, ep, cycles


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    Xr, qr, ur, d_ref, f_ref, wall_r, ep_r, cyc_r = run(16)
    E_ref = float(np.trapezoid(f_ref, d_ref))
    mref = LinearFEM(Mesh(Xr, quads_to_tris(qr)))
    print("OpenCourant ref E", E_ref, "wall", wall_r, flush=True)
    np.savez(OUT / "reference_oc.npz", X=Xr, quads=qr, u=ur, disp=d_ref, force=f_ref, ep=ep_r)

    def score(method, solver, n_r, X, u, dd, ff, wall, dof, ep_max):
        En = float(np.trapezoid(ff, dd))
        return dict(example="E7", method=method, solver=solver, cells_thru_wall=n_r, dof=dof, wall_s=wall,
                    absorbed_energy=En, energy_err=abs(En - E_ref) / E_ref,
                    mean_force=float(ff[dd > 4.0].mean()), mean_force_ref=float(f_ref[d_ref > 4.0].mean()),
                    force_hist_relL2=history_error(d_ref, f_ref, dd, ff), **field_errors(mref, ur, X, u),
                    ep_max=ep_max)

    rows = []
    for n_r in (2, 4):
        X, q, u, dd, ff, wall, ep, _ = run(n_r)
        rows.append(score("FEM-HEX8", "OpenCourant (1-layer hex, ELFORM 2)", n_r, X, u, dd, ff, wall,
                          2 * len(X), float(ep.max())))
        np.savez(OUT / f"oc_HEX8_nr{n_r}.npz", X=X, quads=q, u=u, disp=dd, force=ff, ep=ep)
        print(json.dumps(rows[-1]), flush=True)
        f = np.load(OUT / f"CH_1_2_2.5_nr{n_r}.npz")
        old = next(r for r in json.loads((OUT / "results.json").read_text())["rows"]
                   if r["method"] == "CH_1_2_2.5" and r["cells_thru_wall"] == n_r)
        rows.append(score("CH_1_2_2.5", "in-house C-HiDeNN explicit", n_r, f["X"], f["u"], f["disp"], f["force"],
                          old["wall_s"], old["dof"], float(np.max(f["ep"]))))
        print(json.dumps(rows[-1]), flush=True)
    (OUT / "results_oc.json").write_text(json.dumps(dict(
        reference="OpenCourant latest-20261011, 1-layer hex plane strain, 16 cells through the wall",
        ref=dict(absorbed_energy=E_ref, mean_force=float(f_ref[d_ref > 4.0].mean()), wall_s=wall_r,
                 ep_max=float(ep_r.max())), rows=rows), indent=1))


if __name__ == "__main__":
    main()
