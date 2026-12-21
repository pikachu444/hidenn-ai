"""E6 projectile on a clamped beam with OpenCourant as the reference and for the FE rows.

Plane strain as one layer of fully integrated hexahedra (z fixed); the two
parts interact through *CONTACT_AUTOMATIC_SURFACE_TO_SURFACE (frictionless,
penalty). Same geometry, materials, gap and impact speed as
e6_two_body_impact.py.
  * reference: cells of 0.0625 mm
  * FE rows: cells of 0.5 mm and 0.25 mm (same nodes as the T3 rows)
The C-HiDeNN results (the method under study, in-house solver) are read from
reports/e6/CH_*.npz and scored against the OpenCourant reference.

    python e6_opencourant.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from hidennbench import LinearFEM
from hidennbench.compare import field_errors, history_error
from hidennbench.mesh import Mesh, rectangle
from hidennbench.references.planestrain import J2, PlaneStrainModel, grid_quads, quads_to_tris

import e6_two_body_impact as e6

DZ = 0.1
STEEL = J2(200e3, 0.3, 500.0, 1000.0, 7.85e-9)        # same as e6.STEEL
ALU = J2(70e3, 0.33, 150.0, 300.0, 2.7e-9)            # same as e6.ALU
OUT = Path(__file__).resolve().parents[1] / "reports" / "e6"
WORK = Path(os.environ.get("HIDENN_WORK_DIR", "/tmp")) / "oc_e6"


def run(h):
    nbx, nby = int(round(e6.BL / h)), max(int(round(e6.BT / h)), 1)
    npx, npy = max(int(round(e6.PW / h)), 1), int(round(e6.PH / h))
    beam = rectangle(e6.BL, e6.BT, nbx, nby, y0=-e6.BT)
    proj = rectangle(e6.PW, e6.PH, npx, npy, y0=e6.GAP)
    M = PlaneStrainModel(dz=DZ, t_end=e6.T_END, n_frames=60, title=f"E6 projectile on beam h={h}")
    b = M.add_part("beam", beam.nodes, grid_quads(nbx, nby), ALU)
    p = M.add_part("projectile", proj.nodes, grid_quads(npx, npy), STEEL)
    M.fix(b, np.where(np.abs(beam.nodes[:, 0]) < 1e-9)[0], "x")
    M.fix(b, np.where(np.abs(beam.nodes[:, 0] - e6.BL) < 1e-9)[0], "xy")
    M.fix(p, np.where(np.abs(proj.nodes[:, 0]) < 1e-9)[0], "x")
    M.velocity(p, (0.0, -e6.V0))
    M.contact(p, b)
    wd = WORK / f"h{h}"
    r = M.run(wd, nt=2)
    assert r.ok, wd
    t, (ub, up) = M.frames(r)
    ep = M.plastic_strain(r)
    imid = (nby // 2) * (nbx + 1)                      # x = 0, y = -BT/2
    assert abs(beam.nodes[imid, 1] + e6.BT / 2) < 1e-9 and abs(beam.nodes[imid, 0]) < 1e-9
    mid = ub[:, imid, 1]
    _, (_, vel_p) = M.frames(r, "Velocity")
    vp = vel_p[:, :, 1].mean(axis=1)                   # mean projectile velocity
    return dict(t=t, mid=mid, vp=vp, Xb=beam.nodes, Xp=proj.nodes, ub=ub[-1], up=up[-1],
                qb=grid_quads(nbx, nby), qp=grid_quads(npx, npy), epb=ep[0], wall=r.wall_time)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    R = run(0.0625)
    mb = LinearFEM(Mesh(R["Xb"], quads_to_tris(R["qb"])))
    mp = LinearFEM(Mesh(R["Xp"], quads_to_tris(R["qp"])))
    print("OpenCourant ref mid max", R["mid"].min(), "v_end", R["vp"][-1], "wall", R["wall"], flush=True)
    np.savez(OUT / "reference_oc.npz", **{k: v for k, v in R.items() if k != "wall"})

    def score(method, solver, h, d, wall, dof, ep_max):
        feb = field_errors(mb, R["ub"], d["Xb"], d["ub"])
        fep = field_errors(mp, R["up"], d["Xp"], d["up"])
        return dict(example="E6", method=method, solver=solver, h=h, dof=dof, wall_s=wall,
                    mid_hist_relL2=history_error(R["t"], R["mid"], d["t"], d["mid"]),
                    mid_max=float(d["mid"].min()),
                    mid_max_err=float(abs(d["mid"].min() - R["mid"].min()) / abs(R["mid"].min())),
                    v_proj_end=float(d["vp"][-1]), v_proj_end_ref=float(R["vp"][-1]),
                    beam_mean_disp_err=feb["mean_disp_err"], proj_mean_disp_err=fep["mean_disp_err"],
                    beam_rel_L2=feb["rel_L2"], ep_max_beam=ep_max)

    old_rows = json.loads((OUT / "results.json").read_text())["rows"]
    rows = []
    for h in (0.5, 0.25):
        d = run(h)
        rows.append(score("FEM-HEX8", "OpenCourant (1-layer hex, ELFORM 2)", h, d, d["wall"],
                          2 * (len(d["Xb"]) + len(d["Xp"])), float(d["epb"].max())))
        np.savez(OUT / f"oc_HEX8_h{h}.npz", **{k: v for k, v in d.items() if k != "wall"})
        print(json.dumps(rows[-1]), flush=True)
        f = dict(np.load(OUT / f"CH_1_2_2.5_h{h}.npz"))
        old = next(r for r in old_rows if r["method"] == "CH_1_2_2.5" and r["h"] == h)
        rows.append(score("CH_1_2_2.5", "in-house C-HiDeNN explicit", h, f, old["wall_s"], old["dof"],
                          float(np.max(f["epb"]))))
        print(json.dumps(rows[-1]), flush=True)
    (OUT / "results_oc.json").write_text(json.dumps(dict(
        reference="OpenCourant latest-20261011, 1-layer hex plane strain, 0.0625 mm cells, "
                  "automatic surface-to-surface contact",
        ref=dict(mid_max=float(R["mid"].min()), v_proj_end=float(R["vp"][-1]), wall_s=R["wall"],
                 ep_max_beam=float(R["epb"].max())), rows=rows), indent=1))


if __name__ == "__main__":
    main()
