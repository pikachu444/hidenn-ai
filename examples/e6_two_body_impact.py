"""E6 - two deformable parts in contact: projectile on a clamped beam.

Half model (symmetry at x = 0). Steel projectile 2 x 4 mm (half-width x
height) at 100 m/s hits an aluminium beam of half-span 20 mm and thickness
2 mm, clamped at x = 20. Both parts finite-strain J2. Two-pass
node-to-segment penalty contact. 120 microseconds. This is the smallest
multi-part problem where contact between deforming bodies drives the
response, i.e. the case the HiDeNN papers have not demonstrated.
Reference: T6 with cells of ~0.125 mm. Coarse models with 0.5 mm and 0.25 mm.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from hidennbench import CHiDeNN, Discretization, LinearFEM, rectangle
from hidennbench.compare import field_errors, history_error
from hidennbench.contact import NodeToSegment
from hidennbench.interp.fem import QuadraticFEM
from hidennbench.materials import J2Plasticity
from hidennbench.solvers.explicit import ExplicitSolver, Part

STEEL = J2Plasticity(200e3, 0.3, 500.0, 1000.0, rho=7.85e-9)
ALU = J2Plasticity(70e3, 0.33, 150.0, 300.0, rho=2.7e-9)
PW, PH, BL, BT, GAP, V0, T_END = 2.0, 4.0, 20.0, 2.0, 0.05, 100e3, 120e-6
OUT = Path(__file__).resolve().parents[1] / "reports" / "e6"


def interp(kind, m):
    if kind == "FEM-T6":
        return QuadraticFEM(m)
    if kind == "FEM-T3":
        return LinearFEM(m)
    _, s, p, a = kind.split("_")
    return CHiDeNN(m, int(s), int(p), float(a), support="patch")


def build(kind, h):
    f = 2 if kind == "FEM-T6" else 1           # T6 uses half as many cells: same unknowns
    beam = rectangle(BL, BT, int(round(BL / h / f)), max(int(round(BT / h / f)), 1), y0=-BT)
    proj = rectangle(PW, PH, max(int(round(PW / h / f)), 1), int(round(PH / h / f)), y0=GAP)
    ib, ip = interp(kind, beam), interp(kind, proj)
    q = 6 if kind.startswith("CH") else 4
    db, dp = Discretization(ib, ALU, quad_degree=q), Discretization(ip, STEEL, quad_degree=q)
    sym_b = ib.nodes_where(lambda x: np.abs(x[:, 0]) < 1e-9)
    clamp = ib.nodes_where(lambda x: np.abs(x[:, 0] - BL) < 1e-9)
    sym_p = ip.nodes_where(lambda x: np.abs(x[:, 0]) < 1e-9)
    parts = [Part(db, fixed=[(sym_b, 0), (clamp, 0), (clamp, 1)], name="beam"),
             Part(dp, fixed=[(sym_p, 0)], v0=(0.0, -V0), name="projectile")]
    s = ExplicitSolver(parts)
    off = s.offsets
    top_b = ib.nodes_where(lambda x: np.abs(x[:, 1]) < 1e-9)
    bot_p = ip.nodes_where(lambda x: np.abs(x[:, 1] - GAP) < 1e-9) + off[1]
    seg_b = beam.edge_sets["top"]
    seg_p = proj.edge_sets["bottom"] + off[1]
    s.contacts = [NodeToSegment(bot_p, seg_b, s.penalty(bot_p, 0.1), max_pen=0.5),
                  NodeToSegment(top_b, seg_p, s.penalty(top_b, 0.1), max_pen=0.5)]
    return s, ib, ip


def run(kind, h, n_frames=60):
    s, ib, ip = build(kind, h)
    r = s.run(T_END, n_frames, verbose=True)
    o = r.offsets
    pd = ib.at_points(np.array([[1e-9, -BT / 2]]))
    mid = np.array([pd.interpolate(u[o[0]:o[1]])[0, 1] for u in r.u])
    vp = np.gradient(np.array([u[o[1]:o[2], 1].mean() for u in r.u]), r.times)
    return s, r, ib, ip, mid, vp


def main(h_ref=0.125):
    OUT.mkdir(parents=True, exist_ok=True)
    sr, rr, ibr, ipr, mid_r, vp_r = run("FEM-T6", h_ref)
    o = rr.offsets
    print("ref", rr.dt, rr.n_steps, rr.wall_time, mid_r.min(), vp_r[-1], flush=True)
    np.savez(OUT / "reference.npz", t=rr.times, mid=mid_r, vp=vp_r, Xb=ibr.nodes, Xp=ipr.nodes,
             ub=rr.u[-1][o[0]:o[1]], up=rr.u[-1][o[1]:o[2]], eb=ibr.mesh.elems, ep_=ipr.mesh.elems,
             epb=rr.ep[-1][0], energies=rr.energies)
    rows = []
    for h in (0.5, 0.25):
        for kind in ("FEM-T3", "FEM-T6", "CH_1_2_2.5"):
            s, r, ib, ip, mid, vp = run(kind, h)
            oo = r.offsets
            feb = field_errors(ibr, rr.u[-1][o[0]:o[1]], ib.nodes, r.u[-1][oo[0]:oo[1]])
            fep = field_errors(ipr, rr.u[-1][o[1]:o[2]], ip.nodes, r.u[-1][oo[1]:oo[2]])
            row = dict(example="E6", method=kind, h=h, dof=2 * (ib.n_nodes + ip.n_nodes), dt=r.dt, steps=r.n_steps,
                       wall_s=r.wall_time, mid_hist_relL2=history_error(rr.times, mid_r, r.times, mid),
                       mid_max=float(mid.min()), mid_max_err=float(abs(mid.min() - mid_r.min()) / abs(mid_r.min())),
                       v_proj_end=float(vp[-1]), v_proj_end_ref=float(vp_r[-1]),
                       beam_mean_disp_err=feb["mean_disp_err"], proj_mean_disp_err=fep["mean_disp_err"],
                       beam_rel_L2=feb["rel_L2"], ep_max_beam=float(np.max(r.ep[-1][0])))
            rows.append(row)
            np.savez(OUT / f"{kind}_h{h}.npz", t=r.times, mid=mid, vp=vp, Xb=ib.nodes, Xp=ip.nodes,
                     ub=r.u[-1][oo[0]:oo[1]], up=r.u[-1][oo[1]:oo[2]], eb=ib.mesh.elems, ep_=ip.mesh.elems,
                     epb=r.ep[-1][0], energies=r.energies)
            print(json.dumps(row), flush=True)
    (OUT / "results.json").write_text(json.dumps(dict(ref=dict(dt=rr.dt, steps=rr.n_steps, wall_s=rr.wall_time,
                                                              mid_max=float(mid_r.min())), rows=rows), indent=1))


if __name__ == "__main__":
    main()
