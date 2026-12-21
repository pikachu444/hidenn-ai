"""E7 - crash-type energy absorber: lateral crushing of a thin steel ring.

Quarter model of a ring (outer radius 20 mm, wall 1.5 mm, plane strain)
crushed by a rigid plate moving down at 20 m/s. The quarter model uses the
ring's horizontal mid-plane as a symmetry plane, so a plate travel of 6 mm
in the model equals a full-ring crush of 12 mm (30 % of the diameter) between
two plates; forces and displacements are reported for the full ring
(force x 2 for the x-symmetry, crush distance x 2). Finite-strain J2 steel. This is the
textbook energy-absorber problem (plastic hinges, force plateau) and the
2D analogue of the tube and rail crushing in the crashbench examples.
Outputs the plate force-displacement curve, mean crush force, absorbed
energy and the final shape. Reference: T6 with 8 cells through the wall.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from hidennbench import CHiDeNN, Discretization, LinearFEM
from hidennbench.compare import field_errors, history_error
from hidennbench.contact import RigidWall
from hidennbench.interp.fem import QuadraticFEM
from hidennbench.materials import J2Plasticity
from hidennbench.mesh import annulus
from hidennbench.solvers.explicit import ExplicitSolver, Part

RO, T, VP, CRUSH = 20.0, 1.5, 20e3, 6.0          # quarter-model plate travel
T_END = CRUSH / VP
MAT = J2Plasticity(200e3, 0.3, 300.0, 1000.0, rho=7.85e-9)
OUT = Path(__file__).resolve().parents[1] / "reports" / "e7"


def make(kind, n_r):
    f = 2 if kind == "FEM-T6" else 1
    nr = max(n_r // f, 1)
    nt = int(round(np.pi / 2 * (RO - T / 2) / (T / n_r))) // f       # near-square cells
    m = annulus(RO - T, RO, nr, nt, 0.0, np.pi / 2)
    if kind == "FEM-T6":
        return QuadraticFEM(m)
    if kind == "FEM-T3":
        return LinearFEM(m)
    _, s, p, a = kind.split("_")
    return CHiDeNN(m, int(s), int(p), float(a), support="patch")


def run(it, n_frames=60):
    d = Discretization(it, MAT, quad_degree=6 if it.name.startswith("C-") else 4)
    on_y0 = it.nodes_where(lambda x: np.abs(x[:, 1]) < 1e-9)   # symmetry plane y = 0 (fixed base, mid-plane)
    on_x0 = it.nodes_where(lambda x: np.abs(x[:, 0]) < 1e-9)   # symmetry plane x = 0
    s = ExplicitSolver([Part(d, fixed=[(on_y0, 1), (on_x0, 0)])])
    cand = it.nodes_where(lambda x: np.hypot(x[:, 0], x[:, 1]) > RO - 1e-6)
    s.contacts = [RigidWall((0.0, RO), (0.0, -1.0), cand, stiffness=s.penalty(cand, 0.1), velocity=(0.0, -VP))]
    r = s.run(T_END, n_frames, verbose=True)
    disp = 2 * VP * r.times                                    # full-ring crush distance
    force = np.array([rr[0, 1] for rr in r.reactions])         # contact reaction on the plate, upward
    force = np.concatenate([[0.0], force]) * 2                 # both halves (x-symmetry), per unit depth
    return d, r, disp, force


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ref_it = make("FEM-T6", 16)
    dref, rr, d_ref, f_ref = run(ref_it)
    E_ref = float(np.trapezoid(f_ref, d_ref))
    print("ref", rr.dt, rr.n_steps, rr.wall_time, "E", E_ref, flush=True)
    np.savez(OUT / "reference.npz", X=ref_it.nodes, u=rr.u[-1], elems=ref_it.mesh.elems, ep=rr.ep[-1][0],
             qxy=dref.qd.xy, disp=d_ref, force=f_ref)
    rows = []
    for n_r in (2, 4):
        for kind in ("FEM-T3", "FEM-T6", "CH_1_2_2.5"):
            it = make(kind, n_r)
            d, r, dd, ff = run(it)
            En = float(np.trapezoid(ff, dd))
            fe = field_errors(ref_it, rr.u[-1], it.nodes, r.u[-1])
            k = dd > 4.0
            row = dict(example="E7", method=kind, cells_thru_wall=n_r, dof=2 * it.n_nodes, dt=r.dt, steps=r.n_steps,
                       wall_s=r.wall_time, absorbed_energy=En, energy_err=abs(En - E_ref) / E_ref,
                       mean_force=float(ff[k].mean()), mean_force_ref=float(f_ref[d_ref > 4.0].mean()),
                       force_hist_relL2=history_error(d_ref, f_ref, dd, ff), **fe,
                       ep_max=float(np.max(r.ep[-1][0])))
            rows.append(row)
            np.savez(OUT / f"{kind}_nr{n_r}.npz", X=it.nodes, u=r.u[-1], elems=it.mesh.elems, ep=r.ep[-1][0],
                     qxy=d.qd.xy, disp=dd, force=ff)
            print(json.dumps(row), flush=True)
    (OUT / "results.json").write_text(json.dumps(dict(ref=dict(dt=rr.dt, steps=rr.n_steps, wall_s=rr.wall_time,
                                                              absorbed_energy=E_ref), rows=rows), indent=1))


if __name__ == "__main__":
    main()
