"""E5 - elastoplastic impact on a rigid wall (plane-strain Taylor test).

Copper bar, half model (symmetry at x = 0): half-width 3.2 mm, length 32.4 mm,
initial velocity 227 m/s toward a rigid wall at y = 0; finite-strain J2 with
linear hardening (E 117 GPa, nu 0.35, rho 8.93e-9 t/mm^3, sigma_y 400 MPa,
H 100 MPa); 80 microseconds. Plane-strain variant of the classic
Wilkins-Guinan / Simo Taylor-bar benchmark: large plastic strain (> 100 %),
contact with a wall, wave propagation - the ingredients of crash analysis.
Units: mm, s, t, N, MPa.

Reference: T6 on 12 x 121 cells. Coarse models on 4 x 40 and 8 x 81 cells.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from hidennbench import CHiDeNN, Discretization, LinearFEM, rectangle
from hidennbench.compare import field_errors
from hidennbench.contact import RigidWall
from hidennbench.interp.fem import QuadraticFEM
from hidennbench.materials import J2Plasticity
from hidennbench.solvers.explicit import ExplicitSolver, Part

W, L, V0, T_END = 3.2, 32.4, 227e3, 80e-6
MAT = J2Plasticity(117e3, 0.35, 400.0, 100.0, rho=8.93e-9)
OUT = Path(__file__).resolve().parents[1] / "reports" / "e5"


def make(kind, nx, ny):
    if kind == "FEM-T6":
        return QuadraticFEM(rectangle(W, L, max(nx // 2, 1), ny // 2))
    m = rectangle(W, L, nx, ny)
    if kind == "FEM-T3":
        return LinearFEM(m)
    _, s, p, a = kind.split("_")
    return CHiDeNN(m, int(s), int(p), float(a), support="patch")


def run(it, n_frames=40):
    d = Discretization(it, MAT, quad_degree=4 if not it.name.startswith("C-") else 6)
    sym = it.nodes_where(lambda x: np.abs(x[:, 0]) < 1e-9)
    bottom = it.nodes_where(lambda x: np.abs(x[:, 1]) < 1e-9)
    s = ExplicitSolver([Part(d, fixed=[(sym, 0)], v0=(0.0, -V0))])
    # all nodes in the lower 40 % may touch the wall after mushrooming
    cand = it.nodes_where(lambda x: x[:, 1] < 0.4 * L)
    s.contacts = [RigidWall((0.0, 0.0), (0.0, 1.0), cand, stiffness=s.penalty(cand, 0.1))]
    r = s.run(T_END, n_frames, verbose=True)
    return d, r


def metrics(it, r):
    x = it.nodes + r.u[-1]
    return dict(final_length=float(x[:, 1].max()), foot_halfwidth=float(x[x[:, 1] < 0.5, 0].max()),
                ep_max=float(np.max(r.ep[-1][0])), ke_end=float(r.energies[-1, 0]),
                e_total_drift=float((r.energies[-1].sum() - r.energies[0].sum()) / r.energies[0].sum()))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ref_it = make("FEM-T6", 24, 243)
    dref, rr = run(ref_it)
    mref = metrics(ref_it, rr)
    print("ref", rr.dt, rr.n_steps, rr.wall_time, mref, flush=True)
    np.savez(OUT / "reference.npz", X=ref_it.nodes, u=rr.u[-1], elems=ref_it.mesh.elems, ep=rr.ep[-1][0],
             qxy=dref.qd.xy, t=rr.times, energies=rr.energies)
    rows = []
    for nx, ny in ((4, 40), (8, 81)):
        for kind in ("FEM-T3", "FEM-T6", "CH_1_2_2.5"):
            it = make(kind, nx, ny)
            d, r = run(it)
            mm = metrics(it, r)
            fe = field_errors(ref_it, rr.u[-1], it.nodes, r.u[-1])
            row = dict(example="E5", method=kind, mesh=f"{nx}x{ny}", dof=2 * it.n_nodes, dt=r.dt, steps=r.n_steps,
                       wall_s=r.wall_time, **fe, **mm,
                       length_err=abs(mm["final_length"] - mref["final_length"]) / (L - mref["final_length"]),
                       foot_err=abs(mm["foot_halfwidth"] - mref["foot_halfwidth"]) / (mref["foot_halfwidth"] - W))
            rows.append(row)
            np.savez(OUT / f"{kind}_{nx}x{ny}.npz", X=it.nodes, u=r.u[-1], elems=it.mesh.elems, ep=r.ep[-1][0],
                     qxy=d.qd.xy, t=r.times, energies=r.energies)
            print(json.dumps(row), flush=True)
    (OUT / "results.json").write_text(json.dumps(dict(ref=dict(dt=rr.dt, steps=rr.n_steps, wall_s=rr.wall_time, **mref),
                                                      rows=rows), indent=1))


if __name__ == "__main__":
    main()
