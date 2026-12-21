"""E4 - nonlinear dynamics: neo-Hookean cantilever, tip load applied then released.

Same beam as E3 (10 x 1, plane strain, E = 1000, nu = 0.3, rho = 1e-3).
End traction Q = 2 applied suddenly at t = 0 and removed at t = 1.0 (about
half the first period), then free vibration to t = 3.0. Explicit central
differences for all methods, CFL 0.8. Reference: T6 on 80 x 8 cells.
Mirrors the load/unload dynamic tests of Liu Y. et al. (Eng. Comput. 2026).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from e3_hyperelastic_cantilever import LX, LY, NU, E, make  # noqa: E402

from hidennbench import Discretization  # noqa: E402
from hidennbench.compare import field_errors, history_error  # noqa: E402
from hidennbench.materials import NeoHookean  # noqa: E402
from hidennbench.solvers.explicit import ExplicitSolver, Part  # noqa: E402

Q, T_OFF, T_END, RHO = 2.0, 1.0, 3.0, 1e-3
OUT = Path(__file__).resolve().parents[1] / "reports" / "e4"


def run(it, n_frames=150):
    d = Discretization(it, NeoHookean(E, NU, rho=RHO), quad_degree=6)
    left = it.nodes_where(lambda x: np.abs(x[:, 0]) < 1e-9)
    f = jnp.asarray(d.traction_load(it.mesh.edge_sets["right"], lambda xy, n: np.tile([0.0, -Q], (len(xy), 1))))
    s = ExplicitSolver([Part(d, fixed=[(left, 0), (left, 1)])],
                       traction=lambda t: f * (t < T_OFF))
    r = s.run(T_END, n_frames)
    pd = it.at_points(np.array([[LX - 1e-9, LY / 2]]))
    tip = np.array([pd.interpolate(u)[0, 1] for u in r.u])
    return r, tip


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ref_it = make("FEM-T6", 160, 16)
    rr, tip_ref = run(ref_it)
    print("ref", rr.dt, rr.n_steps, rr.wall_time, tip_ref.min(), flush=True)
    np.savez(OUT / "reference.npz", t=rr.times, tip=tip_ref, X=ref_it.nodes, u=rr.u[::10], elems=ref_it.mesh.elems)
    rows = []
    for nx, ny in ((20, 2), (40, 4)):
        for kind in ("FEM-T3", "FEM-T6", "CH_1_2_2.5"):
            it = make(kind, nx, ny)
            r, tip = run(it)
            k = np.argmin(np.abs(rr.times - T_OFF))
            fe_on = field_errors(ref_it, rr.u[k], it.nodes, r.u[np.argmin(np.abs(r.times - T_OFF))])
            fe_end = field_errors(ref_it, rr.u[-1], it.nodes, r.u[-1])
            row = dict(example="E4", method=kind, mesh=f"{nx}x{ny}", dof=2 * it.n_nodes, dt=r.dt, steps=r.n_steps,
                       wall_s=r.wall_time, tip_hist_relL2=history_error(rr.times, tip_ref, r.times, tip),
                       tip_min=float(tip.min()), tip_min_err=float(abs(tip.min() - tip_ref.min()) / abs(tip_ref.min())),
                       mean_disp_err_t1=fe_on["mean_disp_err"], mean_disp_err_end=fe_end["mean_disp_err"],
                       rel_L2_end=fe_end["rel_L2"])
            rows.append(row)
            np.savez(OUT / f"{kind}_{nx}x{ny}.npz", t=r.times, tip=tip, X=it.nodes, u=r.u[::10], elems=it.mesh.elems)
            print(json.dumps(row), flush=True)
    (OUT / "results.json").write_text(json.dumps(dict(ref=dict(dt=rr.dt, steps=rr.n_steps, wall_s=rr.wall_time,
                                                              tip_min=float(tip_ref.min())), rows=rows), indent=1))


if __name__ == "__main__":
    main()
