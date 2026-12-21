"""E4 with CalculiX as reference and for the FE rows.

Same beam, load and release as e4_hyperelastic_dynamic.py; all methods use
the uncoupled neo-Hookean law of CalculiX (*HYPERELASTIC, NEO HOOKE).
  * reference and FE rows: CalculiX *DYNAMIC (implicit HHT, ALPHA = -0.05),
    NLGEOM, automatic increments with maximum 2.5e-3,
    step 1 with the end load to t = 1, step 2 without it to t = 3
  * C-HiDeNN: in-house explicit central differences (the method under study)
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import e4_hyperelastic_dynamic as e4  # noqa: E402
from e3_hyperelastic_cantilever import LX, LY, make  # noqa: E402

from hidennbench import Discretization  # noqa: E402
from hidennbench.compare import field_errors, history_error  # noqa: E402
from hidennbench.materials import NeoHookeanUncoupled  # noqa: E402
from hidennbench.references import calculix  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "reports" / "e4"
MAT = NeoHookeanUncoupled(e4.E, e4.NU, rho=e4.RHO)
C10, D1 = MAT.constants()
DT = 2.5e-3


def parse_blocks(dat, n_nodes):
    """All displacement blocks in a .dat file: list of (set, time, {node: u})."""
    out, cur = [], None
    for line in Path(dat).read_text().splitlines():
        m = re.search(r"displacements \(vx,vy,vz\) for set (\S+) and time\s+(\S+)", line)
        if m:
            cur = (m.group(1), float(m.group(2)), {})
            out.append(cur)
            continue
        p = line.split()
        if cur is not None and len(p) == 4:
            try:
                cur[2][int(p[0]) - 1] = [float(v) for v in p[1:]]
            except ValueError:
                cur = None
        elif cur is not None and p:
            cur = None
    return out


def read_frd_disp(frd, n_nodes):
    """Displacement blocks of a CalculiX .frd file: list of (time, {node: u})."""
    out, cur, t = [], None, None
    for line in Path(frd).read_text().splitlines():
        if line.startswith("    1PSTEP") or line.startswith("  100CL"):
            if line.startswith("  100CL"):
                t = float(line[12:24])
            continue
        if line.startswith(" -4  DISP"):
            cur = {}
            out.append((t, cur))
            continue
        if cur is not None and line.startswith(" -1"):
            nid = int(line[3:13])
            cur[nid - 1] = [float(line[13 + 12 * k:25 + 12 * k]) for k in range(3)]
        elif cur is not None and line.startswith(" -3"):
            cur = None
    return out


# HHT-alpha: a little numerical damping of the highest mesh frequencies; with ALPHA=0 the
# fine reference mesh forced increments down to ~7e-5 (hours of run time)
ALPHA = -0.05
N_OUT0, N_OUT1 = 100, 200          # output every 0.01 time units


def ccx(kind, nx, ny, tag):
    it = make(kind, nx, ny)
    d = Discretization(it, MAT, quad_degree=6)
    f = d.traction_load(it.mesh.edge_sets["right"], lambda xy, n: np.tile([0.0, -e4.Q], (len(xy), 1)))
    left = it.nodes_where(lambda x: np.abs(x[:, 0]) < 1e-9)
    tipn = int(np.argmin(np.linalg.norm(it.nodes - np.array([LX, LY / 2]), axis=1)))
    X = np.column_stack([it.nodes, np.zeros(it.n_nodes)])
    conn = it.conn_q if kind == "FEM-T6" else it.mesh.elems
    wd = Path(f"/tmp/ccx_e4/{tag}")
    wd.mkdir(parents=True, exist_ok=True)
    calculix.write_inp(wd / "job.inp", X, conn, "CPE6" if kind == "FEM-T6" else "CPE3", 0, 0, {0: left, 1: left},
                       None, material_cards=["*HYPERELASTIC, NEO HOOKE", f"{C10:.12e}, {D1:.12e}",
                                             "*DENSITY", f"{e4.RHO:.12e}"])
    s = (wd / "job.inp").read_text()
    head = s[:s.index("*STEP")]
    fixed_bc = s[s.index("*BOUNDARY"):s.index("*NODE PRINT")]
    L = [head.rstrip(), "*NSET, NSET=TIP", str(tipn + 1),
         # output times apply to all output requests of a step in CalculiX: a dense grid
         # gives the tip history, and the fields at T_OFF and T_END are on the grid
         "*TIME POINTS, NAME=TP0, TIME=TOTAL TIME"] + [f"{v:.6f}" for v in np.arange(1, N_OUT0 + 1) * e4.T_OFF / N_OUT0] + \
        ["*TIME POINTS, NAME=TP1, TIME=TOTAL TIME"] + \
        [f"{v:.6f}" for v in e4.T_OFF + np.arange(1, N_OUT1 + 1) * (e4.T_END - e4.T_OFF) / N_OUT1]
    cl = [f"{i + 1}, {c + 1}, {v:.12e}" for i, row in enumerate(f) for c, v in enumerate(row) if v != 0.0]
    for k, (t0, t1, loads) in enumerate(((0.0, e4.T_OFF, cl), (e4.T_OFF, e4.T_END, None))):
        # automatic increments (max DT): the sudden load makes fixed increments diverge on fine meshes
        L += ["*STEP, NLGEOM, INC=50000", f"*DYNAMIC, ALPHA={ALPHA}",
              f"{DT:.12e}, {t1 - t0:.12e}, 1e-7, {DT:.12e}"]
        if k == 0:
            L += [fixed_bc.rstrip(), "*CLOAD"] + loads
        else:
            L += ["*CLOAD, OP=NEW"]
        L += ["*NODE PRINT, NSET=TIP, TIME POINTS=TP" + str(k), "U", "*NODE FILE, TIME POINTS=TP" + str(k), "U",
              "*END STEP"]
    (wd / "job.inp").write_text("\n".join(L) + "\n")
    import subprocess
    import time
    t0 = time.perf_counter()
    subprocess.run(["ccx", "-i", "job"], cwd=wd, check=True, stdout=open(wd / "ccx.log", "w"),
                   stderr=subprocess.STDOUT, env={"OMP_NUM_THREADS": "4", "PATH": "/usr/bin:/bin"})
    wall = time.perf_counter() - t0
    blocks = parse_blocks(wd / "job.dat", it.n_nodes)
    tip_b = [(t + (e4.T_OFF if i >= 0 and False else 0), u) for (sname, t, u) in blocks if sname == "TIP" for i in [0]]
    # step-local times: CalculiX prints total time, use as is
    times = np.array([0.0] + [t for s_, t, u in blocks if s_ == "TIP"])
    tip = np.array([0.0] + [u[tipn][1] for s_, t, u in blocks if s_ == "TIP"])
    full = read_frd_disp(wd / "job.frd", it.n_nodes)

    def field(target):
        t, u = min(full, key=lambda tu: abs(tu[0] - target))
        assert abs(t - target) < 1e-6, (t, target)
        U = np.zeros((it.n_nodes, 2))
        for i, v in u.items():
            U[i] = v[:2]
        return U
    return it, times, tip, field(e4.T_OFF), field(e4.T_END), wall


def main():
    ref_it, t_ref, tip_ref, u1_ref, u3_ref, wref = ccx("FEM-T6", 160, 16, "ref")
    print("CalculiX ref tip min", tip_ref.min(), "wall", wref, "samples", len(t_ref), t_ref[-1], flush=True)
    e4.NeoHookean = lambda E, nu, rho: NeoHookeanUncoupled(E, nu, rho)     # same law for C-HiDeNN
    rows = []
    for nx, ny in ((20, 2), (40, 4)):
        for kind in ("FEM-T3", "FEM-T6", "CH_1_2_2.5"):
            if kind.startswith("FEM"):
                it, t, tip, u1, u3, wall = ccx(kind, nx, ny, f"{kind}_{nx}x{ny}")
                solver, dt = "CalculiX 2.21 implicit " + ("CPE6" if kind == "FEM-T6" else "CPE3"), DT
            else:
                it = make(kind, nx, ny)
                r, tip = e4.run(it)
                t, wall, solver, dt = r.times, r.wall_time, "in-house C-HiDeNN explicit", r.dt
                u1, u3 = r.u[np.argmin(np.abs(r.times - e4.T_OFF))], r.u[-1]
            fe1 = field_errors(ref_it, u1_ref, it.nodes, u1)
            fe3 = field_errors(ref_it, u3_ref, it.nodes, u3)
            row = dict(example="E4", method=kind, solver=solver, mesh=f"{nx}x{ny}", dof=2 * it.n_nodes, dt=dt,
                       wall_s=wall, tip_hist_relL2=history_error(t_ref, tip_ref, t, tip), tip_min=float(tip.min()),
                       tip_min_err=float(abs(tip.min() - tip_ref.min()) / abs(tip_ref.min())),
                       mean_disp_err_t1=fe1["mean_disp_err"], mean_disp_err_end=fe3["mean_disp_err"],
                       rel_L2_end=fe3["rel_L2"])
            rows.append(row)
            np.savez(OUT / f"ccx_{kind}_{nx}x{ny}.npz", t=t, tip=tip)
            print(json.dumps(row), flush=True)
    np.savez(OUT / "reference_ccx.npz", t=t_ref, tip=tip_ref)
    (OUT / "results_ccx.json").write_text(json.dumps(dict(reference="CalculiX CPE6 160x16 implicit dynamic NLGEOM",
                                                         ref=dict(tip_min=float(tip_ref.min()), wall_s=wref), rows=rows),
                                                    indent=1))


if __name__ == "__main__":
    main()
