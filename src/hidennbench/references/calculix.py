"""Static reference solutions with CalculiX (``ccx``, open source).

Writes an Abaqus-style input from a :class:`~hidennbench.mesh.Mesh` with
C3D4 or C3D10 elements (C3D10 mid-nodes in the same order as
:class:`~hidennbench.interp.fem.QuadraticFEM`), nodal boundary conditions and
nodal loads (consistent loads computed by our own discretization of the same
element type, so the load vector is identical), runs ``ccx`` and reads the
nodal displacements from the ``.dat`` file. The same input runs in Abaqus.
"""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path

import numpy as np


def write_inp(path, nodes, elems, etype, E, nu, fixed: dict, loads: np.ndarray | None = None):
    """fixed: {component: node indices (0-based)}; loads: (n_nodes, 3)."""
    L = ["*HEADING", "hidennbench reference", "*NODE, NSET=NALL"]
    L += [f"{i + 1}, {x:.12e}, {y:.12e}, {z:.12e}" for i, (x, y, z) in enumerate(nodes)]
    L.append(f"*ELEMENT, TYPE={etype}, ELSET=EALL")
    for k, e in enumerate(elems):
        ids = [str(v + 1) for v in e]
        rows = [ids[i:i + 15] for i in range(0, len(ids), 15)]
        L.append(f"{k + 1}, " + ",\n".join(", ".join(r) for r in rows))
    L += ["*MATERIAL, NAME=M", "*ELASTIC", f"{E:.12e}, {nu:.12e}", "*SOLID SECTION, ELSET=EALL, MATERIAL=M"]
    for c, ids in fixed.items():
        L.append(f"*NSET, NSET=FIX{c}")
        ids = np.asarray(ids) + 1
        L += [", ".join(map(str, ids[i:i + 16])) for i in range(0, len(ids), 16)]
    L += ["*STEP", "*STATIC", "*BOUNDARY"]
    L += [f"FIX{c}, {c + 1}, {c + 1}, 0." for c in fixed]
    if loads is not None:
        L.append("*CLOAD")
        for i, f in enumerate(loads):
            for c in range(3):
                if f[c] != 0.0:
                    L.append(f"{i + 1}, {c + 1}, {f[c]:.12e}")
    L += ["*NODE PRINT, NSET=NALL", "U", "*END STEP"]
    Path(path).write_text("\n".join(L) + "\n")


def read_dat_displacements(path, n_nodes) -> np.ndarray:
    u = np.zeros((n_nodes, 3))
    on = False
    for line in Path(path).read_text().splitlines():
        if "displacements (vx,vy,vz)" in line:
            on = True
            continue
        if on:
            p = line.split()
            if len(p) == 4:
                try:
                    u[int(p[0]) - 1] = [float(v) for v in p[1:]]
                except ValueError:
                    pass
            elif p and not line.strip()[0].isdigit():
                on = False
    return u


def solve(workdir, nodes, elems, etype, E, nu, fixed, loads, nt: int = 2):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    write_inp(workdir / "job.inp", nodes, elems, etype, E, nu, fixed, loads)
    ccx = shutil.which("ccx")
    t0 = time.perf_counter()
    subprocess.run([ccx, "-i", "job"], cwd=workdir, check=True, stdout=open(workdir / "ccx.log", "w"),
                   stderr=subprocess.STDOUT, env={"OMP_NUM_THREADS": str(nt), "PATH": "/usr/bin:/bin"})
    return read_dat_displacements(workdir / "job.dat", len(nodes)), time.perf_counter() - t0
