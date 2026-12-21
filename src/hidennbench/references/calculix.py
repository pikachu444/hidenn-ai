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


# C3D4 / C3D10 face numbering (CalculiX/Abaqus): vertex triples of faces 1..4
TET_FACES = ((0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0))


def tet_faces_of(elems: np.ndarray, elem_ids: np.ndarray, facets: np.ndarray) -> np.ndarray:
    """CalculiX face number (1..4) of each boundary facet (vertex triple) of its element."""
    out = np.zeros(len(facets), dtype=np.int64)
    for k, (e, f) in enumerate(zip(elem_ids, facets)):
        fs = set(int(v) for v in f)
        for j, tri in enumerate(TET_FACES):
            if {int(elems[e, i]) for i in tri} == fs:
                out[k] = j + 1
                break
        else:
            raise ValueError("facet does not belong to element")
    return out


def write_inp(path, nodes, elems, etype, E, nu, fixed: dict, loads: np.ndarray | None = None,
              materials: list | None = None, dT: float | None = None, dloads: list | None = None,
              material_cards: list[str] | None = None, nlgeom: bool = False, increments: int = 1):
    """fixed: {component: node indices (0-based)}; loads: (n_nodes, 3).

    materials: optional list of (name, element indices, E, nu, alpha) for
    multi-material models (then E and nu are ignored). dT: uniform temperature
    change applied in the step (thermal expansion from a 0 initial temperature).
    """
    L = ["*HEADING", "hidennbench reference", "*NODE, NSET=NALL"]
    L += [f"{i + 1}, {x:.12e}, {y:.12e}, {z:.12e}" for i, (x, y, z) in enumerate(nodes)]
    L.append(f"*ELEMENT, TYPE={etype}, ELSET=EALL")
    for k, e in enumerate(elems):
        ids = [str(v + 1) for v in e]
        rows = [ids[i:i + 15] for i in range(0, len(ids), 15)]
        L.append(f"{k + 1}, " + ",\n".join(", ".join(r) for r in rows))
    if materials is None:
        materials = [("M", np.arange(len(elems)), E, nu, 0.0)]
    for name, ids, Em, num, alpha in materials:
        ids = np.asarray(ids) + 1
        L.append(f"*ELSET, ELSET=E{name}")
        L += [", ".join(map(str, ids[i:i + 16])) for i in range(0, len(ids), 16)]
        L.append(f"*MATERIAL, NAME={name}")
        L += material_cards if material_cards else ["*ELASTIC", f"{Em:.12e}, {num:.12e}"]
        if alpha:
            L += ["*EXPANSION", f"{alpha:.12e}"]
        L.append(f"*SOLID SECTION, ELSET=E{name}, MATERIAL={name}")
    if dT is not None:
        L += ["*INITIAL CONDITIONS, TYPE=TEMPERATURE", "NALL, 0."]
    for c, ids in fixed.items():
        L.append(f"*NSET, NSET=FIX{c}")
        ids = np.asarray(ids) + 1
        L += [", ".join(map(str, ids[i:i + 16])) for i in range(0, len(ids), 16)]
    if nlgeom:
        dt = 1.0 / increments
        L += [f"*STEP, NLGEOM, INC={20 * increments}", "*STATIC, DIRECT", f"{dt:.12e}, 1.0", "*BOUNDARY"]
    else:
        L += ["*STEP", "*STATIC", "*BOUNDARY"]
    L += [f"FIX{c}, {c + 1}, {c + 1}, 0." for c in fixed]
    if dT is not None:
        L += ["*TEMPERATURE", f"NALL, {dT:.12e}"]
    for eids, faces, pr in dloads or []:
        L.append("*DLOAD")
        L += [f"{e + 1}, P{fc}, {pr:.12e}" for e, fc in zip(eids, faces)]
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


def solve(workdir, nodes, elems, etype, E, nu, fixed, loads, nt: int = 2, materials=None, dT=None, dloads=None,
          material_cards=None, nlgeom=False, increments=1):
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    write_inp(workdir / "job.inp", nodes, elems, etype, E, nu, fixed, loads, materials, dT, dloads,
              material_cards, nlgeom, increments)
    ccx = shutil.which("ccx")
    t0 = time.perf_counter()
    subprocess.run([ccx, "-i", "job"], cwd=workdir, check=True, stdout=open(workdir / "ccx.log", "w"),
                   stderr=subprocess.STDOUT, env={"OMP_NUM_THREADS": str(nt), "PATH": "/usr/bin:/bin"})
    return read_dat_displacements(workdir / "job.dat", len(nodes)), time.perf_counter() - t0


def export_stiffness(workdir, nodes, elems, etype, E, nu, fixed: dict, materials=None, nt: int = 2):
    """Stiffness matrix assembled by CalculiX (*FREQUENCY, SOLVER=MATRIXSTORAGE).

    Returns (K, gdof): K over CalculiX's free dofs (symmetric, full) and the
    global dof index 3*node + direction of each row, so callers can map it to
    their own numbering. A tiny density is added because the procedure also
    writes the mass matrix."""
    import scipy.sparse as sp
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    write_inp(workdir / "job.inp", nodes, elems, etype, E, nu, fixed, None, materials)
    s = (workdir / "job.inp").read_text()
    s = s.replace("*STATIC", "*FREQUENCY, SOLVER=MATRIXSTORAGE\n1")
    s = s.replace("*NODE PRINT, NSET=NALL\nU\n", "")
    s = s.replace("*ELASTIC\n", "*DENSITY\n1.0e-12\n*ELASTIC\n")
    (workdir / "job.inp").write_text(s)
    subprocess.run([shutil.which("ccx"), "-i", "job"], cwd=workdir, check=True,
                   stdout=open(workdir / "ccx.log", "w"), stderr=subprocess.STDOUT,
                   env={"OMP_NUM_THREADS": str(nt), "PATH": "/usr/bin:/bin"})
    d = np.loadtxt(workdir / "job.dof")
    node = np.floor(d + 1e-6).astype(np.int64)
    direction = np.rint((d - node) * 10).astype(np.int64)
    gdof = 3 * (node - 1) + direction - 1
    S = np.loadtxt(workdir / "job.sti")
    U = sp.coo_matrix((S[:, 2], (S[:, 0].astype(int) - 1, S[:, 1].astype(int) - 1)), shape=(len(d),) * 2).tocsr()
    return (U + U.T - sp.diags(U.diagonal())).tocsr(), gdof
