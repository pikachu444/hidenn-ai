"""Run OpenCourant (community continuation of OpenRadioss, https://opencourant.org)
on an LS-DYNA keyword or Radioss deck and read the results.

The Linux release (``OpenCourant_linux64.zip`` from opencourant.org/downloads)
is unpacked to ``$OPENCOURANT_HOME`` (default ``~/tools/opencourant/OpenCourant``).
Starter -> Engine -> ``anim_to_vtk`` for nodal fields, ``th_to_csv`` for
time histories. Windows installs (the laptop) use the same directory layout
with ``win64`` executables.
"""

from __future__ import annotations

import glob
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def home() -> Path:
    """$OPENCOURANT_HOME, else the first existing default install location."""
    if "OPENCOURANT_HOME" in os.environ:
        return Path(os.environ["OPENCOURANT_HOME"])
    for base in (Path.home(), Path("/home/user")):
        cand = base / "tools/opencourant/OpenCourant"
        if cand.exists():
            return cand
    return Path.home() / "tools/opencourant/OpenCourant"


def _env(nt: int) -> dict:
    h = home()
    env = dict(os.environ)
    libs = [h / "extlib/hm_reader/linux64", h / "extlib/h3d/lib/linux64"]
    env.update(OPENRADIOSS_PATH=str(h), RAD_CFG_PATH=str(h / "hm_cfg_files"),
               RAD_H3D_PATH=str(h / "extlib/h3d/lib/linux64"), OMP_NUM_THREADS=str(nt),
               LD_LIBRARY_PATH=":".join(map(str, libs)) + ":" + env.get("LD_LIBRARY_PATH", ""))
    return env


@dataclass
class OCResult:
    workdir: Path
    anim: list            # sorted animation files
    ok: bool
    starter_errors: int
    wall_time: float


def run(deck: str | Path, workdir: str | Path, nt: int = 2, timeout: float = 7200) -> OCResult:
    import time
    deck, workdir = Path(deck), Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    local = workdir / deck.name
    if local.resolve() != deck.resolve():
        local.write_bytes(deck.read_bytes())
    ex = home() / "exec"
    env = _env(nt)
    t0 = time.perf_counter()
    with open(workdir / "starter.log", "w") as log:
        subprocess.run([str(ex / "starter_linux64_gf"), "-i", local.name, "-np", "1"],
                       cwd=workdir, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
    stem = local.stem
    listing = (workdir / f"{stem}_0000.out").read_text(errors="ignore")
    import re
    counts = re.findall(r"(\d+)\s+ERROR\(S\)", listing)
    n_err = int(counts[-1]) if counts else -1
    rads = sorted(glob.glob(str(workdir / f"{stem}_0001.rad")))
    if n_err != 0 or not rads:
        return OCResult(workdir, [], False, n_err, time.perf_counter() - t0)
    with open(workdir / "engine.log", "w") as log:
        subprocess.run([str(ex / "engine_linux64_gf"), "-i", Path(rads[0]).name, "-nt", str(nt)],
                       cwd=workdir, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
    anim = sorted(a for a in glob.glob(str(workdir / f"{stem}A[0-9][0-9][0-9]*")) if Path(a).suffix == "")
    ok = "NORMAL TERMINATION" in (workdir / f"{stem}_0001.out").read_text(errors="ignore")
    return OCResult(workdir, anim, ok, n_err, time.perf_counter() - t0)


def anim_points(anim_file: str | Path) -> np.ndarray:
    """Node coordinates of one animation frame (via anim_to_vtk + meshio)."""
    import meshio
    anim_file = Path(anim_file)
    vtk = anim_file.with_suffix(".vtk")
    with open(vtk, "w") as out:
        subprocess.run([str(home() / "exec/anim_to_vtk_linux64_gf"), anim_file.name],
                       cwd=anim_file.parent, env=_env(1), stdout=out, stderr=subprocess.DEVNULL, check=True)
    return meshio.read(str(vtk)).points
