"""Plane-strain models for OpenCourant (or LS-DYNA) as one layer of hexahedra.

OpenCourant has no plane-strain continuum element that its LS-DYNA reader
accepts, so a 2D quadrilateral mesh is extruded by ``dz`` into one layer of
8-node hexahedra and every z displacement is fixed. This is the usual way to
run plane-strain problems in 3D explicit codes. Forces from the solver are
per thickness ``dz``; :meth:`PlaneStrainModel.per_depth` converts them to
per unit depth, the convention of the 2D in-house solvers.

The deck uses only common LS-DYNA keywords (``*MAT_PLASTIC_KINEMATIC``,
``*SECTION_SOLID``, ``*BOUNDARY_SPC_SET``, ``*INITIAL_VELOCITY``,
``*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE``, ``*RIGIDWALL_PLANAR[_MOVING]``),
so the same file runs in LS-DYNA for a cross-check. Units: mm, s, t, N, MPa.

Typical use::

    m = PlaneStrainModel(dz=0.1, t_end=1e-4, n_frames=60)
    p = m.add_part("beam", nodes2d, quads, J2(...))
    m.fix(p, idx, "x")
    run = m.run(workdir)                          # OpenCourant
    frames = m.frames(run)                        # per part: (n_frames, n_nodes2d, 2)
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import opencourant


def _f10(x: float) -> str:
    """A number in a 10-character LS-DYNA field (sign included)."""
    s = f"{x:10.3e}"
    assert len(s) == 10, s
    return s


def grid_quads(n_i: int, n_j: int, periodic_i: bool = False) -> np.ndarray:
    """Counter-clockwise quads of a structured grid whose node index is j * n_row + i.

    ``n_row = n_i + 1`` (open) or ``n_i`` (periodic in i). This is the node
    order of :func:`hidennbench.mesh.rectangle` and :func:`hidennbench.mesh.annulus`,
    so the same nodes can be used by the in-house and the reference model.
    """
    n_row = n_i if periodic_i else n_i + 1
    q = []
    for j in range(n_j):
        for i in range(n_i):
            i2 = (i + 1) % n_row
            q.append([j * n_row + i, j * n_row + i2, (j + 1) * n_row + i2, (j + 1) * n_row + i])
    return np.array(q, dtype=np.int64)


def quads_to_tris(quads: np.ndarray) -> np.ndarray:
    """Two triangles per quad (for interpolating reference fields with linear FE)."""
    return np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])


@dataclass
class J2:
    """Bilinear isotropic-hardening plasticity: sigma_y + H * plastic strain."""
    E: float
    nu: float
    sigma_y: float
    H: float
    rho: float

    @property
    def etan(self) -> float:          # tangent modulus of the uniaxial curve
        return self.H * self.E / (self.E + self.H)


@dataclass
class _Part:
    name: str
    nodes: np.ndarray               # (n, 2)
    quads: np.ndarray               # (m, 4), counter-clockwise
    mat: J2
    node0: int = 0                  # first node id - 1
    elem0: int = 0


@dataclass
class PlaneStrainModel:
    dz: float
    t_end: float
    n_frames: int = 60
    elform: int = 2                 # LS-DYNA solid formulation: 2 = selective reduced (fully integrated)
    dt_scale: float = 0.8
    title: str = "hidennbench plane-strain model"
    parts: list = field(default_factory=list)
    _spc: list = field(default_factory=list)
    _vel: list = field(default_factory=list)
    _contacts: list = field(default_factory=list)
    _walls: list = field(default_factory=list)
    th_dt: float | None = None

    # ------------------------------------------------------------------ model
    def add_part(self, name, nodes2d, quads, mat: J2) -> int:
        nodes2d, quads = np.asarray(nodes2d, float), np.asarray(quads, np.int64)
        u, w = nodes2d[quads[:, 1]] - nodes2d[quads[:, 0]], nodes2d[quads[:, 3]] - nodes2d[quads[:, 0]]
        a = u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]
        assert np.all(a > 0), "quads must be counter-clockwise"
        node0 = sum(2 * len(p.nodes) for p in self.parts)
        elem0 = sum(len(p.quads) for p in self.parts)
        self.parts.append(_Part(name, nodes2d, quads, mat, node0, elem0))
        return len(self.parts) - 1

    def ids(self, part: int, local) -> np.ndarray:
        """Node ids (both layers) of part-local 2D node indices."""
        p = self.parts[part]
        local = np.asarray(local, np.int64)
        return np.concatenate([p.node0 + local + 1, p.node0 + len(p.nodes) + local + 1])

    def fix(self, part: int, local, dofs: str) -> None:
        self._spc.append((self.ids(part, local), dofs))

    def velocity(self, part: int, v) -> None:
        self._vel.append((self.ids(part, np.arange(len(self.parts[part].nodes))), tuple(v)))

    def contact(self, slave: int, master: int, penalty_scale: float = 1.0) -> None:
        """Automatic surface-to-surface contact between two parts (frictionless)."""
        self._contacts.append((slave, master, penalty_scale))

    def rigid_wall(self, point, normal, part: int | None = None, local=None, velocity: float = 0.0,
                   mass: float = 1.0) -> None:
        """Planar rigid wall through ``point`` with ``normal`` pointing into the body.

        ``velocity`` > 0 moves the wall along its normal (``*RIGIDWALL_PLANAR_MOVING``
        with ``mass``, chosen much larger than the model so the speed stays constant).
        """
        nodes = None if part is None else self.ids(part, local)
        self._walls.append((tuple(point), tuple(normal), nodes, velocity, mass))

    @staticmethod
    def per_depth(force_on_layer: np.ndarray, dz: float) -> np.ndarray:
        return np.asarray(force_on_layer) / dz

    # ------------------------------------------------------------------ deck
    def write(self, path) -> Path:
        path = Path(path)
        dt_out = self.t_end / self.n_frames
        o = ["*KEYWORD", "*TITLE", self.title,
             "*CONTROL_TERMINATION", f"{self.t_end:10.4e}",
             "*CONTROL_TIMESTEP", f"       0.0{self.dt_scale:10.3f}",
             "*DATABASE_BINARY_D3PLOT", f"{dt_out:10.4e}",
             "*DATABASE_GLSTAT", f"{self.th_dt or dt_out / 10:10.4e}"]
        if self._walls:
            o += ["*DATABASE_RWFORC", f"{self.th_dt or dt_out / 10:10.4e}"]
        if self._contacts:
            o += ["*DATABASE_RCFORC", f"{self.th_dt or dt_out / 10:10.4e}"]
        for k, p in enumerate(self.parts, 1):
            m = p.mat
            o += ["*PART", p.name, f"{k:10d}{k:10d}{k:10d}",
                  "*SECTION_SOLID", f"{k:10d}{self.elform:10d}",
                  "*MAT_PLASTIC_KINEMATIC",
                  f"{k:10d}{m.rho:10.3e}{m.E:10.3e}{m.nu:10.4f}{m.sigma_y:10.3f}{m.etan:10.3f}       1.0",
                  "       0.0       0.0       0.0"]   # no strain-rate effect, no failure
        o.append("*NODE")
        for p in self.parts:
            n = len(p.nodes)
            for layer, z in enumerate((0.0, self.dz)):
                for i, (x, y) in enumerate(p.nodes):
                    o.append(f"{p.node0 + layer * n + i + 1:8d}{x:16.9f}{y:16.9f}{z:16.9f}       0       0")
        o.append("*ELEMENT_SOLID")
        for k, p in enumerate(self.parts, 1):
            n = len(p.nodes)
            for e, q in enumerate(p.quads):
                ids = [p.node0 + v + 1 for v in q] + [p.node0 + n + v + 1 for v in q]
                o.append(f"{p.elem0 + e + 1:8d}{k:8d}" + "".join(f"{v:8d}" for v in ids))
        sid = [0]

        def nset(ids):
            sid[0] += 1
            o.extend(["*SET_NODE_LIST", f"{sid[0]:10d}"])
            ids = list(map(int, ids))
            o.extend("".join(f"{v:10d}" for v in ids[s:s + 8]) for s in range(0, len(ids), 8))
            return sid[0]

        all_ids = np.concatenate([self.ids(k, np.arange(len(p.nodes))) for k, p in enumerate(self.parts)])
        s = nset(all_ids)
        o += ["*BOUNDARY_SPC_SET", f"{s:10d}         0         0         0         1         0         0         0"]
        for ids, dofs in self._spc:
            s = nset(ids)
            f = ["1" if c in dofs else "0" for c in "xyz"]
            o += ["*BOUNDARY_SPC_SET", f"{s:10d}         0" + "".join(f"{c:>10s}" for c in f) + "         0         0         0"]
        for ids, v in self._vel:
            s = nset(ids)
            o += ["*INITIAL_VELOCITY", f"{s:10d}", "".join(_f10(c) for c in (v[0], v[1], 0.0))]
        for sl, ma, sc in self._contacts:
            o += ["*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE",
                  f"{sl + 1:10d}{ma + 1:10d}         3         3",
                  "       0.0       0.0       0.0       0.0       0.0         0       0.0   1.0e+20",
                  f"{sc:10.3f}{sc:10.3f}"]
        for (pt, nrm, ids, v, mass) in self._walls:
            s = nset(ids) if ids is not None else 0
            head = np.asarray(pt) + np.asarray(nrm, float) / np.linalg.norm(nrm)
            card = "".join(f"{c:10.4f}" for c in (*pt, 0.0)[:3]) if len(pt) == 3 else \
                "".join(f"{c:10.4f}" for c in (pt[0], pt[1], 0.0))
            card += "".join(f"{c:10.4f}" for c in (head[0], head[1], 0.0)) + "       0.0"
            if v:
                o += ["*RIGIDWALL_PLANAR_MOVING", f"{s:10d}         0         0", card, _f10(mass) + _f10(v)]
            else:
                o += ["*RIGIDWALL_PLANAR", f"{s:10d}         0         0", card]
        o.append("*END")
        path.write_text("\n".join(o) + "\n")
        return path

    # ------------------------------------------------------------------ run / read
    def run(self, workdir, name: str = "model", nt: int = 2, timeout: float = 7200) -> opencourant.OCResult:
        workdir = Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        deck = self.write(workdir / f"{name}.k")
        return opencourant.run(deck, workdir, nt=nt, timeout=timeout)

    def frames(self, res: opencourant.OCResult, field: str = "Displacement"):
        """A nodal vector field per part at every animation frame (z = 0 layer).

        ``field`` is ``"Displacement"``, ``"Velocity"`` or ``"Acceleration"``.
        Returns the frame times (n_f,) and a list over parts of arrays (n_f, n_nodes2d, 2).
        """
        import meshio
        out = [[] for _ in self.parts]
        times = []
        for k, a in enumerate(res.anim):
            vtk = Path(a).with_suffix(".vtk")
            if not vtk.exists() or vtk.stat().st_mtime < Path(a).stat().st_mtime:
                with open(vtk, "w") as f:
                    subprocess.run([str(opencourant.home() / "exec/anim_to_vtk_linux64_gf"), Path(a).name],
                                   cwd=Path(a).parent, env=opencourant._env(1), stdout=f,
                                   stderr=subprocess.DEVNULL, check=True)
            mm = meshio.read(str(vtk))
            nid = np.asarray(mm.point_data["NODE_ID"]).astype(np.int64).ravel()
            disp = np.asarray(mm.point_data[field])[:, :2]
            pos = {v: i for i, v in enumerate(nid)}
            for pi, p in enumerate(self.parts):
                ids = p.node0 + np.arange(len(p.nodes)) + 1
                out[pi].append(disp[[pos[i] for i in ids]])
            times.append(_vtk_time(vtk))
        return np.array(times), [np.array(u) for u in out]

    def plastic_strain(self, res: opencourant.OCResult, frame: int = -1):
        """Element plastic strain per part at an animation frame."""
        import meshio
        vtk = Path(res.anim[frame]).with_suffix(".vtk")
        mm = meshio.read(str(vtk))
        key = [k for k in mm.cell_data if "3DELEM_Plastic_Strain" == k]
        eid = np.concatenate([np.asarray(c).ravel() for c in mm.cell_data["ELEMENT_ID"]]).astype(np.int64)
        ep = np.concatenate([np.asarray(c).ravel() for c in mm.cell_data[key[0]]])
        pos = {v: i for i, v in enumerate(eid)}
        return [ep[[pos[p.elem0 + e + 1] for e in range(len(p.quads))]] for p in self.parts]


def _vtk_time(vtk: Path) -> float:
    """The TIME entry of the FIELD block that anim_to_vtk writes (meshio drops it)."""
    with open(vtk) as f:
        for _ in range(12):
            if f.readline().startswith("TIME"):
                return float(f.readline().split()[0])
    raise ValueError(f"no TIME in {vtk}")


def time_history(workdir, stem: str = "model") -> dict:
    """Time histories (``<stem>T01``) converted with th_to_csv; columns by header name."""
    workdir = Path(workdir)
    t01 = workdir / f"{stem}T01"
    subprocess.run([str(opencourant.home() / "exec/th_to_csv_linux64_gf"), t01.name], cwd=workdir,
                   env=opencourant._env(1), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    import csv
    with open(workdir / f"{stem}T01.csv") as f:
        rows = list(csv.reader(f))
    head = [h.strip() for h in rows[0]]
    data = np.array([[float(v) for v in r] for r in rows[1:] if r and len(r) == len(head)])
    return {h: data[:, i] for i, h in enumerate(head)}
