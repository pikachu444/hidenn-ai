"""Mesh input from external tools.

* :func:`read_mesh` - any format meshio reads (Gmsh MSH 2.2/4.1, VTU, Abaqus
  INP, ...). Simplex volume cells become the elements; boundary triangles (3D)
  or lines (2D) become facet sets named ``surf_<tag>`` after their Gmsh
  geometrical / physical entity, so CAD faces can be addressed directly.
* :func:`read_caelab_run` - the output directory of ``caelab-mesher mesh``
  (https://github.com/pikachu444/caelab-mesher): ``mesh.msh`` + ``report.json``.
* :func:`gmsh_mesh` - mesh an OCC model built by a callback with the Gmsh API
  (used for parametric CAD in the examples; the same STEP can be sent to
  caelab-mesher).

Facet orientation is recomputed from the volume mesh (outward normals), so
the facet sets do not depend on the writer's conventions.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .mesh import Mesh

_VOL = {2: "triangle", 3: "tetra"}
_FAC = {2: "line", 3: "triangle"}


def _from_meshio(m, dim: int | None = None) -> Mesh:
    cd = m.cells_dict
    if dim is None:
        dim = 3 if "tetra" in cd else 2
    elems = cd[_VOL[dim]]
    used = np.unique(elems)
    remap = -np.ones(len(m.points), dtype=np.int64)
    remap[used] = np.arange(len(used))
    nodes = m.points[used, :dim]
    mesh = Mesh(nodes, remap[elems])
    for key in ("gmsh:physical", "gmsh:geometrical"):
        if key in m.cell_data_dict and _VOL[dim] in m.cell_data_dict[key]:
            mesh.elem_tags = np.asarray(m.cell_data_dict[key][_VOL[dim]], dtype=np.int64)
            break
    # boundary facets of the volume mesh, keyed by sorted node tuple -> oriented row
    bf = mesh.boundary_facets()
    lut = {tuple(sorted(r)): r for r in bf}
    tags = None
    for key in ("gmsh:physical", "gmsh:geometrical"):
        if key in m.cell_data_dict and _FAC[dim] in m.cell_data_dict[key]:
            tags = m.cell_data_dict[key][_FAC[dim]]
            break
    if tags is not None and _FAC[dim] in cd:
        fac = remap[cd[_FAC[dim]]]
        for t in np.unique(tags):
            rows = [lut[tuple(sorted(r))] for r in fac[tags == t] if tuple(sorted(r)) in lut]
            if rows:
                mesh.edge_sets[f"surf_{int(t)}"] = np.array(rows, dtype=np.int64)
                mesh.node_sets[f"surf_{int(t)}"] = np.unique(np.array(rows))
    return mesh


def read_mesh(path: str | Path, dim: int | None = None) -> Mesh:
    import meshio
    return _from_meshio(meshio.read(str(path)), dim)


def read_caelab_run(run_dir: str | Path) -> tuple[Mesh, dict]:
    run_dir = Path(run_dir)
    report = json.loads((run_dir / "report.json").read_text()) if (run_dir / "report.json").exists() else {}
    return read_mesh(run_dir / "mesh.msh"), report


def gmsh_mesh(build, h: float, dim: int = 3, order: int = 1, step_out: str | None = None,
              options: dict | None = None) -> Mesh:
    """Build an OCC model with ``build(gmsh)`` and mesh it with target size h."""
    import tempfile

    import gmsh
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("m")
        build(gmsh)
        gmsh.model.occ.synchronize()
        if step_out:
            gmsh.write(step_out)
        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        gmsh.option.setNumber("Mesh.MeshSizeMin", 0.2 * h)
        for k, v in (options or {}).items():
            gmsh.option.setNumber(k, v)
        gmsh.model.mesh.generate(dim)
        gmsh.model.mesh.setOrder(order)
        with tempfile.TemporaryDirectory() as td:
            f = str(Path(td) / "m.msh")
            gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
            gmsh.option.setNumber("Mesh.SaveAll", 1)
            gmsh.write(f)
            return read_mesh(f, dim)
    finally:
        gmsh.finalize()
