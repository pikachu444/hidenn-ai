"""All-hexahedral meshes of 2.5D parts by layered extrusion of a quad footprint.

Many product parts (housings with ribs and bosses, layered chip packages,
stamped brackets seen from the stamping direction) are unions of prisms
along one axis: each region of the footprint is extruded over its own height
range. If the footprint is meshed once with quadrilaterals that respect every
region outline, stacking node layers at the union of all region heights and
keeping, in each band, only the quads whose region covers that band gives a
conforming mesh of 8-node hexahedra. This is the "layered" or "2.5D"
construction of commercial pre-processors; the quad footprint comes from
gmsh (all-quad recombination).

    fp = Footprint(nodes2d, quads, region)      # region id per quad
    hm = layered_hex(fp, levels=[0, 1, 3.5, 6], n_layers=[2, 3, 3],
                     present=lambda region, band: region_heights[region] > band)
    nodes, hex8, tags = hm.nodes, hm.hex8, hm.band_region
    hex20 = hex8_to_hex20(nodes, hex8)          # CalculiX C3D20 node order
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class Footprint:
    nodes: np.ndarray        # (n, 2)
    quads: np.ndarray        # (m, 4) counter-clockwise seen from +z
    region: np.ndarray       # (m,) region id


@dataclass
class HexMesh:
    nodes: np.ndarray        # (N, 3)
    hex8: np.ndarray         # (M, 8): bottom face counter-clockwise from +z, then top face
    region: np.ndarray       # (M,) footprint region of each hexahedron
    band: np.ndarray         # (M,) band index (between levels[b] and levels[b+1])
    layer_z: np.ndarray      # (L,) z of each node layer
    footprint: Footprint

    def nodes_at_z(self, z: float, tol: float = 1e-9) -> np.ndarray:
        return np.where(np.abs(self.nodes[:, 2] - z) < tol)[0]


def layered_hex(fp: Footprint, levels, n_layers, present: Callable[[int, int], bool]) -> HexMesh:
    """Extrude ``fp`` through the bands between ``levels`` (n_layers[b] element layers in band b).

    ``present(region, band)`` says whether the region has material in that band.
    Only nodes used by some hexahedron are kept.
    """
    levels = np.asarray(levels, float)
    assert len(n_layers) == len(levels) - 1
    zs, band_of_layer = [levels[0]], []
    for b, n in enumerate(n_layers):
        zs += list(np.linspace(levels[b], levels[b + 1], n + 1)[1:])
        band_of_layer += [b] * n
    zs = np.array(zs)
    n2 = len(fp.nodes)
    regions = np.unique(fp.region)
    keep = {(r, b): present(int(r), b) for r in regions for b in range(len(n_layers))}
    hexes, reg, band = [], [], []
    for k, b in enumerate(band_of_layer):
        mask = np.array([keep[(r, b)] for r in fp.region])
        q = fp.quads[mask]
        hexes.append(np.hstack([q + k * n2, q + (k + 1) * n2]))
        reg.append(fp.region[mask])
        band.append(np.full(mask.sum(), b))
    hex8 = np.vstack(hexes)
    used = np.unique(hex8)
    remap = -np.ones(n2 * len(zs), np.int64)
    remap[used] = np.arange(len(used))
    allnodes = np.column_stack([np.tile(fp.nodes, (len(zs), 1)), np.repeat(zs, n2)])
    return HexMesh(allnodes[used], remap[hex8], np.concatenate(reg), np.concatenate(band), zs, fp)


# CalculiX / Abaqus C3D20 edge order: 9-12 bottom edges, 13-16 top edges, 17-20 vertical edges
HEX20_EDGES = np.array([[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4],
                        [0, 4], [1, 5], [2, 6], [3, 7]])


def hex8_to_hex20(nodes: np.ndarray, hex8: np.ndarray):
    """Add shared mid-edge nodes. Returns (nodes20, hex20) in C3D20 order."""
    e = np.sort(hex8[:, HEX20_EDGES].reshape(-1, 2), axis=1)
    uniq, inv = np.unique(e, axis=0, return_inverse=True)
    mid = 0.5 * (nodes[uniq[:, 0]] + nodes[uniq[:, 1]])
    nodes20 = np.vstack([nodes, mid])
    hex20 = np.hstack([hex8, len(nodes) + inv.reshape(len(hex8), 12)])
    return nodes20, hex20


def hex_volumes(nodes: np.ndarray, hex8: np.ndarray) -> np.ndarray:
    """Volumes by the 6-tetrahedron split along the 0-6 diagonal (exact for planar faces)."""
    t = [(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)]
    v = np.zeros(len(hex8))
    for a, b, c, d in t:
        p = nodes[hex8[:, [a, b, c, d]]]
        v += np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0]) / 6
    return v


def quad_footprint(build, h: float, region_of: Callable[[np.ndarray], int],
                   optimize: tuple = ("UntangleMeshGeometry",)) -> Footprint:
    """All-quad footprint mesh with gmsh.

    ``build(gmsh)`` creates OCC surfaces in the z = 0 plane whose shared
    curves are the region outlines (use occ.fragment). ``region_of(centroid)``
    returns the region id of a quad from its centroid (x, y); quads never
    straddle an outline, so this is unambiguous.
    """
    import gmsh
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("fp")
        build(gmsh)
        gmsh.model.occ.synchronize()
        # Blossom recombination leaves a few triangles on multiply connected faces;
        # one subdivision step makes every cell a quad and halves the size, so mesh at 2h
        gmsh.option.setNumber("Mesh.MeshSizeMax", 2 * h)
        gmsh.option.setNumber("Mesh.MeshSizeMin", 0.6 * h)
        gmsh.option.setNumber("Mesh.Algorithm", 8)               # frontal-Delaunay for quads
        gmsh.option.setNumber("Mesh.RecombineAll", 1)
        gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 1)  # Blossom
        gmsh.option.setNumber("Mesh.SubdivisionAlgorithm", 1)    # all quads
        gmsh.model.mesh.generate(2)
        for method in optimize:
            gmsh.model.mesh.optimize(method, niter=5)
        tags, xyz, _ = gmsh.model.mesh.getNodes()
        idx = -np.ones(int(tags.max()) + 1, np.int64)
        idx[tags.astype(np.int64)] = np.arange(len(tags))
        nodes = xyz.reshape(-1, 3)[:, :2]
        quads, region = [], []
        for _, s in gmsh.model.getEntities(2):
            types, _, conn = gmsh.model.mesh.getElements(2, s)
            assert list(types) == [3], f"surface {s} has non-quad elements {types}"
            q = idx[conn[0].astype(np.int64)].reshape(-1, 4)
            quads.append(q)
            region.append(np.array([region_of(c) for c in nodes[q].mean(axis=1)]))
        quads, region = np.vstack(quads), np.concatenate(region)
        used = np.unique(quads)
        remap = -np.ones(len(nodes), np.int64)
        remap[used] = np.arange(len(used))
        nodes, quads = nodes[used], remap[quads]
        p = nodes[quads]
        area = 0.5 * np.sum(p[:, :, 0] * np.roll(p[:, :, 1], -1, 1) - np.roll(p[:, :, 0], -1, 1) * p[:, :, 1], axis=1)
        quads[area < 0] = quads[area < 0][:, ::-1]
        return Footprint(nodes, quads, region)
    finally:
        gmsh.finalize()
