"""Lagrange simplex finite elements: linear (T3 / TET4) and quadratic (T6 / TET10).

Both work in 2D and 3D. The quadratic element appends one mid-edge node per
mesh edge after the vertices (straight-sided elements), so a quadratic model
on a mesh with cells of size 2h has about the same number of unknowns as a
linear or C-HiDeNN model on cells of size h: the "same DoF" comparison.
Mid-node order follows T6 in 2D and Abaqus/CalculiX C3D10 in 3D.
"""

from __future__ import annotations

import numpy as np

from ..simplex import bary_gradients, edges_of
from .base import Interpolant, PointData


class LinearFEM(Interpolant):
    @property
    def name(self) -> str:
        return "FEM-T3" if self.dim == 2 else "FEM-TET4"

    def evaluate(self, elem: np.ndarray, bary: np.ndarray) -> PointData:
        conn = self.mesh.elems[elem]
        xv = self.mesh.nodes[conn]
        dN = bary_gradients(xv)
        xy = np.einsum("pk,pkd->pd", bary, xv)
        return PointData(conn.copy(), bary.copy(), dN, xy, elem.copy())


class QuadraticFEM(Interpolant):
    def __init__(self, mesh):
        super().__init__(mesh)
        e = mesh.elems
        pairs = edges_of(mesh.dim)
        edges = np.concatenate([e[:, [a, b]] for a, b in pairs])
        key = np.sort(edges, axis=1)
        uniq, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.ravel()
        mid = 0.5 * (mesh.nodes[uniq[:, 0]] + mesh.nodes[uniq[:, 1]])
        self._nodes = np.vstack([mesh.nodes, mid])
        ne = mesh.n_elems
        mids = [mesh.n_nodes + inv[k * ne:(k + 1) * ne] for k in range(len(pairs))]
        self.conn_q = np.column_stack([e] + mids)
        self.conn6 = self.conn_q                      # 2D name used by older code
        self._pairs = pairs

    @property
    def name(self) -> str:
        return "FEM-T6" if self.dim == 2 else "FEM-TET10"

    @property
    def nodes(self) -> np.ndarray:
        return self._nodes

    def evaluate(self, elem: np.ndarray, bary: np.ndarray) -> PointData:
        xv = self.mesh.nodes[self.mesh.elems[elem]]
        L, dL = bary, bary_gradients(xv)
        nv = self.dim + 1
        N = [L[:, k] * (2 * L[:, k] - 1) for k in range(nv)]
        dN = [(4 * L[:, k] - 1)[:, None] * dL[:, k] for k in range(nv)]
        for a, b in self._pairs:
            N.append(4 * L[:, a] * L[:, b])
            dN.append(4 * (L[:, a][:, None] * dL[:, b] + L[:, b][:, None] * dL[:, a]))
        xy = np.einsum("pk,pkd->pd", bary, xv)
        return PointData(self.conn_q[elem].copy(), np.stack(N, 1), np.stack(dN, 1), xy, elem.copy())
