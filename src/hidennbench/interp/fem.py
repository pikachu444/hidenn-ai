"""Linear triangle (T3 / CST) finite-element interpolation."""

from __future__ import annotations

import numpy as np

from .base import Interpolant, PointData


class LinearFEM(Interpolant):
    name = "FEM-T3"

    def evaluate(self, elem: np.ndarray, bary: np.ndarray) -> PointData:
        m = self.mesh
        conn = m.elems[elem]
        x = m.nodes[conn]                          # (n,3,2)
        # gradients of barycentric coordinates: constant per triangle
        x0, x1, x2 = x[:, 0], x[:, 1], x[:, 2]
        det = (x1[:, 0] - x0[:, 0]) * (x2[:, 1] - x0[:, 1]) - (x2[:, 0] - x0[:, 0]) * (x1[:, 1] - x0[:, 1])
        dN = np.empty((len(elem), 3, 2))
        dN[:, 0, 0] = (x1[:, 1] - x2[:, 1]) / det
        dN[:, 0, 1] = (x2[:, 0] - x1[:, 0]) / det
        dN[:, 1, 0] = (x2[:, 1] - x0[:, 1]) / det
        dN[:, 1, 1] = (x0[:, 0] - x2[:, 0]) / det
        dN[:, 2, 0] = (x0[:, 1] - x1[:, 1]) / det
        dN[:, 2, 1] = (x1[:, 0] - x0[:, 0]) / det
        xy = np.einsum("pk,pkd->pd", bary, x)
        return PointData(conn.copy(), bary.copy(), dN, xy, elem.copy())


class QuadraticFEM(Interpolant):
    """Six-node quadratic triangle (T6), straight-sided.

    Mid-side nodes are appended after the mesh vertices, so a T6 model on a
    mesh with n/2 cells per side has about the same number of unknowns as a
    T3 or C-HiDeNN model on n cells: the fair "same DoF" comparison.
    """

    name = "FEM-T6"

    def __init__(self, mesh):
        super().__init__(mesh)
        e = mesh.elems
        edges = np.concatenate([e[:, [0, 1]], e[:, [1, 2]], e[:, [2, 0]]])
        key = np.sort(edges, axis=1)
        uniq, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.ravel()
        mid = 0.5 * (mesh.nodes[uniq[:, 0]] + mesh.nodes[uniq[:, 1]])
        self._nodes = np.vstack([mesh.nodes, mid])
        ne = mesh.n_elems
        m01, m12, m20 = (mesh.n_nodes + inv[k * ne:(k + 1) * ne] for k in range(3))
        self.conn6 = np.column_stack([e, m01, m12, m20])

    @property
    def nodes(self) -> np.ndarray:
        return self._nodes

    def evaluate(self, elem: np.ndarray, bary: np.ndarray) -> PointData:
        lin = LinearFEM(self.mesh).evaluate(elem, bary)
        L, dL = bary, lin.dN                                  # (n,3), (n,3,2)
        N = np.column_stack([L[:, 0] * (2 * L[:, 0] - 1), L[:, 1] * (2 * L[:, 1] - 1), L[:, 2] * (2 * L[:, 2] - 1),
                             4 * L[:, 0] * L[:, 1], 4 * L[:, 1] * L[:, 2], 4 * L[:, 2] * L[:, 0]])
        dN = np.empty((len(elem), 6, 2))
        for k in range(3):
            dN[:, k] = (4 * L[:, k] - 1)[:, None] * dL[:, k]
        for k, (a, b) in enumerate(((0, 1), (1, 2), (2, 0))):
            dN[:, 3 + k] = 4 * (L[:, a][:, None] * dL[:, b] + L[:, b][:, None] * dL[:, a])
        return PointData(self.conn6[elem].copy(), N, dN, lin.xy, elem.copy())
