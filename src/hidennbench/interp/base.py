"""Common data structures for interpolants (FEM, C-HiDeNN).

An interpolant turns nodal values ``u_j`` into a field ``u(x) = sum_j N_j(x) u_j``.
Everything downstream (energy, internal force, stiffness, mass, post-processing)
only needs, at a set of points, the indices of the nodes whose shape functions
are non-zero there, the shape-function values and their spatial gradients.
That is what :class:`PointData` holds. Padding entries have index 0 and zero
values so that gathers stay rectangular.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..mesh import Mesh


@dataclass
class PointData:
    idx: np.ndarray      # (n_pts, S) node indices
    N: np.ndarray        # (n_pts, S)
    dN: np.ndarray       # (n_pts, S, 2) gradients w.r.t. reference coordinates X
    xy: np.ndarray       # (n_pts, 2) point coordinates
    elem: np.ndarray     # (n_pts,) containing element
    w: np.ndarray | None = None  # (n_pts,) quadrature weights (area measure) if quadrature

    @property
    def n_pts(self) -> int:
        return self.idx.shape[0]

    @property
    def support(self) -> int:
        return self.idx.shape[1]

    def interpolate(self, u: np.ndarray) -> np.ndarray:
        """Field values at the points for nodal values ``u`` of shape (n_nodes, k)."""
        return np.einsum("ps,psk->pk", self.N, u[self.idx])

    def gradient(self, u: np.ndarray) -> np.ndarray:
        """(n_pts, k, 2) gradient of the field."""
        return np.einsum("psd,psk->pkd", self.dN, u[self.idx])


class Interpolant:
    """Base class. Subclasses implement :meth:`evaluate`."""

    name = "base"

    def __init__(self, mesh: Mesh):
        self.mesh = mesh

    @property
    def nodes(self) -> np.ndarray:
        """Coordinates of the unknowns' nodes (vertices, plus extra nodes for T6)."""
        return self.mesh.nodes

    @property
    def n_nodes(self) -> int:
        return self.nodes.shape[0]

    def nodes_where(self, pred) -> np.ndarray:
        return np.where(pred(self.nodes))[0]

    def evaluate(self, elem: np.ndarray, bary: np.ndarray) -> PointData:
        raise NotImplementedError

    # ------------------------------------------------------------------
    def quadrature(self, degree: int = 4) -> PointData:
        """Gauss points of every triangle with the given polynomial degree rule."""
        bary, wts = triangle_rule(degree)
        ne = self.mesh.n_elems
        elem = np.repeat(np.arange(ne), len(wts))
        b = np.tile(bary, (ne, 1))
        pd = self.evaluate(elem, b)
        area = np.abs(self.mesh.signed_areas())
        pd.w = (area[:, None] * wts[None, :]).ravel()
        return pd

    def edge_quadrature(self, edges: np.ndarray, n_gauss: int = 4) -> tuple[PointData, np.ndarray]:
        """Gauss points on boundary edges.

        Returns the point data (with ``w`` = length weights) and the outward unit
        normal at each point. Edges must be oriented counter-clockwise around
        the domain (as produced by :meth:`Mesh.boundary_edges`).
        """
        g, gw = np.polynomial.legendre.leggauss(n_gauss)
        t = 0.5 * (g + 1.0)
        x = self.mesh.nodes
        pa, pb = x[edges[:, 0]], x[edges[:, 1]]
        pts = (pa[:, None, :] * (1 - t)[None, :, None] + pb[:, None, :] * t[None, :, None]).reshape(-1, 2)
        L = np.linalg.norm(pb - pa, axis=1)
        tang = (pb - pa) / L[:, None]
        normal = np.column_stack([tang[:, 1], -tang[:, 0]])
        # locate the adjacent element: the one containing both edge nodes
        elem_of_edge = _elements_of_edges(self.mesh, edges)
        elem = np.repeat(elem_of_edge, n_gauss)
        bary = _barycentric(self.mesh, elem, pts)
        pd = self.evaluate(elem, bary)
        pd.w = (L[:, None] * 0.5 * gw[None, :]).ravel()
        return pd, np.repeat(normal, n_gauss, axis=0)

    def at_points(self, pts: np.ndarray) -> PointData:
        elem, bary = self.mesh.find_element(pts)
        return self.evaluate(elem, np.clip(bary, 0.0, 1.0) / np.clip(bary, 0.0, 1.0).sum(1, keepdims=True))

    def at_nodes(self) -> PointData:
        """Evaluate at the nodes themselves (one owning element per node)."""
        return self.at_points(self.nodes)


def _elements_of_edges(mesh: Mesh, edges: np.ndarray) -> np.ndarray:
    e = mesh.elems
    lookup: dict[tuple[int, int], int] = {}
    for k, (a, b, c) in enumerate(e):
        for p, q in ((a, b), (b, c), (c, a)):
            lookup[(min(p, q), max(p, q))] = k
    return np.array([lookup[(min(a, b), max(a, b))] for a, b in edges], dtype=np.int64)


def _barycentric(mesh: Mesh, elem: np.ndarray, pts: np.ndarray) -> np.ndarray:
    x = mesh.nodes
    p0, p1, p2 = (x[mesh.elems[elem, k]] for k in range(3))
    det = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1])
    l1 = ((pts[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (pts[:, 1] - p0[:, 1])) / det
    l2 = ((p1[:, 0] - p0[:, 0]) * (pts[:, 1] - p0[:, 1]) - (pts[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1])) / det
    return np.column_stack([1 - l1 - l2, l1, l2])


def triangle_rule(degree: int) -> tuple[np.ndarray, np.ndarray]:
    """Dunavant symmetric rules on the reference triangle; weights sum to 1."""
    def orbit3(a, w):
        b = 1 - 2 * a
        return [[a, a, b], [a, b, a], [b, a, a]], [w] * 3

    def orbit6(a, b, w):
        c = 1 - a - b
        pts = [[a, b, c], [a, c, b], [b, a, c], [b, c, a], [c, a, b], [c, b, a]]
        return pts, [w] * 6

    if degree <= 1:
        return np.array([[1 / 3, 1 / 3, 1 / 3]]), np.array([1.0])
    if degree == 2:
        p, w = orbit3(1 / 6, 1 / 3)
    elif degree <= 4:
        p1, w1 = orbit3(0.445948490915965, 0.223381589678011)
        p2, w2 = orbit3(0.091576213509771, 0.109951743655322)
        p, w = p1 + p2, w1 + w2
    else:
        p1, w1 = orbit3(0.249286745170910, 0.116786275726379)
        p2, w2 = orbit3(0.063089014491502, 0.050844906370207)
        p3, w3 = orbit6(0.053145049844817, 0.310352451033784, 0.082851075618374)
        p, w = p1 + p2 + p3, w1 + w2 + w3
    return np.array(p), np.array(w)
