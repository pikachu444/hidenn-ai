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
from ..simplex import barycentric, simplex_rule


@dataclass
class PointData:
    idx: np.ndarray      # (n_pts, S) node indices
    N: np.ndarray        # (n_pts, S)
    dN: np.ndarray       # (n_pts, S, d) gradients w.r.t. reference coordinates X
    xy: np.ndarray       # (n_pts, d) point coordinates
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
        """(n_pts, k, d) gradient of the field."""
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
    @property
    def dim(self) -> int:
        return self.mesh.dim

    def evaluate_chunked(self, elem: np.ndarray, bary: np.ndarray, chunk: int = 2048) -> PointData:
        """:meth:`evaluate` in blocks of points to bound temporary memory
        (C-HiDeNN builds (points x patch x patch) arrays)."""
        if len(elem) <= chunk:
            return self.evaluate(elem, bary)
        parts = [self.evaluate(elem[i:i + chunk], bary[i:i + chunk]) for i in range(0, len(elem), chunk)]
        return PointData(*(np.concatenate([getattr(q, f) for q in parts]) for f in ("idx", "N", "dN", "xy", "elem")))

    def quadrature(self, degree: int = 4) -> PointData:
        """Quadrature points of every simplex, exact to the given degree."""
        bary, wts = simplex_rule(self.dim, degree)
        ne = self.mesh.n_elems
        elem = np.repeat(np.arange(ne), len(wts))
        b = np.tile(bary, (ne, 1))
        pd = self.evaluate_chunked(elem, b)
        vol = np.abs(self.mesh.signed_volumes())
        pd.w = (vol[:, None] * wts[None, :]).ravel()
        return pd

    def facet_quadrature(self, facets: np.ndarray, degree: int = 6) -> tuple[PointData, np.ndarray]:
        """Quadrature on boundary facets (edges in 2D, triangles in 3D).

        Returns the point data (``w`` = facet measure weights) and the outward
        unit normal at each point. Facets must be oriented outward, as given
        by :meth:`Mesh.boundary_facets` / :meth:`Mesh.facets_on`.
        """
        d = self.dim
        fb, fw = simplex_rule(d - 1, degree)
        x = self.mesh.nodes
        xf = x[facets]                                            # (nf, d, d)
        pts = np.einsum("qk,fkd->fqd", fb, xf).reshape(-1, d)
        if d == 2:
            t = xf[:, 1] - xf[:, 0]
            meas = np.linalg.norm(t, axis=1)
            normal = np.column_stack([t[:, 1], -t[:, 0]]) / meas[:, None]
        else:
            c = np.cross(xf[:, 1] - xf[:, 0], xf[:, 2] - xf[:, 0])
            meas = 0.5 * np.linalg.norm(c, axis=1)
            normal = c / (2 * meas[:, None])
        elem = np.repeat(self.mesh.element_of_facets(facets), len(fw))
        bary = barycentric(x[self.mesh.elems[elem]], pts)
        pd = self.evaluate_chunked(elem, bary)
        pd.w = (meas[:, None] * fw[None, :]).ravel()
        return pd, np.repeat(normal, len(fw), axis=0)

    def edge_quadrature(self, edges: np.ndarray, n_gauss: int = 4) -> tuple[PointData, np.ndarray]:
        """2D name kept for the existing examples (Gauss-Legendre degree 2n-1)."""
        return self.facet_quadrature(edges, 2 * n_gauss - 1)

    def at_points(self, pts: np.ndarray) -> PointData:
        elem, bary = self.mesh.find_element(pts)
        b = np.clip(bary, 0.0, 1.0)
        return self.evaluate_chunked(elem, b / b.sum(1, keepdims=True))

    def at_nodes(self) -> PointData:
        """Evaluate at the nodes themselves (one owning element per node)."""
        return self.at_points(self.nodes)


def triangle_rule(degree: int) -> tuple[np.ndarray, np.ndarray]:
    return simplex_rule(2, degree)
