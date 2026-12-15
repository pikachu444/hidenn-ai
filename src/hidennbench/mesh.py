"""Simplex meshes (2D triangles, 3D tetrahedra) shared by every discretization.

All discretizations (linear FEM, HiDeNN with movable nodes, C-HiDeNN) share the
same node set and the same triangulation. C-HiDeNN only changes how the field
is interpolated inside each triangle, so a fair comparison always uses the
same ``Mesh`` object.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from math import factorial

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from .simplex import barycentric, edges_of, facets_of, signed_volumes


@dataclass
class Mesh:
    """Simplex mesh in 2D (triangles) or 3D (tetrahedra).

    Attributes
    ----------
    nodes:
        (n_nodes, d) nodal coordinates, d = 2 or 3.
    elems:
        (n_elems, d + 1) node indices, positively oriented.
    node_sets:
        Named node index arrays (boundary groups etc.).
    edge_sets:
        Named boundary facets (edges in 2D, triangles in 3D), each row oriented
        so that the normal given by :func:`facet_normals` points outward.
        ``facet_sets`` is the same dictionary under a dimension-neutral name.
    """

    nodes: np.ndarray
    elems: np.ndarray
    node_sets: dict[str, np.ndarray] = field(default_factory=dict)
    edge_sets: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.nodes = np.asarray(self.nodes, dtype=float)
        self.elems = np.asarray(self.elems, dtype=np.int64)
        assert self.elems.shape[1] == self.dim + 1, "elements must be simplices"
        vol = self.signed_volumes()
        flip = vol < 0
        if np.any(flip):
            self.elems[flip] = self.elems[flip][:, [0, 2, 1] + list(range(3, self.dim + 1))]
        self._tree = None
        if not hasattr(self, "elem_tags"):
            self.elem_tags = np.zeros(self.n_elems, dtype=np.int64)   # region id per element

    @property
    def dim(self) -> int:
        return self.nodes.shape[1]

    @property
    def facet_sets(self) -> dict[str, np.ndarray]:
        return self.edge_sets

    @property
    def n_nodes(self) -> int:
        return self.nodes.shape[0]

    @property
    def n_elems(self) -> int:
        return self.elems.shape[0]

    def signed_volumes(self, nodes: np.ndarray | None = None) -> np.ndarray:
        return signed_volumes(self.nodes if nodes is None else nodes, self.elems)

    def signed_areas(self, nodes: np.ndarray | None = None) -> np.ndarray:
        """2D name kept for the existing examples (= signed_volumes)."""
        return self.signed_volumes(nodes)

    def char_length(self) -> float:
        """Mean element size h = (d! * mean simplex measure)^(1/d)."""
        d = self.dim
        return float((factorial(d) * np.mean(np.abs(self.signed_volumes()))) ** (1.0 / d))

    def node_size(self) -> np.ndarray:
        """Mean length of the edges incident to each node (local element size)."""
        e = self.elems
        pairs = np.array(edges_of(self.dim))
        a, b = e[:, pairs[:, 0]].ravel(), e[:, pairs[:, 1]].ravel()
        L = np.linalg.norm(self.nodes[a] - self.nodes[b], axis=1)
        s = np.zeros(self.n_nodes)
        c = np.zeros(self.n_nodes)
        np.add.at(s, a, L)
        np.add.at(s, b, L)
        np.add.at(c, a, 1)
        np.add.at(c, b, 1)
        return s / np.maximum(c, 1)

    def adjacency(self) -> sp.csr_matrix:
        """Node-to-node adjacency through element edges (no self loops)."""
        e = self.elems
        pairs = np.array(edges_of(self.dim))
        a, b = e[:, pairs[:, 0]].ravel(), e[:, pairs[:, 1]].ravel()
        rows, cols = np.concatenate([a, b]), np.concatenate([b, a])
        adj = sp.csr_matrix((np.ones(rows.size), (rows, cols)), shape=(self.n_nodes,) * 2)
        adj.data[:] = 1.0
        return adj

    def _all_facets(self) -> np.ndarray:
        loc = facets_of(self.dim)
        return np.concatenate([self.elems[:, list(f)] for f in loc])

    def boundary_facets(self) -> np.ndarray:
        """All boundary facets, oriented with outward normals."""
        f = self._all_facets()
        key = np.sort(f, axis=1)
        _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        return f[cnt[inv.ravel()] == 1]

    def boundary_edges(self) -> np.ndarray:
        return self.boundary_facets()

    def facets_on(self, mask_fn) -> np.ndarray:
        """Boundary facets whose nodes all satisfy ``mask_fn(x)``."""
        bf = self.boundary_facets()
        ok = mask_fn(self.nodes)
        return bf[np.all(ok[bf], axis=1)]

    def edges_on(self, mask_fn) -> np.ndarray:
        return self.facets_on(mask_fn)

    def element_of_facets(self, facets: np.ndarray) -> np.ndarray:
        """The (unique) element that owns each boundary facet."""
        loc = facets_of(self.dim)
        lookup: dict[tuple, int] = {}
        for f in loc:
            keys = np.sort(self.elems[:, list(f)], axis=1)
            for k, row in enumerate(map(tuple, keys)):
                lookup[row] = k
        return np.array([lookup[tuple(sorted(r))] for r in facets], dtype=np.int64)

    def find_element(self, pts: np.ndarray, k_near: int = 24) -> tuple[np.ndarray, np.ndarray]:
        """Containing element and barycentric coordinates for each point.

        Candidates are the elements with the nearest centroids (KD-tree); a
        point outside every candidate falls back to a full search. Points
        outside the mesh get the element with the least negative coordinate.
        """
        pts = np.atleast_2d(np.asarray(pts, dtype=float))
        x, e = self.nodes, self.elems
        if self._tree is None:
            self._tree = cKDTree(x[e].mean(axis=1))
        k = min(k_near, self.n_elems)
        _, cand = self._tree.query(pts, k=k)
        cand = cand.reshape(len(pts), k)
        xv = x[e[cand]]                                         # (n,k,d+1,d)
        lam = barycentric(xv.reshape(-1, self.dim + 1, self.dim),
                          np.repeat(pts, k, axis=0)).reshape(len(pts), k, -1)
        mn = lam.min(axis=2)
        j = np.argmax(mn, axis=1)
        r = np.arange(len(pts))
        out_e, out_b, best = cand[r, j], lam[r, j], mn[r, j]
        bad = np.where(best < -1e-9)[0]
        for s in range(0, len(bad), 256):
            q = bad[s:s + 256]
            allx = x[e]
            lam_all = np.stack([barycentric(allx, np.repeat(pts[i:i + 1], self.n_elems, 0)) for i in q])
            mn_all = lam_all.min(axis=2)
            jj = np.argmax(mn_all, axis=1)
            out_e[q] = jj
            out_b[q] = lam_all[np.arange(len(q)), jj]
        return out_e, out_b


# ---------------------------------------------------------------------------
# Generators
# ---------------------------------------------------------------------------

def _grid_triangles(nx: int, ny: int, pattern: str = "cross") -> np.ndarray:
    """Triangles of an (nx x ny)-cell structured grid with (nx+1)(ny+1) nodes."""
    tris = []
    for j in range(ny):
        for i in range(nx):
            a = j * (nx + 1) + i
            b, c, d = a + 1, a + nx + 2, a + nx + 1
            flip = pattern == "cross" and (i + j) % 2 == 1
            if flip:
                tris += [[a, b, d], [b, c, d]]
            else:
                tris += [[a, b, c], [a, c, d]]
    return np.array(tris, dtype=np.int64)


def rectangle(lx: float, ly: float, nx: int, ny: int, x0: float = 0.0, y0: float = 0.0,
              pattern: str = "cross") -> Mesh:
    xs = np.linspace(x0, x0 + lx, nx + 1)
    ys = np.linspace(y0, y0 + ly, ny + 1)
    X, Y = np.meshgrid(xs, ys)
    nodes = np.column_stack([X.ravel(), Y.ravel()])
    m = Mesh(nodes, _grid_triangles(nx, ny, pattern))
    tol = 1e-9 * max(lx, ly)
    m.node_sets = {
        "left": np.where(np.abs(nodes[:, 0] - x0) < tol)[0],
        "right": np.where(np.abs(nodes[:, 0] - x0 - lx) < tol)[0],
        "bottom": np.where(np.abs(nodes[:, 1] - y0) < tol)[0],
        "top": np.where(np.abs(nodes[:, 1] - y0 - ly) < tol)[0],
    }
    m.edge_sets = {
        "left": m.edges_on(lambda x: np.abs(x[:, 0] - x0) < tol),
        "right": m.edges_on(lambda x: np.abs(x[:, 0] - x0 - lx) < tol),
        "bottom": m.edges_on(lambda x: np.abs(x[:, 1] - y0) < tol),
        "top": m.edges_on(lambda x: np.abs(x[:, 1] - y0 - ly) < tol),
    }
    return m


def quarter_plate_with_hole(a: float, b: float, n_r: int, n_t: int, grading: float = 1.0) -> Mesh:
    """Quarter of a square plate [0,b]^2 with a circular hole of radius a.

    Mapped mesh: n_t cells along each half of the outer boundary (so 2*n_t
    around the quarter), n_r cells radially. ``grading`` > 1 clusters cells
    toward the hole. Symmetry edges: "sym_x" (y=0) and "sym_y" (x=0); outer
    edges: "outer_right" (x=b) and "outer_top" (y=b); hole edge: "hole".
    """
    nt = 2 * n_t
    th = np.linspace(0.0, np.pi / 2, nt + 1)
    # outer boundary point for each theta-index: walk along x=b then y=b
    outer = np.zeros((nt + 1, 2))
    for k in range(nt + 1):
        if k <= n_t:
            outer[k] = [b, b * k / n_t]
        else:
            outer[k] = [b * (nt - k) / n_t, b]
    inner = np.column_stack([a * np.cos(th), a * np.sin(th)])
    s = np.linspace(0.0, 1.0, n_r + 1)
    if grading != 1.0:
        s = (grading ** s - 1.0) / (grading - 1.0)
    nodes = np.zeros(((n_r + 1) * (nt + 1), 2))
    for j in range(n_r + 1):
        for k in range(nt + 1):
            nodes[j * (nt + 1) + k] = (1 - s[j]) * inner[k] + s[j] * outer[k]
    m = Mesh(nodes, _grid_triangles(nt, n_r))
    tol = 1e-9 * b
    r = np.hypot(nodes[:, 0], nodes[:, 1])
    m.node_sets = {
        "sym_x": np.where(np.abs(nodes[:, 1]) < tol)[0],
        "sym_y": np.where(np.abs(nodes[:, 0]) < tol)[0],
        "hole": np.where(np.abs(r - a) < 1e-9 * a)[0],
    }
    m.edge_sets = {
        "outer_right": m.edges_on(lambda x: np.abs(x[:, 0] - b) < tol),
        "outer_top": m.edges_on(lambda x: np.abs(x[:, 1] - b) < tol),
        "hole": m.edges_on(lambda x: np.abs(np.hypot(x[:, 0], x[:, 1]) - a) < 1e-9 * a),
    }
    return m


def annulus(r_in: float, r_out: float, n_r: int, n_t: int, theta0: float = 0.0, theta1: float = 2 * np.pi) -> Mesh:
    """Ring (or ring sector) mesh, n_r cells through the thickness."""
    full = np.isclose(theta1 - theta0, 2 * np.pi)
    nt_nodes = n_t if full else n_t + 1
    th = theta0 + (theta1 - theta0) * np.arange(nt_nodes) / n_t
    rr = np.linspace(r_in, r_out, n_r + 1)
    nodes = np.array([[r * np.cos(t), r * np.sin(t)] for r in rr for t in th])
    tris = []
    for j in range(n_r):
        for i in range(n_t):
            i2 = (i + 1) % nt_nodes if full else i + 1
            a, b = j * nt_nodes + i, j * nt_nodes + i2
            c, d = (j + 1) * nt_nodes + i2, (j + 1) * nt_nodes + i
            if (i + j) % 2:
                tris += [[a, b, d], [b, c, d]]
            else:
                tris += [[a, b, c], [a, c, d]]
    m = Mesh(nodes, np.array(tris))
    r = np.hypot(nodes[:, 0], nodes[:, 1])
    m.node_sets = {"inner": np.where(np.isclose(r, r_in))[0], "outer": np.where(np.isclose(r, r_out))[0]}
    m.edge_sets = {"outer": m.edges_on(lambda x: np.isclose(np.hypot(x[:, 0], x[:, 1]), r_out)),
                   "inner": m.edges_on(lambda x: np.isclose(np.hypot(x[:, 0], x[:, 1]), r_in))}
    return m
