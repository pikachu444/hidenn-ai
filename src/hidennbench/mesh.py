"""Two-dimensional meshes used by every discretization in this package.

All discretizations (linear FEM, HiDeNN with movable nodes, C-HiDeNN) share the
same node set and the same triangulation. C-HiDeNN only changes how the field
is interpolated inside each triangle, so a fair comparison always uses the
same ``Mesh`` object.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp


@dataclass
class Mesh:
    """Triangular mesh in 2D.

    Attributes
    ----------
    nodes:
        (n_nodes, 2) nodal coordinates.
    elems:
        (n_elems, 3) node indices, counter-clockwise.
    node_sets:
        Named node index arrays (boundary groups etc.).
    edge_sets:
        Named boundary edges, (n_edges, 2) node index pairs oriented so that the
        domain lies on the left (outward normal = rotate tangent clockwise).
    """

    nodes: np.ndarray
    elems: np.ndarray
    node_sets: dict[str, np.ndarray] = field(default_factory=dict)
    edge_sets: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.nodes = np.asarray(self.nodes, dtype=float)
        self.elems = np.asarray(self.elems, dtype=np.int64)
        area = self.signed_areas()
        flip = area < 0
        if np.any(flip):
            self.elems[flip] = self.elems[flip][:, [0, 2, 1]]

    @property
    def n_nodes(self) -> int:
        return self.nodes.shape[0]

    @property
    def n_elems(self) -> int:
        return self.elems.shape[0]

    def signed_areas(self, nodes: np.ndarray | None = None) -> np.ndarray:
        x = self.nodes if nodes is None else nodes
        p0, p1, p2 = (x[self.elems[:, k]] for k in range(3))
        return 0.5 * ((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1])
                      - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1]))

    def char_length(self) -> float:
        """Mean element size h = sqrt(2 * mean triangle area)."""
        return float(np.sqrt(2.0 * np.mean(np.abs(self.signed_areas()))))

    def adjacency(self) -> sp.csr_matrix:
        """Node-to-node adjacency through element edges (no self loops)."""
        e = self.elems
        rows = np.concatenate([e[:, 0], e[:, 1], e[:, 2], e[:, 1], e[:, 2], e[:, 0]])
        cols = np.concatenate([e[:, 1], e[:, 2], e[:, 0], e[:, 0], e[:, 1], e[:, 2]])
        a = sp.csr_matrix((np.ones(rows.size), (rows, cols)), shape=(self.n_nodes,) * 2)
        a.data[:] = 1.0
        return a

    def boundary_edges(self) -> np.ndarray:
        """All boundary edges, oriented counter-clockwise around the domain."""
        e = self.elems
        edges = np.concatenate([e[:, [0, 1]], e[:, [1, 2]], e[:, [2, 0]]])
        key = np.sort(edges, axis=1)
        _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        return edges[cnt[inv.ravel()] == 1]

    def edges_on(self, mask_fn) -> np.ndarray:
        """Boundary edges whose two end nodes both satisfy ``mask_fn(xy)``."""
        be = self.boundary_edges()
        ok = mask_fn(self.nodes)
        return be[ok[be[:, 0]] & ok[be[:, 1]]]

    def find_element(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Containing element and barycentric coordinates for each point.

        Brute force over elements in chunks; meshes here have at most ~2e4
        triangles, which is fast enough for post-processing.
        """
        pts = np.atleast_2d(pts)
        x = self.nodes
        p0, p1, p2 = (x[self.elems[:, k]] for k in range(3))
        det = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1])
        out_e = np.full(len(pts), -1, dtype=np.int64)
        out_b = np.zeros((len(pts), 3))
        best = np.full(len(pts), -np.inf)
        for s in range(0, len(pts), 512):
            q = pts[s:s + 512, None, :]
            l1 = ((q[..., 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (q[..., 1] - p0[:, 1])) / det
            l2 = ((p1[:, 0] - p0[:, 0]) * (q[..., 1] - p0[:, 1]) - (q[..., 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1])) / det
            l0 = 1.0 - l1 - l2
            mn = np.minimum(np.minimum(l0, l1), l2)
            k = np.argmax(mn, axis=1)
            r = np.arange(len(k))
            out_e[s:s + 512] = k
            out_b[s:s + 512] = np.stack([l0[r, k], l1[r, k], l2[r, k]], axis=1)
            best[s:s + 512] = mn[r, k]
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
