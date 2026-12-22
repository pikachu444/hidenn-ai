"""Lossless node, constraint and load transfer for straight-sided C3D10 meshes."""

from dataclasses import dataclass
import numpy as np
from ..simplex import edges_of


@dataclass(frozen=True)
class QuadraticOrder:
    """Original zero-based row indices in vertex-first, lexicographic edge order."""

    original: np.ndarray
    inverse: np.ndarray
    vertices: int

    def forward(self, values):
        values = np.asarray(values)
        if len(values) != len(self.original):
            raise ValueError("node count")
        return values[self.original]

    def restore(self, values):
        values = np.asarray(values)
        if len(values) != len(self.inverse):
            raise ValueError("node count")
        return values[self.inverse]


def quadratic_order(x, conn, tolerance=6e-6):
    """Reject curved edges and conflicting mids. Inputs use zero-based indices."""
    x = np.asarray(x, dtype=float)
    conn = np.asarray(conn)
    if (
        x.ndim != 2
        or x.shape[1] != 3
        or not np.isfinite(x).all()
        or conn.ndim != 2
        or conn.shape[1] != 10
        or not len(conn)
        or conn.dtype.kind not in "iu"
        or conn.min() < 0
        or conn.max() >= len(x)
    ):
        raise ValueError("C3D10 input")
    corners = np.unique(conn[:, :4])
    pairs = conn[:, edges_of(3)].reshape(-1, 2).astype(np.int64)
    lo, hi = pairs.min(1), pairs.max(1)
    if np.any(lo == hi):
        raise ValueError("repeated vertex")
    code = lo * len(x) + hi
    _, first, slot = np.unique(code, return_index=True, return_inverse=True)
    ids = conn[:, 4:].ravel()
    mids = ids[first]
    if not np.array_equal(mids[slot.ravel()], ids):
        raise ValueError("inconsistent edge")
    order = np.concatenate([corners, mids])
    if len(order) != len(x) or len(np.unique(order)) != len(x):
        raise ValueError("not a permutation")
    midpoint = (x[lo[first]] + x[hi[first]]) / 2
    if np.max(abs(x[mids] - midpoint)) > tolerance:
        raise ValueError("curved midside")
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    return QuadraticOrder(order, inverse, len(corners))
