"""Geometry and quadrature on simplices (triangles in 2D, tetrahedra in 3D).

Everything here works for any spatial dimension ``d`` with simplices of
``d + 1`` vertices, so the interpolants and the assembly above it need no
dimension-specific code.
"""

from __future__ import annotations

from functools import lru_cache
from math import factorial

import numpy as np
from scipy.special import roots_jacobi


def edges_of(d: int) -> list[tuple[int, int]]:
    """Local vertex pairs of the simplex edges, in the T6/C3D10 mid-node order."""
    if d == 2:
        return [(0, 1), (1, 2), (2, 0)]
    if d == 3:
        return [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]
    raise ValueError(d)


def facets_of(d: int) -> list[tuple[int, ...]]:
    """Local facets oriented with outward normal for a positively oriented simplex."""
    if d == 2:
        return [(0, 1), (1, 2), (2, 0)]
    if d == 3:
        return [(0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)]
    raise ValueError(d)


def signed_volumes(x: np.ndarray, elems: np.ndarray) -> np.ndarray:
    """Signed measure (area / volume) of each simplex."""
    d = x.shape[1]
    T = x[elems[:, 1:]] - x[elems[:, :1]]                 # (ne, d, d) rows = edge vectors
    return np.linalg.det(T) / factorial(d)


def bary_gradients(xv: np.ndarray) -> np.ndarray:
    """Gradients of the barycentric coordinates, xv (n, d+1, d) -> (n, d+1, d)."""
    T = (xv[:, 1:] - xv[:, :1]).transpose(0, 2, 1)        # columns = edge vectors
    Ti = np.linalg.inv(T)                                  # rows = grad lambda_1..d
    g0 = -Ti.sum(axis=1, keepdims=True)
    return np.concatenate([g0, Ti], axis=1)


def barycentric(xv: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Barycentric coordinates of pts (n, d) in simplices xv (n, d+1, d)."""
    T = (xv[:, 1:] - xv[:, :1]).transpose(0, 2, 1)
    lam = np.linalg.solve(T, (pts - xv[:, 0])[..., None])[..., 0]
    return np.concatenate([1.0 - lam.sum(1, keepdims=True), lam], axis=1)


@lru_cache(maxsize=None)
def simplex_rule(d: int, degree: int) -> tuple[np.ndarray, np.ndarray]:
    """Quadrature on the reference simplex: barycentric points (n, d+1) and
    weights summing to 1, exact for polynomials of the given degree.

    2D uses the symmetric Dunavant rules (degree <= 6); other cases use the
    conical (collapsed) Gauss-Jacobi product rule, which has positive weights
    and interior points for any degree (Stroud 1971).
    """
    if d == 2 and degree <= 6:
        return _dunavant(degree)
    if d == 1:
        g, w = np.polynomial.legendre.leggauss(max(1, (degree + 2) // 2))
        t = 0.5 * (g + 1)
        return np.column_stack([1 - t, t]), 0.5 * w
    n = max(1, (degree + 2) // 2)
    # collapsed coordinates: x_k in [0,1] with Jacobi weights (1-x)^(d-1-k)
    pts1d, wts1d = [], []
    for k in range(d):
        a = d - 1 - k
        r, w = roots_jacobi(n, a, 0)
        pts1d.append(0.5 * (r + 1))
        wts1d.append(w / 2 ** (a + 1))
    grids = np.meshgrid(*pts1d, indexing="ij")
    W = np.ones_like(grids[0])
    for k, wk in enumerate(wts1d):
        shape = [1] * d
        shape[k] = -1
        W = W * wk.reshape(shape)
    X = [g.ravel() for g in grids]
    # map collapsed coordinates to barycentric
    lam = np.zeros((X[0].size, d + 1))
    rem = np.ones(X[0].size)
    for k in range(d):
        lam[:, k + 1] = rem * X[k]
        rem = rem * (1 - X[k])
    lam[:, 0] = rem
    w = W.ravel() * factorial(d)                            # reference volume 1/d!
    return lam, w / w.sum()


def _dunavant(degree: int):
    def orbit3(a, w):
        b = 1 - 2 * a
        return [[a, a, b], [a, b, a], [b, a, a]], [w] * 3

    def orbit6(a, b, w):
        c = 1 - a - b
        return [[a, b, c], [a, c, b], [b, a, c], [b, c, a], [c, a, b], [c, b, a]], [w] * 6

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


def monomial_exponents(d: int, p: int) -> np.ndarray:
    """Exponents of the complete polynomial basis of total degree <= p in d variables."""
    out = []

    def rec(prefix, left, k):
        if k == d - 1:
            out.append(prefix + [left])
            return
        for e in range(left, -1, -1):
            rec(prefix + [e], left - e, k + 1)

    for total in range(p + 1):
        rec([], total, 0)
    return np.array(out, dtype=int)


def monomials(y: np.ndarray, p: int):
    """Values (n, m) and gradients (n, m, d) of the monomials at points y (n, d)."""
    d = y.shape[-1]
    E = monomial_exponents(d, p)
    V = np.ones(y.shape[:-1] + (len(E),))
    for k in range(d):
        V = V * y[..., k:k + 1] ** E[:, k]
    G = np.zeros(y.shape[:-1] + (len(E), d))
    for k in range(d):
        Ek = E[:, k]
        term = np.where(Ek > 0, Ek * y[..., k:k + 1] ** np.maximum(Ek - 1, 0), 0.0)
        for j in range(d):
            if j != k:
                term = term * y[..., j:j + 1] ** E[:, j]
        G[..., k] = term
    return V, G
