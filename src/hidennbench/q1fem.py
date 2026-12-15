"""Bilinear (Q1) FEM on a tensor grid: the reference for the TD solver.

The TD solver with 1D linear factors spans exactly the Q1 space on the same
grid, so this is the "same-space" FEM reference: with enough modes the TD
answer must converge to it for every parameter value.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


class Q1Cantilever:
    def __init__(self, xs: np.ndarray, ys: np.ndarray, E0: float, nu: float, H: float):
        self.xs, self.ys, self.E0, self.nu, self.H = xs, ys, E0, nu, H
        nx, ny = len(xs) - 1, len(ys) - 1
        self.nn = (nx + 1) * (ny + 1)
        nid = lambda i, j: j * (nx + 1) + i
        self.elems = np.array([[nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)]
                               for j in range(ny) for i in range(nx)])
        self.ecy = np.array([0.5 * (ys[j] + ys[j + 1]) for j in range(ny) for i in range(nx)])
        self.ehx = np.array([xs[i + 1] - xs[i] for j in range(ny) for i in range(nx)])
        self.ehy = np.array([ys[j + 1] - ys[j] for j in range(ny) for i in range(nx)])
        self._Kunit = self._element_unit_stiffness()

    def _element_unit_stiffness(self):
        """Element stiffness per unit E for each element (plane stress)."""
        nu = self.nu
        D = np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]]) / (1 - nu ** 2)
        g = np.array([-1, 1]) / np.sqrt(3)
        xi_n = np.array([-1, 1, 1, -1])
        eta_n = np.array([-1, -1, 1, 1])
        Ks = []
        for hx, hy in zip(self.ehx, self.ehy):
            K = np.zeros((8, 8))
            for xi in g:
                for eta in g:
                    dNx = xi_n * (1 + eta * eta_n) / 4 * 2 / hx
                    dNy = eta_n * (1 + xi * xi_n) / 4 * 2 / hy
                    B = np.zeros((3, 8))
                    B[0, 0::2], B[1, 1::2] = dNx, dNy
                    B[2, 0::2], B[2, 1::2] = dNy, dNx
                    K += B.T @ D @ B * hx * hy / 4
            Ks.append(K)
        return np.array(Ks)

    def solve_segments(self, th: np.ndarray, q: float) -> np.ndarray:
        """E = E0 * th[d] in the d-th of D equal x-segments, uniform top pressure q."""
        D = len(th)
        ecx = np.array([0.5 * (self.xs[i] + self.xs[i + 1]) for j in range(len(self.ys) - 1)
                        for i in range(len(self.xs) - 1)])
        seg = np.minimum((ecx / (self.xs[-1] / D)).astype(int), D - 1)
        return self._solve(self.E0 * np.asarray(th)[seg], lambda x: np.full_like(x, q))

    def solve(self, th1: float, th2: float, P: float, width: float) -> np.ndarray:
        E = self.E0 * np.where(self.ecy > self.H / 2, th1, 1.0)
        return self._solve(E, lambda x: -P * np.exp(-0.5 * ((x - th2) / width) ** 2) / (width * np.sqrt(2 * np.pi)))

    def _solve(self, E: np.ndarray, qfun) -> np.ndarray:
        dofs = (2 * self.elems[:, :, None] + np.arange(2)).reshape(-1, 8)
        rows = np.repeat(dofs, 8, 1).ravel()
        cols = np.tile(dofs, (1, 8)).ravel()
        K = sp.coo_matrix(((E[:, None, None] * self._Kunit).ravel(), (rows, cols)),
                          shape=(2 * self.nn,) * 2).tocsr()
        f = np.zeros(2 * self.nn)
        nx = len(self.xs) - 1
        top = (len(self.ys) - 1) * (nx + 1) + np.arange(nx + 1)
        g, w = np.polynomial.legendre.leggauss(8)
        for i in range(nx):
            a, b = self.xs[i], self.xs[i + 1]
            x = 0.5 * (a + b) + 0.5 * (b - a) * g
            q = qfun(x)
            t = (x - a) / (b - a)
            f[2 * top[i] + 1] += np.sum(q * (1 - t) * w) * 0.5 * (b - a)
            f[2 * top[i + 1] + 1] += np.sum(q * t * w) * 0.5 * (b - a)
        clamp = np.arange(0, self.nn, nx + 1)
        fixed = np.concatenate([2 * clamp, 2 * clamp + 1])
        free = np.setdiff1d(np.arange(2 * self.nn), fixed)
        u = np.zeros(2 * self.nn)
        u[free] = spla.spsolve(K[free][:, free].tocsc(), f[free])
        return u.reshape(len(self.ys), nx + 1, 2)
