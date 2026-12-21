"""Parametric problems expressed as separable forms.

:class:`PlateWithHole` - quarter of a square plate [0,b]^2 with a circular
hole of radius ``a`` (a SHAPE parameter), remote tension sigma in x and
lam*sigma in y (lam = biaxiality, optional second parameter). The reference
square (xi, eta) maps to the physical plate by blending the hole arc and the
outer boundary,

    x(xi, eta; a) = (1 - eta) a (cos(pi xi/2), sin(pi xi/2)) + eta X_out(xi),

so the mesh topology never changes when ``a`` changes (no remeshing): only
the coefficient field A(xi, eta; a) = B^T D B det J changes. A is not
separable in (xi, eta, a) and is compressed by truncated SVD.
"""

from __future__ import annotations

import numpy as np

from hidennbench.td import Grid1D
from hidennbench.tdgen.forms import LoadBatch, SeparableProblem, TermBatch, compress_coefficient

PAIRS = [(i, j) for i in range(4) for j in range(i, 4)]


def elastic_D(E, nu, plane="stress"):
    if plane == "stress":
        return E / (1 - nu ** 2) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    return np.array([[lam + 2 * mu, lam, 0], [lam, lam + 2 * mu, 0], [0, 0, mu]])


def mapped_A(Jac: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Jac (..., 2, 2) = d(x, y)/d(xi, eta). Returns A (..., 4, 4) with
    energy density 1/2 g.A.g, g = (u1,xi, u1,eta, u2,xi, u2,eta)."""
    det = Jac[..., 0, 0] * Jac[..., 1, 1] - Jac[..., 0, 1] * Jac[..., 1, 0]
    Ji = np.empty_like(Jac)
    Ji[..., 0, 0], Ji[..., 1, 1] = Jac[..., 1, 1] / det, Jac[..., 0, 0] / det
    Ji[..., 0, 1], Ji[..., 1, 0] = -Jac[..., 0, 1] / det, -Jac[..., 1, 0] / det
    B = np.zeros(Jac.shape[:-2] + (3, 4))
    B[..., 0, 0], B[..., 0, 1] = Ji[..., 0, 0], Ji[..., 1, 0]
    B[..., 1, 2], B[..., 1, 3] = Ji[..., 0, 1], Ji[..., 1, 1]
    B[..., 2, 0], B[..., 2, 1] = Ji[..., 0, 1], Ji[..., 1, 1]
    B[..., 2, 2], B[..., 2, 3] = Ji[..., 0, 0], Ji[..., 1, 0]
    return np.einsum("...ki,kl,...lj->...ij", B, D, B) * np.abs(det)[..., None, None]


class PlateWithHole:
    def __init__(self, b=1.0, a_range=(0.15, 0.5), lam_range=None, n_xi=32, n_eta=16, grading=4.0,
                 n_a=9, n_lam=5, E=1.0, nu=0.3, sigma=1.0, tol=1e-7):
        assert n_xi % 2 == 0
        self.b, self.a_range, self.lam_range, self.sigma = b, a_range, lam_range, sigma
        self.D = elastic_D(E, nu, "stress")
        s = np.linspace(0, 1, n_eta + 1)
        eta = (grading ** s - 1) / (grading - 1)
        self.gxi = Grid1D(np.linspace(0, 1, n_xi + 1))
        self.geta = Grid1D(eta)
        self.ga = Grid1D(np.linspace(*a_range, n_a))
        grids = [self.gxi, self.geta, self.ga]
        if lam_range is not None:
            self.glam = Grid1D(np.linspace(*lam_range, n_lam))
            grids.append(self.glam)
        meas_a = self.ga.wq / (a_range[1] - a_range[0])
        # coefficient field on the full quadrature grid (xi, eta, a), compressed
        A = self.coefficients(self.gxi.xq, self.geta.xq, self.ga.xq[None, None, :])
        bil = {}
        self.ranks = {}
        for (i, j) in PAIRS:
            vals = A[..., i, j]
            if np.max(np.abs(vals)) < 1e-14:
                continue
            W = compress_coefficient(vals, [self.gxi.wq, self.geta.wq, meas_a], tol=tol)
            if lam_range is not None:
                meas_l = self.glam.wq / (lam_range[1] - lam_range[0])
                W.append(np.tile(meas_l, (W[0].shape[0], 1)))
            bil[(i, j)] = TermBatch(W)
            self.ranks[(i, j)] = W[0].shape[0]
        # loads: right edge (eta = 1, xi < 1/2) t_x = sigma; top edge (xi > 1/2) t_y = lam sigma
        Ne1 = self.geta.basis(np.array([1.0]))[0]
        right = (self.gxi.xq < 0.5) * sigma * 2 * b * self.gxi.wq
        top = (self.gxi.xq > 0.5) * sigma * 2 * b * self.gxi.wq
        Na, Nx = self.ga.Nq, self.gxi.Nq
        loads = [LoadBatch(0, [Nx, Ne1, Na] + ([self.glam.Nq] if lam_range else []),
                           [right[None], np.ones((1, 1)), meas_a[None]]
                           + ([self.glam.wq[None] / (lam_range[1] - lam_range[0])] if lam_range else []))]
        if lam_range is not None:
            loads.append(LoadBatch(1, [Nx, Ne1, Na, self.glam.Nq],
                                   [top[None], np.ones((1, 1)), meas_a[None],
                                    (self.glam.xq * self.glam.wq / (lam_range[1] - lam_range[0]))[None]]))
        # symmetry: u_y = 0 on y = 0 (xi = 0), u_x = 0 on x = 0 (xi = 1)
        fx = [np.ones(self.gxi.n), np.ones(self.geta.n)]
        fy = [np.ones(self.gxi.n), np.ones(self.geta.n)]
        fx[0][-1] = 0.0
        fy[0][0] = 0.0
        npar = len(grids) - 2
        self.fixed = [fx + [np.ones(g.n) for g in grids[2:]], fy + [np.ones(g.n) for g in grids[2:]]]
        self.problem = SeparableProblem(grids, bil, loads, self.fixed)
        self.n_params = npar

    # ------------------------------------------------------------------
    def mapping(self, xi, eta, a):
        """Physical coordinates and Jacobian. Broadcasts xi[:,None], eta[None,:], a."""
        xi = np.asarray(xi)[:, None] if np.ndim(xi) == 1 else xi
        eta = np.asarray(eta)[None, :] if np.ndim(eta) == 1 else eta
        b = self.b
        ph = 0.5 * np.pi * xi
        ix, iy = a * np.cos(ph), a * np.sin(ph)
        dix, diy = -0.5 * np.pi * a * np.sin(ph), 0.5 * np.pi * a * np.cos(ph)
        lo = xi <= 0.5
        ox = np.where(lo, b, b * (2 - 2 * xi))
        oy = np.where(lo, 2 * b * xi, b)
        dox = np.where(lo, 0.0, -2 * b)
        doy = np.where(lo, 2 * b, 0.0)
        x = (1 - eta) * ix + eta * ox
        y = (1 - eta) * iy + eta * oy
        J = np.stack([np.stack([(1 - eta) * dix + eta * dox, ox - ix + 0 * eta], -1),
                      np.stack([(1 - eta) * diy + eta * doy, oy - iy + 0 * eta], -1)], -2)
        return x, y, J

    def coefficients(self, xi, eta, a):
        xi3 = np.asarray(xi)[:, None, None]
        eta3 = np.asarray(eta)[None, :, None]
        a3 = np.broadcast_to(np.asarray(a), (1, 1, np.size(a))) if np.ndim(a) else np.full((1, 1, 1), a)
        _, _, J = self.mapping(xi3, eta3, a3)
        return mapped_A(J, self.D)

    def exact_at(self, a, lam=0.0):
        """Coefficients and loads at one parameter point for full_order_solve."""
        A4 = self.coefficients(self.gxi.xq, self.geta.xq, np.array([a]))[..., 0, :, :]
        A = {(i, j): A4[..., i, j] for (i, j) in PAIRS if np.max(np.abs(A4[..., i, j])) > 1e-14}
        Ne1 = self.geta.basis(np.array([1.0]))[0]
        right = (self.gxi.xq < 0.5) * self.sigma * 2 * self.b * self.gxi.wq
        top = (self.gxi.xq > 0.5) * self.sigma * 2 * self.b * self.gxi.wq
        loads = [(0, self.gxi.Nq, right[None], Ne1, np.ones((1, 1)))]
        if lam:
            loads.append((1, self.gxi.Nq, lam * top[None], Ne1, np.ones((1, 1))))
        fixed = [(self.fixed[0][0], self.fixed[0][1]), (self.fixed[1][0], self.fixed[1][1])]
        return A, loads, fixed

    def hole_stress(self, U, a):
        """sigma_xx at the hole top (x = 0, y = a), i.e. xi = 1, eta = 0, from
        the nodal field U (n_eta, n_xi, 2) by one-sided differences."""
        xi, eta = self.gxi.x, self.geta.x
        _, _, J = self.mapping(np.array([1.0]), np.array([0.0]), a)
        J = J[0, 0]
        du_dxi = (U[0, -1] - U[0, -2]) / (xi[-1] - xi[-2])
        du_deta = (U[1, -1] - U[0, -1]) / (eta[1] - eta[0])
        H = np.column_stack([du_dxi, du_deta]) @ np.linalg.inv(J)        # rows: u comps
        eps = np.array([H[0, 0], H[1, 1], H[0, 1] + H[1, 0]])
        return float((self.D @ eps)[0])
