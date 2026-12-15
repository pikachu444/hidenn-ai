"""Space-parameter tensor decomposition with an arbitrary number of parameters.

Generalises :mod:`hidennbench.td` from 2 to D design parameters, to measure
how the data-free TD surrogate and a data-driven surrogate scale with the
number of design variables.

Problem: cantilever [0, L] x [0, H], clamped at x = 0, uniform pressure P/L on
the top face, plane stress. The beam is split along x into D equal segments;
segment d has Young's modulus th_d * E0 with th_d in [th_lo, th_hi]
(log-uniform). The displacement is sought in CP form

    u_c(x, y, th_1..th_D) = sum_m X_m^c(x) Y_m^c(y) prod_d T_{d,m}^c(th_d)

and the loss is the total potential energy averaged over the log-uniform
parameter measure. Because E(x, th) = E0 sum_d chi_d(x) th_d is a sum of D
separable terms, every integral is a product of 1D integrals and the cost of
one loss evaluation grows linearly with D.

Solver: greedy enrichment. New modes are fitted alone by alternating least
squares (each 1D block sub-problem is quadratic, so one linear solve is
exact), then all modes are refined by block ALS sweeps. The full-Hessian
Newton of :mod:`hidennbench.td` is too large for D = 8 or 16.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from hidennbench.td import Grid1D

jax.config.update("jax_enable_x64", True)


class SegmentedCantileverTD:
    def __init__(self, L, H, E0, nu, P, D, gx: Grid1D, gy: Grid1D, gt: Grid1D):
        self.L, self.H, self.E0, self.nu, self.P, self.D = L, H, E0, nu, P, D
        self.gx, self.gy, self.gt = gx, gy, gt
        self.lam1 = nu / (1 - nu ** 2)
        self.mu1 = 1 / (2 * (1 + nu))
        seg = np.minimum((gx.xq / (L / D)).astype(int), D - 1)
        self.chi = [(seg == d).astype(float) for d in range(D)]
        # log-uniform parameter measure, normalised to a probability on each axis
        # gt lives in compliance s = 1/th (u is close to linear in 1/th, so
        # hat functions in s are accurate); log-uniform measure in th = in s.
        self.th_q = 1.0 / gt.xq
        wt = gt.wq / gt.xq
        self.wt = wt / wt.sum()
        self.qx = (-P / L) * gx.wq                      # load density times weights
        self.Ny_top = gy.basis(np.array([H]))[0][0]
        self.fixed_x0 = jnp.ones(gx.n).at[0].set(0.0)
        self.M = 0
        n_f = 2 + D
        self.params = {c: [jnp.zeros((0, self._n(k))) for k in range(n_f)] for c in ("ux", "uy")}

    def _n(self, k):
        return self.gx.n if k == 0 else self.gy.n if k == 1 else self.gt.n

    # ------------------------------------------------------------------
    def loss(self, params):
        gx, gy, gt = self.gx, self.gy, self.gt
        D = self.D

        def fac(p):
            X = (p[0] * self.fixed_x0) @ gx.Nq.T
            dX = (p[0] * self.fixed_x0) @ gx.dNq.T
            Y, dY = p[1] @ gy.Nq.T, p[1] @ gy.dNq.T
            T = [q @ gt.Nq.T for q in p[2:]]
            return X, dX, Y, dY, T

        Xa, dXa, Ya, dYa, Ta = fac(params["ux"])
        Xb, dXb, Yb, dYb, Tb = fac(params["uy"])
        exx, eyy = (dXa, Ya, Ta), (Xb, dYb, Tb)
        ga, gb = (Xa, dYa, Ta), (dXb, Yb, Tb)
        wt, th = jnp.asarray(self.wt), jnp.asarray(self.th_q)
        # parameter Gram matrices with weight 1 and with weight th, per axis
        def grams(A, B):
            G1 = [(a * wt) @ b.T for a, b in zip(A[2], B[2])]
            Gth = [(a * wt * th) @ b.T for a, b in zip(A[2], B[2])]
            return G1, Gth

        def inner(A, B):
            Gy = (A[1] * gy.wq) @ B[1].T
            G1, Gth = grams(A, B)
            P1 = G1[0]
            for g in G1[1:]:
                P1 = P1 * g
            tot = 0.0
            for d in range(D):
                Gx = (A[0] * gx.wq * self.chi[d]) @ B[0].T
                # replace axis d's weight-1 Gram by its weight-th Gram
                Pd = Gth[d]
                for k in range(D):
                    if k != d:
                        Pd = Pd * G1[k]
                tot = tot + jnp.sum(Gx * Gy * Pd)
            return tot

        tr2 = inner(exx, exx) + 2 * inner(exx, eyy) + inner(eyy, eyy)
        sq = inner(exx, exx) + inner(eyy, eyy)
        g2 = inner(ga, ga) + 2 * inner(ga, gb) + inner(gb, gb)
        U = self.E0 * (0.5 * self.lam1 * tr2 + self.mu1 * (sq + 0.5 * g2))
        Ytop = params["uy"][1] @ self.Ny_top
        Tm = jnp.ones(Ytop.shape)
        for t in Tb:
            Tm = Tm * (t @ wt)
        W = jnp.sum((Xb @ self.qx) * Ytop * Tm)
        return U - W

    # ------------------------------------------------------------------
    def _als(self, rows, n_sweeps, ridge=1e-10):
        loss = self.loss
        nf = 2 + self.D

        def block_loss(b, params, c, d):
            p = {k: list(v) for k, v in params.items()}
            p[c][d] = p[c][d].at[rows].set(b)
            return loss(p)

        g_fn = jax.jit(jax.grad(block_loss), static_argnums=(2, 3))
        h_fn = jax.jit(jax.hessian(block_loss), static_argnums=(2, 3))
        params = {k: list(v) for k, v in self.params.items()}
        for _ in range(n_sweeps):
            for c in ("ux", "uy"):
                for d in range(nf):
                    b = params[c][d][rows]
                    g = np.asarray(g_fn(b, params, c, d)).ravel()
                    Hm = np.asarray(h_fn(b, params, c, d)).reshape(g.size, g.size)
                    Hm = Hm + ridge * (abs(np.trace(Hm)) / g.size + 1e-30) * np.eye(g.size)
                    step = np.linalg.lstsq(Hm, g, rcond=1e-12)[0]
                    params[c][d] = params[c][d].at[rows].set(b - jnp.asarray(step.reshape(b.shape)))
        self.params = params
        return float(loss(params))

    def _pack(self):
        keys = [(c, d) for c in ("ux", "uy") for d in range(2 + self.D)]
        shapes = [self.params[c][d].shape for c, d in keys]

        def unflat(z):
            out, k = {"ux": [], "uy": []}, 0
            for (c, d), sh in zip(keys, shapes):
                n = int(np.prod(sh))
                out[c].append(z[k:k + n].reshape(sh))
                k += n
            return out

        z = jnp.concatenate([self.params[c][d].ravel() for c, d in keys])
        return z, unflat

    def fit_newton_cg(self, n_iter=60, tol=1e-11, mu0=1e-3, cg_iter=3000):
        """Matrix-free damped Newton: (H + mu*s*I) p = -g solved by CG with
        Hessian-vector products (forward-over-reverse). Memory O(n)."""
        z, unflat = self._pack()
        f = jax.jit(lambda z: self.loss(unflat(z)))
        g_fn = jax.jit(jax.grad(f))
        hvp = jax.jit(lambda z, v: jax.jvp(jax.grad(f), (z,), (v,))[1])

        @jax.jit
        def solve(z, g, shift):
            A = lambda v: hvp(z, v) + shift * v
            return jax.scipy.sparse.linalg.cg(A, -g, maxiter=cg_iter, tol=1e-10)[0]

        rng = np.random.default_rng(0)
        v, mu = float(f(z)), mu0
        for _ in range(n_iter):
            g = g_fn(z)
            r = jnp.asarray(rng.standard_normal(z.shape))
            scale = abs(float(r @ hvp(z, r) / (r @ r))) + 1e-30
            while mu < 1e12:
                step = solve(z, g, mu * scale)
                vn = float(f(z + step))
                if np.isfinite(vn) and vn < v:
                    mu = max(mu / 3, 1e-10)
                    break
                mu *= 10
            if mu >= 1e12:
                break
            z, dv, v = z + step, v - vn, vn
            if dv < tol * abs(v):
                break
        self.params = unflat(z)
        return v

    def fit_newton(self, n_iter=60, tol=1e-11, mu0=1e-3):
        """Damped Newton (Levenberg-Marquardt) on all factors; for small models."""
        keys = [(c, d) for c in ("ux", "uy") for d in range(2 + self.D)]
        shapes = [self.params[c][d].shape for c, d in keys]

        def unflat(z):
            out, k = {"ux": [], "uy": []}, 0
            for (c, d), sh in zip(keys, shapes):
                n = int(np.prod(sh))
                out[c].append(z[k:k + n].reshape(sh))
                k += n
            return out

        z = jnp.concatenate([self.params[c][d].ravel() for c, d in keys])
        f = jax.jit(lambda z: self.loss(unflat(z)))
        g_fn, h_fn = jax.jit(jax.grad(f)), jax.jit(jax.hessian(f))
        v, mu = float(f(z)), mu0
        for _ in range(n_iter):
            g, Hm = np.asarray(g_fn(z)), np.asarray(h_fn(z))
            scale = np.mean(np.abs(np.diag(Hm))) + 1e-30
            while mu < 1e12:
                step = np.linalg.solve(Hm + mu * scale * np.eye(len(g)), -g)
                vn = float(f(z + step))
                if vn < v:
                    mu = max(mu / 3, 1e-12)
                    break
                mu *= 10
            if mu >= 1e12:
                break
            z, dv, v = z + step, v - vn, vn
            if dv < tol * abs(v):
                break
        self.params = unflat(z)
        return v

    def fit_greedy(self, n_modes, add=2, new_sweeps=8, all_sweeps=6, seed=1, log=None, newton=0, matrix_free=True):
        rng = np.random.default_rng(seed)
        nf = 2 + self.D
        while self.M < n_modes:
            k = min(add, n_modes - self.M)
            for c in self.params:
                self.params[c] = [jnp.concatenate([v, jnp.asarray(
                    rng.standard_normal((k, self._n(d))) * (0.1 if d < 2 else 0.01) + (0 if d < 2 else 1.0))])
                    for d, v in enumerate(self.params[c])]
            new = np.arange(self.M, self.M + k)
            self.M += k
            self._als(new, new_sweeps)
            v = self._als(np.arange(self.M), all_sweeps) if all_sweeps else None
            if newton:
                v = (self.fit_newton_cg if matrix_free else self.fit_newton)(newton)
            if log:
                log(self.M, v)
        return self

    def predict(self, th: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """th: (D,) -> displacements (len(ys), len(xs), 2)."""
        Nx, Ny = self.gx.basis(xs)[0], self.gy.basis(ys)[0]
        Nt = self.gt.basis(1.0 / np.asarray(th, float))[0]            # (D, nt)
        out = []
        for c in ("ux", "uy"):
            p = [np.asarray(v) for v in self.params[c]]
            X = (p[0] * np.asarray(self.fixed_x0)) @ Nx.T
            Y = p[1] @ Ny.T
            s = np.ones(self.M)
            for d in range(self.D):
                s = s * (p[2 + d] @ Nt[d])
            out.append(np.einsum("m,mx,my->yx", s, X, Y))
        return np.stack(out, -1)

    def n_trainable(self):
        return 2 * self.M * (self.gx.n + self.gy.n + self.D * self.gt.n)
