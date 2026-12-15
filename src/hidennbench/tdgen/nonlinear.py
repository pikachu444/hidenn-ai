"""Data-free parametric surrogate for a NONLINEAR (hyperelastic) problem.

For a nonlinear strain energy W(F) the integrand is no longer a polynomial
in the separated factors, so the space-parameter integral does not split
into products of 1D integrals. The energy must be integrated on the full
tensor grid of quadrature points (xi, eta, th_1, ..., th_D): the cost of one
loss evaluation grows like prod_a nq_a, i.e. exponentially in the number of
parameters. This is the structural reason why the cost advantage of the TD
surrogate shrinks for nonlinear problems (unless further approximations such
as empirical interpolation of the nonlinear term are added).

Problem: cantilever [0, L] x [0, H] clamped at x = 0, compressible
neo-Hookean, plane strain, uniform follower-free (dead) pressure q on the top
face. Parameters: th_1 = load factor (q = th_1 q0), th_2 = stiffness factor
(mu = th_2 mu0, lambda = th_2 lambda0).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from hidennbench.td import Grid1D

jax.config.update("jax_enable_x64", True)


def neo_hookean(F11, F12, F21, F22, mu, lam):
    """Plane-strain compressible neo-Hookean energy density."""
    J = F11 * F22 - F12 * F21
    I1 = F11 ** 2 + F12 ** 2 + F21 ** 2 + F22 ** 2 + 1.0
    lnJ = jnp.log(J)
    return 0.5 * mu * (I1 - 3.0) - mu * lnJ + 0.5 * lam * lnJ ** 2


class HyperelasticCantileverTD:
    def __init__(self, L=10.0, H=1.0, E=1000.0, nu=0.3, q0=0.1, n_xi=24, n_eta=4,
                 load_range=(0.2, 1.0), stiff_range=(0.5, 2.0), n_par=7):
        self.L, self.H, self.q0 = L, H, q0
        self.mu0 = E / (2 * (1 + nu))
        self.lam0 = E * nu / ((1 + nu) * (1 - 2 * nu))
        self.gxi = Grid1D(np.linspace(0, 1, n_xi + 1))
        self.geta = Grid1D(np.linspace(0, 1, n_eta + 1))
        self.g1 = Grid1D(np.linspace(*load_range, n_par))
        self.g2 = Grid1D(np.linspace(*stiff_range, n_par))
        self.grids = [self.gxi, self.geta, self.g1, self.g2]
        self.ranges = [load_range, stiff_range]
        self.mask_xi = jnp.ones(self.gxi.n).at[0].set(0.0)
        self.Ne1 = self.geta.basis(np.array([1.0]))[0][0]
        self.n_axes = 4

    # ---------------- CP surrogate
    def energy(self, params):
        gx, ge, g1, g2 = self.grids
        th1, th2 = jnp.asarray(g1.xq), jnp.asarray(g2.xq)
        m1 = jnp.asarray(g1.wq / (self.ranges[0][1] - self.ranges[0][0]))
        m2 = jnp.asarray(g2.wq / (self.ranges[1][1] - self.ranges[1][0]))

        def field(p, dxi=False, deta=False):
            X = (p[0] * self.mask_xi) @ jnp.asarray((gx.dNq if dxi else gx.Nq).T)
            Y = p[1] @ jnp.asarray((ge.dNq if deta else ge.Nq).T)
            T1 = p[2] @ jnp.asarray(g1.Nq.T)
            T2 = p[3] @ jnp.asarray(g2.Nq.T)
            return jnp.einsum("mi,mj,mk,ml->ijkl", X, Y, T1, T2)

        ux, uy = params
        # physical gradients: x = L xi, y = H eta
        F11 = 1.0 + field(ux, dxi=True) / self.L
        F12 = field(ux, deta=True) / self.H
        F21 = field(uy, dxi=True) / self.L
        F22 = 1.0 + field(uy, deta=True) / self.H
        mu = self.mu0 * th2[None, None, None, :]
        lam = self.lam0 * th2[None, None, None, :]
        Wd = neo_hookean(F11, F12, F21, F22, mu, lam)
        w = (jnp.asarray(gx.wq)[:, None, None, None] * jnp.asarray(ge.wq)[None, :, None, None]
             * m1[None, None, :, None] * m2[None, None, None, :]) * self.L * self.H
        U = jnp.sum(Wd * w)
        # external work: -q0 th1 * int u_y(x, H) dx
        Xt = (uy[0] * self.mask_xi) @ jnp.asarray(gx.Nq.T)
        Wext = jnp.sum((Xt @ jnp.asarray(gx.wq)) * self.L * (uy[1] @ jnp.asarray(self.Ne1))
                       * ((uy[2] @ jnp.asarray(g1.Nq.T)) @ (-self.q0 * th1 * m1))
                       * ((uy[3] @ jnp.asarray(g2.Nq.T)) @ m2))
        return U - Wext

    def evaluate(self, params, th):
        out = []
        for p in params:
            p = [np.asarray(v) for v in p]
            X = (p[0] * np.asarray(self.mask_xi)) @ self.gxi.basis(self.gxi.x)[0].T
            Y = p[1] @ self.geta.basis(self.geta.x)[0].T
            s = (p[2] @ self.g1.basis(np.array([th[0]]))[0][0]) * (p[3] @ self.g2.basis(np.array([th[1]]))[0][0])
            out.append(np.einsum("m,mx,my->yx", s, X, Y))
        return np.stack(out, -1)

    # ---------------- full-order reference (same Q1 space, Newton + load steps)
    def full_order(self, th, n_steps=5):
        gx, ge = self.gxi, self.geta
        nx, ny = gx.n, ge.n
        mu, lam = self.mu0 * th[1], self.lam0 * th[1]
        w = jnp.asarray(np.outer(gx.wq, ge.wq)) * self.L * self.H
        Nx, dNx, Ny, dNy = (jnp.asarray(a) for a in (gx.Nq, gx.dNq, ge.Nq, ge.dNq))
        mask = np.ones((2, nx, ny))
        mask[:, 0, :] = 0.0
        free = mask.ravel() > 0.5
        top = jnp.asarray(gx.Nq.T @ gx.wq) * self.L          # (nx,) consistent load at eta = 1

        def pi(z, qf):
            U = z.reshape(2, nx, ny)
            F11 = 1 + dNx @ U[0] @ Ny.T / self.L
            F12 = Nx @ U[0] @ dNy.T / self.H
            F21 = dNx @ U[1] @ Ny.T / self.L
            F22 = 1 + Nx @ U[1] @ dNy.T / self.H
            return jnp.sum(neo_hookean(F11, F12, F21, F22, mu, lam) * w) + qf * jnp.sum(top * U[1, :, -1])

        g_fn, h_fn = jax.jit(jax.grad(pi)), jax.jit(jax.hessian(pi))
        z = jnp.zeros(2 * nx * ny)
        for k in range(1, n_steps + 1):
            qf = self.q0 * th[0] * k / n_steps
            for _ in range(30):
                g = np.asarray(g_fn(z, qf))[free]
                K = np.asarray(h_fn(z, qf))[np.ix_(free, free)]
                d = np.linalg.solve(K, -g)
                step = np.zeros(2 * nx * ny)
                step[free] = d
                a = 1.0
                while not np.isfinite(float(pi(z + a * step, qf))) and a > 1e-4:
                    a *= 0.5
                z = z + a * jnp.asarray(step)
                if np.linalg.norm(d) < 1e-10 * (1 + float(jnp.linalg.norm(z))):
                    break
        return np.asarray(z).reshape(2, nx, ny).transpose(2, 1, 0)
