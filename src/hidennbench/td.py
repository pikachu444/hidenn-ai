"""Space-parameter tensor decomposition solver (INN / C-HiDeNN-TD / TAPS style).

This is the part of the HiDeNN family behind the claim "no pre-training, no
data". The unknown is a function of space *and* of the design parameters,

    u_c(x, y, th1, th2) = sum_m X_m^c(x) Y_m^c(y) T1_m^c(th1) T2_m^c(th2),   c = x, y

where every factor is a 1D interpolation (here 1D linear finite elements,
i.e. an INN with s = 1, p = 1) with trainable nodal values. The "training"
loss is the total potential energy integrated over the parameter space,

    L = int_Theta [ 1/2 int_Omega eps : C(th) : eps dOmega - int_Gamma t(th) . u dGamma ] dTheta,

which is the Galerkin weak form of elasticity extended to the parameter
dimensions (Guo et al., TAPS, 2025; Park et al., INN, Nat. Commun. 2025).
No simulation data enters the loss. Once minimised, evaluating u for any
parameter value is a few small dot products.

Because every factor is one-dimensional, all integrals separate into products
of 1D integrals: the cost grows linearly with the number of dimensions
instead of exponentially. Dirichlet conditions are imposed by fixing nodal
values of the 1D factors (Kronecker property), here u = 0 at x = 0.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import optax

jax.config.update("jax_enable_x64", True)


@dataclass
class Grid1D:
    """1D linear FE space with Gauss quadrature, nodes ``x``."""

    x: np.ndarray
    n_gauss: int = 3

    def __post_init__(self):
        g, w = np.polynomial.legendre.leggauss(self.n_gauss)
        a, b = self.x[:-1], self.x[1:]
        h = b - a
        self.xq = (0.5 * (a[:, None] + b[:, None]) + 0.5 * h[:, None] * g[None, :]).ravel()
        self.wq = (0.5 * h[:, None] * w[None, :]).ravel()
        self.Nq, self.dNq = self.basis(self.xq)

    @property
    def n(self) -> int:
        return len(self.x)

    def basis(self, pts: np.ndarray):
        """Dense (n_pts, n_nodes) values and derivatives of hat functions."""
        pts = np.asarray(pts, dtype=float)
        k = np.clip(np.searchsorted(self.x, pts, side="right") - 1, 0, self.n - 2)
        a, b = self.x[k], self.x[k + 1]
        t = (pts - a) / (b - a)
        N = np.zeros((len(pts), self.n))
        dN = np.zeros((len(pts), self.n))
        r = np.arange(len(pts))
        N[r, k], N[r, k + 1] = 1 - t, t
        dN[r, k], dN[r, k + 1] = -1 / (b - a), 1 / (b - a)
        return N, dN


class ParametricCantileverTD:
    """Bi-material cantilever with a moving load, solved in space x parameters.

    Domain [0, L] x [0, H], clamped at x = 0. Young's modulus E0 in the lower
    half and th1 * E0 in the upper half (th1 = stiffness ratio). A Gaussian
    pressure of total force P and width w acts on the top face, centred at
    x = th2. Plane stress, unit thickness.
    """

    def __init__(self, L, H, E0, nu, P, width, gx: Grid1D, gy: Grid1D, g1: Grid1D, g2: Grid1D,
                 n_modes: int = 20, seed: int = 0):
        self.L, self.H, self.E0, self.nu, self.P, self.width = L, H, E0, nu, P, width
        self.g = [gx, gy, g1, g2]
        self.M = n_modes
        # plane-stress Lame constants per unit E
        self.lam1 = nu / (1 - nu ** 2)
        self.mu1 = 1 / (2 * (1 + nu))
        top = (gy.xq > H / 2).astype(float)
        # E(y, th1) = E0 * [1 * 1 + top(y) * (th1 - 1)]  -> two separable terms
        self.mat_terms = [(np.ones_like(gy.xq), np.ones_like(g1.xq)), (top, g1.xq - 1.0)]
        # load: q(x, th2) = -P * gauss(x - th2), integrated over x and th2 (2D, not separable)
        q = np.exp(-0.5 * ((gx.xq[:, None] - g2.xq[None, :]) / width) ** 2) / (width * np.sqrt(2 * np.pi))
        self.Q = -P * q * gx.wq[:, None] * g2.wq[None, :]          # (nqx, nq2)
        self.Ny_top = gy.basis(np.array([H]))[0][0]                 # (ny,)
        self.vol = (g1.x[-1] - g1.x[0]) * (g2.x[-1] - g2.x[0])
        rng = np.random.default_rng(seed)
        self.params = {c: [jnp.asarray(0.1 * rng.standard_normal((n_modes, g.n))) for g in self.g]
                       for c in ("ux", "uy")}
        self.fixed_x0 = jnp.ones(gx.n).at[0].set(0.0)                # clamp: X_m(0) = 0

    # ------------------------------------------------------------------
    def _factors(self, p):
        gx, gy, g1, g2 = self.g
        X = (p[0] * self.fixed_x0) @ gx.Nq.T
        dX = (p[0] * self.fixed_x0) @ gx.dNq.T
        Y, dY = p[1] @ gy.Nq.T, p[1] @ gy.dNq.T
        T1, T2 = p[2] @ g1.Nq.T, p[3] @ g2.Nq.T
        return X, dX, Y, dY, T1, T2

    def loss(self, params):
        """Parameter-averaged total potential energy (the 'training loss')."""
        gx, gy, g1, g2 = self.g
        Xa, dXa, Ya, dYa, T1a, T2a = self._factors(params["ux"])
        Xb, dXb, Yb, dYb, T1b, T2b = self._factors(params["uy"])
        # strain components as lists of separable sums: (x-factor, y-factor) pairs,
        # parameter factors (T1, T2) belong to the displacement component
        exx = (dXa, Ya, T1a, T2a)
        eyy = (Xb, dYb, T1b, T2b)
        gxy_a = (Xa, dYa, T1a, T2a)    # du_x/dy
        gxy_b = (dXb, Yb, T1b, T2b)    # du_y/dx

        def inner(A, B, cy, c1):
            """sum_{m,n} int A_m B_n E-term over x, y, th1, th2 (all separable)."""
            Gx = (A[0] * gx.wq) @ B[0].T
            Gy = (A[1] * gy.wq * cy) @ B[1].T
            G1 = (A[2] * g1.wq * c1) @ B[2].T
            G2 = (A[3] * g2.wq) @ B[3].T
            return jnp.sum(Gx * Gy * G1 * G2)

        U = 0.0
        for cy, c1 in self.mat_terms:
            I = lambda A, B: inner(A, B, cy, c1)
            tr2 = I(exx, exx) + 2 * I(exx, eyy) + I(eyy, eyy)
            sq = I(exx, exx) + I(eyy, eyy)
            g2_ = I(gxy_a, gxy_a) + 2 * I(gxy_a, gxy_b) + I(gxy_b, gxy_b)
            U = U + self.E0 * (0.5 * self.lam1 * tr2 + self.mu1 * (sq + 0.5 * g2_))
        # external work: int int q(x,th2) u_y(x,H,th) dx dth
        Ytop = params["uy"][1] @ self.Ny_top                           # (M,)
        W = jnp.sum(jnp.einsum("mx,xt,mt->m", Xb, self.Q, T2b) * Ytop * jnp.sum(T1b * g1.wq, axis=1))
        return (U - W) / self.vol

    # ------------------------------------------------------------------
    def fit(self, n_iter: int = 3000, log_every: int = 200, tol: float = 1e-10):
        """Minimise the energy with L-BFGS. Returns the loss history."""
        opt = optax.lbfgs()
        loss = jax.jit(self.loss)
        vg = jax.jit(optax.value_and_grad_from_state(self.loss))
        state = opt.init(self.params)

        @jax.jit
        def step(params, state):
            value, grad = vg(params, state=state)
            upd, state = opt.update(grad, state, params, value=value, grad=grad, value_fn=self.loss)
            return optax.apply_updates(params, upd), state, value

        hist, prev = [], None
        params = self.params
        for k in range(n_iter):
            params, state, v = step(params, state)
            v = float(v)
            if k % log_every == 0:
                hist.append((k, v))
            if prev is not None and abs(prev - v) < tol * abs(v):
                hist.append((k, v))
                break
            prev = v
        self.params = params
        return hist

    def fit_als(self, n_sweeps: int = 100, tol: float = 1e-9, ridge: float = 1e-10):
        """Alternating least squares: the loss is quadratic in each 1D factor
        when the others are frozen, so each block update is one exact Newton
        step (a small linear solve). This is the 'subspace iteration' used in
        TAPS and is far more robust than plain gradient descent for CP forms.
        """
        blocks = [(c, d) for c in ("ux", "uy") for d in range(4)]
        loss = self.loss

        def block_loss(b, params, c, d):
            p = {k: list(v) for k, v in params.items()}
            p[c][d] = b
            return loss(p)

        g_fn = jax.jit(jax.grad(block_loss), static_argnums=(2, 3))
        h_fn = jax.jit(jax.hessian(block_loss), static_argnums=(2, 3))
        params = {k: list(v) for k, v in self.params.items()}
        hist, prev = [], None
        for sweep in range(n_sweeps):
            for c, d in blocks:
                b = params[c][d]
                g = np.asarray(g_fn(b, params, c, d)).ravel()
                H = np.asarray(h_fn(b, params, c, d)).reshape(g.size, g.size)
                H = H + ridge * (np.trace(H) / g.size + 1e-30) * np.eye(g.size)
                step = np.linalg.lstsq(H, g, rcond=1e-12)[0]
                params[c][d] = b - jnp.asarray(step.reshape(b.shape))
                # balance the CP scaling: normalise spatial/param factors, keep norm in T2
            v = float(loss(params))
            hist.append((sweep, v))
            if prev is not None and abs(prev - v) < tol * abs(v):
                break
            prev = v
        self.params = params
        return hist

    def _flat(self):
        leaves = [self.params[c][d] for c in ("ux", "uy") for d in range(4)]
        shapes = [l.shape for l in leaves]
        return jnp.concatenate([l.ravel() for l in leaves]), shapes

    def _unflat(self, z, shapes):
        out, k, i = {"ux": [], "uy": []}, 0, 0
        for c in ("ux", "uy"):
            for d in range(4):
                n = int(np.prod(shapes[i]))
                out[c].append(z[k:k + n].reshape(shapes[i]))
                k += n
                i += 1
        return out

    def fit_newton(self, n_iter: int = 200, tol: float = 1e-11, mu0: float = 1e-3):
        """Damped (Levenberg-Marquardt style) Newton on all factors at once.

        The full Hessian is affordable here (a few thousand unknowns). Damping
        handles the non-convexity of the CP product; steps that do not lower
        the energy are rejected and the damping is increased.
        """
        z, shapes = self._flat()
        f = jax.jit(lambda z: self.loss(self._unflat(z, shapes)))
        g_fn = jax.jit(jax.grad(f))
        h_fn = jax.jit(jax.hessian(f))
        v = float(f(z))
        mu, hist = mu0, [(0, v)]
        for k in range(1, n_iter + 1):
            g = np.asarray(g_fn(z))
            H = np.asarray(h_fn(z))
            scale = np.mean(np.abs(np.diag(H))) + 1e-30
            while True:
                try:
                    step = np.linalg.solve(H + mu * scale * np.eye(len(g)), -g)
                except np.linalg.LinAlgError:
                    mu *= 10
                    continue
                vn = float(f(z + step))
                if vn < v:
                    mu = max(mu / 3, 1e-12)
                    break
                mu *= 10
                if mu > 1e12:
                    break
            if mu > 1e12:
                break
            z = z + step
            dv, v = v - vn, vn
            hist.append((k, v))
            if dv < tol * abs(v):
                break
        self.params = self._unflat(z, shapes)
        return hist

    def _als_rows(self, rows: np.ndarray, n_sweeps: int = 8, ridge: float = 1e-10):
        """ALS updating only the given mode rows (other modes frozen).

        Each block update solves the exact quadratic sub-problem, so starting
        from random factors it moves away from the zero saddle point of the
        CP product, unlike gradient or Newton steps started near zero.
        """
        loss = self.loss

        def block_loss(b, params, c, d):
            p = {k: list(v) for k, v in params.items()}
            p[c][d] = p[c][d].at[rows].set(b)
            return loss(p)

        g_fn = jax.jit(jax.grad(block_loss), static_argnums=(2, 3))
        h_fn = jax.jit(jax.hessian(block_loss), static_argnums=(2, 3))
        params = {k: list(v) for k, v in self.params.items()}
        for _ in range(n_sweeps):
            for c in ("ux", "uy"):
                for d in range(4):
                    b = params[c][d][rows]
                    g = np.asarray(g_fn(b, params, c, d)).ravel()
                    H = np.asarray(h_fn(b, params, c, d)).reshape(g.size, g.size)
                    H = H + ridge * (abs(np.trace(H)) / g.size + 1e-30) * np.eye(g.size)
                    step = np.linalg.lstsq(H, g, rcond=1e-12)[0]
                    params[c][d] = params[c][d].at[rows].set(b - jnp.asarray(step.reshape(b.shape)))
        self.params = params

    def fit_greedy(self, n_modes: int, add: int = 2, newton_iter: int = 60, seed: int = 1, log=None):
        """Progressive enrichment (as in PGD / TAPS).

        New modes start from random spatial factors and parameter factors near
        one, are first fitted alone by ALS against the current residual, and
        then all modes are refined together by damped Newton.
        """
        rng = np.random.default_rng(seed)
        self.params = {c: [jnp.zeros((0, g.n)) for g in self.g] for c in ("ux", "uy")}
        self.M = 0
        hist = []
        while self.M < n_modes:
            k = min(add, n_modes - self.M)
            for c in self.params:
                new = []
                for d, (v, g) in enumerate(zip(self.params[c], self.g)):
                    init = rng.standard_normal((k, g.n)) * (0.1 if d < 2 else 0.01) + (0 if d < 2 else 1.0)
                    new.append(jnp.concatenate([v, jnp.asarray(init)]))
                self.params[c] = new
            rows = np.arange(self.M, self.M + k)
            self.M += k
            self._als_rows(rows)
            h = self.fit_newton(newton_iter)
            hist.append((self.M, h[-1][1], len(h)))
            if log:
                log(self.M, h[-1][1], len(h))
        return hist

    def predict(self, th1: float, th2: float, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """Displacements on the tensor grid xs x ys -> (len(ys), len(xs), 2)."""
        gx, gy, g1, g2 = self.g
        Nx, Ny = gx.basis(xs)[0], gy.basis(ys)[0]
        N1, N2 = g1.basis(np.array([th1]))[0][0], g2.basis(np.array([th2]))[0][0]
        out = []
        for c in ("ux", "uy"):
            p = [np.asarray(v) for v in self.params[c]]
            X = (p[0] * np.asarray(self.fixed_x0)) @ Nx.T
            Y = p[1] @ Ny.T
            s = (p[2] @ N1) * (p[3] @ N2)
            out.append(np.einsum("m,mx,my->yx", s, X, Y))
        return np.stack(out, -1)

    def n_trainable(self) -> int:
        return 2 * self.M * sum(g.n for g in self.g)
