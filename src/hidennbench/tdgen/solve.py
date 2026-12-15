"""Solvers for separated (CP) surrogates and the full-order reference.

* :func:`fit_greedy` - progressive enrichment: new modes are fitted alone by
  alternating least squares (each 1D block is an exact quadratic solve), then
  all modes are refined together by damped Newton (Levenberg-Marquardt with
  the exact Hessian). In tests ALS alone stalls far from the optimum when there
  are several parameters; the global Newton step is what makes the CP fit
  converge.
* :func:`full_order_solve` - the same discrete space without separation at a
  fixed parameter value (tensor-product Q1 on the mapped grid). This is the
  reference the surrogate must reproduce; the difference measures only the
  separation (rank) and parameter-interpolation error.
"""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np

from hidennbench.tdgen.forms import G_INDEX, SeparableProblem, energy

jax.config.update("jax_enable_x64", True)


def _keys(prob):
    return [(c, a) for c in range(2) for a in range(prob.n_axes)]


def _flatten(params, keys):
    return jnp.concatenate([params[c][a].ravel() for c, a in keys])


def _unflattener(params, keys):
    shapes = [params[c][a].shape for c, a in keys]

    def unflat(z):
        out = [[None] * len(params[0]) for _ in range(2)]
        k = 0
        for (c, a), sh in zip(keys, shapes):
            n = int(np.prod(sh))
            out[c][a] = z[k:k + n].reshape(sh)
            k += n
        return out

    return unflat


def newton(prob: SeparableProblem, params, n_iter=60, tol=1e-11, mu0=1e-3, loss=energy):
    keys = _keys(prob)
    unflat = _unflattener(params, keys)
    z = _flatten(params, keys)
    f = jax.jit(lambda z: loss(prob, unflat(z)))
    g_fn, h_fn = jax.jit(jax.grad(f)), jax.jit(jax.hessian(f))
    v, mu = float(f(z)), mu0
    for _ in range(n_iter):
        g, Hm = np.asarray(g_fn(z)), np.asarray(h_fn(z))
        scale = np.mean(np.abs(np.diag(Hm))) + 1e-30
        while mu < 1e12:
            try:
                step = np.linalg.solve(Hm + mu * scale * np.eye(len(g)), -g)
            except np.linalg.LinAlgError:
                mu *= 10
                continue
            vn = float(f(z + step))
            if np.isfinite(vn) and vn < v:
                mu = max(mu / 3, 1e-12)
                break
            mu *= 10
        if mu >= 1e12:
            break
        z, dv, v = z + step, v - vn, vn
        if dv < tol * abs(v):
            break
    return unflat(z), v


def als_rows(prob: SeparableProblem, params, rows, n_sweeps=8, ridge=1e-10, loss=energy):
    def block_loss(b, params, c, a):
        p = [list(x) for x in params]
        p[c][a] = p[c][a].at[rows].set(b)
        return loss(prob, p)

    g_fn = jax.jit(jax.grad(block_loss), static_argnums=(2, 3))
    h_fn = jax.jit(jax.hessian(block_loss), static_argnums=(2, 3))
    params = [list(x) for x in params]
    for _ in range(n_sweeps):
        for c, a in _keys(prob):
            b = params[c][a][rows]
            g = np.asarray(g_fn(b, params, c, a)).ravel()
            Hm = np.asarray(h_fn(b, params, c, a)).reshape(g.size, g.size)
            Hm = Hm + ridge * (abs(np.trace(Hm)) / g.size + 1e-30) * np.eye(g.size)
            step = np.linalg.lstsq(Hm, g, rcond=1e-12)[0]
            params[c][a] = params[c][a].at[rows].set(b - jnp.asarray(step.reshape(b.shape)))
    return params


def fit_greedy(prob: SeparableProblem, n_modes: int, add: int = 2, newton_iter: int = 60,
               seed: int = 1, loss=energy, log=None, als_sweeps: int = 8):
    """Returns the CP parameters. ``log(M, value, seconds, params)`` is called
    after each enrichment step."""
    rng = np.random.default_rng(seed)
    params = [[jnp.zeros((0, g.n)) for g in prob.grids] for _ in range(2)]
    M, t0 = 0, time.perf_counter()
    while M < n_modes:
        k = min(add, n_modes - M)
        for c in range(2):
            for a, g in enumerate(prob.grids):
                init = rng.standard_normal((k, g.n)) * (0.1 if a < 2 else 0.01) + (0.0 if a < 2 else 1.0)
                params[c][a] = jnp.concatenate([params[c][a], jnp.asarray(init)])
        rows = np.arange(M, M + k)
        M += k
        if als_sweeps:
            params = als_rows(prob, params, rows, n_sweeps=als_sweeps, loss=loss)
        params, v = newton(prob, params, newton_iter, loss=loss)
        if log:
            log(M, v, time.perf_counter() - t0, params)
    return params


from functools import partial


@partial(jax.jit, static_argnums=(0, 1, 7, 8))
def _assemble(nx, ny, Nx, Ny, dNx, dNy, wq, pairs, comps, A_arr, L_arr):
    def g_of(U, i):
        c, k = G_INDEX[i]
        Bx = dNx if k == 0 else Nx
        By = dNy if k == 1 else Ny
        return Bx @ U[c] @ By.T

    def pi(z):
        U = z.reshape(2, nx, ny)
        val = 0.0
        for (i, j), a in zip(pairs, A_arr):
            s = jnp.sum(g_of(U, i) * a * g_of(U, j) * wq)
            val = val + (s if i == j else 2.0 * s)
        W = 0.0
        for comp, (Nxl, wx, Nyl, wy) in zip(comps, L_arr):
            W = W + jnp.sum(jnp.diag((wx @ Nxl) @ U[comp] @ (wy @ Nyl).T))
        return 0.5 * val - W

    z0 = jnp.zeros(2 * nx * ny)
    return jax.hessian(pi)(z0), -jax.grad(pi)(z0)


def full_order_solve(gxi, geta, A: dict, loads: list, fixed=None) -> np.ndarray:
    """Q1 tensor-product solve on the mapped grid at one parameter value.

    A[(i, j)]: (nq_xi, nq_eta) coefficient arrays (i <= j). loads: list of
    (comp, N_xi, w_xi, N_eta, w_eta) with weights of shape (R, np).
    fixed[c] = (mask_xi, mask_eta) node masks (1 = free) or None.
    Returns displacements (n_eta, n_xi, 2).
    """
    nx, ny = gxi.n, geta.n
    Nq = [jnp.asarray(gxi.Nq), jnp.asarray(geta.Nq)]
    dNq = [jnp.asarray(gxi.dNq), jnp.asarray(geta.dNq)]
    wq = jnp.asarray(np.outer(gxi.wq, geta.wq))

    pairs = sorted(A)
    A_arr = [jnp.asarray(A[k]) for k in pairs]
    L_arr = [tuple(jnp.asarray(x) for x in ld[1:]) for ld in loads]
    comps = [ld[0] for ld in loads]
    K, f = _assemble(nx, ny, Nq[0], Nq[1], dNq[0], dNq[1], wq, tuple(pairs), tuple(comps), A_arr, L_arr)
    K, f = np.asarray(K), np.asarray(f)
    free = np.ones(2 * nx * ny, bool)
    if fixed is not None:
        for c in range(2):
            if fixed[c] is not None:
                mask = np.outer(fixed[c][0], fixed[c][1]).ravel() > 0.5
                free[c * nx * ny:(c + 1) * nx * ny] &= mask
    u = np.zeros(2 * nx * ny)
    u[free] = np.linalg.solve(K[np.ix_(free, free)], f[free])
    return u.reshape(2, nx, ny).transpose(2, 1, 0)
