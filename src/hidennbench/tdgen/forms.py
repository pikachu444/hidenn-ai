"""Separated (CP) fields and separable variational forms.

This module is the general engine behind the data-free space-parameter
surrogates (HiDeNN-TD / INN-TD / TAPS family) for 2D linear elasticity on a
mapped tensor-product reference domain.

Notation
--------
Axes: 0 = xi, 1 = eta (reference square [0,1]^2), 2.. = design parameters.
Each axis carries a :class:`~hidennbench.td.Grid1D` (1D hat functions with
Gauss quadrature). A displacement component is a CP sum

    u_c(xi, eta, th) = sum_m  prod_a  F^c_{a,m}(z_a),

and the reference gradient is g = (u1,xi, u1,eta, u2,xi, u2,eta).

The energy is

    Pi = 1/2 sum_ij  int g_i A_ij(xi, eta, th) g_j  dxi deta dmu(th)  -  l(u),

where A_ij = J^{-1} C J^{-T} det J (mapped elasticity) is supplied in
separated form: a batch of R terms, each a product of 1D weights per axis.
Every integral is then a product of 1D integrals, so one evaluation costs
O(R M^2 sum_a nq_a): linear, not exponential, in the number of axes.

Geometry enters only through A (and the load), which is how a shape
parameter is handled without remeshing: the reference grid is fixed and the
mapping x(xi, eta; th) changes. A non-affine mapping makes A non-separable;
:func:`compress_coefficient` builds a truncated separated approximation.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from hidennbench.td import Grid1D

jax.config.update("jax_enable_x64", True)

# g index -> (component, axis that is differentiated)
G_INDEX = [(0, 0), (0, 1), (1, 0), (1, 1)]


@dataclass
class TermBatch:
    """R separable terms: weights[a] has shape (R, nq_a) at axis-a quadrature
    points (already multiplied by quadrature weights and, for parameter axes,
    by the parameter measure)."""

    weights: list

    @property
    def R(self) -> int:
        return int(self.weights[0].shape[0])


@dataclass
class LoadBatch:
    """Linear form on component ``comp``: R separable terms. For each axis a
    basis matrix N[a] (np_a, n_a) at the evaluation points (quadrature points
    for volume integrals, a single point for an edge) and weights (R, np_a)."""

    comp: int
    N: list
    weights: list


@dataclass
class SeparableProblem:
    """Everything the TD solver needs. ``bilinear[(i, j)]`` is the TermBatch
    of A_ij (i <= j; symmetry handled by the solver). ``fixed[c][a]`` is a
    0/1 mask over axis-a nodes for homogeneous Dirichlet conditions of
    component c (only spatial axes are used)."""

    grids: list
    bilinear: dict
    loads: list
    fixed: list = field(default_factory=list)

    @property
    def n_axes(self) -> int:
        return len(self.grids)


def init_params(prob: SeparableProblem, M: int, rng: np.random.Generator):
    out = []
    for c in range(2):
        f = []
        for a, g in enumerate(prob.grids):
            if a < 2:
                f.append(jnp.asarray(0.1 * rng.standard_normal((M, g.n))))
            else:
                f.append(jnp.asarray(1.0 + 0.01 * rng.standard_normal((M, g.n))))
        out.append(f)
    return out


def _masked(prob, params):
    if not prob.fixed:
        return params
    return [[p * jnp.asarray(prob.fixed[c][a]) if a < 2 else p for a, p in enumerate(params[c])]
            for c in range(2)]


def energy(prob: SeparableProblem, params) -> jnp.ndarray:
    """Parameter-averaged total potential energy of a CP displacement."""
    params = _masked(prob, params)
    nax = prob.n_axes
    # factor values at quadrature points, and derivatives for spatial axes
    val = [[params[c][a] @ jnp.asarray(prob.grids[a].Nq.T) for a in range(nax)] for c in range(2)]
    der = [[params[c][a] @ jnp.asarray(prob.grids[a].dNq.T) for a in range(2)] for c in range(2)]

    def gfac(i):
        c, k = G_INDEX[i]
        return [der[c][a] if a == k else val[c][a] for a in range(nax)]

    U = 0.0
    for (i, j), tb in prob.bilinear.items():
        A, B = gfac(i), gfac(j)
        prod = None
        for a in range(nax):
            G = jnp.einsum("mq,nq,rq->rmn", A[a], B[a], jnp.asarray(tb.weights[a]))
            prod = G if prod is None else prod * G
        s = jnp.sum(prod)
        U = U + (s if i == j else 2.0 * s)
    W = 0.0
    for lb in prob.loads:
        prod = None
        for a in range(nax):
            p = params[lb.comp][a]
            if a < 2 and prob.fixed:
                p = p * jnp.asarray(prob.fixed[lb.comp][a])
            v = p @ jnp.asarray(lb.N[a].T)                       # (M, np)
            G = jnp.asarray(lb.weights[a]) @ v.T                 # (R, M)
            prod = G if prod is None else prod * G
        W = W + jnp.sum(prod)
    return 0.5 * U - W


def evaluate(prob: SeparableProblem, params, xi, eta, theta) -> np.ndarray:
    """Displacements (len(eta), len(xi), 2) at one parameter point."""
    params = _masked(prob, params)
    Nx, Ny = prob.grids[0].basis(np.asarray(xi))[0], prob.grids[1].basis(np.asarray(eta))[0]
    out = []
    for c in range(2):
        p = [np.asarray(v) for v in params[c]]
        s = np.ones(p[0].shape[0])
        for d, t in enumerate(theta):
            s = s * (p[2 + d] @ prob.grids[2 + d].basis(np.array([t]))[0][0])
        out.append(np.einsum("m,mx,my->yx", s, p[0] @ Nx.T, p[1] @ Ny.T))
    return np.stack(out, -1)


def compress_coefficient(values: np.ndarray, wq: list, tol: float = 1e-8, max_rank: int = 200) -> list:
    """Separated approximation of a coefficient sampled on the tensor grid of
    quadrature points, ``values`` of shape (nq_0, nq_1, ..., nq_k).

    Sequential truncated SVD (tensor-train, then expanded to CP terms):
    returns a list of per-axis weight arrays (R, nq_a) with the quadrature
    weights wq[a] folded in. ``tol`` is the relative Frobenius truncation per
    unfolding. Used for non-affine geometry (shape) parameters.
    """
    shape = values.shape
    cores = []
    rest = values.reshape(1, -1)
    r_prev = 1
    for a in range(len(shape) - 1):
        mat = rest.reshape(r_prev * shape[a], -1)
        U, S, Vt = np.linalg.svd(mat, full_matrices=False)
        keep = S > tol * S[0]
        r = int(min(max_rank, max(1, keep.sum())))
        cores.append(U[:, :r].reshape(r_prev, shape[a], r))
        rest = S[:r, None] * Vt[:r]
        r_prev = r
    cores.append(rest.reshape(r_prev, shape[-1], 1))
    # expand the TT into CP terms: one term per multi-index of TT ranks
    terms = [(np.ones(1), [])]
    for a, core in enumerate(cores):
        new = []
        for (coef_idx, facs) in terms:
            i = int(coef_idx[0]) if a > 0 else 0
            for r in range(core.shape[2]):
                new.append((np.array([r]), facs + [core[i, :, r]]))
        terms = new
    W = [np.stack([f[a] for _, f in terms]) * np.asarray(wq[a])[None, :] for a in range(len(shape))]
    return W
