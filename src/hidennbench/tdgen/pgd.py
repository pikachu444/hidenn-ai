"""Space-parameter tensor decomposition (PGD form) on unstructured meshes.

Problem class
-------------
Linear systems K(g, theta) u = f(g, theta) whose operator and load are sums of
terms that are *separable in the affine parameters* and *tabulated in the
geometric parameters*:

    K = sum_t  K_t[g]  prod_{p in affine} a_tp(theta_p)
    f = sum_l  f_l[g]  prod_{p in affine} b_lp(theta_p)

g is a point of the tensor grid of geometric parameters (shape parameters
realised by mesh morphing, so K_t[g] keeps the reference sparsity pattern),
theta are material/load parameters on which the matrices depend affinely
(Young's moduli, expansion coefficients, temperature change, ...).
Every parameter is discretised on Gauss-Legendre nodes, which serve both as
quadrature for the parameter-space Galerkin integral and as Lagrange
interpolation nodes for evaluating off-grid parameter values.

Approximation
-------------
    u(x, mu) ~= sum_m  U_m(x)  prod_p  F_mp(mu_p)      (mu = all parameters)

which is the space-parameter TD/PGD form of Ammar-Chinesta and of
HiDeNN-TD / TAPS (Guo et al. 2025, arXiv 2503.13933) with the spatial
factor kept as a full finite-element field instead of a further split in
x, y, z, so arbitrary 3D meshes are allowed.

Solver
------
Energy minimisation  min  int_mu ( 1/2 u.K u - f.u ) dmu  over the separated
form, by greedy enrichment. Each new mode is found by the alternating
fixed point: one sparse spatial solve (PCG preconditioned by a
factorisation of the nominal operator) and, because the parameter integral
is a weighted sum over grid points, closed-form pointwise updates of each
parameter factor. After each enrichment all parameter factors are
re-optimised with the spatial modes fixed (block coordinate descent, an
M x M solve per grid point); this replaces the full Newton update used in
the small structured case (tdgen.solve), which is not affordable with
full 3D spatial modes.

Cost note: tabulating K_t[g] needs one assembly per point of the geometric
grid, which grows exponentially with the number of *geometric* parameters.
Affine parameters cost nothing extra. Non-affine dependence on many shape
parameters would need an empirical interpolation (EIM/DEIM) of the
operator, which is not implemented here.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla


# --------------------------------------------------------------------------- grids
@dataclass
class ParamDim:
    name: str
    lo: float
    hi: float
    n: int = 5
    geometric: bool = False

    def __post_init__(self) -> None:
        x, w = np.polynomial.legendre.leggauss(self.n)
        self.nodes = 0.5 * (self.lo + self.hi) + 0.5 * (self.hi - self.lo) * x
        self.weights = 0.5 * w                   # sums to 1 (mean over the range)
        self._xi = x

    def lagrange(self, values: np.ndarray) -> np.ndarray:
        """Lagrange basis on the Gauss nodes evaluated at values: (len(values), n)."""
        xi = (2 * np.asarray(values, float) - self.lo - self.hi) / (self.hi - self.lo)
        X = self._xi
        L = np.ones((len(xi), self.n))
        for j in range(self.n):
            for k in range(self.n):
                if k != j:
                    L[:, j] *= (xi - X[k]) / (X[j] - X[k])
        return L


# ------------------------------------------------------------------ tabulated terms
class TabulatedTerm:
    """Matrices K[g] on one sparsity pattern for every point g of the geometric grid.

    Data are stored as an (n_g, nnz) array so that sum_g c_g K[g] is one
    matrix-vector product on the data."""

    def __init__(self, mats: list[sp.spmatrix], dtype=np.float64):
        # structural union of the patterns (|.| so that no entry cancels)
        S = abs(mats[0].tocsr())
        for M in mats[1:]:
            S = S + abs(M.tocsr())
        S = S.tocsr()
        S.sort_indices()
        self.indptr, self.indices, self.shape = S.indptr, S.indices, S.shape
        rows = np.repeat(np.arange(S.shape[0]), np.diff(S.indptr))
        key = rows.astype(np.int64) * S.shape[1] + S.indices
        self.data = np.zeros((len(mats), S.nnz), dtype=dtype)
        for g, M in enumerate(mats):
            M = M.tocoo()
            k = M.row.astype(np.int64) * S.shape[1] + M.col
            pos = np.searchsorted(key, k)
            assert np.array_equal(key[np.minimum(pos, len(key) - 1)], k), "entry outside the pattern"
            np.add.at(self.data[g], pos, M.data)

    @classmethod
    def streamed(cls, pattern: sp.spmatrix, mats, n_g: int, dtype=np.float32) -> "TabulatedTerm":
        """Build from a structural pattern and a generator of matrices, keeping
        only one assembled matrix in memory at a time (large 3D models)."""
        self = cls.__new__(cls)
        S = abs(pattern.tocsr()).tocsr()
        S.sort_indices()
        self.indptr, self.indices, self.shape = S.indptr, S.indices, S.shape
        rows = np.repeat(np.arange(S.shape[0]), np.diff(S.indptr))
        key = rows.astype(np.int64) * S.shape[1] + S.indices
        self.data = np.zeros((n_g, S.nnz), dtype=dtype)
        for g, M in enumerate(mats):
            M = M.tocoo()
            k = M.row.astype(np.int64) * S.shape[1] + M.col
            pos = np.searchsorted(key, k)
            assert np.array_equal(key[np.minimum(pos, len(key) - 1)], k), "entry outside the pattern"
            np.add.at(self.data[g], pos, M.data)
        return self

    def combine(self, c: np.ndarray) -> sp.csr_matrix:
        return sp.csr_matrix((np.asarray(c, self.data.dtype) @ self.data, self.indices, self.indptr),
                             shape=self.shape).astype(np.float64)

    def matrix(self, g: int) -> sp.csr_matrix:
        return sp.csr_matrix((self.data[g].astype(np.float64), self.indices, self.indptr), shape=self.shape)

    def apply_all(self, v: np.ndarray) -> np.ndarray:
        """K[g] v for every g: (n_g, n). v may be (n,) or (n_g, n)."""
        out = np.empty((self.data.shape[0], self.shape[0]))
        for g in range(self.data.shape[0]):
            out[g] = self.matrix(g) @ (v if v.ndim == 1 else v[g])
        return out


@dataclass
class SeparatedFamily:
    """K(g, theta) and f(g, theta) as described in the module docstring.

    dims: geometric dims first, then affine dims.
    K_terms[t]: TabulatedTerm over the flattened geometric grid (free dofs only).
    a[t]: list over affine dims of value arrays on that dim's nodes.
    f_terms[l]: (n_g, n_free) load vectors; b[l]: like a.
    """
    dims: list[ParamDim]
    K_terms: list[TabulatedTerm]
    a: list[list[np.ndarray]]
    f_terms: list[np.ndarray]
    b: list[list[np.ndarray]]

    def __post_init__(self) -> None:
        self.geo = [d for d in self.dims if d.geometric]
        self.aff = [d for d in self.dims if not d.geometric]
        assert self.dims[:len(self.geo)] == self.geo, "geometric dims must come first"
        self.Dg = len(self.geo)
        self.gshape = tuple(d.n for d in self.geo)
        self.n_g = int(np.prod(self.gshape)) if self.gshape else 1
        self.A = np.stack([np.stack(at) for at in self.a]) if self.aff else np.zeros((len(self.a), 0, 0))
        self.B = np.stack([np.stack(bl) for bl in self.b]) if self.aff else np.zeros((len(self.b), 0, 0))
        self.n = self.K_terms[0].shape[0]


# ------------------------------------------------------------------------- solver
@dataclass
class PGDResult:
    U: np.ndarray                       # (M, n_free)
    F: list[np.ndarray]                 # per dim: (M, n_p)
    history: list[dict] = field(default_factory=list)
    Q: np.ndarray | None = None         # (T, n_g, M, M) u_j . K_t[g] u_k
    Fv: np.ndarray | None = None        # (Lt, n_g, M) f_l[g] . u_k

    reason: str = "max_modes"
    timing: dict = field(default_factory=dict)
    pcg_log: list = field(default_factory=list)

    def evaluate(self, family: SeparatedFamily, mu: np.ndarray) -> np.ndarray:
        """u at parameter points mu (n_s, n_dims) -> (n_s, n_free)."""
        mu = np.atleast_2d(mu)
        coef = np.ones((mu.shape[0], self.U.shape[0]))
        for p, d in enumerate(family.dims):
            coef *= d.lagrange(mu[:, p]) @ self.F[p].T
        return coef @ self.U

    def evaluate_galerkin(self, family: SeparatedFamily, mu: np.ndarray) -> np.ndarray:
        """Reduced Galerkin solve in the span of the spatial modes at each mu.

        The reduced operators sum_t a_t(theta) U^T K_t[g] U are exact in the
        affine parameters; in the geometric parameters the reduced matrices
        are Lagrange-interpolated between the Gauss nodes. Data-free like the
        separated evaluation, but uses the modes as a reduced basis."""
        mu = np.atleast_2d(mu)
        fam = family
        out = np.empty((mu.shape[0], self.U.shape[1]))
        for s_, m in enumerate(mu):
            lg = np.ones(1)
            for p, d in enumerate(fam.geo):
                lg = np.kron(lg, d.lagrange(m[p:p + 1])[0])          # (n_g,)
            la = [d.lagrange(m[fam.Dg + q:fam.Dg + q + 1])[0] for q, d in enumerate(fam.aff)]
            ca = np.array([np.prod([la[q] @ fam.A[t, q] for q in range(len(fam.aff))]) for t in range(fam.A.shape[0])])
            cb = np.array([np.prod([la[q] @ fam.B[l, q] for q in range(len(fam.aff))]) for l in range(fam.B.shape[0])])
            Kr = np.einsum("t,g,tgjk->jk", ca, lg, self.Q)
            fr = np.einsum("l,g,lgk->k", cb, lg, self.Fv)
            try:
                c = np.linalg.solve(Kr, fr)
            except np.linalg.LinAlgError:
                # Linearly dependent modes: any solution gives the same field, take the shortest.
                c = np.linalg.lstsq(Kr, fr, rcond=1e-13)[0]
            out[s_] = c @ self.U
        return out


class PGDSolver:
    def __init__(self, fam: SeparatedFamily, precond, verbose: bool = False):
        """precond: a matrix to factorise (nominal operator) or an existing
        LinearOperator approximating its inverse (to share one factorisation)."""
        self.fam = fam
        t0 = time.perf_counter()
        if isinstance(precond, sla.LinearOperator):
            self.M_inv = precond
        else:
            lu = sla.splu(precond.tocsc(), permc_spec="COLAMD")
            self.M_inv = sla.LinearOperator(precond.shape, matvec=lu.solve)
        self.t_factor = time.perf_counter() - t0
        self.verbose = verbose
        self.n_spatial_solves = 0
        self.n_cg = 0
        self.pcg_log = []

    # -------------------------------------------------------------- contractions
    def _geo_factor(self, L, R, skip=None):
        """prod over geometric dims q != skip of w_q L_jq R_kq, shape (*gshape, ML, MR)."""
        fam = self.fam
        ML, MR = L[0].shape[0] if L else 1, R[0].shape[0] if R else 1
        out = np.ones((1,) * fam.Dg + (ML, MR))
        for q, d in enumerate(fam.geo):
            if q == skip:
                continue
            v = d.weights[:, None, None] * L[q].T[:, :, None] * R[q].T[:, None, :]   # (n_q, ML, MR)
            shape = [1] * fam.Dg + [ML, MR]
            shape[q] = d.n
            out = out * v.reshape(shape)
        return out

    def _aff_factor(self, coef, L, R, skip=None):
        """prod over affine dims q != skip of sum_i w a_tq L_jq R_kq, shape (T, ML, MR)."""
        fam = self.fam
        T = coef.shape[0]
        ML, MR = L[0].shape[0], R[0].shape[0]
        out = np.ones((T, ML, MR))
        for qa, d in enumerate(fam.aff):
            q = fam.Dg + qa
            if q == skip:
                continue
            out *= np.einsum("ti,ji,ki,i->tjk", coef[:, qa], L[q], R[q], d.weights)
        return out

    def marg(self, Z, coef, L, R, p=None):
        """Parameter integral of a (term, geo-grid, ML, MR) tensor Z against the
        separated factors L, R, either in total (p None -> (ML, MR)) or as the
        marginal on dim p without dim p's own factors and weight (-> (n_p, ML, MR))."""
        fam = self.fam
        Dg = fam.Dg
        G = self._geo_factor(L, R, skip=p if p is not None and p < Dg else None)
        A = self._aff_factor(coef, L, R, skip=p if p is not None and p >= Dg else None)
        X = Z * G[None]                                      # (T, *g, ML, MR)
        geo_axes = tuple(range(1, 1 + Dg))
        if p is None:
            return np.einsum("tjk,tjk->jk", X.sum(axis=geo_axes), A)
        if p < Dg:
            keep = 1 + p
            Xs = X.sum(axis=tuple(a for a in geo_axes if a != keep))   # (T, n_p, ML, MR)
            return np.einsum("tijk,tjk->ijk", Xs, A)
        Xs = X.sum(axis=geo_axes)                                       # (T, ML, MR)
        return np.einsum("tjk,ti->ijk", Xs * A, coef[:, p - Dg])

    def spatial_coef(self, coef, L, R):
        """Coefficient c_{t,g} (T, n_g) of K_t[g] in the spatial operator for the
        pair (L, R) with ML = MR = 1, or the cross coefficients (T, n_g, ML, MR)."""
        G = self._geo_factor(L, R)
        A = self._aff_factor(coef, L, R)
        C = G[None] * A.reshape((A.shape[0],) + (1,) * self.fam.Dg + A.shape[1:])
        return C.reshape(C.shape[0], self.fam.n_g, *C.shape[-2:])

    # ---------------------------------------------------------- spatial helpers
    def _KU_all(self, u):
        """K_t[g] u for all t, g: (T, n_g, n)."""
        return np.stack([Kt.apply_all(u) for Kt in self.fam.K_terms])

    def _pcg(self, A, b, x0=None, rtol=1e-8):
        iterations = 0

        def iteration(_):
            nonlocal iterations
            iterations += 1

        if not np.isfinite(b).all():
            raise FloatingPointError("nonfinite RHS")
        solution, info = sla.cg(
            A, b, x0=x0, rtol=rtol, atol=0.0, M=self.M_inv, maxiter=500, callback=iteration
        )
        self.n_spatial_solves += 1
        self.n_cg += iterations
        residual = float(np.linalg.norm(b - A @ solution))
        reference = float(np.linalg.norm(b))
        relative = residual / reference if reference else residual
        self.pcg_log.append(
            dict(info=int(info), iterations=iterations, residual=residual, relative=relative)
        )
        if (
            info != 0
            or not np.isfinite(solution).all()
            or not np.isfinite(relative)
            or residual > rtol * reference
        ):
            raise ArithmeticError(
                f"PCG failed info={info}, relative residual={relative}, tolerance={rtol}"
            )
        return solution

    def solve(
        self,
        max_modes: int = 20,
        fp_iters: int = 10,
        fp_tol: float = 1e-4,
        update_sweeps: int = 3,
        tol: float = 1e-5,
        callback=None,
    ) -> PGDResult:
        if min(max_modes, fp_iters) < 1:
            raise ValueError("positive mode and fixed point budget required")
        started = time.perf_counter()
        callback_s = 0.0
        fam = self.fam
        T, Lt = len(fam.K_terms), len(fam.f_terms)
        P = len(fam.dims)
        Fl = np.stack(fam.f_terms)  # (Lt, n_g, n)
        ones = [np.ones((1, d.n)) for d in fam.dims]
        U = np.zeros((0, fam.n))
        F = [np.zeros((0, d.n)) for d in fam.dims]
        Q = np.zeros((T, fam.n_g, 0, 0))  # u_j^T K_t[g] u_k
        Fv = np.zeros((Lt, fam.n_g, 0))  # f_l[g] . u_k
        res = PGDResult(U, F)
        res.pcg_log = self.pcg_log

        def finish(reason):
            res.reason = reason
            res.timing.update(
                iterations_s=time.perf_counter() - started - callback_s, callbacks_s=callback_s
            )
            return res

        # load norm for the stopping criterion: energy of the first mode
        e_first = None
        for m in range(max_modes):
            phi = [np.ones((1, d.n)) for d in fam.dims]
            u = None
            for it in range(fp_iters):
                previous = [values.copy() for values in phi]
                # ---- spatial problem
                c = self.spatial_coef(fam.A, phi, phi)[..., 0, 0]  # (T, n_g)
                Amat = sum(Kt.combine(c[t]) for t, Kt in enumerate(fam.K_terms))
                d = self.spatial_coef(fam.B, phi, ones)[..., 0, 0]  # (Lt, n_g)
                rhs = np.einsum("lg,lgn->n", d, Fl)
                if len(U):
                    e = self.spatial_coef(fam.A, phi, F)[..., 0, :]  # (T, n_g, M)
                    for t, Kt in enumerate(fam.K_terms):
                        V = e[t] @ U  # (n_g, n)
                        rhs -= Kt.apply_all(V).sum(0)
                u_new = self._pcg(Amat, rhs, x0=None if u is None else u * np.linalg.norm(u))
                nrm = np.linalg.norm(u_new)
                if not np.isfinite(nrm):
                    raise FloatingPointError("nonfinite spatial solution")
                if nrm == 0:
                    # Exit before committing u, including on the second or later fixed point sweep.
                    return finish("zero_spatial_mode")
                u_new = u_new / nrm
                # ---- parameter factors (pointwise closed form)
                KU = self._KU_all(u_new)  # (T, n_g, n)
                q = np.einsum("tgn,n->tg", KU, u_new).reshape(T, *fam.gshape, 1, 1)
                r = (
                    np.einsum("tgn,kn->tgk", KU, U).reshape(T, *fam.gshape, 1, len(U))
                    if len(U)
                    else None
                )
                fl = np.einsum("lgn,n->lg", Fl, u_new).reshape(Lt, *fam.gshape, 1, 1)
                for p in range(P):
                    alpha = self.marg(q, fam.A, phi, phi, p)[:, 0, 0]
                    beta = self.marg(fl, fam.B, phi, ones, p)[:, 0, 0]
                    if r is not None:
                        cross = self.marg(r, fam.A, phi, F, p)[:, 0, :]  # (n_p, M)
                        beta = beta - np.einsum("ik,ki->i", cross, F[p])
                    if not np.isfinite(alpha).all() or not np.isfinite(beta).all() or (alpha <= 0).any():
                        raise ArithmeticError("invalid parameter update")
                    phi[p] = (beta / alpha)[None, :]
                    if not np.isfinite(phi[p]).all():
                        raise FloatingPointError("nonfinite factor")
                    if not np.any(phi[p]):
                        return finish("zero_parameter_mode")
                changes = [
                    float(np.linalg.norm(x - y) / max(np.linalg.norm(y), 1.0e-30))
                    for x, y in zip(phi, previous)
                ]
                change = 1.0 if u is None else min(np.linalg.norm(u_new - u), np.linalg.norm(u_new + u))
                u = u_new
                if change < fp_tol:
                    break
            # ---- append mode, extend reduced tensors
            KU = self._KU_all(u)
            qn = np.einsum("tgn,kn->tgk", KU, np.vstack([U, u[None]]))  # (T, n_g, M+1)
            M1 = len(U) + 1
            Qn = np.zeros((T, fam.n_g, M1, M1))
            Qn[:, :, :-1, :-1] = Q
            Qn[:, :, -1, :] = qn
            Qn[:, :, :, -1] = qn
            Q = Qn
            Fv = np.concatenate([Fv, np.einsum("lgn,n->lg", Fl, u)[..., None]], axis=2)
            U = np.vstack([U, u[None]])
            F = [np.vstack([F[p], phi[p]]) for p in range(P)]
            # ---- update all parameter factors with spatial modes fixed
            Qg = Q.reshape(T, *fam.gshape, M1, M1)
            Fg = Fv.reshape(Lt, *fam.gshape, M1, 1)
            for _ in range(update_sweeps):
                for p in range(P):
                    Am = self.marg(Qg, fam.A, F, F, p)  # (n_p, M, M)
                    bm = self.marg(Fg, fam.B, F, ones, p)[..., 0]  # (n_p, M)
                    reg = 1e-12 * np.trace(Am, axis1=1, axis2=2)[:, None, None] * np.eye(M1)
                    F[p] = np.linalg.solve(Am + reg, bm[..., None])[..., 0].T
            energy = 0.5 * self.marg(Qg, fam.A, F, F).sum() - self.marg(Fg, fam.B, F, ones).sum()
            mode_size = np.sqrt(
                abs(self.marg(Qg[..., -1:, -1:], fam.A, [f[-1:] for f in F], [f[-1:] for f in F]).sum())
            )
            if not np.isfinite(energy) or not np.isfinite(mode_size):
                raise ArithmeticError("invalid mode energy")
            if mode_size == 0:
                return finish("zero_mode_energy")
            if e_first is None:
                e_first = mode_size
            h = dict(
                mode=M1,
                energy=float(energy),
                rel_mode=float(mode_size / e_first),
                fp_iters=it + 1,
                time=time.perf_counter() - started - callback_s,
                stop="spatial_tolerance" if change < fp_tol else "fp_limit",
                spatial_change=float(change),
                factor_changes=changes,
                mode_size=float(mode_size),
                spatial_solves=self.n_spatial_solves,
                cg_iters=self.n_cg,
            )
            res.history.append(h)
            res.U, res.F, res.Q, res.Fv = U, F, Q, Fv
            if self.verbose:
                print(
                    f"  mode {M1:2d}  energy {energy:.6e}  |mode|/|first| {h['rel_mode']:.2e}"
                    f"  fp {it + 1}  t {h['time']:.0f}s  cg {self.n_cg}",
                    flush=True,
                )
            if callback is not None:
                before = time.perf_counter()
                callback(res)
                callback_s += time.perf_counter() - before
            if h["rel_mode"] < tol:
                return finish("relative_mode")
        return finish("max_modes")


def fit_offline(product, dims, nominal, *, observer=None, **options):
    """T6. All steps required to construct the PGD model count once. Validation is timed separately."""
    begin = time.perf_counter()
    stiffness, _ = product.assemble(nominal)
    assembled = time.perf_counter()
    lu = sla.splu(stiffness.tocsc(), permc_spec="COLAMD")
    inverse = sla.LinearOperator(stiffness.shape, matvec=lu.solve)
    factored = time.perf_counter()
    family = product.family(dims)
    built = time.perf_counter()
    solver = PGDSolver(family, inverse)
    prepared = time.perf_counter()
    setup = dict(
        assembly_s=assembled - begin,
        lu_s=factored - assembled,
        tabulation_s=built - factored,
        setup_s=prepared - built,
    )

    def report(result):
        result.history[-1]["offline_s"] = sum(setup.values()) + result.history[-1]["time"]
        if observer is not None:
            observer(result, family)

    result = solver.solve(callback=report, **options)
    result.timing.update(setup, offline_s=sum(setup.values()) + result.timing["iterations_s"])
    return result, family
