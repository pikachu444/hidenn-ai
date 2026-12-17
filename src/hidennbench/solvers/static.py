"""Static solvers: linear (one solve) and nonlinear (Newton with load steps).

In the HiDeNN papers the "training" of a data-free solver is the minimisation
of the total potential energy (or of a Galerkin-weighted residual) with respect
to the nodal values. For a hyperelastic body the stationary point of

    Pi(u) = sum_q w_q psi(F_q(u)) - f_ext . u

is exactly the discrete equilibrium, so Newton's method on grad Pi = 0 is the
fastest "optimizer" for this loss. We use Newton for both FEM and C-HiDeNN so
the comparison isolates the interpolation, and provide a gradient-based
optimiser (Adam / L-BFGS) separately to show what "training" means.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ..mechanics import Dirichlet, Discretization


@dataclass
class StaticResult:
    u: np.ndarray
    wall_time: float
    n_iter: int = 1
    history: list = field(default_factory=list)
    converged: bool = True


def _partition(n_dof: int, fixed: np.ndarray):
    free = np.ones(n_dof, dtype=bool)
    free[fixed] = False
    return np.where(free)[0]


def solve_linear(disc: Discretization, bc: Dirichlet, f_ext: np.ndarray,
                 nitsche: list | None = None, *, stiffness: sp.csr_matrix | None = None) -> StaticResult:
    """Solve with optional weak constraints (edges, comp, g_fn).

    Pass the unmodified stiffness of this discretization to reuse an assembly.
    Boundary conditions and Nitsche terms are applied here.
    """
    t0 = time.perf_counter()
    K = disc.linear_stiffness() if stiffness is None else stiffness
    f_ext = np.array(f_ext, dtype=float)
    for edges, comp, g_fn in (nitsche or []):
        KN, fN = disc.nitsche(edges, comp, g_fn)
        K = K + KN
        f_ext = f_ext + fN
    fixed, vals = bc.dofs_values(dim=disc.dim)
    free = _partition(disc.n_dof, fixed)
    u = np.zeros(disc.n_dof)
    u[fixed] = vals
    rhs = f_ext.ravel()[free] - K[free][:, fixed] @ vals
    u[free] = spla.spsolve(K[free][:, free].tocsc(), rhs)
    return StaticResult(u.reshape(-1, disc.dim), time.perf_counter() - t0)


def solve_newton(disc: Discretization, bc: Dirichlet, f_ext: np.ndarray, n_steps: int = 10,
                 tol: float = 1e-8, max_iter: int = 25, u0: np.ndarray | None = None,
                 callback=None) -> StaticResult:
    """Incremental Newton: loads and prescribed displacements scaled by k/n_steps."""
    t0 = time.perf_counter()
    nn = disc.interp.n_nodes
    d = disc.dim
    u = np.zeros((nn, d)) if u0 is None else u0.copy()
    fixed, vals = bc.dofs_values(dim=d)
    free = _partition(disc.n_dof, fixed)
    hist, it_total, ok = [], 0, True
    for k in range(1, n_steps + 1):
        lam = k / n_steps
        uf = u.ravel()
        uf[fixed] = vals * lam
        u = uf.reshape(nn, d)
        fe = f_ext.ravel() * lam
        r0 = None
        for it in range(max_iter):
            r = disc.internal_force(u).ravel() - fe
            rn = np.linalg.norm(r[free])
            r0 = rn if r0 is None else r0
            if rn <= tol * max(r0, np.linalg.norm(fe[free]), 1e-30):
                break
            K = disc.tangent(u)
            du = spla.spsolve(K[free][:, free].tocsc(), -r[free])
            # simple backtracking to keep J > 0
            alpha = 1.0
            for _ in range(20):
                trial = u.ravel().copy()
                trial[free] += alpha * du
                F = np.asarray(disc.deformation_gradient(trial.reshape(nn, d)))
                if np.all(np.linalg.det(F) > 0) and np.isfinite(disc.energy(trial.reshape(nn, d))):
                    break
                alpha *= 0.5
            u = trial.reshape(nn, d)
            it_total += 1
        else:
            ok = False
        hist.append((lam, it + 1, rn))
        if callback is not None:
            callback(k, u)
        if not ok:
            break
    return StaticResult(u, time.perf_counter() - t0, it_total, hist, ok)
