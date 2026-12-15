"""Explicit central-difference dynamics for one or several parts with contact.

Same scheme as LS-DYNA / OpenRadioss explicit: lumped mass, half-step
velocities, critical time step from the highest eigenfrequency. The 2026
C-HiDeNN nonlinear paper (Liu Y. et al., Eng. Comput.) also uses central
differences, so the comparison is like-for-like.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse.linalg as spla

from ..materials import LinearElastic
from ..mechanics import Discretization

jax.config.update("jax_enable_x64", True)


@dataclass
class Part:
    disc: Discretization
    fixed: list = field(default_factory=list)     # list of (node ids, component)
    v0: tuple = (0.0, 0.0)                        # initial velocity
    name: str = "part"


@dataclass
class ExplicitResult:
    times: np.ndarray
    u: np.ndarray                 # (frames, n_total, 2)
    ep: list                      # per part (frames, n_qp) equivalent plastic strain or None
    energies: np.ndarray          # (frames, 3) kinetic, internal(+plastic), contact work proxy
    reactions: np.ndarray         # (frames, n_contacts, 2)
    dt: float
    n_steps: int
    wall_time: float
    offsets: list


def critical_dt(disc: Discretization, mass: np.ndarray) -> float:
    """2 / omega_max with omega_max^2 = lambda_max(M^-1 K) at the undeformed state."""
    mat = disc.mat
    lin = mat if getattr(mat, "hyperelastic", False) else LinearElastic(mat.E, mat.nu, rho=mat.rho)
    d2 = Discretization.__new__(Discretization)
    d2.__dict__.update(disc.__dict__)
    d2.mat = lin
    d2._d2psi = jax.jit(jax.vmap(jax.hessian(lin.psi)))
    K = d2.linear_stiffness()
    Minv = np.repeat(1.0 / mass, 2)
    op = spla.LinearOperator(K.shape, matvec=lambda x: Minv * (K @ x))
    lam = spla.eigs(op, k=1, which="LM", return_eigenvectors=False, tol=1e-4, maxiter=5000)
    return float(2.0 / np.sqrt(np.abs(lam[0])))


class ExplicitSolver:
    def __init__(self, parts: list[Part], contacts: list = (), damping: float = 0.0,
                 body_force=None, traction=None):
        """``traction``: optional function (t) -> (n_total,2) external nodal force."""
        self.parts = parts
        self.contacts = list(contacts)
        self.damping = damping
        self.traction = traction
        self.offsets = np.cumsum([0] + [p.disc.interp.n_nodes for p in parts])
        self.n = int(self.offsets[-1])
        self.mass = np.concatenate([p.disc.lumped_mass() for p in parts])
        self.X = np.concatenate([p.disc.interp.nodes for p in parts])
        fix = np.ones((self.n, 2))
        for p, o in zip(parts, self.offsets):
            for nodes, c in p.fixed:
                fix[np.asarray(nodes) + o, c] = 0.0
        self.free = jnp.asarray(fix)
        self.dt_crit = min(critical_dt(p.disc, p.disc.lumped_mass()) for p in parts)

    def penalty(self, global_nodes: np.ndarray, factor: float = 0.1) -> np.ndarray:
        """Mass-scaled penalty k_i = factor * m_i * omega_max^2 (cf. LS-DYNA SOFT=1).

        Keeps the contact springs below the element frequencies so the stable
        time step is not reduced; contact is then 'soft' and penetration is a
        small fraction of the element size at moderate speeds.
        """
        return factor * self.mass[np.asarray(global_nodes)] * (2.0 / self.dt_crit) ** 2

    def _internal(self):
        fns = []
        for p, o0, o1 in zip(self.parts, self.offsets[:-1], self.offsets[1:]):
            d = p.disc
            if getattr(d.mat, "hyperelastic", False):
                g = jax.grad(d._energy_impl)
                fns.append(("hyper", g, int(o0), int(o1), d))
            else:
                upd = jax.vmap(d.mat.update)
                fns.append(("j2", upd, int(o0), int(o1), d))
        return fns

    def run(self, t_end: float, n_frames: int = 50, cfl: float = 0.8, dt: float | None = None) -> ExplicitResult:
        dt = cfl * self.dt_crit if dt is None else dt
        n_steps = int(np.ceil(t_end / dt))
        per = max(n_steps // n_frames, 1)
        n_frames = n_steps // per
        fns = self._internal()
        m = jnp.asarray(self.mass)
        X = jnp.asarray(self.X)
        free = self.free
        contacts = self.contacts
        damping = self.damping
        traction = self.traction

        # state: u, v, t, per-part (Fold, be, ep) for J2
        def init_state():
            u = jnp.zeros((self.n, 2))
            v = jnp.concatenate([jnp.tile(jnp.asarray(p.v0, dtype=float), (p.disc.interp.n_nodes, 1)) for p in self.parts])
            hist = []
            for kind, _, _, _, d in fns:
                nq = d.qd.n_pts
                if kind == "j2":
                    be, ep = d.mat.init_state(nq)
                    hist.append((jnp.tile(jnp.eye(2), (nq, 1, 1)), be, ep, jnp.zeros(()), jnp.zeros((nq, 2, 2))))
                else:
                    hist.append(())
            return (u, v * free, jnp.zeros(()), tuple(hist), jnp.zeros(()))

        def forces(u, v, t, hist):
            f = jnp.zeros((self.n, 2))
            new_hist, e_int = [], 0.0
            for (kind, fn, o0, o1, d), h in zip(fns, hist):
                up = u[o0:o1]
                if kind == "hyper":
                    f = f.at[o0:o1].add(-fn(up))
                    e_int = e_int + d._energy_impl(up)
                    new_hist.append(())
                else:
                    Fold, be, ep, wp, Pold = h
                    F = d.deformation_gradient(up)
                    P, be_n, ep_n, tau = fn(F, Fold, be, ep)
                    f = f.at[o0:o1].add(-d.force_from_stress(P))
                    # internal work increment (elastic + plastic), trapezoidal P : dF
                    wp = wp + jnp.sum(d._w * jnp.sum(0.5 * (P + Pold) * (F - Fold), axis=(1, 2)))
                    e_int = e_int + wp
                    new_hist.append((F, be_n, ep_n, wp, P))
            reac = []
            x = X + u
            for c in contacts:
                fc, r = c.force(x, v, m, t)
                f = f + fc
                reac.append(r)
            if traction is not None:
                f = f + traction(t)
            f = f - damping * m[:, None] * v
            return f, tuple(new_hist), jnp.stack(reac) if reac else jnp.zeros((0, 2)), e_int

        def step(state, _):
            u, v, t, hist, _r = state
            f, hist_n, reac, e_int = forces(u, v, t, hist)
            v = (v + dt * f / m[:, None]) * free
            u = u + dt * v
            return (u, v, t + dt, hist_n, _r), (reac, e_int)

        @jax.jit
        def frame(state):
            state, (reac, e_int) = jax.lax.scan(step, state, None, length=per)
            return state, reac[-1], e_int[-1]

        state = init_state()
        t0 = time.perf_counter()
        U, EP, EN, R, T = [np.zeros((self.n, 2))], [], [], [], [0.0]
        for k in range(n_frames):
            state, reac, e_int = frame(state)
            u, v = np.asarray(state[0]), np.asarray(state[1])
            U.append(u)
            T.append(float(state[2]))
            ek = 0.5 * float(np.sum(self.mass[:, None] * v ** 2))
            EN.append((ek, float(e_int)))
            R.append(np.asarray(reac))
            EP.append([np.asarray(h[2]) if len(h) else None for h in state[3]])
        wall = time.perf_counter() - t0
        return ExplicitResult(np.array(T), np.array(U), EP, np.array(EN), np.array(R), dt,
                              n_frames * per, wall, list(self.offsets))
