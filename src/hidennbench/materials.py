"""Constitutive models, written per material point, for 2D and 3D.

Hyperelastic models expose a strain-energy density ``psi(F)``. F is 3x3 in 3D;
a 2x2 F means the in-plane block of a plane-strain state (F33 = 1), or plane
stress for :class:`LinearElastic` with ``plane="stress"``; stresses and tangents come from automatic
differentiation, which is exactly how the HiDeNN papers obtain them.
The J2 model is a return-mapping model with history variables.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


def lame(E: float, nu: float) -> tuple[float, float]:
    return E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))


@dataclass(frozen=True)
class LinearElastic:
    """Small-strain isotropic elasticity. ``plane`` is "strain" or "stress"."""

    E: float
    nu: float
    plane: str = "strain"
    rho: float = 1.0
    hyperelastic = True

    def psi(self, F):
        lam, mu = lame(self.E, self.nu)
        d = F.shape[0]
        if d == 2 and self.plane == "stress":
            lam = 2 * lam * mu / (lam + 2 * mu)
        eps = 0.5 * (F + F.T) - jnp.eye(d)
        return 0.5 * lam * jnp.trace(eps) ** 2 + mu * jnp.sum(eps * eps)

    def wave_speed(self) -> float:
        lam, mu = lame(self.E, self.nu)
        return float(((lam + 2 * mu) / self.rho) ** 0.5)


@dataclass(frozen=True)
class NeoHookean:
    """Compressible neo-Hookean (3D, or plane strain with F33 = 1 for 2x2 F)."""

    E: float
    nu: float
    rho: float = 1.0
    hyperelastic = True

    def psi(self, F):
        lam, mu = lame(self.E, self.nu)
        J = jnp.linalg.det(F)
        I1 = jnp.sum(F * F) + (1.0 if F.shape[0] == 2 else 0.0)
        lnJ = jnp.log(J)
        return 0.5 * mu * (I1 - 3.0) - mu * lnJ + 0.5 * lam * lnJ ** 2

    def wave_speed(self) -> float:
        lam, mu = lame(self.E, self.nu)
        return float(((lam + 2 * mu) / self.rho) ** 0.5)


@dataclass(frozen=True)
class NeoHookeanUncoupled:
    """Neo-Hookean in the uncoupled form of CalculiX/Abaqus *HYPERELASTIC, NEO HOOKE:
    W = C10 (J^(-2/3) I1 - 3) + (J - 1)^2 / D1, with C10 = mu/2 and D1 = 2/K
    (3D, or plane strain with F33 = 1 for a 2x2 F). Used where CalculiX is the
    reference so that every method solves the same constitutive model."""

    E: float
    nu: float
    rho: float = 1.0
    hyperelastic = True

    def constants(self):
        mu = self.E / (2 * (1 + self.nu))
        K = self.E / (3 * (1 - 2 * self.nu))
        return mu / 2, 2 / K

    def psi(self, F):
        C10, D1 = self.constants()
        J = jnp.linalg.det(F)
        I1 = jnp.sum(F * F) + (1.0 if F.shape[0] == 2 else 0.0)
        return C10 * (J ** (-2.0 / 3.0) * I1 - 3.0) + (J - 1.0) ** 2 / D1

    def wave_speed(self) -> float:
        lam, mu = lame(self.E, self.nu)
        return float(((lam + 2 * mu) / self.rho) ** 0.5)


@dataclass(frozen=True)
class J2Plasticity:
    """Finite-strain J2 plasticity with linear isotropic hardening.

    Multiplicative split F = Fe Fp, Hencky (logarithmic) elastic strain,
    radial return in principal logarithmic strain space (Simo 1992), plane
    strain via a 3x3 F with F33 = 1. History per material point: the elastic
    left Cauchy-Green tensor ``be`` (3x3) and the equivalent plastic strain.
    Returns the first Piola-Kirchhoff stress (2x2 in-plane block).
    This is the same family of model as LS-DYNA *MAT_024 / OpenCourant LAW36
    with a bilinear curve, which is what the crash references use.
    """

    E: float
    nu: float
    sigma_y: float
    H: float
    rho: float = 1.0
    hyperelastic = False

    def wave_speed(self) -> float:
        lam, mu = lame(self.E, self.nu)
        return float(((lam + 2 * mu) / self.rho) ** 0.5)

    def init_state(self, n: int):
        be = jnp.tile(jnp.eye(3), (n, 1, 1))
        return be, jnp.zeros(n)

    def update(self, F2, F2_old, be_old, ep_old):
        """One step for one point. Returns P (d x d), be_new, ep_new, tau."""
        d = F2.shape[0]
        lam, mu = lame(self.E, self.nu)
        K = lam + 2 * mu / 3
        F = jnp.eye(3).at[:d, :d].set(F2)
        Fo = jnp.eye(3).at[:d, :d].set(F2_old)
        f = F @ jnp.linalg.inv(Fo)                       # relative deformation gradient
        be_tr = f @ be_old @ f.T
        be_tr = 0.5 * (be_tr + be_tr.T)
        lam2, n = jnp.linalg.eigh(be_tr)
        eps = 0.5 * jnp.log(jnp.maximum(lam2, 1e-12))   # principal log strains
        tr = jnp.sum(eps)
        dev = eps - tr / 3
        tau_dev = 2 * mu * dev
        q = jnp.sqrt(1.5) * jnp.linalg.norm(tau_dev)
        f_y = q - (self.sigma_y + self.H * ep_old)
        dgam = jnp.where(f_y > 0, f_y / (3 * mu + self.H), 0.0)
        scale = jnp.where(q > 0, 1 - 3 * mu * dgam / jnp.maximum(q, 1e-30), 1.0)
        dev_new = dev * scale
        eps_new = dev_new + tr / 3
        tau_p = K * tr + 2 * mu * dev_new                # principal Kirchhoff stress
        tau = (n * tau_p) @ n.T
        be_new = (n * jnp.exp(2 * eps_new)) @ n.T
        P = tau @ jnp.linalg.inv(F).T
        return P[:d, :d], be_new, ep_old + dgam, tau
