"""Discrete mechanics shared by FEM and C-HiDeNN.

The only thing that differs between the two methods is the ``PointData`` at the
quadrature points. Energy, internal force, consistent tangent and lumped mass
are computed identically, so differences in the results are due to the
interpolation alone.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp

from .interp.base import Interpolant, PointData

jax.config.update("jax_enable_x64", True)


@dataclass
class Dirichlet:
    """Prescribed nodal displacement components: (nodes, component, value)."""

    items: list[tuple[np.ndarray, int, float]] = field(default_factory=list)

    def add(self, nodes, comp: int, value: float = 0.0) -> "Dirichlet":
        self.items.append((np.asarray(nodes, dtype=np.int64), comp, float(value)))
        return self

    def dofs_values(self, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
        d, v = [], []
        for nodes, c, val in self.items:
            d.append(2 * nodes + c)
            v.append(np.full(len(nodes), val * scale))
        if not d:
            return np.zeros(0, dtype=np.int64), np.zeros(0)
        d, v = np.concatenate(d), np.concatenate(v)
        d, first = np.unique(d, return_index=True)
        return d, v[first]


class Discretization:
    """Mesh + interpolant + quadrature + material."""

    def __init__(self, interp: Interpolant, material, quad_degree: int = 4, thickness: float = 1.0):
        self.interp = interp
        self.mesh = interp.mesh
        self.mat = material
        self.t = thickness
        self.qd: PointData = interp.quadrature(quad_degree)
        self.nqe = len(self.qd.w) // self.mesh.n_elems     # points per element
        self.n_dof = 2 * self.interp.n_nodes
        self._idx = jnp.asarray(self.qd.idx)
        self._dN = jnp.asarray(self.qd.dN)
        self._w = jnp.asarray(self.qd.w * thickness)
        if getattr(material, "hyperelastic", False):
            self._energy = jax.jit(self._energy_impl)
            self._force = jax.jit(jax.grad(self._energy_impl))
            self._dpsi = jax.jit(jax.vmap(jax.grad(material.psi)))
            self._d2psi = jax.jit(jax.vmap(jax.hessian(material.psi)))

    # -------------------------------------------------------------- kinematics
    def deformation_gradient(self, u):
        """F at all quadrature points, u: (n_nodes, 2)."""
        return jnp.eye(2) + jnp.einsum("qsi,qsj->qij", u[self._idx], self._dN)

    def _energy_impl(self, u):
        F = self.deformation_gradient(u)
        return jnp.sum(self._w * jax.vmap(self.mat.psi)(F))

    def energy(self, u) -> float:
        return float(self._energy(jnp.asarray(u)))

    def internal_force(self, u) -> np.ndarray:
        """Nodal internal force (n_nodes, 2) for hyperelastic materials."""
        return np.asarray(self._force(jnp.asarray(u)))

    def force_from_stress(self, P) -> jnp.ndarray:
        """f_sk = sum_q w P_kj dN_sj (for history-dependent materials)."""
        loc = jnp.einsum("qkj,qsj->qsk", P, self._dN) * self._w[:, None, None]
        return jnp.zeros((self.interp.n_nodes, 2)).at[self._idx].add(loc)

    # ---------------------------------------------------------------- tangent
    def tangent(self, u) -> sp.csr_matrix:
        """Consistent tangent K = sum_q w B^T (d2psi/dF2) B (sparse, n_dof^2)."""
        F = self.deformation_gradient(jnp.asarray(u))
        D = np.asarray(self._d2psi(F)).reshape(-1, 4, 4)            # (q, ij, kl)
        return self._assemble_from_D(D)

    def _assemble_from_D(self, D: np.ndarray) -> sp.csr_matrix:
        qd, S = self.qd, self.qd.support
        dN = qd.dN
        w = qd.w * self.t
        # B[q, (i,j), (s,k)] = delta_ik dN[q,s,j]
        ne, nqe = self.mesh.n_elems, self.nqe
        B = np.zeros((len(w), 2, 2, S, 2))
        B[:, 0, :, :, 0] = dN.transpose(0, 2, 1)
        B[:, 1, :, :, 1] = dN.transpose(0, 2, 1)
        B = B.reshape(ne, nqe, 4, 2 * S)
        DB = np.einsum("eqac,eqcd->eqad", (w[:, None, None] * D).reshape(ne, nqe, 4, 4), B)
        # sum over quadrature points of the same element (same support)
        Ke = np.empty((ne, 2 * S, 2 * S))
        for s0 in range(0, ne, 256):
            Ke[s0:s0 + 256] = np.einsum("eqab,eqad->ebd", B[s0:s0 + 256], DB[s0:s0 + 256])
        idx_e = qd.idx.reshape(ne, nqe, S)[:, 0, :]
        dofs = (2 * idx_e[:, :, None] + np.arange(2)[None, None, :]).reshape(ne, 2 * S)
        rows = np.repeat(dofs, 2 * S, axis=1).ravel()
        cols = np.tile(dofs, (1, 2 * S)).ravel()
        K = sp.coo_matrix((Ke.ravel(), (rows, cols)), shape=(self.n_dof, self.n_dof)).tocsr()
        K.eliminate_zeros()
        return K

    def linear_stiffness(self) -> sp.csr_matrix:
        return self.tangent(np.zeros((self.interp.n_nodes, 2)))

    # ------------------------------------------------------------------ loads
    def traction_load(self, edges: np.ndarray, traction_fn, n_gauss: int = 4) -> np.ndarray:
        """Consistent nodal forces for a traction t(x, normal) on boundary edges."""
        pd, nrm = self.interp.edge_quadrature(edges, n_gauss)
        t = np.asarray(traction_fn(pd.xy, nrm))                      # (p,2)
        f = np.zeros((self.interp.n_nodes, 2))
        np.add.at(f, pd.idx, (pd.w * self.t)[:, None, None] * pd.N[..., None] * t[:, None, :])
        return f

    def nitsche(self, edges: np.ndarray, comp: int, g_fn=None, alpha: float = 100.0):
        """Nitsche terms that weakly impose u_comp = g on the given boundary edges.

        Needed because C-HiDeNN shape functions of interior nodes do not vanish
        on boundary edges: fixing only the boundary *nodes* leaves the field
        between nodes free and the test functions inadmissible, which breaks
        the patch test (first-order consistency error at the boundary).
        Linear elasticity only (uses the tangent at u = 0).
        Returns (K_N sparse, f_N (n_nodes,2)).
        """
        pd, nrm = self.interp.edge_quadrature(edges, 4)
        S = pd.support
        D = np.asarray(self._d2psi(jnp.tile(jnp.eye(2), (pd.n_pts, 1, 1))))   # (p,2,2,2,2)
        T = np.einsum("pijkl,pj,psl->pisk", D, nrm, pd.dN).reshape(pd.n_pts, 2, 2 * S)
        Nv = np.zeros((pd.n_pts, 2, S, 2))
        Nv[:, 0, :, 0] = pd.N
        Nv[:, 1, :, 1] = pd.N
        Nv = Nv.reshape(pd.n_pts, 2, 2 * S)
        h = self.mesh.char_length()
        lam_mu = np.max(np.abs(D))
        beta = alpha * lam_mu / h
        w = pd.w * self.t
        NvP, TP = Nv[:, comp, :], T[:, comp, :]
        Kq = (-np.einsum("pa,pb->pab", NvP, TP) - np.einsum("pa,pb->pab", TP, NvP)
              + beta * np.einsum("pa,pb->pab", NvP, NvP)) * w[:, None, None]
        dofs = (2 * pd.idx[:, :, None] + np.arange(2)).reshape(pd.n_pts, 2 * S)
        rows = np.repeat(dofs, 2 * S, axis=1).ravel()
        cols = np.tile(dofs, (1, 2 * S)).ravel()
        K = sp.coo_matrix((Kq.ravel(), (rows, cols)), shape=(self.n_dof, self.n_dof)).tocsr()
        g = np.zeros(pd.n_pts) if g_fn is None else np.asarray(g_fn(pd.xy))
        fq = (-TP + beta * NvP) * (w * g)[:, None]
        f = np.zeros(self.n_dof)
        np.add.at(f, dofs, fq)
        return K, f.reshape(-1, 2)

    # ------------------------------------------------------------------- mass
    def lumped_mass(self, rho: float | None = None) -> np.ndarray:
        """Row-sum lumped mass; falls back to HRZ diagonal scaling if any is <= 0."""
        rho = self.mat.rho if rho is None else rho
        qd = self.qd
        w = qd.w * self.t * rho
        m = np.zeros(self.interp.n_nodes)
        np.add.at(m, qd.idx, w[:, None] * qd.N)
        if np.all(m > 1e-3 * m.mean()):
            return m
        diag = np.zeros(self.interp.n_nodes)
        np.add.at(diag, qd.idx, w[:, None] * qd.N ** 2)
        return diag * w.sum() / diag.sum()

    # ---------------------------------------------------------------- output
    def stress_at(self, u, pd: PointData) -> np.ndarray:
        """Cauchy stress (n,2,2) at arbitrary points for hyperelastic models."""
        F = np.eye(2) + np.einsum("psi,psj->pij", u[pd.idx], pd.dN)
        P = np.asarray(self._dpsi(jnp.asarray(F)))
        J = np.linalg.det(F)
        return np.einsum("pik,pjk->pij", P, F) / J[:, None, None]


def von_mises_plane_strain(sig2: np.ndarray, nu: float) -> np.ndarray:
    """von Mises from in-plane Cauchy stress, sigma_zz = nu (sxx + syy) (linear)."""
    sxx, syy, sxy = sig2[:, 0, 0], sig2[:, 1, 1], sig2[:, 0, 1]
    szz = nu * (sxx + syy)
    return np.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3 * sxy ** 2)
