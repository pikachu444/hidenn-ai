"""Discrete mechanics shared by FEM and C-HiDeNN.

The only thing that differs between the two methods is the ``PointData`` at the
quadrature points. Energy, internal force, consistent tangent and lumped mass
are computed identically, so differences in the results are due to the
interpolation alone.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp

from .interp.base import Interpolant, PointData
from .interp.chidenn import CHiDeNN
from .materials import LinearElastic, lame
from .simplex import simplex_rule

jax.config.update("jax_enable_x64", True)


@dataclass
class Dirichlet:
    """Prescribed nodal displacement components: (nodes, component, value)."""

    items: list[tuple[np.ndarray, int, float]] = field(default_factory=list)

    def add(self, nodes, comp: int, value: float = 0.0) -> "Dirichlet":
        self.items.append((np.asarray(nodes, dtype=np.int64), comp, float(value)))
        return self

    def dofs_values(self, scale: float = 1.0, dim: int = 2) -> tuple[np.ndarray, np.ndarray]:
        d, v = [], []
        for nodes, c, val in self.items:
            d.append(dim * nodes + c)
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
        self.quad_degree = quad_degree
        self._stream_linear = (self.mesh.dim == 3 and type(interp) is CHiDeNN
                               and type(material) is LinearElastic)
        if self._stream_linear:
            self.nqe = len(simplex_rule(self.mesh.dim, quad_degree)[1])
        else:
            self.nqe = len(self.qd.w) // self.mesh.n_elems
        self.dim = self.mesh.dim
        self.n_dof = self.dim * self.interp.n_nodes
        if getattr(material, "hyperelastic", False):
            self._energy = jax.jit(self._energy_impl)
            self._force = jax.jit(jax.grad(self._energy_impl))
            self._dpsi = jax.jit(jax.vmap(jax.grad(material.psi)))
            self._d2psi = jax.jit(jax.vmap(jax.hessian(material.psi)))

    @cached_property
    def qd(self) -> PointData:
        # Streaming linear solves need neither global point data nor a device copy.
        return self.interp.quadrature(self.quad_degree)

    @cached_property
    def _idx(self):
        with jax.ensure_compile_time_eval():
            return jnp.asarray(self.qd.idx)

    @cached_property
    def _dN(self):
        with jax.ensure_compile_time_eval():
            return jnp.asarray(self.qd.dN)

    @cached_property
    def _w(self):
        with jax.ensure_compile_time_eval():
            return jnp.asarray(self.qd.w * self.t)

    # -------------------------------------------------------------- kinematics
    def deformation_gradient(self, u):
        """F at all quadrature points, u: (n_nodes, d)."""
        return jnp.eye(self.dim) + jnp.einsum("qsi,qsj->qij", u[self._idx], self._dN)

    def _energy_impl(self, u):
        F = self.deformation_gradient(u)
        return jnp.sum(self._w * jax.vmap(self.mat.psi)(F))

    def energy(self, u) -> float:
        return float(self._energy(jnp.asarray(u)))

    def internal_force(self, u) -> np.ndarray:
        """Nodal internal force (n_nodes, d) for hyperelastic materials."""
        return np.asarray(self._force(jnp.asarray(u)))

    def force_from_stress(self, P) -> jnp.ndarray:
        """f_sk = sum_q w P_kj dN_sj (for history-dependent materials)."""
        loc = jnp.einsum("qkj,qsj->qsk", P, self._dN) * self._w[:, None, None]
        return jnp.zeros((self.interp.n_nodes, self.dim)).at[self._idx].add(loc)

    # ---------------------------------------------------------------- tangent
    def tangent(self, u) -> sp.csr_matrix:
        """Consistent tangent K = sum_q w B^T (d2psi/dF2) B (sparse, n_dof^2)."""
        F = self.deformation_gradient(jnp.asarray(u))
        d = self.dim
        D = np.asarray(self._d2psi(F)).reshape(-1, d * d, d * d)    # (q, ij, kl)
        return self._assemble_from_D(D)

    def _assemble_from_D(self, D: np.ndarray) -> sp.csr_matrix:
        qd, S = self.qd, self.qd.support
        dN = qd.dN
        w = qd.w * self.t
        # B[q, (i,j), (s,k)] = delta_ik dN[q,s,j]
        d = self.dim
        ne, nqe = self.mesh.n_elems, self.nqe
        n_e = d * S
        idx_e = qd.idx.reshape(ne, nqe, S)[:, 0, :]
        dofs = (d * idx_e[:, :, None] + np.arange(d)[None, None, :]).reshape(ne, n_e)
        Dw = (w[:, None, None] * D).reshape(ne, nqe, d * d, d * d)
        dNe = dN.reshape(ne, nqe, S, d)
        K = sp.csr_matrix((self.n_dof, self.n_dof))
        # chunk size bounded by memory of the dense element blocks (~150 MB)
        chunk = max(1, int(1.5e8 // (8 * (n_e * n_e + nqe * d * d * n_e * 2))))
        for s0 in range(0, ne, chunk):
            sl = slice(s0, s0 + chunk)
            B = np.zeros((dNe[sl].shape[0], nqe, d, d, S, d))
            for i in range(d):
                B[:, :, i, :, :, i] = dNe[sl].transpose(0, 1, 3, 2)
            B = B.reshape(-1, nqe, d * d, n_e)
            DB = np.einsum("eqac,eqcd->eqad", Dw[sl], B)
            Ke = np.einsum("eqab,eqad->ebd", B, DB)
            dch = dofs[sl]
            rows = np.repeat(dch, n_e, axis=1).ravel()
            cols = np.tile(dch, (1, n_e)).ravel()
            K = K + sp.coo_matrix((Ke.ravel(), (rows, cols)), shape=(self.n_dof, self.n_dof)).tocsr()
        K.eliminate_zeros()
        return K

    def linear_stiffness(self, E=None, nu=None) -> sp.csr_matrix:
        """Small-strain stiffness. With per-element arrays ``E`` and ``nu`` the
        isotropic elasticity tensor varies by element (multi-material models,
        3D or plane strain); otherwise the discretization's material is used."""
        if E is None and self._stream_linear:
            return self._linear_chidenn_3d()
        if E is None:
            return self.tangent(np.zeros((self.interp.n_nodes, self.dim)))
        return self._assemble_from_D(self.elastic_D(E, nu).reshape(-1, self.dim ** 2, self.dim ** 2))

    def _linear_chidenn_3d(self, blocks=None) -> sp.csr_matrix:
        """Accumulate 3x3 nodal blocks of the integrated gradient outer product.

        For constant isotropic elasticity and G_ab = integral grad(Na) grad(Nb)^T,
        K_ab = lambda G_ab + mu G_ab^T + mu trace(G_ab) I. Apply this map once
        after assembly, avoiding the zero-filled B tensor and duplicate DOF indices.
        """
        shape = (self.n_dof, self.n_dof)
        G = sp.bsr_matrix(shape, blocksize=(3, 3))
        if blocks is None:
            blocks = self.interp.gradient_blocks(self.quad_degree)
        for idx, grad, weights in blocks:
            ne, size = idx.shape
            g = grad.reshape(ne, self.nqe, 3 * size)
            gram = g.swapaxes(1, 2) @ (g * (weights * self.t)[..., None])
            element_blocks = gram.reshape(ne, size, 3, size, 3).swapaxes(2, 3)
            # Each element contributes one block row for every supporting node.
            order = np.argsort(idx.ravel(), kind="stable")
            counts = np.bincount(idx.ravel(), minlength=self.interp.n_nodes)
            indptr = np.r_[0, counts.cumsum() * size]
            indices = idx[order // size].ravel()
            data = element_blocks[order // size, order % size].reshape(-1, 3, 3)
            local = sp.bsr_matrix((data, indices, indptr), shape=shape)
            local.sum_duplicates()
            G = G + local
        lam, mu = lame(self.mat.E, self.mat.nu)
        blocks = G.data
        diag = np.arange(3)
        K = lam * blocks + mu * blocks.swapaxes(1, 2)
        K[:, diag, diag] += mu * np.trace(blocks, axis1=1, axis2=2)[:, None]
        result = sp.bsr_matrix((K, G.indices, G.indptr), shape=shape).tocsr()
        result.eliminate_zeros()
        return result

    def elastic_D(self, E, nu) -> np.ndarray:
        """Per-quadrature-point isotropic tensor C_ijkl (q, d, d, d, d) from per-element E, nu."""
        d = self.dim
        E = np.repeat(np.asarray(E, float), self.nqe)
        nu = np.repeat(np.asarray(nu, float), self.nqe)
        lam = E * nu / ((1 + nu) * (1 - 2 * nu))
        mu = E / (2 * (1 + nu))
        I = np.eye(d)
        C = (lam[:, None, None, None, None] * np.einsum("ij,kl->ijkl", I, I)[None]
             + mu[:, None, None, None, None] * (np.einsum("ik,jl->ijkl", I, I) + np.einsum("il,jk->ijkl", I, I))[None])
        return C

    def eigenstrain_load(self, eps0: np.ndarray, E=None, nu=None) -> np.ndarray:
        """Nodal forces f_s = sum_q w (C : eps0) . grad N_s for an eigenstrain
        (e.g. thermal: eps0 = alpha dT I) given per element (ne, d, d)."""
        d = self.dim
        if E is None:
            C = np.asarray(self._d2psi(jnp.tile(jnp.eye(d), (len(self.qd.w), 1, 1))))
        else:
            C = self.elastic_D(E, nu)
        e0 = np.repeat(np.asarray(eps0), self.nqe, axis=0)
        sig0 = np.einsum("qijkl,qkl->qij", C, e0)
        f = np.zeros((self.interp.n_nodes, d))
        np.add.at(f, self.qd.idx, np.einsum("qij,qsj->qsi", sig0, self.qd.dN) * (self.qd.w * self.t)[:, None, None])
        return f

    # ------------------------------------------------------------------ loads
    def traction_load(self, edges: np.ndarray, traction_fn, n_gauss: int = 4) -> np.ndarray:
        """Consistent nodal forces for a traction t(x, normal) on boundary facets."""
        pd, nrm = self.interp.facet_quadrature(edges, 2 * n_gauss - 1)
        t = np.asarray(traction_fn(pd.xy, nrm))                      # (p,d)
        f = np.zeros((self.interp.n_nodes, self.dim))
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
        d = self.dim
        pd, nrm = self.interp.facet_quadrature(edges, 7 if d == 2 else 6)
        S = pd.support
        D = np.asarray(self._d2psi(jnp.tile(jnp.eye(d), (pd.n_pts, 1, 1))))   # (p,d,d,d,d)
        T = np.einsum("pijkl,pj,psl->pisk", D, nrm, pd.dN).reshape(pd.n_pts, d, d * S)
        Nv = np.zeros((pd.n_pts, d, S, d))
        for i in range(d):
            Nv[:, i, :, i] = pd.N
        Nv = Nv.reshape(pd.n_pts, d, d * S)
        h = self.mesh.char_length()
        lam_mu = np.max(np.abs(D))
        beta = alpha * lam_mu / h
        w = pd.w * self.t
        NvP, TP = Nv[:, comp, :], T[:, comp, :]
        dofs = (d * pd.idx[:, :, None] + np.arange(d)).reshape(pd.n_pts, d * S)
        K = sp.csr_matrix((self.n_dof, self.n_dof))
        n_e = d * S
        chunk = max(1, int(1e8 // (8 * n_e * n_e)))
        for s0 in range(0, pd.n_pts, chunk):
            sl = slice(s0, s0 + chunk)
            Kq = (-np.einsum("pa,pb->pab", NvP[sl], TP[sl]) - np.einsum("pa,pb->pab", TP[sl], NvP[sl])
                  + beta * np.einsum("pa,pb->pab", NvP[sl], NvP[sl])) * w[sl, None, None]
            rows = np.repeat(dofs[sl], n_e, axis=1).ravel()
            cols = np.tile(dofs[sl], (1, n_e)).ravel()
            K = K + sp.coo_matrix((Kq.ravel(), (rows, cols)), shape=(self.n_dof, self.n_dof)).tocsr()
        g = np.zeros(pd.n_pts) if g_fn is None else np.asarray(g_fn(pd.xy))
        fq = (-TP + beta * NvP) * (w * g)[:, None]
        f = np.zeros(self.n_dof)
        np.add.at(f, dofs, fq)
        return K, f.reshape(-1, d)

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
        """Cauchy stress (n,d,d) at arbitrary points for hyperelastic models."""
        F = np.eye(self.dim) + np.einsum("psi,psj->pij", u[pd.idx], pd.dN)
        P = np.asarray(self._dpsi(jnp.asarray(F)))
        J = np.linalg.det(F)
        return np.einsum("pik,pjk->pij", P, F) / J[:, None, None]


def von_mises_plane_strain(sig2: np.ndarray, nu: float) -> np.ndarray:
    """von Mises from in-plane Cauchy stress, sigma_zz = nu (sxx + syy) (linear)."""
    sxx, syy, sxy = sig2[:, 0, 0], sig2[:, 1, 1], sig2[:, 0, 1]
    szz = nu * (sxx + syy)
    return np.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3 * sxy ** 2)
