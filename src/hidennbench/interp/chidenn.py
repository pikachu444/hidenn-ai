"""Convolution HiDeNN (C-HiDeNN) interpolation on a triangle mesh.

Construction (Lu et al., Comput. Mech. 2023; Park et al., Comput. Mech. 2023;
Liu Y. et al., Eng. Comput. 2026):

    u(x) = sum_{i in vertices(e)} L_i(x) * sum_{j in A_s(i)} W^i_j(x) u_j ,   x in element e

* ``L_i`` are the ordinary linear FE shape functions of the element.
* ``A_s(i)`` is the *patch* of vertex ``i``: all nodes within ``s`` graph hops.
* ``W^i_j`` are radial point interpolation (RPI) functions built on the patch:
  a radial basis (here the cubic spline kernel with support radius ``rho_i``)
  augmented with a complete polynomial of order ``p``. They interpolate the
  patch nodes exactly and reproduce polynomials up to order ``p``.

Consequences that matter for a FEM developer:

* The number of unknowns is still one value per node per component, but each
  element couples to every node of the union of its vertex patches, so the
  stiffness matrix is wider-banded than FEM.
* The Kronecker-delta property ``N_j(x_k) = delta_jk`` is kept, so essential
  boundary conditions are imposed on nodes exactly as in FEM.
* Partition of unity and p-th order polynomial reproduction hold, so the
  patch test passes for p >= 1.
* Inside an element the function is smooth (not just linear), which is where
  the extra accuracy on a coarse mesh comes from.

Hyper-parameters (the ones the papers call "trainable or tunable"):
``s`` patch size (hops), ``p`` polynomial order, ``a`` dilation, i.e. the
kernel support relative to the patch radius.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .base import Interpolant, PointData


def _n_poly(p: int) -> int:
    return (p + 1) * (p + 2) // 2


def _poly(xi: np.ndarray, eta: np.ndarray, p: int):
    """Monomials up to total order p and their derivatives w.r.t. (xi, eta)."""
    terms, dxi, deta = [], [], []
    for total in range(p + 1):
        for j in range(total + 1):
            i = total - j
            terms.append(xi ** i * eta ** j)
            dxi.append(i * xi ** max(i - 1, 0) * eta ** j if i > 0 else np.zeros_like(xi))
            deta.append(j * xi ** i * eta ** max(j - 1, 0) if j > 0 else np.zeros_like(xi))
    return np.stack(terms, -1), np.stack(dxi, -1), np.stack(deta, -1)


def _cubic_spline(q: np.ndarray):
    """Cubic spline kernel phi(q) and dphi/dq, support q <= 1."""
    q = np.abs(q)
    phi = np.where(q <= 0.5, 2 / 3 - 4 * q ** 2 + 4 * q ** 3,
                   np.where(q <= 1.0, 4 / 3 - 4 * q + 4 * q ** 2 - 4 / 3 * q ** 3, 0.0))
    dphi = np.where(q <= 0.5, -8 * q + 12 * q ** 2,
                    np.where(q <= 1.0, -4 + 8 * q - 4 * q ** 2, 0.0))
    return phi, dphi


class CHiDeNN(Interpolant):
    name = "C-HiDeNN"

    def __init__(self, mesh, s: int = 1, p: int = 2, a: float = 1.5):
        super().__init__(mesh)
        self.s, self.p, self.a = s, p, a
        self.name = f"C-HiDeNN(s={s},p={p},a={a:g})"
        self._build_patches()
        self._build_moment_inverses()
        self._build_element_unions()

    # ------------------------------------------------------------------
    def _build_patches(self) -> None:
        m = self.mesh
        adj = m.adjacency() + sp.identity(m.n_nodes, format="csr")
        need = _n_poly(self.p) + 1
        reach = [sp.identity(m.n_nodes, format="csr")]
        for _ in range(self.s + 3):
            reach.append((reach[-1] @ adj).tocsr())
            reach[-1].data[:] = 1.0
        patches = []
        for i in range(m.n_nodes):
            hops = self.s
            nbrs = reach[hops][i].indices
            # widen patches that cannot support a complete order-p polynomial
            # (too few nodes, or nodes on too few lines, typical at corners)
            while hops < self.s + 3 and not self._unisolvent(nbrs, i):
                hops += 1
                nbrs = reach[hops][i].indices
            # put the node itself first
            nbrs = np.concatenate([[i], nbrs[nbrs != i]])
            patches.append(nbrs)
        self.pmax = max(len(q) for q in patches)
        self.patch = np.zeros((m.n_nodes, self.pmax), dtype=np.int64)
        self.pmask = np.zeros((m.n_nodes, self.pmax), dtype=bool)
        for i, q in enumerate(patches):
            self.patch[i, :len(q)] = q
            self.pmask[i, :len(q)] = True
        d = np.linalg.norm(m.nodes[self.patch] - m.nodes[:, None, :], axis=-1)
        d[~self.pmask] = 0.0
        self.radius = d.max(axis=1)          # patch radius per node
        self.rho = self.a * self.radius      # kernel support per node

    def _unisolvent(self, nbrs: np.ndarray, i: int, p: int | None = None) -> bool:
        p = self.p if p is None else p
        k = _n_poly(p)
        if nbrs.size < k + 1:
            return False
        y = self.mesh.nodes[nbrs] - self.mesh.nodes[i]
        y = y / np.abs(y).max()
        Pm, _, _ = _poly(y[:, 0], y[:, 1], p)
        sv = np.linalg.svd(Pm, compute_uv=False)
        return sv[-1] > 1e-8 * sv[0]

    def _build_moment_inverses(self) -> None:
        """A_i = first P columns of G_i^{-1}, G_i = [[R, P], [P^T, 0]]."""
        m, P = self.mesh, self.pmax
        k = _n_poly(self.p)
        self.A = np.zeros((m.n_nodes, P + k, P))
        self.cond = np.zeros(m.n_nodes)
        # nodes whose patch cannot carry order p even after widening (e.g. a
        # beam only two elements thick) fall back to the highest order it can
        self.p_node = np.full(m.n_nodes, self.p)
        for i in range(m.n_nodes):
            n = int(self.pmask[i].sum())
            nb = self.patch[i, :n]
            while self.p_node[i] > 1 and not self._unisolvent(nb, i, int(self.p_node[i])):
                self.p_node[i] -= 1
            k = _n_poly(int(self.p_node[i]))
            y = m.nodes[nb]
            c, rho = m.nodes[i], self.rho[i]
            dist = np.linalg.norm(y[:, None, :] - y[None, :, :], axis=-1)
            R, _ = _cubic_spline(dist / rho)
            Pm, _, _ = _poly((y[:, 0] - c[0]) / rho, (y[:, 1] - c[1]) / rho, int(self.p_node[i]))
            G = np.zeros((n + k, n + k))
            G[:n, :n], G[:n, n:], G[n:, :n] = R, Pm, Pm.T
            self.cond[i] = np.linalg.cond(G)
            Ginv = np.linalg.inv(G)
            self.A[i, :n, :n] = Ginv[:n, :n]
            self.A[i, P:P + k, :n] = Ginv[n:, :n]

    def _build_element_unions(self) -> None:
        m = self.mesh
        unions = []
        for e in m.elems:
            u = np.unique(np.concatenate([self.patch[v][self.pmask[v]] for v in e]))
            unions.append(u)
        self.smax = max(len(u) for u in unions)
        self.union = np.zeros((m.n_elems, self.smax), dtype=np.int64)
        self.umask = np.zeros((m.n_elems, self.smax), dtype=bool)
        # pos[e, k, j]: slot in union of element e for patch slot j of vertex k
        self.pos = np.zeros((m.n_elems, 3, self.pmax), dtype=np.int64)
        for ei, (e, u) in enumerate(zip(m.elems, unions)):
            self.union[ei, :len(u)] = u
            self.umask[ei, :len(u)] = True
            for k, v in enumerate(e):
                pv = self.patch[v][self.pmask[v]]
                self.pos[ei, k, :len(pv)] = np.searchsorted(u, pv)

    # ------------------------------------------------------------------
    def _rpi(self, node: np.ndarray, x: np.ndarray):
        """W^i(x) and grad for vertex ``node`` (n,) at points x (n,2)."""
        P = self.pmax
        y = self.mesh.nodes[self.patch[node]]                # (n,P,2)
        mask = self.pmask[node]
        rho = self.rho[node][:, None]
        diff = x[:, None, :] - y                             # (n,P,2)
        dist = np.linalg.norm(diff, axis=-1)
        phi, dphi = _cubic_spline(dist / rho)
        phi = np.where(mask, phi, 0.0)
        safe = np.where(dist > 1e-14, dist, 1.0)
        dr = np.where(mask[..., None] & (dist[..., None] > 1e-14),
                      (dphi / rho / safe)[..., None] * diff, 0.0)   # (n,P,2)
        c = self.mesh.nodes[node]
        xi = (x[:, 0] - c[:, 0]) / rho[:, 0]
        eta = (x[:, 1] - c[:, 1]) / rho[:, 0]
        pp, pxi, peta = _poly(xi, eta, self.p)
        A = self.A[node]                                     # (n,P+k,P)
        W = np.einsum("nr,nrj->nj", np.concatenate([phi, pp], 1), A)
        gx = np.concatenate([dr[..., 0], pxi / rho], 1)
        gy = np.concatenate([dr[..., 1], peta / rho], 1)
        dW = np.stack([np.einsum("nr,nrj->nj", gx, A), np.einsum("nr,nrj->nj", gy, A)], -1)
        return W, dW

    def evaluate(self, elem: np.ndarray, bary: np.ndarray) -> PointData:
        m = self.mesh
        conn = m.elems[elem]
        xv = m.nodes[conn]
        x = np.einsum("pk,pkd->pd", bary, xv)
        # gradients of the linear FE functions L_k
        x0, x1, x2 = xv[:, 0], xv[:, 1], xv[:, 2]
        det = (x1[:, 0] - x0[:, 0]) * (x2[:, 1] - x0[:, 1]) - (x2[:, 0] - x0[:, 0]) * (x1[:, 1] - x0[:, 1])
        dL = np.empty((len(elem), 3, 2))
        dL[:, 0] = np.column_stack([(x1[:, 1] - x2[:, 1]), (x2[:, 0] - x1[:, 0])]) / det[:, None]
        dL[:, 1] = np.column_stack([(x2[:, 1] - x0[:, 1]), (x0[:, 0] - x2[:, 0])]) / det[:, None]
        dL[:, 2] = np.column_stack([(x0[:, 1] - x1[:, 1]), (x1[:, 0] - x0[:, 0])]) / det[:, None]
        n = len(elem)
        N = np.zeros((n, self.smax))
        dN = np.zeros((n, self.smax, 2))
        rows = np.arange(n)[:, None]
        for k in range(3):
            W, dW = self._rpi(conn[:, k], x)
            slots = self.pos[elem, k]                        # (n,P)
            L = bary[:, k][:, None]
            np.add.at(N, (rows, slots), L * W)
            contrib = dL[:, k][:, None, :] * W[..., None] + L[..., None] * dW
            np.add.at(dN, (rows, slots), contrib)
        idx = self.union[elem]
        mask = self.umask[elem]
        N = np.where(mask, N, 0.0)
        dN = np.where(mask[..., None], dN, 0.0)
        return PointData(idx, N, dN, x, elem.copy())
