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
``s`` patch size (hops), ``p`` polynomial order, ``a`` dilation.

Kernel support (``support``):

* ``"element"`` (default, as in the authors' code ``pyinn``,
  ``Interpolator.NonlinearInterpolator``): rho = a * d_c with d_c the element
  size; pyinn uses a = 20 (``alpha_dil``) with s = 2, p = 2 and the cubic
  spline kernel. On a graded mesh d_c is taken per node as the mean length of
  the edges at the node.
* ``"patch"``: rho = a * (distance to the farthest patch node). Used in the
  first round of this study (a = 2.5); kept to reproduce those results.

Works on triangles (2D) and tetrahedra (3D).
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from ..simplex import bary_gradients, monomials, simplex_rule
from .base import Interpolant, PointData


def _n_poly(p: int, d: int = 2) -> int:
    from math import comb
    return comb(p + d, d)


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

    def __init__(self, mesh, s: int = 2, p: int = 2, a: float = 20.0, support: str = "element"):
        super().__init__(mesh)
        assert support in ("element", "patch")
        self.s, self.p, self.a, self.support = s, p, a, support
        self.name = f"C-HiDeNN(s={s},p={p},a={a:g}{'' if support == 'element' else ',patch'})"
        self._build_patches()
        self._build_moment_inverses()
        self._build_element_unions()

    # ------------------------------------------------------------------
    def _build_patches(self) -> None:
        m = self.mesh
        adj = m.adjacency() + sp.identity(m.n_nodes, format="csr")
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
        if self.support == "patch":
            self.rho = self.a * self.radius
        else:
            self.rho = self.a * m.node_size()
        # the kernel must reach every patch node, otherwise R loses rank
        self.rho = np.maximum(self.rho, 1.05 * self.radius)

    def _unisolvent(self, nbrs: np.ndarray, i: int, p: int | None = None) -> bool:
        p = self.p if p is None else p
        k = _n_poly(p, self.mesh.dim)
        if nbrs.size < k + 1:
            return False
        y = self.mesh.nodes[nbrs] - self.mesh.nodes[i]
        y = y / np.abs(y).max()
        Pm, _ = monomials(y, p)
        sv = np.linalg.svd(Pm, compute_uv=False)
        return sv[-1] > 1e-8 * sv[0]

    def _build_moment_inverses(self) -> None:
        """A_i = first P columns of G_i^{-1}, G_i = [[R, P], [P^T, 0]]."""
        m, P = self.mesh, self.pmax
        k = _n_poly(self.p, m.dim)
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
            k = _n_poly(int(self.p_node[i]), m.dim)
            y = m.nodes[nb]
            c, rho = m.nodes[i], self.rho[i]
            dist = np.linalg.norm(y[:, None, :] - y[None, :, :], axis=-1)
            R, _ = _cubic_spline(dist / rho)
            # polynomial in coordinates scaled by the patch radius (conditioning)
            Pm, _ = monomials((y - c) / self.radius[i], int(self.p_node[i]))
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
        self.pos = np.zeros((m.n_elems, m.dim + 1, self.pmax), dtype=np.int64)
        for ei, (e, u) in enumerate(zip(m.elems, unions)):
            self.union[ei, :len(u)] = u
            self.umask[ei, :len(u)] = True
            for k, v in enumerate(e):
                pv = self.patch[v][self.pmask[v]]
                self.pos[ei, k, :len(pv)] = np.searchsorted(u, pv)

    # ------------------------------------------------------------------
    def _rpi(self, node: np.ndarray, x: np.ndarray, width: int):
        """Evaluate each vertex patch at a group of points x (batch, nq, dim)."""
        y = self.mesh.nodes[self.patch[node, :width]]
        mask = self.pmask[node, None, :width]
        rho = self.rho[node, None, None]
        diff = x[:, :, None, :] - y[:, None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        phi, dphi = _cubic_spline(dist / rho)
        phi = np.where(mask, phi, 0.0)
        safe = np.where(dist > 1e-14, dist, 1.0)
        dr = np.where(mask[..., None] & (dist[..., None] > 1e-14),
                      (dphi / rho / safe)[..., None] * diff, 0.0)
        hr = self.radius[node, None, None]
        pp, pg = monomials((x - self.mesh.nodes[node, None]) / hr, self.p)

        # Single-point calls also cover facet loads and all 2D problems.
        # Retain their original summation order, including on empty point sets.
        if x.shape[1] == 1 and width == self.pmax:
            A = self.A[node]
            W = np.einsum("nr,nrj->nj", np.concatenate([phi[:, 0], pp[:, 0]], 1), A)
            dW = np.stack([np.einsum("nr,nrj->nj", np.concatenate(
                [dr[:, 0, :, k], pg[:, 0, :, k] / hr[:, 0]], 1), A) for k in range(self.dim)], -1)
            return W[:, None], dW[:, None]
        # Drop unused kernel slots, retaining the polynomial rows at the end.
        A = np.concatenate((self.A[node, :width, :width], self.A[node, self.pmax:, :width]), axis=1)
        values = np.concatenate((phi, pp), axis=2)
        grads = np.concatenate((dr, pg / hr[..., None]), axis=2)
        W = values @ A
        b, q, _, d = grads.shape
        dW = grads.swapaxes(2, 3).reshape(b, q * d, -1) @ A
        return W, dW.reshape(b, q, d, width).swapaxes(2, 3)

    def gradient_blocks(self, degree: int, *, with_elements: bool = False):
        """Stream gradients, optionally including element IDs for heterogeneous loads."""
        bary, weights = simplex_rule(self.dim, degree)
        volumes = np.abs(self.mesh.signed_volumes())
        sizes = self.umask.sum(axis=1)
        patches = self.pmask.sum(axis=1)
        # Largest first. Limit both the element Gram matrices and the RPI work arrays.
        order = np.argsort(-sizes, kind="stable")
        start = 0
        while start < len(order):
            size = sizes[order[start]]
            count = max(1, min(4096 // len(weights), 500_000 // (size * size)))
            elem = order[start:start + count]
            start += count
            conn = self.mesh.elems[elem]
            xv = self.nodes[conn]
            x = np.einsum("qk,ekd->eqd", bary, xv)
            dL = bary_gradients(xv)
            dN = np.zeros((len(elem), size, len(weights), self.dim))
            for k, nodes in enumerate(conn.T):
                width = patches[nodes].max()
                W, dW = self._rpi(nodes, x, width)
                # Slots are unique within a vertex patch after excluding padding.
                e, j = np.nonzero(self.pmask[nodes, :width])
                slot = self.pos[elem[e], k, j]
                dN[e, slot] += (dL[e, k, None, :] * W[e, :, j, None]
                                + bary[None, :, k, None] * dW[e, :, j])
            block = self.union[elem, :size], dN.swapaxes(1, 2), volumes[elem, None] * weights
            yield (elem, *block) if with_elements else block

    def evaluate(self, elem: np.ndarray, bary: np.ndarray) -> PointData:
        m = self.mesh
        d = m.dim
        conn = m.elems[elem]
        xv = m.nodes[conn]
        x = np.einsum("pk,pkd->pd", bary, xv)
        dL = bary_gradients(xv)                              # linear FE functions L_k
        n = len(elem)
        N = np.zeros((n, self.smax))
        dN = np.zeros((n, self.smax, d))
        rows = np.arange(n)[:, None]
        for k in range(d + 1):
            W, dW = self._rpi(conn[:, k], x[:, None], self.pmax)
            W, dW = W[:, 0], dW[:, 0]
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
