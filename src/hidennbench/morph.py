"""Mesh morphing by harmonic extension of boundary displacements.

A shape parameter is represented by a displacement field D_p over the
reference mesh: x(theta) = X + sum_p (theta_p - theta_p0) D_p(X). Each D_p is
the harmonic extension (Laplace equation, linear simplex elements, per
component) of a prescribed motion of some boundary faces, with the other
boundary faces either held (Dirichlet 0) or left to slide (natural
condition) component by component. This is the standard "harmonic /
Laplacian mesh motion" of ALE and shape optimisation (e.g. Helenbrook,
IJNME 2003; Jasak & Tukovic 2006); the linearity in theta keeps the
geometry family simple to tabulate, and the extension keeps element quality
for moderate motions (checked through the minimum signed volume).

Where a moving face meets a fixed body along an edge (a rib top meeting a
wall, an opening corner in a thin floor) the harmonic field is singular
along that edge and inverts elements even with volume stiffening. For such
features, box maps in the spirit of free-form deformation (Sederberg &
Parry 1986), piecewise linear in the moving coordinate and blended
linearly across, are used instead: the map is triangular, so its Jacobian
determinant is the diagonal stretch and positivity can be checked by hand.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

from .mesh import Mesh
from .simplex import bary_gradients


def laplacian(mesh: Mesh, stiffening: float = 1.0) -> sp.csr_matrix:
    """Linear-element Laplacian with diffusivity (V_max / V_e)^stiffening.

    Volume-based diffusivity (Jasak & Tukovic 2006; Stein, Tezduyar & Benney,
    J. Appl. Mech. 2003, "Jacobian-based stiffening") makes small elements,
    which sit at thin features and re-entrant edges, move nearly rigidly, so
    the distortion is carried by the larger elements; without it the motion
    of an edge shared by two bodies (rib top meeting a wall) is a line
    singularity of the harmonic field and inverts the elements next to it."""
    X = mesh.nodes[mesh.elems]
    G = bary_gradients(X)                                   # (ne, d+1, d)
    vol = np.abs(mesh.signed_volumes())
    gamma = (vol.max() / vol) ** stiffening
    Ke = np.einsum("eid,ejd->eij", G, G) * (vol * gamma)[:, None, None]
    nv = mesh.elems.shape[1]
    rows = np.repeat(mesh.elems, nv, axis=1).ravel()
    cols = np.tile(mesh.elems, (1, nv)).ravel()
    return sp.csr_matrix((Ke.ravel(), (rows, cols)), shape=(mesh.n_nodes,) * 2)


@dataclass
class MorphMode:
    """One shape mode: per component, nodes with prescribed motion (values per
    unit parameter change) and nodes held fixed; other nodes are free."""
    name: str
    prescribed: dict = field(default_factory=dict)   # comp -> (node ids, values)
    held: dict = field(default_factory=dict)          # comp -> node ids


def harmonic_mode(mesh: Mesh, mode: MorphMode, L: sp.csr_matrix | None = None) -> np.ndarray:
    """Displacement field (n_nodes, d) per unit parameter change."""
    L = laplacian(mesh) if L is None else L
    D = np.zeros((mesh.n_nodes, mesh.dim))
    for c in range(mesh.dim):
        pres_ids, pres_val = mode.prescribed.get(c, (np.zeros(0, int), np.zeros(0)))
        held = np.asarray(mode.held.get(c, np.zeros(0, int)), dtype=np.int64)
        if len(pres_ids) == 0:
            continue
        fixed = np.concatenate([np.asarray(pres_ids, np.int64), held])
        val = np.concatenate([np.broadcast_to(pres_val, (len(pres_ids),)), np.zeros(len(held))])
        fixed, first = np.unique(fixed, return_index=True)
        val = val[first]
        free = np.setdiff1d(np.arange(mesh.n_nodes), fixed)
        d = np.zeros(mesh.n_nodes)
        d[fixed] = val
        rhs = -L[free][:, fixed] @ val
        d[free] = sla.spsolve(L[free][:, free].tocsc(), rhs)
        D[:, c] = d
    return D


class Morpher:
    """x(theta) = X + sum_p (theta_p - theta0_p) D_p, with D_p harmonic modes."""

    def __init__(self, mesh: Mesh, modes: list, theta0: np.ndarray, stiffening: float = 1.0):
        """modes: MorphMode (harmonic extension) or a callable X -> (n, d)
        displacement per unit parameter (box / free-form maps)."""
        self.mesh = mesh
        L = None
        D = []
        for m in modes:
            if callable(m):
                D.append(np.asarray(m(mesh.nodes), float))
            else:
                L = laplacian(mesh, stiffening) if L is None else L
                D.append(harmonic_mode(mesh, m, L))
        self.D = np.stack(D)                                            # (P, n, d)
        self.theta0 = np.asarray(theta0, float)
        self.names = [getattr(m, "name", getattr(m, "__name__", f"p{i}")) for i, m in enumerate(modes)]

    def nodes(self, theta) -> np.ndarray:
        dt = np.asarray(theta, float) - self.theta0
        return self.mesh.nodes + np.einsum("p,pnd->nd", dt, self.D)

    def min_volume_ratio(self, theta) -> float:
        """min over elements of morphed/reference signed volume (must stay > 0)."""
        v0 = self.mesh.signed_volumes()
        v1 = self.mesh.signed_volumes(self.nodes(theta))
        return float(np.min(v1 / v0))
