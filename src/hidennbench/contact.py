"""Penalty contact in 2D (node-to-wall and node-to-segment).

Written in JAX so it runs inside the explicit time loop. For C-HiDeNN the
slave points are the nodes (they are true material points thanks to the
Kronecker-delta property) and the master surface is the polyline through the
boundary nodes. That is an approximation for C-HiDeNN, whose true boundary
between nodes is curved; FEM T3 has exactly this polyline boundary.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True, eq=False)
class RigidWall:
    """Moving rigid plane: point p0 + velocity * t, outward unit normal n."""

    p0: tuple
    normal: tuple
    nodes: np.ndarray            # slave node ids
    stiffness: object            # scalar or per-slave array
    velocity: tuple = (0.0, 0.0)
    mu_damp: float = 0.0         # contact damping as fraction of critical

    def force(self, x, v, m, t):
        """Contact forces on all nodes and the total reaction on the wall."""
        n = jnp.asarray(self.normal)
        p = jnp.asarray(self.p0) + jnp.asarray(self.velocity) * t
        xs = x[self.nodes]
        g = (xs - p) @ n
        pen = jnp.minimum(g, 0.0)
        vn = (v[self.nodes] - jnp.asarray(self.velocity)) @ n
        c = 2 * self.mu_damp * jnp.sqrt(jnp.asarray(self.stiffness) * m[self.nodes])
        fn = -jnp.asarray(self.stiffness) * pen - jnp.where(pen < 0, c * vn, 0.0)
        fn = jnp.maximum(fn, 0.0)
        f = jnp.zeros_like(x).at[self.nodes].add(fn[:, None] * n[None, :])
        return f, -jnp.sum(fn) * n


@dataclass(frozen=True, eq=False)
class NodeToSegment:
    """Slave nodes of one body against boundary segments of another.

    ``segments`` (k,2) node pairs oriented with the master body on the left,
    so the outward normal is the tangent rotated clockwise.
    """

    slaves: np.ndarray
    segments: np.ndarray
    stiffness: object
    max_pen: float               # ignore 'contacts' deeper than this (wrong side)

    def force(self, x, v, m, t):
        a, b = x[self.segments[:, 0]], x[self.segments[:, 1]]
        d = b - a
        L2 = jnp.sum(d * d, 1)
        nrm = jnp.stack([d[:, 1], -d[:, 0]], 1) / jnp.sqrt(L2)[:, None]
        xs = x[self.slaves]
        rel = xs[:, None, :] - a[None, :, :]
        xi = jnp.sum(rel * d[None], -1) / L2[None]
        g = jnp.sum(rel * nrm[None], -1)                                  # (s,k)
        inside = (xi >= 0) & (xi <= 1) & (g < 0) & (g > -self.max_pen)
        # pick the segment with the smallest |g| among candidates
        score = jnp.where(inside, -g, jnp.inf)
        k = jnp.argmin(score, 1)
        has = jnp.isfinite(jnp.min(score, 1))
        gs = jnp.take_along_axis(g, k[:, None], 1)[:, 0]
        xis = jnp.take_along_axis(xi, k[:, None], 1)[:, 0]
        fn = jnp.where(has, -jnp.asarray(self.stiffness) * gs, 0.0)                     # >= 0
        fvec = fn[:, None] * nrm[k]
        f = jnp.zeros_like(x).at[self.slaves].add(fvec)
        seg = jnp.asarray(self.segments)
        f = f.at[seg[k, 0]].add(-(1 - xis)[:, None] * fvec)
        f = f.at[seg[k, 1]].add(-xis[:, None] * fvec)
        return f, jnp.sum(fvec, 0)
