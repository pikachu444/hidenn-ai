"""HiDeNN with trainable nodal positions (r-adaptivity).

The original HiDeNN papers (Zhang et al., Comput. Mech. 2021; Saha et al.,
CMAME 2021) write the linear FE shape functions as a small neural network
whose weights and biases are functions of the nodal coordinates. Making the
coordinates trainable and minimising the total potential energy over both the
nodal displacements u and the coordinates X moves nodes toward regions of high
gradient: classical r-adaptivity, obtained "for free" from autodiff.

For a linear elastic body with fixed loads, the discrete solution u(X)
minimises Pi for a given mesh, and

    Pi(u(X), X) = Pi_exact + 1/2 ||u - u_h(X)||_E^2,

so lowering the minimum energy is the same as lowering the energy-norm error.
By the envelope theorem dPi*/dX = dPi/dX at fixed u, which we obtain with
JAX. Each "training" iteration is therefore one linear FE solve plus one
autodiff gradient - this is the loss-minimisation loop the papers describe,
written in the cheapest exact form.
"""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from .interp.fem import LinearFEM
from .mechanics import Discretization
from .mesh import Mesh
from .solvers.static import solve_linear

jax.config.update("jax_enable_x64", True)


def _t3_strain_energy(X, u, elems, psi, thickness):
    x0, x1, x2 = X[elems[:, 0]], X[elems[:, 1]], X[elems[:, 2]]
    det = (x1[:, 0] - x0[:, 0]) * (x2[:, 1] - x0[:, 1]) - (x2[:, 0] - x0[:, 0]) * (x1[:, 1] - x0[:, 1])
    dN = jnp.stack([
        jnp.stack([x1[:, 1] - x2[:, 1], x2[:, 0] - x1[:, 0]], -1),
        jnp.stack([x2[:, 1] - x0[:, 1], x0[:, 0] - x2[:, 0]], -1),
        jnp.stack([x0[:, 1] - x1[:, 1], x1[:, 0] - x0[:, 0]], -1)], 1) / det[:, None, None]
    F = jnp.eye(2) + jnp.einsum("esi,esj->eij", u[elems], dN)
    return thickness * jnp.sum(0.5 * det * jax.vmap(psi)(F))


def r_adapt(mesh: Mesh, material, bc_fn, load_fn, movable: np.ndarray, n_iter: int = 150,
            lr: float = 0.02, min_area_ratio: float = 0.2, log_every: int = 10):
    """Optimise interior node positions of a T3 mesh.

    bc_fn(interp) -> Dirichlet, load_fn(disc) -> f_ext. ``movable``: node ids
    allowed to move. ``lr`` is relative to the local element size.
    Returns (adapted mesh, history list of (iter, Pi*, seconds)).
    """
    m = Mesh(mesh.nodes.copy(), mesh.elems.copy(), dict(mesh.node_sets), dict(mesh.edge_sets))
    area0 = np.abs(m.signed_areas())
    h = m.char_length()
    elems = jnp.asarray(m.elems)
    grad_X = jax.jit(jax.grad(lambda X, u: _t3_strain_energy(X, u, elems, material.psi, 1.0)))
    opt = optax.adam(lr * h)
    mask = np.zeros_like(m.nodes)
    mask[movable] = 1.0
    state = opt.init(jnp.asarray(m.nodes))
    hist, t0 = [], time.perf_counter()
    best = (np.inf, m.nodes.copy())
    for k in range(n_iter + 1):
        disc = Discretization(LinearFEM(m), material, quad_degree=1)
        f = load_fn(disc)
        u = solve_linear(disc, bc_fn(disc.interp), f).u
        pi = 0.5 * float(np.sum(disc.internal_force(u) * u)) - float(np.sum(f * u))
        # Pi* = -1/2 f.u for linear problems with homogeneous BCs
        if pi < best[0]:
            best = (pi, m.nodes.copy())
        if k % log_every == 0 or k == n_iter:
            hist.append((k, pi, time.perf_counter() - t0))
        if k == n_iter:
            break
        g = np.asarray(grad_X(jnp.asarray(m.nodes), jnp.asarray(u))) * mask
        upd, state = opt.update(jnp.asarray(g), state)
        trial = m.nodes + np.asarray(upd)
        # reject steps that collapse or invert elements
        step = 1.0
        while step > 1e-3:
            cand = m.nodes + step * (trial - m.nodes)
            if np.all(m.signed_areas(cand) > min_area_ratio * area0):
                break
            step *= 0.5
        m.nodes = cand
    m.nodes = best[1]
    return m, hist
