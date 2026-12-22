"""C-HiDeNN in a total Lagrangian formulation, straight C3D10 input geometry.

The independent unknowns are vertex values. Interior gradients come from the
convolution basis. A quadratic edge lift makes the prescribed midside trace
compatible with the discrete homogeneous boundary. Surface virtual work is
transferred through the same trace operator as the displacement.
"""

from dataclasses import dataclass
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import spsolve
from ..simplex import bary_gradients, edges_of, simplex_rule
from .reindex import quadratic_order


def edge_trace(it, x, cells):
    """Matrix from convolution DOFs to the samples on every reference node."""
    order = quadratic_order(x, cells)
    if not np.array_equal(order.original, np.arange(len(x))):
        raise ValueError("apply quadratic_order first")
    n = it.n_nodes
    if n != order.vertices or not np.array_equal(it.mesh.elems, cells[:, :4]):
        raise ValueError("corner order")
    edges = np.empty((len(x) - n, 2), int)
    for k, (a, b) in enumerate(edges_of(3)):
        edges[cells[:, 4 + k] - n] = cells[:, [a, b]]
    parts = [sp.eye(n, format="csr")]
    for i in range(0, len(edges), 256):
        pair = edges[i : i + 256]
        target = x[pair].mean(1)[:, None]
        blocks = []
        for nodes in pair.T:
            w, _ = it._rpi(nodes, target, it.pmax)
            block = sp.csr_matrix(
                (
                    w[:, 0].ravel() * 0.5,
                    it.patch[nodes].ravel(),
                    np.arange(len(pair) + 1) * it.pmax,
                ),
                shape=(len(pair), n),
            )
            block.sum_duplicates()
            blocks.append(block)
        parts.append(blocks[0] + blocks[1])
    trace = sp.vstack(parts, format="csr")
    trace.eliminate_zeros()
    if np.max(abs(trace @ it.nodes - x)) > 6e-6:
        raise ValueError("linear reproduction")
    return trace, edges


def volume(it, cells, rule):
    """Flatten gradients in (element, integration point, spatial derivative) order."""
    bary, w = rule
    vol = it.mesh.signed_volumes()
    if not (vol > 0).all():
        raise ValueError("orientation")
    blocks = []
    for i in range(0, len(cells), 128):
        ids = np.arange(i, min(i + 128, len(cells)))
        data = it.evaluate(np.repeat(ids, len(w)), np.tile(bary, (len(ids), 1)))
        values = data.dN.transpose(0, 2, 1).reshape(-1, data.idx.shape[1])
        idx = np.repeat(data.idx, 3, axis=0)
        block = sp.csr_matrix(
            (values.ravel(), idx.ravel(), np.arange(len(idx) + 1) * idx.shape[1]),
            shape=(len(idx), it.n_nodes),
        )
        block.eliminate_zeros()
        blocks.append(block)
    return sp.vstack(blocks, format="csr"), (vol[:, None] * w).ravel()


def constrained(trace, edges, grad, it, cells, bary, free):
    """Replace boundary-edge trace by its linear interpolant in the trial AND test spaces."""
    n = it.n_nodes
    dofs = np.flatnonzero(free[:n])
    fixed_mid = np.flatnonzero(~free[n:])
    if len(fixed_mid) == 0:
        return trace[:, dofs], grad[:, dofs]
    if free[edges[fixed_mid]].any():
        raise ValueError("unpaired boundary constraint")
    # On the reduced DOFs the prescribed edge's linear interpolant vanishes.
    err = trace[n + fixed_mid][:, dofs]
    slots = np.full(len(free), -1, int)
    slots[n + fixed_mid] = np.arange(len(fixed_mid))
    elem, k = np.nonzero(slots[cells[:, 4:]] >= 0)
    a, b = np.asarray(edges_of(3))[k].T
    dL = bary_gradients(it.nodes[cells[elem, :4]])
    ii = np.arange(len(k))
    dh = 4 * (
        bary[:, a].T[:, :, None] * dL[ii, b, None, :]
        + bary[:, b].T[:, :, None] * dL[ii, a, None, :]
    )
    rows = elem[:, None] * len(bary) * 3 + np.arange(len(bary) * 3)
    cols = slots[cells[elem, k + 4]]
    lift = sp.coo_matrix(
        (dh.ravel(), (rows.ravel(), np.repeat(cols, rows.shape[1]))),
        shape=(grad.shape[0], len(fixed_mid)),
    ).tocsr()
    sample = trace[:, dofs].multiply(free[:, None]).tocsr()
    sample.eliminate_zeros()
    return sample, grad[:, dofs] - lift @ err


def pressure_surface(x, conn, pressure, trace):
    """Quadratic trace and two surface tangents for each ordered pressure face."""
    bary, weights = simplex_rule(2, 4)
    # Unit-sum weights, reference triangle area is one half.
    dl = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
    values = [bary * (2 * bary - 1)]
    deriv = [(4 * bary - 1)[:, :, None] * dl]
    for a, b in edges_of(2):
        values.append(4 * (bary[:, a] * bary[:, b])[:, None])
        deriv.append(4 * (bary[:, a, None] * dl[b] + bary[:, b, None] * dl[a])[:, None])
    N = np.hstack(values)
    d = np.concatenate(deriv, axis=1)
    index = conn.ravel()

    def assemble(vals):
        local = sp.kron(sp.eye(len(conn)), sp.csr_matrix(vals), format="csr")
        return local @ trace[index], local @ x[index]

    shape, _ = assemble(N)
    da, xa = assemble(d[:, :, 0])
    db, xb = assemble(d[:, :, 1])
    return shape, da, db, xa, xb, (0.5 * pressure[:, None] * weights).ravel()


def follower(surface, v, tangent):
    """Return reduced nodal forces and their generally nonsymmetric derivative."""
    N, da, db, xa, xb, p = surface
    a = xa + da @ v
    b = xb + db @ v
    f = N.T @ (p[:, None] * np.cross(a, b))
    if not tangent:
        return f, None
    cross = []
    for k in range(3):
        cross.append(
            N.T
            @ (
                da.multiply((p * b[:, k])[:, None])
                - db.multiply((p * a[:, k])[:, None])
            )
        )
    x, y, z = cross
    return f, sp.bmat([[None, z, -y], [-z, None, x], [y, -x, None]], format="csr")


def constitutive(F, lam, mu):
    eye = np.eye(3)
    green = (F.transpose(0, 2, 1) @ F - eye) * 0.5
    S = lam * np.trace(green, axis1=1, axis2=2)[:, None, None] * eye + 2 * mu * green
    return F @ S, S


def stiffness(G, F, S, weights, lam, mu):
    """d(F S)/dF including geometric stiffness, in component-major order."""
    eye = np.eye(3)
    B = F @ F.transpose(0, 2, 1)
    indices = np.arange(len(weights), dtype=np.int32)
    result = [[None] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(i, 3):
            outer = F[:, i, :, None] * F[:, j, None, :]
            C = lam * outer + mu * (
                outer.transpose(0, 2, 1) + B[:, i, j, None, None] * eye
            )
            if i == j:
                C += S
            block = sp.bsr_matrix(
                (C * weights[:, None, None], indices, np.arange(len(weights) + 1)),
                shape=(3 * len(weights),) * 2,
            )
            result[i][j] = G.T @ (block @ G)
            if i != j:
                result[j][i] = result[i][j].T
    return sp.bmat(result, format="csr")


@dataclass
class PressureBody:
    G: sp.csr_matrix
    trace: sp.csr_matrix
    dv: np.ndarray
    surface: tuple
    lam: float
    mu: float

    def residual(self, v, scale=1.0, tangent=False):
        F = np.eye(3) + (self.G @ v).reshape(-1, 3, 3).transpose(0, 2, 1)
        minimum = float(np.linalg.det(F).min())
        if not minimum > 0:
            raise ValueError("inverted configuration")
        P, S = constitutive(F, self.lam, self.mu)
        internal = self.G.T @ (P.transpose(0, 2, 1) * self.dv[:, None, None]).reshape(
            -1, 3
        )
        f, df = follower(self.surface, v, tangent)
        jac = None
        if tangent:
            jac = stiffness(self.G, F, S, self.dv, self.lam, self.mu) - scale * df
        return (internal - scale * f).T.ravel(), jac, minimum, f

    def solve(self, limit=14, tol=1e-6, report=None):
        """Full Newton with an updated pressure normal at every iterate."""
        v = np.zeros((self.trace.shape[1], 3))
        for i in range(limit + 1):
            r, _, J, f = self.residual(v)
            ratio = float(np.linalg.norm(r) / np.linalg.norm(f))
            if report:
                report(
                    dict(
                        iteration=i,
                        ratio=ratio,
                        min_J=J,
                        peak_mm=float(np.linalg.norm(v, axis=1).max()),
                    )
                )
            if not np.isfinite(ratio):
                raise ArithmeticError("nonfinite residual")
            if ratio <= tol:
                return v
            if i == limit:
                break
            _, K, _, _ = self.residual(v, tangent=True)
            update = spsolve(K.tocsc(), -r, permc_spec="MMD_AT_PLUS_A")
            v += update.reshape(3, -1).T
        raise ArithmeticError("nonlinear solve did not converge")


def pressure_body(it, x, cells, free, conn, pressures, E, nu):
    if not np.array_equal(free, np.repeat(free[:, :1], 3, axis=1)):
        raise ValueError("requires complete vertex clamps")
    b = (5 - np.sqrt(5)) / 20
    rule = (b + (1 - 4 * b) * np.eye(4), np.full(4, 0.25))
    trace, edges = edge_trace(it, x, cells)
    grad, dv = volume(it, cells, rule)
    trace, G = constrained(trace, edges, grad, it, cells, rule[0], free[:, 0])
    surface = pressure_surface(x, conn, pressures, trace)
    return PressureBody(
        G, trace, dv, surface, E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    )


def thermal_solution(it, x, cells, free, lam, mu, thermal, degree=2):
    """Linear thermal expansion with separate boundary lifts for x, y and z."""
    rule = simplex_rule(3, degree)
    trace, edges = edge_trace(it, x, cells)
    grad, dv = volume(it, cells, rule)
    # Split by displacement component. Each component has its own symmetry set.
    reduced = [
        constrained(trace, edges, grad, it, cells, rule[0], mask) for mask in free.T
    ]
    L, M, T = [
        np.repeat(np.asarray(v).reshape(-1), len(rule[1])) for v in (lam, mu, thermal)
    ]
    if not len(L) == len(M) == len(T) == len(dv):
        raise ValueError("one property per element")
    stress = dv * (3 * L + 2 * M) * T
    gradients = [[g[j::3] for j in range(3)] for _, g in reduced]
    force = np.concatenate([gradients[i][i].T @ stress for i in range(3)])
    blocks = [[None] * 3 for _ in range(3)]
    for i, A in enumerate(gradients):
        for j in range(i, 3):
            B = gradients[j]
            block = A[i].T @ B[j].multiply((dv * L)[:, None]) + A[j].T @ B[i].multiply(
                (dv * M)[:, None]
            )
            if i == j:
                for g in A:
                    block += g.T @ g.multiply((dv * M)[:, None])
            blocks[i][j] = block
            blocks[j][i] = block.T
    K = sp.bmat(blocks, format="csc")
    solution = spsolve(K, force, permc_spec="MMD_AT_PLUS_A")
    residual = np.linalg.norm(K @ solution - force) / np.linalg.norm(force)
    if not residual < 1e-6:
        raise ArithmeticError("thermal residual")
    vectors = np.split(solution, np.cumsum([P.shape[1] for P, _ in reduced])[:-1])
    u = np.column_stack([P @ v for (P, _), v in zip(reduced, vectors, strict=True)])
    if np.any(u[~free]):
        raise ArithmeticError("prescribed trace")
    return u, float(residual)
