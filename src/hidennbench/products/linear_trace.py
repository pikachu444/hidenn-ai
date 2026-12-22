"""Batched small-strain elasticity with one target-mesh trace per displacement component."""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from .nonlinear import edge_trace, constrained


def tetra_four():
    """Degree-two symmetric tetrahedral rule with unit-sum weights."""
    b = (5 - np.sqrt(5)) / 20
    return b + (1 - 4 * b) * np.eye(4), np.full(4, 0.25)


def gradients(it, ids, bary):
    """Compress zero-padded support before merging rows. Keep global vertex indices."""
    blocks = []
    for i in range(0, len(ids), 96):
        group = ids[i : i + 96]
        data = it.evaluate(np.repeat(group, len(bary)), np.tile(bary, (len(group), 1)))
        values = data.dN.transpose(0, 2, 1).reshape(-1, data.idx.shape[1])
        idx = np.repeat(data.idx, 3, axis=0)
        block = sp.csr_matrix(
            (values.ravel(), idx.ravel(), np.arange(len(idx) + 1) * idx.shape[1]),
            shape=(len(idx), it.n_nodes),
        )
        block.eliminate_zeros()
        blocks.append(block)
    return sp.vstack(blocks, format="csr")


def assemble(it, x, cells, free, young, poisson, rule=None, batch=4096):
    """Return the component-major reduced stiffness and the three trace maps.

    Straight sided geometry. Material arrays follow element order. Do not interpolate
    a phase label or average moduli on a patch spanning a material interface.
    """
    young, poisson = np.asarray(young), np.asarray(poisson)
    if young.shape != poisson.shape or young.shape != (len(cells),) or batch < 1:
        raise ValueError("one material per tetrahedron")
    if not ((young > 0) & (poisson > -1) & (poisson < 0.5) & np.isfinite(young)).all():
        raise ValueError("invalid elastic data")
    if free.shape != x.shape or free.dtype != bool:
        raise ValueError("component mask")
    trace, edges = edge_trace(it, x, cells)
    volumes = it.mesh.signed_volumes()
    if not (volumes > 0).all():
        raise ValueError("orientation")
    bary, weights = tetra_four() if rule is None else rule
    mu = young / (2 * (1 + poisson))
    lam = 2 * mu * poisson / (1 - 2 * poisson)
    # Store only six component blocks until all batches have been accumulated.
    blocks = [[None] * 3 for _ in range(3)]
    for start in range(0, len(cells), batch):
        ids = np.arange(start, min(len(cells), start + batch))
        grad = gradients(it, ids, bary)
        unique = {}
        reduced = []
        for mask in free.T:
            key = mask.tobytes()
            if key not in unique:
                P, G = constrained(trace, edges, grad, it, cells[ids], bary, mask)
                unique[key] = (P, [G[k::3] for k in range(3)])
            reduced.append(unique[key])
        L, M = [
            (volumes[ids, None] * v[ids, None] * weights).reshape(-1, 1)
            for v in (lam, mu)
        ]
        for i, (_, A) in enumerate(reduced):
            for j in range(i, 3):
                B = reduced[j][1]
                block = A[i].T @ B[j].multiply(L) + A[j].T @ B[i].multiply(M)
                if i == j:
                    for g in A:
                        block += g.T @ g.multiply(M)
                blocks[i][j] = block if start == 0 else blocks[i][j] + block
    for i in range(3):
        for j in range(i + 1, 3):
            blocks[j][i] = blocks[i][j].T
    return sp.bmat(blocks, format="csc"), [p for p, _ in reduced]


def load_solution(K, maps, force, solve=None):
    """Transfer external virtual work exactly, including loads on midside nodes."""
    if force.shape != (maps[0].shape[0], 3) or not np.isfinite(force).all():
        raise ValueError("load shape")
    rhs = np.concatenate([p.T @ v for p, v in zip(maps, force.T, strict=True)])
    if not np.linalg.norm(rhs) > 0:
        raise ValueError("zero active load")
    v = spsolve(K, rhs, permc_spec="MMD_AT_PLUS_A") if solve is None else solve(K, rhs)
    ratio = float(np.linalg.norm(K @ v - rhs) / np.linalg.norm(rhs))
    if not ratio < 1.0e-6:
        raise ArithmeticError("linear equilibrium")
    parts = np.split(v, np.cumsum([p.shape[1] for p in maps])[:-1])
    u = np.column_stack([p @ w for p, w in zip(maps, parts, strict=True)])
    np.testing.assert_allclose((force * u).sum(), rhs @ v, rtol=1.0e-9, atol=1.0e-12)
    return u, ratio
