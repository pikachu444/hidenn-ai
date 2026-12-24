"""Space-parameter TD (tdgen.pgd) on small synthetic families."""
import itertools

import numpy as np
import scipy.sparse as sp

from hidennbench.tdgen.pgd import ParamDim, PGDSolver, SeparatedFamily, TabulatedTerm


def _spd(n, seed):
    r = np.random.default_rng(seed)
    A = sp.random(n, n, density=0.2, random_state=seed) + sp.eye(n) * 0
    A = A @ A.T + sp.eye(n) * n
    return sp.csr_matrix(A), r.standard_normal(n)


def _family():
    n = 40
    g = ParamDim("g", 0.5, 1.5, 4, geometric=True)
    e1 = ParamDim("e1", 1.0, 3.0, 4)
    e2 = ParamDim("e2", 0.5, 2.0, 4)
    K1, f1 = _spd(n, 1)
    K2, f2 = _spd(n, 2)
    # geometry-dependent operator, two affine moduli, load scaled by e2
    Kt = [TabulatedTerm([K1 * (1 + gv ** 2) for gv in g.nodes]), TabulatedTerm([K2 * gv for gv in g.nodes])]
    a = [[e1.nodes, np.ones(4)], [np.ones(4), e2.nodes]]
    ft = [np.stack([f1 * gv for gv in g.nodes]), np.stack([f2 for _ in g.nodes])]
    b = [[np.ones(4), np.ones(4)], [np.ones(4), e2.nodes]]
    fam = SeparatedFamily([g, e1, e2], Kt, a, ft, b)
    return fam, (K1, K2, f1, f2)


def test_pgd_converges_to_grid_solutions():
    fam, (K1, K2, f1, f2) = _family()
    res = PGDSolver(fam, K1 + K2, verbose=False).solve(max_modes=25, tol=1e-10)
    errs, errs_g = [], []
    for gv, e1, e2 in itertools.product(*[d.nodes for d in fam.dims]):
        K = (1 + gv ** 2) * e1 * K1 + gv * e2 * K2
        u = np.linalg.solve(K.toarray(), gv * f1 + e2 * f2)
        mu = np.array([[gv, e1, e2]])
        errs.append(np.linalg.norm(res.evaluate(fam, mu)[0] - u) / np.linalg.norm(u))
        errs_g.append(np.linalg.norm(res.evaluate_galerkin(fam, mu)[0] - u) / np.linalg.norm(u))
    assert max(errs) < 1e-3, max(errs)
    assert max(errs_g) < 1e-4, max(errs_g)
    e = [h["energy"] for h in res.history]
    assert all(b <= a + 1e-12 * abs(a) for a, b in zip(e, e[1:])), "energy must not increase"


def test_galerkin_accepts_dependent_modes():
    fam, (K1, K2, f1, f2) = _family()
    res = PGDSolver(fam, K1 + K2, verbose=False).solve(max_modes=3, tol=1e-10)
    mu = np.array([[d.nodes[0] for d in fam.dims]])
    expected = res.evaluate_galerkin(fam, mu)
    twice = [0, 1, 2, 2]
    res.U, res.F = res.U[twice], [f[twice] for f in res.F]
    res.Q, res.Fv = res.Q[:, :, twice][:, :, :, twice], res.Fv[:, :, twice]
    exact = np.linalg.solve

    def singular(*args):
        raise np.linalg.LinAlgError("Singular matrix")

    np.linalg.solve = singular
    try:
        actual = res.evaluate_galerkin(fam, mu)
    finally:
        np.linalg.solve = exact
    assert np.allclose(actual, expected, rtol=1e-8, atol=1e-10 * abs(expected).max())
