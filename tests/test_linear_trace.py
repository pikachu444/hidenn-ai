import numpy as np
import pytest
from hidennbench import CHiDeNN, Mesh
from hidennbench.interp.fem import QuadraticFEM
from hidennbench.products.common_chidenn import SETTINGS, thermal_system
from hidennbench.products.linear_trace import assemble, load_solution
from hidennbench.simplex import simplex_rule


def small():
    mesh = Mesh(
        np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, -1.0]]),
        np.array([[0, 1, 2, 3], [0, 2, 1, 4]]),
    )
    q = QuadraticFEM(mesh)
    return (
        CHiDeNN(mesh, **SETTINGS),
        q.nodes,
        q.conn_q,
        np.array([200.0, 300.0]),
        np.array([0.3, 0.29]),
    )


def test_heterogeneous_assembly_matches_independent_gram():
    it, x, c, E, p = small()
    K, _ = assemble(it, x, c, np.ones_like(x, bool), E, p, simplex_rule(3, 2), batch=1)
    old, _ = thermal_system(it, E, p, np.zeros_like(E))
    order = np.arange(old.shape[0]).reshape(-1, 3).T.ravel()
    np.testing.assert_allclose(K.toarray(), old[order][:, order].toarray(), atol=1e-9)


def test_split_boundary_and_midpoint_work():
    it, x, c, E, p = small()
    free = np.repeat((x[:, 0] != 0)[:, None], 3, axis=1)
    free[x[:, 2] == 0, 2] = False
    K, P = assemble(it, x, c, free, E, p, batch=1)
    K2, _ = assemble(it, x, c, free, E, p, batch=2)
    np.testing.assert_allclose(K.toarray(), K2.toarray(), atol=1e-11)
    F = np.zeros_like(x)
    F[c[0, 4], 0] = 1
    u, r = load_solution(K, P, F)
    assert r < 1e-12 and not u[~free].any() and (u * F).sum() > 0
    with pytest.raises(ArithmeticError):
        load_solution(K, P, F, lambda K, f: f * 0)
    with pytest.raises(ValueError):
        assemble(it, x, c, free, E, -p * 10)
