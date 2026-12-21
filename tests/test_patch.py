"""Patch tests: a linear displacement field must be reproduced."""
import numpy as np
import pytest

from hidennbench import CHiDeNN, Dirichlet, Discretization, LinearFEM, rectangle
from hidennbench.interp.fem import QuadraticFEM
from hidennbench.materials import LinearElastic
from hidennbench.solvers.static import solve_linear


def exact(x):
    return np.column_stack([1e-3 * (x[:, 0] + 2 * x[:, 1]), 1e-3 * (-x[:, 0] + 0.5 * x[:, 1])])


def _perturbed_mesh(seed=0, n=6):
    m = rectangle(1.0, 1.0, n, n)
    rng = np.random.default_rng(seed)
    interior = np.setdiff1d(np.arange(m.n_nodes), np.unique(m.boundary_edges()))
    m.nodes[interior] += rng.uniform(-0.25, 0.25, (len(interior), 2)) / n
    return m


def _nodal_bc(it):
    bnd = it.nodes_where(lambda x: (np.abs(x - 0.5) > 0.5 - 1e-9).any(1))
    ue = exact(it.nodes)
    bc = Dirichlet()
    for i in bnd:
        bc.add([i], 0, ue[i, 0]).add([i], 1, ue[i, 1])
    return bc


@pytest.mark.parametrize("make", [LinearFEM, QuadraticFEM])
def test_fem_patch_exact(make):
    it = make(_perturbed_mesh())
    disc = Discretization(it, LinearElastic(1000.0, 0.3), quad_degree=4)
    u = solve_linear(disc, _nodal_bc(it), np.zeros_like(it.nodes)).u
    assert np.max(np.abs(u - exact(it.nodes))) < 1e-12


@pytest.mark.parametrize("s,p,a", [(1, 1, 1.5), (1, 2, 2.5), (2, 3, 2.5)])
def test_chidenn_patch_with_nitsche(s, p, a):
    m = _perturbed_mesh()
    it = CHiDeNN(m, s=s, p=p, a=a, support="patch")
    disc = Discretization(it, LinearElastic(1000.0, 0.3), quad_degree=6)
    be = m.boundary_edges()
    nit = [(be, 0, lambda x: exact(x)[:, 0]), (be, 1, lambda x: exact(x)[:, 1])]
    u = solve_linear(disc, Dirichlet(), np.zeros_like(m.nodes), nitsche=nit).u
    # not machine precision: C-HiDeNN functions are not polynomials, so Gauss
    # quadrature integrates them only approximately (as in all meshfree methods)
    assert np.max(np.abs(u - exact(m.nodes))) / 3e-3 < 1e-3
    pts = np.random.default_rng(1).uniform(0.05, 0.95, (50, 2))
    pd = it.at_points(pts)
    assert np.allclose(pd.interpolate(u), exact(pd.xy), atol=3e-6)


def test_chidenn_nodal_bc_is_not_consistent():
    """Documented finding: fixing boundary nodes only leaves an O(h) error."""
    m = _perturbed_mesh()
    it = CHiDeNN(m, s=1, p=2, a=2.5, support="patch")
    disc = Discretization(it, LinearElastic(1000.0, 0.3), quad_degree=6)
    u = solve_linear(disc, _nodal_bc(it), np.zeros_like(m.nodes)).u
    assert np.max(np.abs(u - exact(m.nodes))) / 3e-3 > 1e-5


def test_partition_of_unity_and_kronecker():
    m = _perturbed_mesh(3)
    it = CHiDeNN(m, s=2, p=2, a=2.0, support="patch")
    pd = it.quadrature(6)
    assert np.allclose(pd.N.sum(1), 1.0, atol=1e-10)
    assert np.allclose(pd.dN.sum(1), 0.0, atol=1e-8)
    nd = it.at_nodes()
    U = np.zeros((m.n_nodes, m.n_nodes))
    np.add.at(U, (np.arange(m.n_nodes)[:, None], nd.idx), nd.N)
    assert np.allclose(U, np.eye(m.n_nodes), atol=1e-9)
