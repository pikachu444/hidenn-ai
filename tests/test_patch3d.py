"""3D patch tests: a linear displacement field must be reproduced exactly.

Unstructured tetrahedral mesh of a box from Gmsh. FEM: nodal Dirichlet data
on the whole boundary. C-HiDeNN: Nitsche on the whole boundary (nodal data
alone leaves the O(h) inconsistency documented in test_patch.py).
"""

import numpy as np
import pytest

from hidennbench import Dirichlet, Discretization
from hidennbench.interp.chidenn import CHiDeNN
from hidennbench.interp.fem import LinearFEM, QuadraticFEM
from hidennbench.materials import LinearElastic
from hidennbench.mesh_io import gmsh_mesh
from hidennbench.solvers.static import solve_linear

A = np.array([[1e-3, 2e-3, -1e-3], [0.5e-3, -1e-3, 3e-3], [2e-3, 1e-3, 1e-3]])


@pytest.fixture(scope="module")
def box():
    return gmsh_mesh(lambda g: g.model.occ.addBox(0, 0, 0, 1.0, 0.6, 0.4), h=0.25)


def _solve(it, nitsche):
    disc = Discretization(it, LinearElastic(1000.0, 0.3), quad_degree=4)
    f = np.zeros((it.n_nodes, 3))
    bf = it.mesh.boundary_facets()
    if nitsche:
        bc = Dirichlet()
        nit = [(bf, c, (lambda x, c=c: x @ A[c])) for c in range(3)]
    else:
        X = it.nodes
        on = np.unique(bf) if it.n_nodes == it.mesh.n_nodes else _all_boundary_nodes(it)
        bc = Dirichlet()
        for c in range(3):
            bc.items.append((on, c, 0.0))
        nit = None
        # nodal values differ per node: impose through a lifted solve
        u = np.zeros((it.n_nodes, 3))
        u[on] = X[on] @ A.T
        K = disc.linear_stiffness()
        fixed = (3 * on[:, None] + np.arange(3)).ravel()
        free = np.setdiff1d(np.arange(disc.n_dof), fixed)
        import scipy.sparse.linalg as spla
        uf = u.ravel()
        uf[free] = spla.spsolve(K[free][:, free].tocsc(), -K[free][:, fixed] @ uf[fixed])
        return uf.reshape(-1, 3)
    return solve_linear(disc, bc, f, nitsche=nit).u


def _all_boundary_nodes(it):
    X = it.nodes
    tol = 1e-9
    m = (np.abs(X[:, 0]) < tol) | (np.abs(X[:, 0] - 1.0) < tol) | (np.abs(X[:, 1]) < tol) \
        | (np.abs(X[:, 1] - 0.6) < tol) | (np.abs(X[:, 2]) < tol) | (np.abs(X[:, 2] - 0.4) < tol)
    return np.where(m)[0]


@pytest.mark.parametrize("kind", ["tet4", "tet10"])
def test_fem_patch_3d(box, kind):
    it = LinearFEM(box) if kind == "tet4" else QuadraticFEM(box)
    u = _solve(it, nitsche=False)
    err = np.abs(u - it.nodes @ A.T).max() / np.abs(A).max()
    assert err < 1e-9


@pytest.mark.parametrize("s,a,support", [(1, 2.5, "patch"), (2, 20.0, "element")])
def test_chidenn_patch_3d_nitsche(box, s, a, support):
    it = CHiDeNN(box, s=s, p=2, a=a, support=support)
    u = _solve(it, nitsche=True)
    err = np.abs(u - it.nodes @ A.T).max() / np.abs(A).max()
    assert err < 1e-4


def test_chidenn_streamed_stiffness(box):
    """Compare against the original JAX tangent and padded quadrature assembly."""
    it = CHiDeNN(box, s=1, p=2, a=2.5, support="patch")
    disc = Discretization(it, LinearElastic(2400., 0.38), quad_degree=2, thickness=1.7)
    fast = disc.linear_stiffness()
    assert fast.dtype == np.float64
    assert "qd" not in vars(disc)
    exact = disc.tangent(np.zeros_like(box.nodes))
    np.testing.assert_allclose(fast.toarray(), exact.toarray(), rtol=2e-11, atol=1e-9)
    np.testing.assert_allclose(fast.toarray(), fast.T.toarray(), rtol=2e-11, atol=1e-9)
    u = box.nodes @ A.T
    np.testing.assert_allclose(fast @ u.ravel(), disc.internal_force(u).ravel(), rtol=1e-9, atol=1e-9)
