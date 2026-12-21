import numpy as np
from hidennbench import Mesh, CHiDeNN, Discretization
from hidennbench.materials import LinearElastic
from hidennbench.products.common_chidenn import thermal_system, sample_c3d10, SETTINGS
from hidennbench.interp.fem import QuadraticFEM
from scipy.spatial import Delaunay


def mesh():
    x = np.random.default_rng(448).random((15,3))
    return Mesh(x, Delaunay(x).simplices.copy())


def test_thermal():
    m = mesh()
    it = CHiDeNN(m, **SETTINGS)
    E = np.linspace(2000., 130000., m.n_elems)
    nu = np.linspace(.25, .38, m.n_elems)
    eps = np.linspace(-.002, -.0001, m.n_elems)
    K, f = thermal_system(it, E, nu, eps)
    d = Discretization(it, LinearElastic(1., .3), quad_degree=2)
    np.testing.assert_allclose(K.toarray(), d.linear_stiffness(E,nu).toarray(), rtol=1e-9, atol=1e-7)
    np.testing.assert_allclose(f, d.eigenstrain_load(eps[:,None,None]*np.eye(3), E,nu).ravel(), atol=1e-10)
    np.testing.assert_allclose(f.reshape(-1,3).sum(0), 0., atol=1e-9)


def test_c3d10():
    m = mesh()
    q = QuadraticFEM(m)
    it = CHiDeNN(m, **SETTINGS)
    u = 1.25*m.nodes - [0.1, 0.2, 0.3]
    got = sample_c3d10(it,u,q.nodes,q.conn_q)
    np.testing.assert_allclose(got, 1.25*q.nodes - [0.1, 0.2, 0.3], atol=1e-11)
