import numpy as np
from hidennbench import Mesh, CHiDeNN
from hidennbench.interp.fem import QuadraticFEM
from hidennbench.products.nonlinear import pressure_body, constitutive, follower
from hidennbench.products.common_chidenn import SETTINGS


def problem(clamped=False):
    vertices = np.vstack([np.zeros(3), np.eye(3)])
    mesh = Mesh(vertices, np.array([[0, 1, 2, 3]]))
    it = CHiDeNN(mesh, **SETTINGS)
    fem = QuadraticFEM(mesh)
    x = fem.nodes
    free = np.ones_like(x, dtype=bool)
    if clamped:
        free[x[:, 2] == 0] = False
    face = fem.conn_q[:, [0, 3, 1, 7, 8, 4]]
    return (
        pressure_body(it, x, fem.conn_q, free, face, np.array([2.0]), 2000.0, 0.38),
        x,
        free,
    )


def test_rotation_does_not_generate_stress():
    R = np.array([[0.0, 1, 0], [-1, 0, 0], [0, 0, 1]])
    P, S = constitutive(R[None], 1400, 800)
    assert not P.any() and not S.any()


def test_tilted_pressure_and_total_derivative():
    body, x, _ = problem()
    v = np.zeros((4, 3))
    f, _ = follower(body.surface, v, False)
    np.testing.assert_allclose(f.sum(0), [0, 1, 0], atol=1e-12)
    v[1, 1] = 0.21
    f, _ = follower(body.surface, v, False)
    np.testing.assert_allclose(f.sum(0), [-0.21, 1, 0], atol=1e-12)
    rng = np.random.default_rng(42)
    v += rng.normal(size=v.shape) * 0.01
    dv = rng.normal(size=v.shape)
    r, K, _, _ = body.residual(v, tangent=True)
    step = 1e-6
    central = (body.residual(v + step * dv)[0] - body.residual(v - step * dv)[0]) / (
        2 * step
    )
    np.testing.assert_allclose(K @ dv.T.ravel(), central, rtol=1e-7, atol=1e-6)


def test_clamp_and_nonlinear_balance():
    body, x, free = problem(True)
    v = body.solve()
    assert np.max(abs(body.trace @ v)) > 0
    assert not (body.trace @ v)[~free].any()
    r, _, J, f = body.residual(v)
    assert J > 0 and np.linalg.norm(r) < 1e-6 * np.linalg.norm(f)


def test_uniform_heating_with_three_symmetry_planes():
    from hidennbench.products.nonlinear import thermal_solution

    vertices = np.vstack([np.zeros(3), np.eye(3)])
    mesh = Mesh(vertices, np.array([[0, 1, 2, 3]]))
    it = CHiDeNN(mesh, **SETTINGS)
    fem = QuadraticFEM(mesh)
    x = fem.nodes
    u, r = thermal_solution(it, x, fem.conn_q, x != 0, [1200.0], [800.0], [0.001])
    np.testing.assert_allclose(u, x * 0.001, atol=1e-15)
    assert r < 1e-10
