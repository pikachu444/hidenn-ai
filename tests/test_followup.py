"""Verification of the small-strain update and the flat shell formulation."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import flat_shell as shell
from housing_indent import NU, E, H, Plasticity, Y, radial_return

from hidennbench import CHiDeNN, Discretization, Mesh
from hidennbench.materials import LinearElastic


def test_yield_and_gradient():
    strain = np.array([np.eye(3) * 0.003, np.diag([0.025, -0.01, -0.005])])
    plastic = np.zeros_like(strain)
    ep = np.zeros(2)
    _w, s, dp, dg = radial_return(strain, plastic, ep)
    np.testing.assert_allclose(s[0], np.eye(3) * E * 0.003 / (1 - 2 * NU))
    np.testing.assert_allclose(np.trace(dp, axis1=1, axis2=2), 0, atol=1e-14)
    assert dg[0] == 0 and dg[1] > 0
    dev = s[1] - np.trace(s[1]) * np.eye(3) / 3
    np.testing.assert_allclose(np.linalg.norm(dev) * np.sqrt(1.5), Y + H * dg[1])
    np.testing.assert_allclose(np.sqrt(2 / 3) * np.linalg.norm(dp[1]), dg[1])
    _, s2, _, dg2 = radial_return(strain, dp, dg)
    np.testing.assert_allclose(s2, s, atol=1.0e-12)
    np.testing.assert_allclose(dg2, 0, atol=1.0e-12)
    a = np.random.default_rng(12).normal(size=strain.shape)
    a = 0.5 * (a + a.swapaxes(1, 2))
    h = 1.0e-7

    def energy(offset):
        return radial_return(strain + offset * a, plastic, ep)[0]

    np.testing.assert_allclose((energy(h) - energy(-h)) / (2 * h), (a * s).sum((1, 2)), rtol=1.0e-7)


def test_elastic_and_plastic_assembly():
    x = np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
    e = np.array([[0, i, j, 6] for i, j in [(1, 2), (2, 3), (3, 7), (7, 4), (4, 5), (5, 1)]])
    it = CHiDeNN(Mesh(x, e), 1, 1, 1, "patch")
    blocks = list(it.gradient_blocks(2))
    K = Discretization(it, LinearElastic(E, NU), 2)._linear_chidenn_3d(blocks)
    kernel = Plasticity(blocks, len(x))
    v = np.random.default_rng(3).normal(size=x.shape)
    u = v * 1.0e-5
    f, w = kernel.integrate(u)
    np.testing.assert_allclose(K @ u.ravel(), f.ravel(), atol=1.0e-12)
    np.testing.assert_allclose(2 * w, np.sum(u * f))
    f, w = kernel.integrate(0.02 * v)
    assert np.max(kernel.ep) == 0
    h = 1.0e-7
    dw = (kernel.integrate((0.02 + h) * v)[1] - kernel.integrate((0.02 - h) * v)[1]) / (2 * h)
    np.testing.assert_allclose(dw, np.sum(f * v), rtol=1.0e-7)
    kernel.integrate(0.02 * v, True)
    assert kernel.ep.max() > 0


def test_flat_shell():
    mesh, _, f = shell.geometry(4)
    it = CHiDeNN(mesh, 1, 2, 2.5, "patch")
    K = shell.shell_matrix(it)
    x, y = mesh.nodes.T
    z = np.zeros_like(x)
    o = np.ones_like(x)
    np.testing.assert_allclose((K - K.T).data, 0, atol=1.0e-9)
    for rigid in (
        [o, z, z, z, z],
        [z, o, z, z, z],
        [z, z, o, z, z],
        [-y, x, z, z, z],
        [z, z, x, -o, z],
        [z, z, y, z, -o],
    ):
        np.testing.assert_allclose(K @ np.concatenate(rigid), 0, atol=1.0e-7)
    bend = np.concatenate([z, z, x**2 / 2, -x, z])
    np.testing.assert_allclose(
        bend @ (K @ bend), shell.E * shell.T**3 / (12 * (1 - shell.NU**2)) * 60 * 20, rtol=1e-7
    )
    np.testing.assert_allclose(f.sum(0), [0.1, 0], atol=1e-12)
    sol, _info = shell.shell_ch(4)
    np.testing.assert_allclose(sol[:, 0].reshape(5, -1), sol[:, 0].reshape(5, -1)[::-1], atol=1e-8)
    np.testing.assert_allclose(sol[:, 1].reshape(5, -1), -sol[:, 1].reshape(5, -1)[::-1], atol=1e-8)


def test_curved_t10_sampling():
    from housing_indent import interpolate_t10

    from hidennbench.simplex import edges_of

    corners = np.vstack((np.zeros(3), np.eye(3)))
    x = np.vstack([corners, *[(corners[i] + corners[j]) / 2 for i, j in edges_of(3)]])
    x[4, 1] = -0.07
    er = np.arange(10).reshape(1, -1)
    f = x * 2 + 1
    queries = np.array([[0.5, -0.07, 0], [0.2, 0.2, 0.2], [2, 2, 2]])
    actual, keep = interpolate_t10(queries, x, er, f)
    np.testing.assert_array_equal(keep, [True, True, False])
    np.testing.assert_allclose(actual, 2 * queries[:2] + 1, atol=1.0e-9)
