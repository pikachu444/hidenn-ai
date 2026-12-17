"""Check the fused C-HiDeNN kernel against the independent autodiff path."""

import os
from pathlib import Path

import numpy as np
import pytest

from hidennbench import CHiDeNN, Discretization, Mesh
from hidennbench.materials import LinearElastic, NeoHookeanUncoupled
from hidennbench.solvers.neo3d import Neo3D, equilibrium

WORK = Path(os.environ.get("HIDENN_WORK_DIR", Path(__file__).resolve().parents[1] / "work")) / "nl"


@pytest.fixture(scope="module")
def block():
    # Subdivide a unit cube around its body diagonal.
    x = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float
    )
    e = [[0, i, j, 6] for i, j in [(1, 2), (2, 3), (3, 7), (7, 4), (4, 5), (5, 1)]]
    return CHiDeNN(Mesh(x, e), 1, 1, 1, "patch")


def test_neo3d_force_energy(block):
    mat = NeoHookeanUncoupled(2400.0, 0.38)
    d = Discretization(block, mat, 4)
    k = Neo3D(block, *mat.constants(), WORK)
    u = np.random.default_rng(23).normal(size=block.nodes.shape) * 0.07
    f, w, j = k.evaluate(u)
    assert j > 0
    np.testing.assert_allclose(f, d.internal_force(u), atol=1e-10, rtol=1e-11)
    np.testing.assert_allclose(w, d.energy(u), rtol=1e-11)
    np.testing.assert_allclose(f.sum(0), 0, atol=1e-10)
    with pytest.raises(ArithmeticError):
        k.evaluate(-2 * block.nodes)
    with pytest.raises(ValueError):
        k.evaluate(u[:-1])


def test_neo3d_mass_and_rigid_rotation(block):
    k = Neo3D(block, 1.0, 0.4, WORK, dynamic=True)
    R = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    f, w, j = k.evaluate(block.nodes @ (R - np.eye(3)))
    assert np.all(k.volume > 0)
    np.testing.assert_allclose(k.volume.sum(), 1.0)
    np.testing.assert_allclose(f, 0, atol=1e-11)
    np.testing.assert_allclose(w, 0, atol=1e-11)
    np.testing.assert_allclose(j, 1.0)


def test_neo3d_equilibrium(block):
    mat = NeoHookeanUncoupled(100.0, 0.3)
    k = Neo3D(block, *mat.constants(), WORK)
    zero = Discretization(block, LinearElastic(mat.E, mat.nu), 4)
    K = zero._linear_chidenn_3d(k.blocks).toarray()
    fixed = np.flatnonzero(np.repeat(block.nodes[:, 0] == 0, 3))
    free = np.setdiff1d(np.arange(K.shape[0]), fixed)

    def solve(v):
        return np.linalg.solve(K[np.ix_(free, free)], v)

    f = np.zeros_like(block.nodes)
    f[block.nodes[:, 0] > 0, 1] = 0.1
    d = Discretization(block, mat, 4)
    for i, (u, info) in enumerate(equilibrium(k, fixed, f, solve, steps=2), 1):
        assert info["residual"] < 1.0e-6
        np.testing.assert_array_equal(u.ravel()[fixed], 0.0)
        np.testing.assert_allclose(d.internal_force(u).ravel()[free], i / 2 * f.ravel()[free], atol=2.0e-7)


def test_coulomb_wall_projection(monkeypatch):
    import jax.numpy as jnp

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    from impact3d import wall_step

    v = jnp.array([[3.0, -2.0, 4.0], [1.0, -20.0, 1.0], [1.0, 1.0, 2.0], [3.0, -1.0, 4.0]])
    y = jnp.array([0.0, 0.0, 0.0, 2.0])
    np.testing.assert_allclose(
        wall_step(y, v, 1.0, 0.5), [[2.4, 0.0, 3.2], [0.0, 0.0, 0.0], [1.0, 1.0, 2.0], [3.0, -1.0, 4.0]]
    )
    np.testing.assert_allclose(wall_step(y, v, 1.0, 0.0)[:, [0, 2]], v[:, [0, 2]])
