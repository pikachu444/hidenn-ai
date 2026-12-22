from hidennbench.solvers.edge_gradient import derivatives
from hidennbench.shell_patch import derivatives as point
import numpy as np


def patch():
    x = np.array([[i, j, 0.0] for j in range(5) for i in range(9)])
    q = np.array([[k, k + 1, k + 10, k + 9] for k in range(36) if k % 9 != 8])
    return x, q


def test_flat_membrane_internal_balance():
    x, q = patch()

    def error(fn):
        p, i, g, a = fn(x, q)
        force = np.bincount(i, weights=g[:, 0] * np.repeat(a, np.diff(p)))
        return max(abs(force[(x[:, 0] > 0) & (x[:, 0] < 8)]))

    assert error(point) > 1.0e-3
    assert error(derivatives) < 1.0e-8


def test_metric_flat_patch_and_padded_triangle():
    x, q = patch()
    q = np.vstack([q[:-1], [34, 35, 44, 44], [34, 44, 43, 43]])
    p, i, g, a = derivatives(x, q)
    assert len(i) > 4 * len(q)
    np.testing.assert_allclose(np.add.reduceat(g, p[:-1]), 0, atol=1e-12)
    J = np.add.reduceat(x[i, :, None] * g[:, None, :], p[:-1], axis=0)
    np.testing.assert_allclose(
        J.transpose(0, 2, 1) @ J,
        np.broadcast_to(np.eye(2), (len(q), 2, 2)),
        atol=1.0e-10,
    )
    assert a.sum() == 32.0
