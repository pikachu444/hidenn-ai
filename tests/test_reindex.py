import numpy as np
import pytest
from hidennbench.products.reindex import quadratic_order


def fixture():
    v = np.vstack([np.zeros(3), np.eye(3)])
    c = np.array([[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]])
    return np.vstack([v, (v[[0, 1, 2, 0, 1, 2]] + v[[1, 2, 0, 3, 3, 3]]) / 2]), c


def test_load_and_constrained_midpoint_roundtrip():
    x, c = fixture()
    shuffle = np.array([0, 8, 1, 3, 4, 6, 2, 9, 7, 5])
    q = quadratic_order(x[shuffle], np.argsort(shuffle)[c])
    values = np.arange(30).reshape(10, 3)
    assert q.vertices == 4
    np.testing.assert_array_equal(q.restore(q.forward(values)), values)
    assert q.forward(shuffle == 8)[q.inverse[1]]
    assert np.sum(q.forward(values) ** 2) == np.sum(values**2)


def test_refuse_curved_or_ambiguous_edge():
    x, c = fixture()
    with pytest.raises(ValueError, match="inconsistent"):
        quadratic_order(x, np.vstack([c, c[:, [0, 1, 2, 3, 5, 4, 6, 7, 8, 9]]]))
    x[-1, 0] += 0.01
    with pytest.raises(ValueError, match="curved"):
        quadratic_order(x, c)
