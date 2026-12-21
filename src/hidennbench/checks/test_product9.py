import unittest, torch
from hidennbench.tdgen.product import shape, EDGES, map_tet, Elastic, traction, VectorTD

D = torch.float64


def cell():
    corners = torch.cat((torch.zeros((1, 3), dtype=D), torch.eye(3, dtype=D)))
    return torch.cat(
        [corners, torch.stack([(corners[i] + corners[j]) * 0.5 for i, j in EDGES])]
    )


class Product(unittest.TestCase):
    def test_partition_and_affine(self):
        x = cell()
        n, g, dv = map_tet(x, torch.arange(10)[None])
        torch.testing.assert_close(n.sum(-1), torch.ones(4, dtype=D))
        torch.testing.assert_close(g.sum(-2), torch.zeros(1, 4, 3, dtype=D))
        torch.testing.assert_close(x.T @ g, torch.eye(3, dtype=D).expand(1, 4, 3, 3))
        self.assertAlmostEqual(float(dv.sum()), 1 / 6)
        with self.assertRaises(ValueError):
            map_tet(-x, torch.arange(10)[None])

    def fixture(self, heat):
        x = cell()
        props = [
            x,
            torch.arange(10)[None],
            torch.ones_like(x, dtype=torch.bool),
            torch.tensor([3.0e3], dtype=D),
            torch.tensor([0.25], dtype=D),
        ]
        kwargs = (
            dict(thermal=torch.tensor([0.01], dtype=D))
            if heat
            else dict(
                pressure=(
                    torch.tensor([[0, 1, 2, 4, 5, 6]]),
                    torch.tensor([6.0], dtype=D),
                )
            )
        )
        return Elastic(*props, **kwargs)

    def test_free_expansion(self):
        op = self.fixture(True)
        self.assertLess(float(op.residual(op.x * 0.01).norm()), 1.0e-12)
        self.assertGreater(float(op.residual(op.x * 0).norm()), 1.0)

    def test_rotation_and_follower(self):
        op = self.fixture(False)
        rot = torch.tensor(
            [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=D
        )
        u = op.x @ rot.T - op.x
        self.assertLess(float(op.energy(u)), 1.0e-24)
        torch.testing.assert_close(
            op.load(u).sum(0), torch.tensor([0.0, -3.0, 0.0], dtype=D)
        )
        torch.testing.assert_close(
            op.load(op.x).sum(0), torch.tensor([0.0, 0.0, 12.0], dtype=D)
        )

    def test_modes(self):
        model = VectorTD()
        generator = torch.Generator().manual_seed(111)
        free = torch.ones(51, 3, dtype=torch.bool)
        free[:4, 1] = False
        y = model(
            torch.rand(51, 3, dtype=D, generator=generator),
            torch.rand(6, dtype=D, generator=generator),
            free,
        )
        self.assertTrue((y[:4, 1] == 0).all())
        y.square().sum().backward()
        self.assertTrue(all(a.log_width.grad.norm() > 0 for a in model.axes))
        self.assertTrue((model.amplitude.grad.abs() > 0).all())
