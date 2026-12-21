"""Independent checks of the shared-coordinate variational solver, no commercial HiDeNN claims."""

import unittest, torch
from hidennbench.tdgen.axis import AxisTD, forcing, amplitude, optimize_joint


class TestAxisTD(unittest.TestCase):
    def test_01_separable_q1_3d(self):
        m = AxisTD((2, 2, 2), modes=2)
        with torch.no_grad():
            for axis in m.axes:
                axis.coefficients.copy_(torch.tensor([[1.0, 2.0]]))
        pts = torch.tensor([[0.5, 0.5, 0.5], [0.0, 0.3, 0.8], [0.25, 0.25, 0.25]], dtype=torch.float64)
        torch.testing.assert_close(m(pts), pts.new_tensor([9.0, 0.0, 9 / 8]))
        # Integral of each hat squared=1/3 and of its derivative squared=4.
        self.assertAlmostEqual(float(m.energy(lambda x, y, z: x * 0).detach()), 0.5 * 81 * 3 * 4 / 9)

    def test_02_move_and_sign(self):
        m = AxisTD((4, 5), modes=3)
        a = m.axes[0]
        with torch.no_grad():
            a.log_width.copy_(torch.tensor([100.0, -100.0, 0.0, -40.0]))
        self.assertTrue((a.knots().diff() > 0).all())
        self.assertEqual(a.knots().tolist()[::4], [0, 1])
        self.assertEqual(len(a.log_width), 4)
        self.assertEqual(a.coefficients.shape, (3, 3))

    def test_03_variational_gradient(self):
        m = AxisTD((4, 4), modes=2)
        m.energy(forcing).backward()
        for axis in m.axes:
            for param, index in [(axis.log_width, 1), (axis.coefficients, (1, 1))]:
                expected = param.grad[index].item()
                with torch.no_grad():
                    eps = 1.0e-6
                    original = param[index].item()
                    param[index] = original + eps
                    high = m.energy(forcing)
                    param[index] = original - eps
                    low = m.energy(forcing)
                    param[index] = original
                self.assertAlmostEqual(expected, float((high - low) / (2 * eps)), places=8)

    def test_04_joint(self):
        m = AxisTD((5, 5), modes=3)
        unit = amplitude(m, forcing)
        run = optimize_joint(m, lambda x, y: forcing(x, y) / unit, 15)
        self.assertGreater(run["min_mode_change"], 1e-5)
        self.assertGreater(min(run["max_move"]), 1e-5)
        self.assertLess(run["last"], run["first"])

    def test_05_exact_load(self):
        # 2D: one unknown, tensor product of hats on 2x2 elements. K=8/3, f=1/4.
        m = AxisTD((2, 2), modes=1, movable=False)
        optimize_joint(m, lambda x, y: torch.ones_like(x), 70)
        self.assertAlmostEqual(
            m(torch.tensor([[0.5, 0.5]], dtype=torch.float64)).item(), 3 / 32, places=5
        )


if __name__ == "__main__":
    unittest.main()
