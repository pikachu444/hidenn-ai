"""Zhang, Lu, Tang & Liu, arXiv:2105.06363v1, §§2.2,4 Eqs. (22)–(25),(43)–(47).
Tensor-product H1 trial space for a scalar on an orthogonal box. No product FE mesh mapping is assumed.
"""

import torch
from torch import nn
from math import prod
from numpy.polynomial.legendre import leggauss


class Axis(nn.Module):
    """One set of movable nodes shared by every mode, §4 Eq. (47). Fixed homogeneous end values."""

    def __init__(self, elements, modes, movable, generator, limit=(0.0, 1.0), min_fraction=0.03):
        super().__init__()
        if elements < 2 or modes < 1 or limit[1] <= limit[0] or not 0 < min_fraction < 1:
            raise ValueError("axis configuration")
        self.limit = limit
        self.minimum = min_fraction
        self.log_width = nn.Parameter(torch.zeros(elements, dtype=torch.float64), requires_grad=movable)
        self.coefficients = nn.Parameter(
            0.07 * torch.randn(elements - 1, modes, dtype=torch.float64, generator=generator)
        )

    def knots(self):
        """Positive element widths with a fixed total. Softmax is an explicit implementation choice."""
        start, stop = self.limit
        widths = (1 - self.minimum) * self.log_width.softmax(0) + self.minimum / len(self.log_width)
        inside = start + (stop - start) * widths.cumsum(0)[:-1]
        return torch.cat([inside.new_tensor([start]), inside, inside.new_tensor([stop])])

    def field(self):
        return nn.functional.pad(self.coefficients, (0, 0, 1, 1))

    def evaluate(self, x):
        """Piecewise linear 1D HiDeNN shape functions on adjacent knots, Eqs. (22)–(25)."""
        nodes = self.knots()
        if (x < nodes[0]).any() or (x > nodes[-1]).any():
            raise ValueError("outside domain")
        elem = (
            torch.searchsorted(nodes.detach(), x.detach().contiguous(), right=True).clamp(
                1, len(nodes) - 1
            )
            - 1
        )
        local = ((x - nodes[elem]) / (nodes[elem + 1] - nodes[elem])).unsqueeze(-1)
        v = self.field()
        return v[elem] * (1 - local) + v[elem + 1] * local

    def gauss(self, xi, weight):
        """§4 Eq. (47). Differentiate basis, Jacobians, source locations and shared knots together."""
        nodes = self.knots()
        h = nodes.diff()[:, None]
        v = self.field()
        theta = (xi + 1) / 2
        x = nodes[:-1, None] + theta * h
        w = h * weight / 2
        values = v[:-1, None, :] + theta[None, :, None] * v.diff(dim=0)[:, None, :]
        slope = (v.diff(dim=0) / h)[:, None, :].expand_as(values)
        return x.flatten(), w.flatten(), values.flatten(0, 1), slope.flatten(0, 1)


class AxisTD(nn.Module):
    """Σ_q X_q(x) Y_q(y) [Z_q(z)]. Full rank is fixed before any step, no greedy enrichment."""

    def __init__(self, elements=(8, 8), modes=3, movable=True, seed=41, quadrature=4, limits=None):
        super().__init__()
        if len(elements) not in (2, 3) or quadrature < 2:
            raise ValueError("2D or 3D and quadrature >=2")
        gen = torch.Generator().manual_seed(seed)
        limits = limits or [(0.0, 1.0)] * len(elements)
        self.axes = nn.ModuleList(
            Axis(n, modes, movable, gen, box) for n, box in zip(elements, limits, strict=True)
        )
        xi, w = leggauss(quadrature)
        self.register_buffer("xi", torch.from_numpy(xi))
        self.register_buffer("weights", torch.from_numpy(w))

    def forward(self, points):
        if points.shape[-1] != len(self.axes):
            raise ValueError("point dimension")
        values = prod(axis.evaluate(points[..., j]) for j, axis in enumerate(self.axes))
        return values.sum(-1)

    def energy(self, source):
        """Poisson Π = 0.5 ∫ |∇u|² − ∫ bu. Full quadrature, no detached geometry or frozen prior modes."""
        data = [a.gauss(self.xi, self.weights) for a in self.axes]
        coords = torch.meshgrid(*(r[0] for r in data), indexing="ij")
        with_weight = [r[1] for r in data]
        mass = [v.T @ (w[:, None] * v) for _, w, v, g in data]
        stiffness = [g.T @ (w[:, None] * g) for _, w, v, g in data]
        strain = sum(
            prod(stiffness[j] if j == i else mass[j] for j in range(len(data))).sum()
            for i in range(len(data))
        )
        letters = "ijk"[: len(data)]
        equation = ",".join([letters] + [idx + "q" for idx in letters] + list(letters)) + "->"
        external = torch.einsum(equation, source(*coords), *[r[2] for r in data], *with_weight)
        return 0.5 * strain - external


def optimize_joint(model, source, iterations):
    """One joint optimizer, all factors and all movable knots. Small variational unit problems only."""
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.LBFGS(
        params,
        max_iter=iterations,
        history_size=30,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-10,
        tolerance_change=1e-13,
    )
    initial = [a.knots().detach() for a in model.axes]
    modes = [a.coefficients.detach().clone() for a in model.axes]
    history = []

    def closure():
        opt.zero_grad(set_to_none=True)
        energy = model.energy(source)
        energy.backward()
        if not torch.isfinite(energy) or not all(
            p.grad is not None and p.grad.isfinite().all() for p in params
        ):
            raise ArithmeticError("invalid variational derivative")
        history.append(float(energy.detach()))
        return energy

    opt.step(closure)
    closure()
    return dict(
        first=history[0],
        last=history[-1],
        evaluations=len(history),
        iterations=opt.state[params[0]]["n_iter"],
        max_gradient=max(float(p.grad.abs().max()) for p in params),
        max_move=[float((a.knots().detach() - x).abs().max()) for a, x in zip(model.axes, initial)],
        min_mode_change=min(
            float((a.coefficients.detach() - v).norm(dim=0).min()) for a, v in zip(model.axes, modes)
        ),
    )


def exact(x, y):
    """Manufactured smooth, off-centre solution for derivative checks. Not a product benchmark."""
    return x * (1 - x) * torch.exp(-8 * x) * y * (1 - y) * torch.exp(-3 * y)


def forcing(x, y):
    def minus_second(x, a):
        return 2 + 2 * a * (1 - 2 * x) - a * a * x * (1 - x)

    return torch.exp(-8 * x - 3 * y) * (
        minus_second(x, 8) * y * (1 - y) + x * (1 - x) * minus_second(y, 3)
    )


def amplitude(model, source):
    """Non-dimensionalization by RMS force and the box Laplacian's first eigenvalue.
    Computed once, before any optimization, with no reference displacement.
    """
    with torch.no_grad():
        data = [axis.gauss(model.xi, model.weights) for axis in model.axes]
        axes = torch.meshgrid(*(r[0] for r in data), indexing="ij")
        weights = prod(torch.meshgrid(*(r[1] for r in data), indexing="ij"))
        rms = ((weights * source(*axes).square()).sum() / weights.sum()).sqrt()
        eigenvalue = sum((torch.pi / (a.limit[1] - a.limit[0])) ** 2 for a in model.axes)
        return float(rms / eigenvalue) if rms > 0 else 1.0


def check(scaled=True):
    grid = torch.linspace(0, 1, 101, dtype=torch.float64)
    x, y = torch.meshgrid(grid, grid, indexing="ij")
    truth = exact(x, y)
    results = {}
    for move in (False, True):
        model = AxisTD((8, 8), modes=2, movable=move, quadrature=5)
        factor = amplitude(model, forcing) if scaled else 1.0
        run = optimize_joint(model, lambda x, y: forcing(x, y) / factor, 300)
        run.update(output_scale=factor, physical_energy=run["last"] * factor**2)
        with torch.no_grad():
            error = (factor * model(torch.stack((x, y), -1)) - truth).norm() / truth.norm()
            run.update(relative_pct=float(error) * 100, knots=[a.knots().tolist() for a in model.axes])
        results["movable" if move else "fixed"] = run
    return results
