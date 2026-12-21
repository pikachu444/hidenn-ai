"""Vector TD on the E8/E9 material mesh. Physical weak form in mm, N, MPa.
Zhang et al. §4 Eqs 43–47 supply separated axes, not this C3D10, thermal or NLGEOM extension.
"""

from pathlib import Path
import re, math
import numpy as np
import torch
from torch import nn
from .axis import Axis

EDGES = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))
FACES = ((0, 1, 2), (0, 3, 1), (1, 3, 2), (2, 3, 0))


def shape(lam):
    """Quadratic simplex, CalculiX edge order. Return N[q,n], dN/dxi[q,n,d]."""
    dim = lam.size(1) - 1
    eye = torch.eye(dim, dtype=lam.dtype)
    dl = torch.cat((-eye.sum(0, keepdim=True), eye), 0)
    values = [lam * (2 * lam - 1)]
    derivatives = [(4 * lam - 1)[..., None] * dl]
    for a, b in EDGES[: (3 if dim == 2 else 6)]:
        values.append(4 * (lam[:, a] * lam[:, b])[:, None])
        derivatives.append(
            4 * (lam[:, a, None] * dl[b] + lam[:, b, None] * dl[a])[:, None]
        )
    return torch.cat(values, 1), torch.cat(derivatives, 1)


def map_tet(coords, tets):
    """Four-point volume quadrature. Never replace det(J) with its absolute value."""
    b = (5 - math.sqrt(5)) / 20
    n, d = shape(b + (1 - 4 * b) * torch.eye(4, dtype=coords.dtype))
    local = coords[tets]
    jac = local.transpose(1, 2)[:, None] @ d[None]
    det = torch.linalg.det(jac)
    if not torch.isfinite(det).all() or det.min() <= 0:
        raise ValueError("inverted C3D10")
    grad = d[None] @ torch.linalg.inv(jac)
    return n, grad, det / 24.0


def deck_pressure(text, tets):
    """Read the actual *DLOAD facets, not a substitute concentrated force."""
    conn = []
    press = []
    for elem, side, p in re.findall(
        r"(?m)^\s*(\d+),\s*P([1-4]),\s*([0-9.+Ee-]+)", text
    ):
        a, b, c = FACES[int(side) - 1]
        edges = [
            next(4 + i for i, pair in enumerate(EDGES) if set(pair) == {i1, i2})
            for i1, i2 in ((a, b), (b, c), (c, a))
        ]
        conn.append(tets[int(elem) - 1, [a, b, c, *edges]])
        press.append(float(p))
    if not conn or len(set(press)) != 2:
        raise ValueError("two loaded patches required")
    return torch.stack(conn), torch.tensor(press, dtype=torch.float64)


def traction(x, conn, p):
    """Follower pressure times current surface area vector. Virtual work, no spurious df/dU U.
    Degree-4 six-point triangle rule integrates quadratic shapes times the cross product.
    """
    pts = []
    weights = []
    for a, w in (
        (0.445948490915965, 0.111690794839005),
        (0.091576213509771, 0.054975871827661),
    ):
        pts.extend([(a, a, 1 - 2 * a), (a, 1 - 2 * a, a), (1 - 2 * a, a, a)])
        weights.extend([w] * 3)
    n, d = shape(x.new_tensor(pts))
    tangents = x[conn].transpose(1, 2)[:, None] @ d
    area = torch.linalg.cross(tangents[..., 0], tangents[..., 1])
    f = n.T @ (area * x.new_tensor(weights)[None, :, None] * p[:, None, None])
    return torch.zeros_like(x).index_add(0, conn.flatten(), f.flatten(0, 1))


class Elastic:
    """E8 small strain eigenstrain. E9 Green strain and second Piola stress, follower DLOAD."""

    def __init__(self, x, tets, free, E, nu, thermal=None, pressure=None):
        self.x, self.tets, self.free = x, tets, free
        self.N, self.grad, self.dv = map_tet(x, tets)
        self.mu = (E / (2 * (1 + nu)))[:, None, None, None]
        self.lam = (E * nu / ((1 + nu) * (1 - 2 * nu)))[:, None, None, None]
        self.thermal = thermal
        self.pressure = pressure
        if (thermal is None) == (pressure is None):
            raise ValueError("one product load")
        if pressure is not None and traction(x, *pressure)[:, 2].sum() <= 0:
            raise ValueError("pressure orientation")

    def deformation(self, u):
        return u[self.tets].transpose(1, 2)[:, None] @ self.grad

    def energy(self, u):
        g = self.deformation(u)
        ident = torch.eye(3, dtype=u.dtype)
        eps = 0.5 * (g + g.transpose(-1, -2))
        if self.thermal is not None:
            eps = eps - self.thermal[:, None, None, None] * ident
        else:
            eps = eps + 0.5 * (g.transpose(-1, -2) @ g)
        trace = eps.diagonal(dim1=-2, dim2=-1).sum(-1)
        return (
            self.dv
            * (
                self.mu[..., 0, 0] * eps.square().sum((-1, -2))
                + 0.5 * self.lam[..., 0, 0] * trace.square()
            )
        ).sum()

    def load(self, u):
        return (
            traction(self.x + u, *self.pressure)
            if self.pressure is not None
            else torch.zeros_like(u)
        )

    def residual(self, u):
        trial = u.detach().requires_grad_()
        internal = torch.autograd.grad(self.energy(trial), trial)[0]
        return internal - self.load(u.detach())


class ProductAxis(Axis):
    """Free ends. Component constraints are applied at the product DOFs, never on the bounding box."""

    def __init__(self, n, m, g):
        super().__init__(n, m, True, g)
        self.ends = nn.Parameter(torch.ones(2, m, dtype=torch.float64))
        with torch.no_grad():
            self.coefficients.add_(1)

    def field(self):
        return torch.cat((self.ends[:1], self.coefficients, self.ends[1:]), 0)


class VectorTD(nn.Module):
    """Three spatial factors and six design axes per vector mode. All factors, knots and modes coupled."""

    def __init__(self, rank=4, seed=41):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.axes = nn.ModuleList(
            [ProductAxis(n, 3 * rank, g) for n in [8, 8, 6, 3, 3, 3, 3, 3, 3]]
        )
        self.amplitude = nn.Parameter(
            0.001 * torch.randn(rank, 3, generator=g, dtype=torch.float64)
        )

    def forward(self, xi, mu, free):
        if xi.shape[1] != 3 or mu.shape != (6,):
            raise ValueError("three coordinates, six design parameters")
        shape_field = math.prod(
            a.evaluate(xi[:, i]) for i, a in enumerate(self.axes[:3])
        )
        parameter = math.prod(
            a.evaluate(v.reshape(1)) for a, v in zip(self.axes[3:], mu, strict=True)
        )
        u = ((shape_field * parameter).view(len(xi), -1, 3) * self.amplitude).sum(1)
        return u.masked_fill(~free, 0.0)
