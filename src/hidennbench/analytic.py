"""Closed-form reference solutions."""

from __future__ import annotations

import numpy as np


def kirsch(xy: np.ndarray, a: float, s0: float, E: float, nu: float, plane: str = "strain"):
    """Infinite plate with a circular hole (radius a) under remote sigma_xx = s0.

    Returns displacement (n,2) and stress (n,2,2). Plane strain kappa = 3 - 4 nu.
    """
    x, y = xy[:, 0], xy[:, 1]
    r = np.hypot(x, y)
    t = np.arctan2(y, x)
    mu = E / (2 * (1 + nu))
    kap = 3 - 4 * nu if plane == "strain" else (3 - nu) / (1 + nu)
    ra2, ra4 = (a / r) ** 2, (a / r) ** 4
    sxx = s0 * (1 - ra2 * (1.5 * np.cos(2 * t) + np.cos(4 * t)) + 1.5 * ra4 * np.cos(4 * t))
    syy = s0 * (-ra2 * (0.5 * np.cos(2 * t) - np.cos(4 * t)) - 1.5 * ra4 * np.cos(4 * t))
    sxy = s0 * (-ra2 * (0.5 * np.sin(2 * t) + np.sin(4 * t)) + 1.5 * ra4 * np.sin(4 * t))
    c = s0 * a / (8 * mu)
    ux = c * (r / a * (kap + 1) * np.cos(t) + 2 * a / r * ((1 + kap) * np.cos(t) + np.cos(3 * t))
              - 2 * (a / r) ** 3 * np.cos(3 * t))
    uy = c * (r / a * (kap - 3) * np.sin(t) + 2 * a / r * ((1 - kap) * np.sin(t) + np.sin(3 * t))
              - 2 * (a / r) ** 3 * np.sin(3 * t))
    sig = np.stack([np.stack([sxx, sxy], -1), np.stack([sxy, syy], -1)], -2)
    return np.column_stack([ux, uy]), sig
