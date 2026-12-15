"""Error metrics against a reference solution, matching the crashbench study.

Node displacement error (Crashtral's main metric): mean over the test model's
nodes of ||u_test - u_ref||_2, with u_ref interpolated from the reference
model at the test nodes' reference positions. Also max error, relative L2.
"""
from __future__ import annotations

import numpy as np

from .interp.base import Interpolant


def field_errors(ref_interp: Interpolant, u_ref: np.ndarray, X_test: np.ndarray, u_test: np.ndarray) -> dict:
    pd = ref_interp.at_points(X_test)
    ur = pd.interpolate(u_ref)
    e = np.linalg.norm(u_test - ur, axis=1)
    return dict(mean_disp_err=float(e.mean()), max_disp_err=float(e.max()),
                rel_L2=float(np.linalg.norm(u_test - ur) / max(np.linalg.norm(ur), 1e-300)))


def history_error(t_ref, y_ref, t, y) -> float:
    """Relative L2 error of a time history, reference interpolated to t."""
    yr = np.interp(t, t_ref, y_ref)
    return float(np.linalg.norm(y - yr) / max(np.linalg.norm(yr), 1e-300))
