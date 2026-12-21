"""Float64 C-HiDeNN total-Lagrangian forces with cached reference gradients."""

import ctypes as ct
import subprocess
from hashlib import sha256
from pathlib import Path

import numpy as np

from ..interp.chidenn import CHiDeNN


def load_kernel(work):
    src = Path(__file__).with_suffix(".c")
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    lib = work / ("neo3d_" + sha256(src.read_bytes()).hexdigest()[:16] + ".so")
    if not lib.exists():
        subprocess.run(["cc", "-O3", "-fPIC", "-shared", str(src), "-lm", "-o", str(lib)], check=True)
    fn = ct.CDLL(str(lib)).neo3d
    fn.restype = ct.c_double
    fn.argtypes = [ct.c_int] * 3 + [ct.c_void_p] * 5 + [ct.c_double] * 2 + [ct.POINTER(ct.c_double)]
    return fn


class Neo3D:
    """Store element batches once. Cook uses symmetric 4-point integration.
    The default uses the repository's degree-4 rule for the housing.
    """

    def __init__(self, interp, c10, d1, work, *, dynamic=False):
        if not isinstance(interp, CHiDeNN) or interp.dim != 3 or min(c10, d1) <= 0:
            raise ValueError("Expected 3D C-HiDeNN and positive constants")
        self.fn = load_kernel(work)
        self.c10, self.d1 = c10, d1
        self.shape = interp.nodes.shape
        self.blocks = []
        if dynamic:
            it = self.dynamic_blocks(interp)
        else:
            it = interp.gradient_blocks(4)
        for idx, grad, w in it:
            self.blocks.append(
                (
                    np.ascontiguousarray(idx, dtype=np.int32),
                    np.ascontiguousarray(grad),
                    np.ascontiguousarray(w),
                )
            )
        self.args = [
            (len(i), g.shape[1], i.shape[1], i.ctypes.data, g.ctypes.data, w.ctypes.data)
            for i, g, w in self.blocks
        ]

    def dynamic_blocks(self, interp):
        # Stroud symmetric degree-2 rule. Sort by active patch width, then drop padding.
        bary = np.eye(4) / np.sqrt(5) + (1 - 1 / np.sqrt(5)) / 4
        size = interp.umask.sum(1)
        order = np.argsort(-size)
        vol = np.abs(interp.mesh.signed_volumes())
        self.volume = np.zeros(interp.n_nodes)
        diag = np.zeros_like(self.volume)
        for j in range(0, len(order), 256):
            el = order[j : j + 256]
            width = size[el[0]]
            pd = interp.evaluate(el.repeat(4), np.tile(bary, (len(el), 1)))
            w = np.repeat(vol[el, None] / 4, 4, axis=1)
            np.add.at(self.volume, pd.idx, pd.N * w.reshape(-1, 1))
            np.add.at(diag, pd.idx, pd.N**2 * w.reshape(-1, 1))
            yield interp.union[el, :width], pd.dN[:, :width].reshape(len(el), 4, width, 3), w
        self.mass_rule = "row_sum"
        self.row_min = float(self.volume.min())
        if self.row_min <= 1e-3 * self.volume.mean():
            self.volume = diag * (vol.sum() / diag.sum())
            self.mass_rule = "HRZ"
        if min(self.volume) <= 0 or not np.isclose(self.volume.sum(), vol.sum()):
            raise ValueError("Invalid lumped mass")

    def evaluate(self, u):
        u = np.ascontiguousarray(u, dtype=np.float64)
        if u.shape != self.shape:
            raise ValueError("Invalid displacement dimensions")
        out = np.zeros_like(u)
        energy = ct.c_double()
        min_j = min(
            self.fn(*args, u.ctypes.data, out.ctypes.data, self.c10, self.d1, ct.byref(energy))
            for args in self.args
        )
        if min_j <= 0 or not np.isfinite(energy.value):
            raise ArithmeticError("Inverted element or non-finite energy")
        return out, energy.value, min_j


def equilibrium(kernel, fixed, loads, factor, steps=4, tol=1e-6, max_iter=120):
    """Preconditioned BFGS with an initial-tangent solve and a work-based line search.

    Reuse the same SPD factorization through all increments. Update only with
    positive-curvature pairs, and check the true unpreconditioned residual.
    """
    free = np.setdiff1d(np.arange(loads.size), fixed)
    f = loads.ravel()[free]
    if steps < 1 or np.linalg.norm(f) == 0:
        raise ValueError("Expected positive steps and nonzero free loads")
    u = np.zeros(loads.shape, dtype=float)
    g = np.zeros_like(f)
    jmin = 1.0
    energy = 0.0
    pairs = []
    for increment in range(1, steps + 1):
        target = f * (increment / steps)
        r = g - target
        for i in range(max_iter + 1):
            relative = np.linalg.norm(r) / np.linalg.norm(target)
            if relative < tol:
                break
            if i == max_iter:
                raise RuntimeError(f"Equilibrium failed at {increment}, residual {relative}")
            # Two-loop recursion. The exact initial stiffness provides the scale.
            q = -r.copy()
            alpha = []
            for s, y, sy in reversed(pairs):
                alpha.append(s @ q / sy)
                q -= alpha[-1] * y
            d = factor(q)
            for s, y, sy in pairs:
                d += s * (alpha.pop() - y @ d / sy)
            slope = r @ d
            if not slope < 0:
                raise ArithmeticError("Non-descent direction")
            a = 1.0
            for _ in range(18):
                trial = u.copy()
                trial.ravel()[free] += a * d
                try:
                    force, stored, jmin = kernel.evaluate(trial)
                except ArithmeticError:
                    a *= 0.5
                    continue
                gv = force.ravel()[free]
                slope_new = (gv - target) @ d
                # At roundoff-scale potential changes rely on directional derivatives.
                if stored - energy - a * (target @ d) <= 1.0e-4 * a * slope or abs(slope_new) < 0.5 * abs(
                    slope
                ):
                    break
                a *= np.clip(-slope / max(1e-40, slope_new - slope), 0.15, 0.5)
            else:
                raise ArithmeticError("Line search failed")
            s, y = a * d, gv - g
            if s @ y > 0:
                pairs.append((s, y, s @ y))
                pairs = pairs[-40:]
            u, energy, g, r = trial, stored, gv, gv - target
            if i % 10 == 9:
                print(
                    "increment",
                    increment,
                    "iteration",
                    i + 1,
                    "residual",
                    np.linalg.norm(r) / np.linalg.norm(target),
                    flush=True,
                )
        yield u, dict(iterations=i, residual=float(relative), min_J=float(jmin), energy_Nmm=float(energy))
