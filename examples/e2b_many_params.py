"""E2b - how the data-free TD surrogate and a data-driven surrogate scale with
the number of design variables D.

Problem: cantilever 4 x 1 (48 x 8 Q1 grid), clamped at x = 0, uniform top
pressure, plane stress. The beam is cut into D equal segments along x and the
Young's modulus of each segment is an independent design variable
th_d in [0.2, 5] (log-uniform), D = 2, 4, 8, 12.

* TD (data-free): CP form in x, y, th_1..th_D, loss = parameter-averaged
  potential energy, greedy enrichment + damped Newton
  (:mod:`hidennbench.td_nd`). No simulation data.
* POD + RBF (data-driven): N Q1 FEM runs at Sobol points, POD of the
  snapshots, cubic RBF of the POD coefficients. N = 8 ... 2048.

Accuracy: relative L2 displacement error against Q1 FEM on 100 random
test designs. Cost is reported in seconds and in "equivalent FEM solves".

    python examples/e2b_many_params.py [D ...]
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.stats import qmc

from hidennbench.q1fem import Q1Cantilever
from hidennbench.td import Grid1D
from hidennbench.td_nd import SegmentedCantileverTD

L, H, E0, NU, P = 4.0, 1.0, 1000.0, 0.3, 1.0
LO, HI = 0.2, 5.0
OUT = Path(__file__).resolve().parents[1] / "reports" / "e2b"


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def run(D, n_modes, n_test=100, newton=60):
    xs, ys = np.linspace(0, L, 49), np.linspace(0, H, 9)
    q1 = Q1Cantilever(xs, ys, E0, NU, H)
    rng = np.random.default_rng(100 + D)
    tests = np.exp(rng.uniform(np.log(LO), np.log(HI), (n_test, D)))
    t0 = time.perf_counter()
    ref = [q1.solve_segments(t, -P / L) for t in tests]
    t_fem = (time.perf_counter() - t0) / n_test
    out = dict(D=D, t_fem=t_fem, td=[], pod={})

    # ---------------- data-free TD
    td = SegmentedCantileverTD(L, H, E0, NU, P, D, Grid1D(xs), Grid1D(ys), Grid1D(np.linspace(1 / HI, 1 / LO, 9)))
    t0 = time.perf_counter()

    def cb(M, v):
        t = time.perf_counter() - t0
        e = [rel(td.predict(th, xs, ys), r) for th, r in zip(tests, ref)]
        out["td"].append(dict(modes=M, loss=v, t=t, mean=float(np.mean(e)), max=float(np.max(e)),
                              n_param=td.n_trainable()))
        print(D, "TD", json.dumps(out["td"][-1]), flush=True)

    td.fit_greedy(n_modes, add=2, all_sweeps=0, newton=newton, matrix_free=False, log=cb)

    # ---------------- data-driven POD + RBF
    sob = qmc.Sobol(D, scramble=True, seed=D)
    pts = sob.random(2048)
    for feat_name, feat in (("log", np.log), ("inv", lambda t: 1 / t)):
        out["pod"][feat_name] = []
        for N in (8, 16, 32, 64, 128, 256, 512, 1024, 2048):
            tr = np.exp(np.log(LO) + pts[:N] * (np.log(HI) - np.log(LO)))
            t0 = time.perf_counter()
            snaps = np.array([q1.solve_segments(t, -P / L).ravel() for t in tr])
            Uu, S, _ = np.linalg.svd(snaps.T, full_matrices=False)
            r = int(np.searchsorted(np.cumsum(S ** 2) / np.sum(S ** 2), 1 - 1e-12) + 1)
            coef = snaps @ Uu[:, :r]
            try:
                rbf = RBFInterpolator(feat(tr), coef, kernel="cubic", degree=1)
            except np.linalg.LinAlgError:
                continue
            t_off = time.perf_counter() - t0
            pr = (rbf(feat(tests)) @ Uu[:, :r].T).reshape(len(tests), *ref[0].shape)
            e = [rel(p, q) for p, q in zip(pr, ref)]
            out["pod"][feat_name].append(dict(N=N, t=t_off, mean=float(np.mean(e)), max=float(np.max(e)), rank=r))
            print(D, "POD", feat_name, json.dumps(out["pod"][feat_name][-1]), flush=True)
    return out


def main(Ds):
    OUT.mkdir(parents=True, exist_ok=True)
    modes = {2: 8, 4: 12, 8: 18, 12: 24}
    for D in Ds:
        res = run(D, modes.get(D, 2 * D))
        (OUT / f"D{D}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [2, 4, 8, 12])
