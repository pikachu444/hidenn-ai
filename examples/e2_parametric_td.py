"""E2 - parametric linear statics: data-free TD surrogate vs data-driven surrogate.

Problem: bi-material cantilever (4 x 1, clamped at x = 0), top-half stiffness
ratio th1 in [0.2, 5], Gaussian pressure of total force 1 centred at
th2 in [0.5, 3.5]. One TD solve gives u(x, y, th1, th2) for every
(th1, th2) without any simulation data ("no pre-training"). We compare with:

* Q1 FEM solved per query (the reference, same spatial space),
* a data-driven surrogate (POD of N FEM snapshots + cubic RBF interpolation
  of the POD coefficients over the parameters), trained on N = 4 ... 81 runs:
  the "pre-trained" approach the HiDeNN-AI marketing contrasts with.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import RBFInterpolator

from hidennbench.q1fem import Q1Cantilever
from hidennbench.td import Grid1D, ParametricCantileverTD

L, H, E0, NU, P, W = 4.0, 1.0, 1000.0, 0.3, 1.0, 0.25
TH1, TH2 = (0.2, 5.0), (0.5, 3.5)
OUT = Path(__file__).resolve().parents[1] / "reports" / "e2"


def test_set(n=6, seed=7):
    rng = np.random.default_rng(seed)
    return np.column_stack([np.exp(rng.uniform(np.log(TH1[0]), np.log(TH1[1]), n * n)),
                            rng.uniform(*TH2, n * n)])


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main(n_modes=12):
    OUT.mkdir(parents=True, exist_ok=True)
    xs, ys = np.linspace(0, L, 33), np.linspace(0, H, 9)
    q1 = Q1Cantilever(xs, ys, E0, NU, H)
    tests = test_set()
    t0 = time.perf_counter()
    ref = [q1.solve(a, b, P, W) for a, b in tests]
    t_fem = (time.perf_counter() - t0) / len(tests)

    # ---------------- data-free TD
    g1 = Grid1D(np.geomspace(*TH1, 17))
    g2 = Grid1D(np.linspace(*TH2, 33))
    td = ParametricCantileverTD(L, H, E0, NU, P, W, Grid1D(xs), Grid1D(ys), g1, g2, n_modes=n_modes)
    log = []
    t0 = time.perf_counter()

    def cb(M, v, it):
        err = [rel(td.predict(a, b, xs, ys), r) for (a, b), r in zip(tests, ref)]
        log.append(dict(modes=M, loss=v, t=time.perf_counter() - t0, mean=float(np.mean(err)), max=float(np.max(err))))
        print(json.dumps(log[-1]), flush=True)

    td.fit_greedy(n_modes, add=2, newton_iter=60, log=cb)
    t_td = time.perf_counter() - t0
    t1 = time.perf_counter()
    pred = [td.predict(a, b, xs, ys) for a, b in tests]
    t_q = (time.perf_counter() - t1) / len(tests)
    err = [rel(p, r) for p, r in zip(pred, ref)]
    tip = [abs(p[-1, -1, 1] - r[-1, -1, 1]) / abs(r[-1, -1, 1]) for p, r in zip(pred, ref)]
    rows = [dict(method="TD (data-free, INN/TAPS-style)", n_sims=0, offline_s=t_td, query_s=t_q,
                 mean=float(np.mean(err)), max=float(np.max(err)), tip_mean=float(np.mean(tip)),
                 n_param=td.n_trainable())]

    # ---------------- data-driven POD + RBF
    for k in (2, 3, 4, 5, 7, 9):
        a = np.geomspace(*TH1, k)
        b = np.linspace(*TH2, k)
        A, B = np.meshgrid(a, b)
        tr = np.column_stack([A.ravel(), B.ravel()])
        t0 = time.perf_counter()
        snaps = np.array([q1.solve(x, y, P, W).ravel() for x, y in tr])
        t_sims = time.perf_counter() - t0
        Uu, S, Vt = np.linalg.svd(snaps.T, full_matrices=False)
        r = int(np.searchsorted(np.cumsum(S ** 2) / np.sum(S ** 2), 1 - 1e-10) + 1)
        coef = snaps @ Uu[:, :r]
        feat = lambda th: np.column_stack([np.log(th[:, 0]), th[:, 1]])
        rbf = RBFInterpolator(feat(tr), coef, kernel="cubic", degree=1)
        pr = (rbf(feat(tests)) @ Uu[:, :r].T).reshape(len(tests), *ref[0].shape)
        e = [rel(p, q) for p, q in zip(pr, ref)]
        tp = [abs(p[-1, -1, 1] - q[-1, -1, 1]) / abs(q[-1, -1, 1]) for p, q in zip(pr, ref)]
        rows.append(dict(method="POD+RBF (data-driven)", n_sims=len(tr), offline_s=t_sims, query_s=None,
                         mean=float(np.mean(e)), max=float(np.max(e)), tip_mean=float(np.mean(tp)), n_param=None))
        print(json.dumps(rows[-1]), flush=True)
    rows.append(dict(method="Q1 FEM per query", n_sims=None, offline_s=0, query_s=t_fem, mean=0, max=0))
    (OUT / "results.json").write_text(json.dumps(dict(rows=rows, td_log=log), indent=1))
    np.savez(OUT / "fields.npz", tests=tests, ref=np.array(ref), td=np.array(pred), xs=xs, ys=ys)


if __name__ == "__main__":
    main()
