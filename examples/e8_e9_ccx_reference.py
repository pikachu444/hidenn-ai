"""Recompute the E8/E9 ground truth and the POD+RBF training set with CalculiX.

The same test designs (seed 7) and Sobol training designs as e8_e9_td_vs_pod.py
are solved with CalculiX 2.21 (thermal load as *TEMPERATURE for the chip,
press load as element-face *DLOAD for the housing). TD errors are evaluated
from the saved TD modes against the CalculiX test solutions; POD+RBF is
trained on CalculiX snapshots. Results are merged into results/<tag>.json
under "ccx".
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.stats import qmc

from hidennbench.products.chip_package import ChipPackage
from hidennbench.products.housing import Housing
from hidennbench.tdgen.pgd import PGDResult

ROOT = Path(__file__).resolve().parents[1]


class _Dims:
    def __init__(self, dims):
        self.dims = dims


def errors(U_pred, U_ref, iz):
    rel = np.linalg.norm(U_pred - U_ref, axis=1) / np.linalg.norm(U_ref, axis=1)
    e = 1e3 * np.abs(U_pred[:, iz] - U_ref[:, iz])
    return dict(rel_l2_mean=float(rel.mean()), rel_l2_max=float(rel.max()),
                warp_abs_um_mean=float(e.mean()), warp_abs_um_max=float(e.max()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="chip", choices=["chip", "housing"])
    ap.add_argument("--pod-n", type=str, default="25,50,100,200")
    ap.add_argument("--nt", type=int, default=2)
    args = ap.parse_args()
    tag = "e8_chip_warpage" if args.case == "chip" else "e9_housing"
    out = json.loads((ROOT / "results" / f"{tag}.json").read_text())
    if args.case == "chip":
        cp = ChipPackage()
        cp.build_mesh()
    else:
        cp = Housing()
        cp.build_mesh()
        cp.setup()
    n_geo = out["params"][0]["n"]
    n_aff = out["params"][-1]["n"]
    dims = cp.default_dims(n_geo, n_aff)
    lo = np.array([d.lo for d in dims])
    hi = np.array([d.hi for d in dims])
    T = np.load(ROOT / "results" / f"{tag}_test.npz")
    mu_test, U_own, iz = T["mu"], T["U"], int(T["iz"])
    wd = Path("/tmp/ccx_runs") / tag
    times = []

    def ccx(mu, k):
        u, t = cp.calculix_solve(mu, wd / f"r{k}", nt=args.nt)
        times.append(t)
        return u

    t0 = time.perf_counter()
    U_test = np.stack([ccx(mu, f"t{k}") for k, mu in enumerate(mu_test)])
    own_vs_ccx = float(np.max(np.linalg.norm(U_own - U_test, axis=1) / np.linalg.norm(U_test, axis=1)))
    print(f"test set: {len(U_test)} CalculiX runs, {np.mean(times):.1f}s each; own FE vs CalculiX max rel diff "
          f"{own_vs_ccx:.1e}", flush=True)
    ccx_out = dict(solver="CalculiX 2.21 (C3D10)", ccx_solve_s=float(np.mean(times)), own_fe_vs_ccx_max_rel=own_vs_ccx)

    Md = np.load(ROOT / "results" / f"{tag}_td_modes.npz")
    res = PGDResult(Md["U"], [Md[f"F{p}"] for p in range(len(dims))])
    e = errors(res.evaluate(_Dims(dims), mu_test), U_test, iz)
    e.update(modes=int(res.U.shape[0]), offline_s=out["td"]["curve"][-1]["offline_s"])
    ccx_out["td_final"] = e
    print("TD vs CalculiX:", e, flush=True)

    Ns = [int(n) for n in args.pod_n.split(",")]
    X_all = qmc.Sobol(len(dims), scramble=True, seed=11).random(int(2 ** np.ceil(np.log2(max(Ns)))))[:max(Ns)]
    U_tr, t_tr = [], []
    ccx_out["pod_rbf"] = []
    for k, x in enumerate(X_all):
        U_tr.append(ccx(lo + (hi - lo) * x, f"p{k}"))
        t_tr.append(times[-1])
        if k + 1 in Ns:
            N = k + 1
            S = np.stack(U_tr)
            t1 = time.perf_counter()
            Uu, s, _ = np.linalg.svd(S.T, full_matrices=False)
            r = int(min(len(s), np.searchsorted(np.cumsum(s ** 2) / np.sum(s ** 2), 1 - 1e-10) + 1))
            basis = Uu[:, :r]
            rbf = RBFInterpolator(X_all[:N], S @ basis, kernel="thin_plate_spline", degree=1)
            t_fit = time.perf_counter() - t1
            t2 = time.perf_counter()
            U_pred = rbf((mu_test - lo) / (hi - lo)) @ basis.T
            t_ev = (time.perf_counter() - t2) / len(mu_test)
            e = errors(U_pred, U_test, iz)
            e.update(N=N, rank=r, offline_s=float(np.sum(t_tr) + t_fit), online_ms=1e3 * t_ev)
            ccx_out["pod_rbf"].append(e)
            print(f"  POD+RBF (CalculiX snapshots) N={N}: rel L2 {e['rel_l2_mean']:.2e}, "
                  f"QoI err {e['warp_abs_um_mean']:.3f} um", flush=True)
            out["ccx"] = ccx_out
            (ROOT / "results" / f"{tag}.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(ROOT / "results" / f"{tag}_test_ccx.npz", mu=mu_test, U=U_test, iz=iz)
    print("total", time.perf_counter() - t0, flush=True)


if __name__ == "__main__":
    main()
