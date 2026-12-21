"""E8/E9: space-parameter TD vs POD+RBF vs full FE on product-like 3D parts.

--case chip     (E8) thermal warpage of a molded flip-chip package
--case housing  (E9) press test of a mobile rear-housing segment with ribs,
                screw bosses and a camera opening (shape: floor thickness,
                rib height, opening width; E; two press loads)

E8 details:

Design variables (PARAMS order): die half-width w [3, 6] mm and mold cap
thickness tm [0.2, 0.6] mm (shape, by mesh morphing), substrate modulus and
CTE, mold modulus and CTE (material). Quarter model, TET10, dT = -150 K.

Compared on the same random test designs against full finite-element solves:
  * space-parameter TD (tdgen.pgd), offline cost = tabulation + spatial solves
  * POD + RBF regression trained on N full solves (N = 25 ... 200)
Outputs results/e8_chip_warpage.json and figures/e8_*.png.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as sla
from scipy.interpolate import RBFInterpolator
from scipy.stats import qmc

from hidennbench.products.chip_package import ChipPackage
from hidennbench.products.housing import Housing
from hidennbench.tdgen.pgd import PGDSolver

ROOT = Path(__file__).resolve().parents[1]


class FullSolver:
    """Full-order solves, PCG preconditioned by the nominal factorisation."""

    def __init__(self, cp, M_inv):
        self.cp, self.M_inv = cp, M_inv
        self.times = []

    def __call__(self, mu):
        t0 = time.perf_counter()
        K, f = self.cp.assemble(mu)
        u, info = sla.cg(K, f, rtol=1e-10, M=self.M_inv, maxiter=2000)
        assert info == 0
        self.times.append(time.perf_counter() - t0)
        return u


def errors(U_pred, U_ref, iz):
    rel = np.linalg.norm(U_pred - U_ref, axis=1) / np.linalg.norm(U_ref, axis=1)
    wp, wr = U_pred[:, iz], U_ref[:, iz]
    return dict(rel_l2_mean=float(rel.mean()), rel_l2_max=float(rel.max()),
                warp_abs_um_mean=float(1e3 * np.abs(wp - wr).mean()),
                warp_abs_um_max=float(1e3 * np.abs(wp - wr).max()),
                warp_rel_max=float(np.max(np.abs(wp - wr) / np.abs(wr))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="chip", choices=["chip", "housing"])
    ap.add_argument("--h", type=float, default=None)
    ap.add_argument("--n-geo", type=int, default=None)
    ap.add_argument("--n-aff", type=int, default=None)
    ap.add_argument("--modes", type=int, default=30)
    ap.add_argument("--n-test", type=int, default=40)
    ap.add_argument("--pod-n", type=str, default="25,50,100,200")
    args = ap.parse_args()

    from hidennbench.interp.fem import QuadraticFEM
    tag = "e8_chip_warpage" if args.case == "chip" else "e9_housing"
    if args.case == "chip":
        cp = ChipPackage(**({"h": args.h} if args.h else {}))
        mesh = cp.build_mesh()
        dims = cp.default_dims(args.n_geo or 5, args.n_aff or 5)
        free = cp.free_dofs()
        nodes = QuadraticFEM(mesh).nodes
        _, qnode = cp.warpage_nodes(nodes)            # QoI: corner warpage uz
    else:
        cp = Housing(**({"h": args.h} if args.h else {}))
        mesh = cp.build_mesh()
        cp.setup()
        dims = cp.default_dims(args.n_geo or 4, args.n_aff or 4)
        free = cp.free
        nodes = QuadraticFEM(mesh).nodes              # QoI: uz at the press centre
        qnode = int(np.argmin(np.linalg.norm(nodes - np.array([*cp.load_c, 0.0]), axis=1)))
    lo = np.array([d.lo for d in dims])
    hi = np.array([d.hi for d in dims])
    iz = int(np.searchsorted(free, 3 * qnode + 2))
    out = dict(mesh=dict(nodes=int(mesh.n_nodes), tets=int(mesh.n_elems), tet10_nodes=int(len(nodes)),
                         free_dofs=int(len(free))),
               params=[dict(name=d.name, lo=d.lo, hi=d.hi, n=d.n, geometric=d.geometric) for d in dims])
    print(out["mesh"], flush=True)

    # nominal operator -> preconditioner shared by all solves
    mid = 0.5 * (lo + hi)
    K0, _ = cp.assemble(mid)
    t0 = time.perf_counter()
    lu = sla.splu(K0.tocsc(), permc_spec="COLAMD")
    t_lu = time.perf_counter() - t0
    M_inv = sla.LinearOperator(K0.shape, matvec=lu.solve)
    full = FullSolver(cp, M_inv)

    # ---------------------------------------------------------------- test set
    rng = np.random.default_rng(7)
    mu_test = lo + (hi - lo) * rng.random((args.n_test, len(dims)))
    cache = ROOT / "results" / f"{tag}_test.npz"
    if cache.exists() and np.load(cache)["mu"].shape == mu_test.shape and np.allclose(np.load(cache)["mu"], mu_test):
        U_test = np.load(cache)["U"]                   # reuse reference solves of an interrupted run
        full.times.append(float(np.load(cache)["t_full"]))
    else:
        U_test = np.stack([full(mu) for mu in mu_test])
        np.savez_compressed(cache, mu=mu_test, U=U_test, free=free, iz=iz, t_full=np.mean(full.times))
    out["full_solve_s"] = float(np.mean(full.times))
    out["splu_factor_s"] = t_lu
    out["qoi_um_range"] = [float(1e3 * U_test[:, iz].min()), float(1e3 * U_test[:, iz].max())]
    print(f"test set done: mean full solve {out['full_solve_s']:.1f}s, warpage range "
          f"{out['qoi_um_range']} um", flush=True)

    # --------------------------------------------------------------------- TD
    t0 = time.perf_counter()
    fam = cp.family(dims)
    t_tab = time.perf_counter() - t0
    solver = PGDSolver(fam, M_inv)          # share the nominal factorisation
    td_curve = []

    def cb(res):
        t_ev = time.perf_counter()
        U_pred = res.evaluate(fam, mu_test)
        t_ev = (time.perf_counter() - t_ev) / len(mu_test)
        e = errors(U_pred, U_test, iz)
        eg = errors(res.evaluate_galerkin(fam, mu_test), U_test, iz)
        e.update({f"galerkin_{k}": v for k, v in eg.items()})
        h = res.history[-1]
        e.update(modes=h["mode"], offline_s=t_tab + h["time"], spatial_solves=h["spatial_solves"],
                 online_ms=1e3 * t_ev)
        td_curve.append(e)
        print(f"    test: rel L2 mean {e['rel_l2_mean']:.2e} max {e['rel_l2_max']:.2e} "
              f"warp err mean {e['warp_abs_um_mean']:.3f} um | Galerkin rel L2 mean {eg['rel_l2_mean']:.2e} "
              f"warp err {eg['warp_abs_um_mean']:.3f} um", flush=True)

    res = solver.solve(max_modes=args.modes, callback=cb, tol=1e-6)
    out["td"] = dict(tabulate_s=t_tab, n_geometries=fam.n_g, curve=td_curve)
    (ROOT / "results" / f"{tag}.json").write_text(json.dumps(out, indent=1))
    del fam, solver                                    # free the tabulated operators before POD
    np.savez_compressed(ROOT / "results" / f"{tag}_td_modes.npz", U=res.U, **{f"F{p}": f for p, f in enumerate(res.F)})

    # ----------------------------------------------------------------- POD+RBF
    out["pod_rbf"] = []
    Ns = [int(n) for n in args.pod_n.split(",")]
    sob = qmc.Sobol(len(dims), scramble=True, seed=11)
    X_all = sob.random(int(2 ** np.ceil(np.log2(max(Ns)))))[:max(Ns)]
    U_tr = []
    t_tr = []
    for k, x in enumerate(X_all):
        U_tr.append(full(lo + (hi - lo) * x))
        t_tr.append(full.times[-1])
        if k + 1 in Ns:
            N = k + 1
            S = np.stack(U_tr)
            t0 = time.perf_counter()
            Uu, s, Vt = np.linalg.svd(S.T, full_matrices=False)
            r = int(min(len(s), np.searchsorted(np.cumsum(s ** 2) / np.sum(s ** 2), 1 - 1e-10) + 1))
            basis = Uu[:, :r]
            coef = S @ basis
            rbf = RBFInterpolator(X_all[:N], coef, kernel="thin_plate_spline", degree=1)
            t_fit = time.perf_counter() - t0
            t_ev = time.perf_counter()
            U_pred = rbf((mu_test - lo) / (hi - lo)) @ basis.T
            t_ev = (time.perf_counter() - t_ev) / len(mu_test)
            e = errors(U_pred, U_test, iz)
            e.update(N=N, rank=r, offline_s=float(np.sum(t_tr) + t_fit), online_ms=1e3 * t_ev)
            out["pod_rbf"].append(e)
            (ROOT / "results" / f"{tag}.json").write_text(json.dumps(out, indent=1))
            print(f"  POD+RBF N={N}: rank {r}, rel L2 mean {e['rel_l2_mean']:.2e} max {e['rel_l2_max']:.2e} "
                  f"warp err mean {e['warp_abs_um_mean']:.3f} um", flush=True)

    (ROOT / "results" / f"{tag}.json").write_text(json.dumps(out, indent=1))
    print("saved", flush=True)


if __name__ == "__main__":
    main()
