"""Figures for E8 (chip warpage) and E9 (housing press test).

* convergence: test error vs offline wall time for TD (separated and
  reduced-Galerkin evaluation) and POD+RBF
* geometry and response: bottom-face uz of two test designs (FE reference)
  on the morphed geometry, and the TD error field for one design
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from hidennbench.interp.fem import QuadraticFEM  # noqa: E402
from hidennbench.products.chip_package import ChipPackage  # noqa: E402
from hidennbench.products.housing import Housing  # noqa: E402
from hidennbench.tdgen.pgd import PGDResult  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})


class _Dims:
    def __init__(self, dims):
        self.dims = dims


def convergence(tag, title, qoi_label):
    d = json.loads((ROOT / "results" / f"{tag}.json").read_text())
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    td = d["td"]["curve"]
    fs = d["full_solve_s"]                       # own FE solve time: TD cost in full-solve equivalents
    t = [c["offline_s"] / fs for c in td]
    for k, (key, lab) in enumerate([("rel_l2_mean", "TD (separated)"), ("galerkin_rel_l2_mean", "TD + reduced Galerkin")]):
        if key in td[0]:
            ax[0].loglog(t, [c[key] for c in td], "o-", ms=3, label=lab, color=["#1f6fb4", "#4aa3df"][k])
    qk = [("warp_abs_um_mean", "TD (separated)"), ("galerkin_warp_abs_um_mean", "TD + reduced Galerkin")]
    for k, (key, lab) in enumerate(qk):
        if key in td[0]:
            ax[1].loglog(t, [c[key] for c in td], "o-", ms=3, label=lab, color=["#1f6fb4", "#4aa3df"][k])
    pr = d["ccx"]["pod_rbf"] if "ccx" in d else d["pod_rbf"]
    tp = [c["N"] for c in pr]
    ax[0].loglog(tp, [c["rel_l2_mean"] for c in pr], "s-", color="#d9622b", label="POD+RBF (N CalculiX solves)")
    ax[1].loglog(tp, [c["warp_abs_um_mean"] for c in pr], "s-", color="#d9622b", label="POD+RBF (N CalculiX solves)")
    xl = "offline cost (number of full FE solves)"
    ax[0].set(xlabel=xl, ylabel="mean relative L2 error vs CalculiX", title=title)
    ax[1].set(xlabel=xl, ylabel=f"mean |error| of {qoi_label} (um)")
    ax[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / f"{tag}_convergence.png", dpi=150)
    plt.close(fig)


def bottom_view(case, tag, qlabel):
    prm = json.loads((ROOT / "results" / f"{tag}.json").read_text())["params"]
    ng, na = prm[0]["n"], prm[-1]["n"]
    if case == "chip":
        cp = ChipPackage()
        cp.build_mesh()
        dims = cp.default_dims(ng, na)
        free = cp.free_dofs()

        def geo(mu):
            return cp.morph(cp.mesh.nodes, mu[0], mu[1])
    else:
        cp = Housing()
        cp.build_mesh()
        cp.setup()
        dims = cp.default_dims(ng, na)
        free = cp.free

        def geo(mu):
            return cp._morpher.nodes(mu[:3])
    T = np.load(ROOT / "results" / (f"{tag}_test_ccx.npz" if (ROOT / "results" / f"{tag}_test_ccx.npz").exists()
                                     else f"{tag}_test.npz"))
    Md = np.load(ROOT / "results" / f"{tag}_td_modes.npz")
    res = PGDResult(Md["U"], [Md[f"F{p}"] for p in range(len(dims))])
    mu, U = T["mu"], T["U"]
    Utd = res.evaluate(_Dims(dims), mu)
    q = QuadraticFEM(cp.mesh)
    nfull = 3 * q.n_nodes
    F = cp.mesh.boundary_facets()
    P = cp.mesh.nodes[F]
    nz = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])[:, 2]
    bot = F[(nz < 0) & (np.abs(P[:, :, 2]).max(1) < 1e-9)]
    rel = np.linalg.norm(Utd - U, axis=1) / np.linalg.norm(U, axis=1)
    picks = [int(np.argmin(U[:, T["iz"]])), int(np.argmax(U[:, T["iz"]]))]
    med = int(np.argsort(rel)[len(rel) // 2])
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    for k, (i, lab) in enumerate([(picks[0], "FE"), (picks[1], "FE"), (med, "TD error")]):
        u = np.zeros(nfull)
        u[free] = U[i] if lab == "FE" else Utd[i] - U[i]
        uz = 1e3 * u.reshape(-1, 3)[: cp.mesh.n_nodes, 2]
        X = geo(mu[i])
        tc = ax[k].tripcolor(X[:, 0], X[:, 1], bot, uz, shading="gouraud", cmap="coolwarm" if lab == "FE" else "PuOr")
        ax[k].set_aspect("equal")
        ax[k].grid(False)
        names = ", ".join(f"{d.name}={v:.3g}" for d, v in zip(dims[:3], mu[i][:3]))
        ax[k].set_title(f"{'CalculiX' if lab == 'FE' else lab}: uz (um)\n{names}", fontsize=7)
        fig.colorbar(tc, ax=ax[k], shrink=0.8)
    fig.suptitle(f"{qlabel}: bottom face, morphed geometry (median TD error {rel[med]:.1%})", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / f"{tag}_bottom.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    import sys
    for case, tag, title, ql in [("chip", "e8_chip_warpage", "E8 chip package warpage", "corner warpage"),
                                 ("housing", "e9_housing", "E9 housing press test", "press-centre deflection")]:
        if (ROOT / "results" / f"{tag}.json").exists() and (len(sys.argv) < 2 or case in sys.argv[1:]):
            convergence(tag, title, ql)
            bottom_view(case, tag, title)
            print("figures", tag)
