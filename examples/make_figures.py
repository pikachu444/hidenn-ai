"""Figures for the report (reads reports/e*/ results)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.tri import Triangulation  # noqa: E402

R = Path(__file__).resolve().parents[1] / "reports"
FIG = R / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 130})
COL = {"FEM-T3": "#1f77b4", "FEM-T6": "#2ca02c", "CH_1_2_2.5": "#d62728", "CH_2_3_2.5": "#9467bd",
       "CH_1_1_1.5": "#ff7f0e", "HiDeNN-r(T3)": "#8c564b"}
LBL = {"FEM-T3": "FEM T3 (linear)", "FEM-T6": "FEM T6 (quadratic)", "CH_1_2_2.5": "C-HiDeNN s=1,p=2",
       "CH_2_3_2.5": "C-HiDeNN s=2,p=3", "CH_1_1_1.5": "C-HiDeNN s=1,p=1", "HiDeNN-r(T3)": "HiDeNN r-adaptive T3"}


def _vert(d):
    """Vertex coordinates/displacements (drop T6 mid-side nodes)."""
    nv = int(d["elems"].max()) + 1
    return d["X"][:nv], d["u"][:nv], d["elems"]


def e1():
    rows = json.loads((R / "e1/results.json").read_text())
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    for kind in ("FEM-T3", "FEM-T6", "CH_1_1_1.5", "CH_1_2_2.5", "CH_2_3_2.5"):
        for bc, ls in (("nodal", "--"), ("nitsche", "-")):
            rr = [r for r in rows if r["method"] == kind and r["bc"] == bc]
            if not rr:
                continue
            lab = LBL[kind] + ("" if kind.startswith("FEM") else (" (nodal BC)" if bc == "nodal" else " (Nitsche BC)"))
            if kind.startswith("FEM"):
                ls = "-"
            ax[0].loglog([r["dof"] for r in rr], [r["energy"] for r in rr], ls, marker="o", ms=3, color=COL[kind], label=lab)
            ax[1].loglog([r["nnz"] for r in rr], [r["energy"] for r in rr], ls, marker="o", ms=3, color=COL[kind])
            ax[2].semilogx([r["dof"] for r in rr], [r["scf"] for r in rr], ls, marker="o", ms=3, color=COL[kind])
    rad = json.loads((R / "e1/results_r_adapt.json").read_text())
    ax[0].loglog([r["dof"] for r in rad], [r["energy"] for r in rad], ":", marker="s", ms=4, color=COL["HiDeNN-r(T3)"],
                 label=LBL["HiDeNN-r(T3)"])
    ax[2].axhline(3.0, color="k", lw=0.8)
    ax[0].set(xlabel="unknowns (DoF)", ylabel="relative energy-norm error", title="Error vs number of unknowns")
    ax[1].set(xlabel="stiffness-matrix non-zeros", ylabel="relative energy-norm error", title="Error vs matrix size (cost)")
    ax[2].set(xlabel="unknowns (DoF)", ylabel="SCF = sigma_xx / sigma_0 at hole", title="Stress concentration (exact 3.0)")
    ax[2].set_ylim(2.4, 3.5)
    ax[0].legend(fontsize=6.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "e1_convergence.png")
    plt.close(fig)
    d = np.load(R / "e1/r_adapt_n8.npz")
    fig, ax = plt.subplots(1, 2, figsize=(8, 4))
    for a, key, t in ((ax[0], "nodes0", "initial mesh (graded)"), (ax[1], "nodes", "after HiDeNN r-adaptation")):
        a.triplot(Triangulation(d[key][:, 0], d[key][:, 1], d["elems"]), lw=0.5, color="k")
        a.set_aspect("equal")
        a.set_title(t)
        a.set_xlim(0, 3.2)
        a.set_ylim(0, 3.2)
    fig.tight_layout()
    fig.savefig(FIG / "e1_r_adapt_mesh.png")
    plt.close(fig)


def e2():
    d = json.loads((R / "e2/results.json").read_text())
    rows, log = d["rows"], d["td_log"]
    dd = [r for r in rows if r["method"].startswith("POD")]
    td = rows[0]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].loglog([r["n_sims"] for r in dd], [r["mean"] for r in dd], "o-", label="data-driven POD+RBF (mean)")
    ax[0].loglog([r["n_sims"] for r in dd], [r["max"] for r in dd], "o--", label="data-driven POD+RBF (max)")
    ax[0].axhline(td["mean"], color="r", label="TD data-free (mean)")
    ax[0].axhline(td["max"], color="r", ls="--", label="TD data-free (max)")
    ax[0].set(xlabel="number of FE simulations used for training", ylabel="relative L2 error vs FEM",
              title="Data-free TD vs data-driven surrogate")
    ax[0].legend(fontsize=7)
    ax[1].semilogy([l["modes"] for l in log], [l["mean"] for l in log], "o-", color="r", label="mean")
    ax[1].semilogy([l["modes"] for l in log], [l["max"] for l in log], "s--", color="r", label="max")
    ax[1].set(xlabel="number of TD modes M", ylabel="relative L2 error vs FEM", title="TD convergence with modes")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "e2_td_vs_data.png")
    plt.close(fig)
    f = np.load(R / "e2/fields.npz")
    i = int(np.argmax([np.linalg.norm(a - b) / np.linalg.norm(b) for a, b in zip(f["td"], f["ref"])]))
    xs, ys = f["xs"], f["ys"]
    X, Y = np.meshgrid(xs, ys)
    fig, ax = plt.subplots(figsize=(8, 2.6))
    s = 3.0 / np.abs(f["ref"][i]).max()
    for U, c, lab in ((f["ref"][i], "k", "Q1 FEM"), (f["td"][i], "r", "TD")):
        ax.plot((X + s * U[..., 0]).T, (Y + s * U[..., 1]).T, color=c, lw=0.6)
        ax.plot(X + s * U[..., 0], Y + s * U[..., 1], color=c, lw=0.6, label=lab)
    h, l = ax.get_legend_handles_labels()
    ax.legend([h[0], h[-1]], ["Q1 FEM", "TD (data-free)"], fontsize=7)
    th1, th2 = f["tests"][i]
    ax.set_title(f"Worst test case: stiffness ratio {th1:.2f}, load at x = {th2:.2f} (displacements x{s:.0f})")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(FIG / "e2_worst_case.png")
    plt.close(fig)


def _deformed(ax, d, color, lw=0.5, fill=None, cmap="viridis", vmax=None, title=None):
    X, u, el = _vert(d)
    x = X + u
    tri = Triangulation(x[:, 0], x[:, 1], el)
    if fill is not None:
        pc = ax.tripcolor(tri, facecolors=fill, cmap=cmap, vmin=0, vmax=vmax, edgecolors="none")
        ax.triplot(tri, lw=0.15, color="k", alpha=0.5)
    else:
        ax.triplot(tri, lw=lw, color=color)
        pc = None
    ax.set_aspect("equal")
    if title:
        ax.set_title(title, fontsize=8)
    return pc


def _elem_ep(d):
    ne = len(d["elems"])
    return d["ep"].reshape(ne, -1).mean(1)


def e3e4():
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.2))
    ref = np.load(R / "e3/reference.npz")
    for a, kind in zip(ax, ("FEM-T3", "FEM-T6", "CH_1_2_2.5")):
        _deformed(a, ref, "0.7", lw=0.2)
        _deformed(a, np.load(R / f"e3/{kind}_20x2.npz"), COL[kind], lw=0.9, title=f"{LBL[kind]} (20x2 cells) vs reference (grey)")
    fig.tight_layout()
    fig.savefig(FIG / "e3_deformed.png")
    plt.close(fig)
    if (R / "e4/reference.npz").exists():
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
        ref = np.load(R / "e4/reference.npz")
        for a, mesh in zip(ax, ("20x2", "40x4")):
            a.plot(ref["t"], ref["tip"], "k", lw=2, label="reference T6 fine")
            for kind in ("FEM-T3", "FEM-T6", "CH_1_2_2.5"):
                p = R / f"e4/{kind}_{mesh}.npz"
                if p.exists():
                    d = np.load(p)
                    a.plot(d["t"], d["tip"], color=COL[kind], label=LBL[kind])
            a.axvline(1.0, color="k", ls=":", lw=0.8)
            a.set(xlabel="time", ylabel="tip deflection", title=f"Tip deflection history, coarse mesh {mesh}")
            a.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(FIG / "e4_tip_history.png")
        plt.close(fig)


def e5():
    if not (R / "e5/results.json").exists():
        return
    ref = np.load(R / "e5/reference.npz")
    vmax = float(_elem_ep(ref).max())
    for mesh in ("4x40", "8x81"):
        fig, ax = plt.subplots(1, 4, figsize=(11, 4.6))
        pc = _deformed(ax[0], ref, None, fill=_elem_ep(ref), vmax=vmax, title="reference T6 12x121")
        for a, kind in zip(ax[1:], ("FEM-T3", "FEM-T6", "CH_1_2_2.5")):
            d = np.load(R / f"e5/{kind}_{mesh}.npz")
            _deformed(a, d, None, fill=_elem_ep(d), vmax=vmax, title=f"{LBL[kind]} {mesh}")
        for a in ax:
            a.set_xlim(0, 14)
            a.set_ylim(-0.2, 24)
        fig.colorbar(pc, ax=ax, shrink=0.7, label="equivalent plastic strain")
        fig.savefig(FIG / f"e5_taylor_{mesh}.png", bbox_inches="tight")
        plt.close(fig)


def e6():
    if not (R / "e6/results.json").exists():
        return
    ref = np.load(R / "e6/reference.npz")
    fig, ax = plt.subplots(2, 2, figsize=(12, 6.2))
    fig.subplots_adjust(hspace=0.45)
    ax = ax.ravel()

    def draw(a, d, title, vmax):
        for X, u, el, ep in ((d["Xb"], d["ub"], d["eb"], d["epb"]), (d["Xp"], d["up"], d["ep_"], None)):
            nv = int(el.max()) + 1
            x = X[:nv] + u[:nv]
            tri = Triangulation(x[:, 0], x[:, 1], el)
            if ep is not None:
                pc = a.tripcolor(tri, facecolors=ep.reshape(len(el), -1).mean(1), vmin=0, vmax=vmax, cmap="viridis")
                a._pc = pc
            else:
                a.tripcolor(tri, facecolors=np.full(len(el), 0.35), cmap="Greys", vmin=0, vmax=1)
            a.triplot(tri, lw=0.15, color="k", alpha=0.5)
        a.set_aspect("equal")
        a.set_xlim(0, 20)
        a.set_ylim(-8, 4)
        a.set_title(title, fontsize=8)

    vmax = float(ref["epb"].max())
    draw(ax[0], ref, "reference T6 (h = 0.125 mm)", vmax)
    for a, kind in zip(ax[1:], ("FEM-T3", "FEM-T6", "CH_1_2_2.5")):
        draw(a, np.load(R / f"e6/{kind}_h0.5.npz"), f"{LBL[kind]} (h = 0.5 mm)", vmax)
    fig.colorbar(ax[0]._pc, ax=list(ax), shrink=0.8, label="equivalent plastic strain (beam)")
    fig.savefig(FIG / "e6_deformed.png", bbox_inches="tight")
    plt.close(fig)
    fig, a = plt.subplots(figsize=(6, 3.4))
    a.plot(ref["t"] * 1e6, ref["mid"], "k", lw=2, label="reference")
    for kind in ("FEM-T3", "FEM-T6", "CH_1_2_2.5"):
        d = np.load(R / f"e6/{kind}_h0.5.npz")
        a.plot(d["t"] * 1e6, d["mid"], color=COL[kind], label=LBL[kind] + " h=0.5")
    a.set(xlabel="time (us)", ylabel="beam mid-span deflection (mm)", title="E6 beam deflection history")
    a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "e6_history.png")
    plt.close(fig)


def e7():
    if not (R / "e7/results.json").exists():
        return
    ref = np.load(R / "e7/reference.npz")
    vmax = float(_elem_ep(ref).max())
    fig, ax = plt.subplots(1, 4, figsize=(13, 3.6))
    pc = _deformed(ax[0], ref, None, fill=_elem_ep(ref), vmax=vmax, title="reference T6\n(8 T6 cells through wall)")
    for a, kind in zip(ax[1:], ("FEM-T3", "FEM-T6", "CH_1_2_2.5")):
        d = np.load(R / f"e7/{kind}_nr2.npz")
        _deformed(a, d, None, fill=_elem_ep(d), vmax=vmax, title=f"{LBL[kind]}\n(2 T3-size cells through wall)")
    for a in ax:
        a.set_xlim(-0.5, 27)
        a.set_ylim(-0.5, 21)
    fig.colorbar(pc, ax=ax, shrink=0.7, label="equivalent plastic strain")
    fig.savefig(FIG / "e7_ring_deformed.png", bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
    for a, nr in zip(ax, (2, 4)):
        a.plot(ref["disp"], ref["force"] / 1e3, "k", lw=2, label="reference")
        for kind in ("FEM-T3", "FEM-T6", "CH_1_2_2.5"):
            d = np.load(R / f"e7/{kind}_nr{nr}.npz")
            a.plot(d["disp"], d["force"] / 1e3, color=COL[kind], label=LBL[kind])
        a.set(xlabel="crush distance, full ring (mm)", ylabel="crush force per unit depth (kN/mm)",
              title=f"Force-displacement, {nr} cells through the wall")
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "e7_force_disp.png")
    plt.close(fig)


if __name__ == "__main__":
    for f in (e1, e2, e3e4, e5, e6, e7):
        try:
            f()
            print("ok", f.__name__)
        except Exception as ex:  # keep going, report
            print("FAILED", f.__name__, ex)
