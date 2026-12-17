"""Plot measured results only, without fitting or rescaling solutions."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

base = Path(__file__).resolve().parent


def read(key):
    return json.loads((base / (key + ".json")).read_text())


def main():
    plt.rcParams.update(
        {
            "font.family": "NanumGothic",
            "font.size": 10,
            "axes.unicode_minus": False,
            "text.color": "#192e43",
            "axes.labelcolor": "#192e43",
            "xtick.color": "#445b70",
            "ytick.color": "#445b70",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), layout="constrained")
    curves = [
        ("t10_32_80", "t10_1.6", "TET10 기준", "#172f49", "-"),
        ("t4_17.7_80", "t4_3.2", "TET4", "#bb4b25", "--"),
        ("ch_480", "ch_3.2", "C-HiDeNN", "#017b77", "-."),
    ]
    for cook, hous, label, col, ls in curves:
        m = np.array(read("cook_" + cook)["monitor"])
        for ax, y in zip(axes[0], [-m[:, 1], m[:, 4]]):
            ax.plot(m[:, 0] * 1e3, y, label=label, c=col, ls=ls, lw=1.9)
        a = np.array(read("housing_" + hous)["history"])
        axes[1, 0].plot(np.r_[0, a[:, 0]], np.r_[0, a[:, 1]], "o", ms=4, c=col, ls=ls, lw=2, label=label)
    a = np.array(read("housing_t10_3.2")["history"])
    axes[1, 0].plot(
        np.r_[0, a[:, 0]],
        np.r_[0, a[:, 1]],
        "s",
        ms=5,
        c="#65539f",
        mfc="none",
        ls=":",
        lw=1.5,
        label="TET10  h=3.2",
    )
    ax = axes[1, 1]
    for i, (kind, label, col) in enumerate(
        [("oc", "OpenCourant", "#172f49"), ("ch", "C-HiDeNN", "#017b77")]
    ):
        keys = [
            f"impact_{kind}_{n}_{mu}" + (f"_{80 * n}" if kind == "ch" else "")
            for n in (3, 6)
            for mu in ("0", "0.2")
        ]
        vals = [read(k)["mean_ux_mm"] * 1000 for k in keys]
        bars = ax.bar(np.arange(4) + 0.37 * (i - 0.5), vals, width=0.36, label=label, color=col)
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
    ax.set_xticks(range(4), ["3³    μ=0", "3³    μ=0.2", "6³    μ=0", "6³    μ=0.2"])
    ax.set_ylim(0, 118)
    for i, (ax, title, x, y) in enumerate(
        zip(
            axes.flat,
            [
                "Cook 보  |  구멍 가장자리의 축방향 변위",
                "Cook 보  |  관측 절점 주변의 평균 응력",
                "하우징  |  중앙 가압부 최대 처짐",
                "경사 충돌  |  마찰과 격자에 따른 접선 변위",
            ],
            ["시간 (ms)", "시간 (ms)", "초기 면적 기준 압력 (MPa)", "한 변의 분할 수와 마찰계수"],
            ["압축 방향 변위 (mm)", "von Mises 응력 (kPa)", "처짐 (mm)", "평균 접선 변위 (μm)"],
        )
    ):
        ax.set_title(title, loc="left", weight="bold", fontsize=13, pad=12)
        ax.grid(axis="y", color="#dae2ea", lw=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#b8c5ce")
        ax.set(xlabel=x, ylabel=y)
        ax.legend(loc="upper left", frameon=False, ncol=2 if i == 3 else 1, fontsize=9)
    fig.savefig(base / "comparison.png", dpi=125, bbox_inches="tight")


if __name__ == "__main__":
    main()
