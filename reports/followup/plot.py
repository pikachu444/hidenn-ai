"""Render the additional comparisons directly from tracked result files."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent


def read(key):
    return json.loads((ROOT / (key + ".json")).read_text())


def main():
    for font in ("Noto Sans CJK KR", "NanumGothic", "Malgun Gothic", "AppleGothic"):
        if font in font_manager.get_font_names():
            plt.rcParams["font.family"] = font
            break
    navy, teal, orange = "#193b54", "#007d77", "#bd501b"
    plt.rcParams.update(
        {
            "text.color": navy,
            "axes.labelcolor": navy,
            "xtick.color": navy,
            "ytick.color": navy,
            "axes.titleweight": "bold",
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.titlepad": 14,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(12.1, 7.9), layout="constrained")
    fig.set_constrained_layout_pads(w_pad=0.16, h_pad=0.16, wspace=0.06, hspace=0.1)
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5)
    a, b, c, d = axes.flat

    def bar(ax, labels, values, colors):
        pos = np.arange(len(labels))[::-1]
        ax.barh(pos, values, 0.52, color=colors)
        for i, v in zip(pos, values):
            ax.text(v + max(values) * 0.02, i, f"{v:.2f}%", va="center", weight="bold")
        ax.set_xlim(0, max(values) * 1.26)
        ax.set_yticks(pos, labels)
        ax.set_xticks([])

    a.set_title("구리 봉 충돌  |  OpenCourant와의 차이", loc="left")
    r = read("impact_errors")["taylor_ch_4_0_3600"]
    bar(
        a,
        ["최종 길이", "변위장", "최대 반경", "최대 등가소성변형률"],
        [100 * r[k] for k in ["length_mm_rel", "displacement_rel_L2", "radius_mm_rel", "ep_max_rel"]],
        [teal, navy, orange, orange],
    )
    b.set_title("두 블록의 경사 충돌  |  평균 상대 접선 변위", loc="left")
    for code, name, color, m in [("oc", "OpenCourant", navy, "o"), ("ch", "C-HiDeNN", teal, "s")]:
        y = [
            read("pair_" + code + "_3_" + mu + ("_300" if code == "ch" else ""))["slip_mm"]
            for mu in ("0", "0.2")
        ]
        b.plot([0, 1], y, marker=m, lw=2.4, color=color, label=name)
    b.legend(frameon=False)
    b.set_xticks([0, 1], ["마찰계수 0", "마찰계수 0.2"])
    b.set_ylabel("변위 (mm)")
    b.grid(axis="y", color="#dfe9ef")
    c.set_title("하우징 중앙부  |  지정 변위에 대한 반력", loc="left")
    for key, name, color, marker in [
        ("t4", "TET4", orange, "^"),
        ("ch", "C-HiDeNN", teal, "s"),
        ("t10", "TET10", navy, "o"),
        ("t10_1.6", "TET10 세분", "#7960a9", "x"),
    ]:
        y = read("indent_" + key)["history"]
        c.plot(
            [0] + [v["depth_mm"] for v in y],
            [0] + [v["reaction_N"] for v in y],
            marker=marker,
            color=color,
            label=name,
            lw=2,
        )
    c.set_xlabel("변위 (mm)")
    c.set_ylabel("반력 (N)")
    c.grid(axis="y", color="#dfe9ef")
    c.set_xticks(np.arange(5) / 4)
    c.legend(frameon=False, loc="upper left", ncol=2, fontsize=9)
    d.set_title("평판 셸  |  16개 시험 하중의 평균 처짐 오차", loc="left")
    s = read("shell")
    vals = [s[k] for k in ("CH_8", "S4_4", "CH_4")] + [
        read("shell_" + k) for k in ("crashtral", "transolver")
    ]
    bar(
        d,
        ["C-HiDeNN 225절점", "S4 65절점", "C-HiDeNN 65절점", "Crashtral-lite S", "Transolver"],
        [v["test_mean"] * 100 for v in vals],
        [teal, navy, teal, orange, orange],
    )
    fig.savefig(ROOT / "additional.png", dpi=160, facecolor="white")


if __name__ == "__main__":
    main()
