"""Assemble the Korean explainer + results report as one self-contained HTML file.

    python docs/build_report.py out.html
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
sys.path.insert(0, str(ROOT / "docs"))
import report_text_ko as T  # noqa: E402

CSS = """
body{font-family:'Pretendard','Noto Sans KR','Malgun Gothic',sans-serif;max-width:1080px;margin:0 auto;padding:24px 28px;
     color:#1d1f23;line-height:1.75;font-size:15px;background:#fff}
h1{font-size:26px;margin:8px 0 4px} h2{font-size:21px;margin-top:44px;border-bottom:2px solid #2b4c7e;padding-bottom:4px}
h3{font-size:17px;margin-top:26px;color:#2b4c7e}
.sub{color:#555;font-size:13.5px}
.t{border-collapse:collapse;width:100%;font-size:13px;margin:10px 0 16px}
.t th,.t td{border:1px solid #cfd6e0;padding:5px 7px;vertical-align:top}
.t th{background:#eef2f8;text-align:left}
.t td.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.good{background:#e8f6ea}.bad{background:#fdecea}
.box{background:#f5f8fc;border-left:4px solid #2b4c7e;padding:10px 14px;margin:14px 0}
.warn{background:#fff7e6;border-left:4px solid #d48806;padding:10px 14px;margin:14px 0}
.note{color:#555;font-size:13.5px}
.eq{overflow-x:auto;margin:8px 0}
figure{margin:14px 0}figure img{max-width:100%;border:1px solid #e3e7ee}
figcaption{font-size:13px;color:#444;margin-top:4px}
code{background:#f1f3f6;padding:1px 4px;border-radius:3px;font-size:13px}
nav ol{columns:2;font-size:14px}
"""


def img(name: str, caption: str) -> str:
    p = REP / "figures" / name
    if not p.exists():
        return f'<p class="note">(그림 {name} 없음)</p>'
    b = base64.b64encode(p.read_bytes()).decode()
    return f'<figure><img src="data:image/png;base64,{b}"><figcaption>{caption}</figcaption></figure>'


def fmt(v, kind="e"):
    if v is None:
        return "-"
    if isinstance(v, str):
        return v
    if kind == "pct":
        return f"{100 * v:.2f}%"
    if kind == "f1":
        return f"{v:.1f}"
    if kind == "f2":
        return f"{v:.2f}"
    if kind == "f3":
        return f"{v:.3f}"
    if kind == "i":
        return f"{int(v):,}"
    return f"{v:.2e}"


def table(rows, cols, best=None):
    """cols: list of (key, header, kind). best: key -> 'min' to highlight best per group."""
    h = "<table class='t'><tr>" + "".join(f"<th>{c[1]}</th>" for c in cols) + "</tr>"
    for r in rows:
        h += "<tr>" + "".join(
            f"<td class='{'n' if c[2] != 's' else ''}'>{fmt(r.get(c[0]), c[2]) if c[2] != 's' else r.get(c[0], '')}</td>"
            for c in cols) + "</tr>"
    return h + "</table>"


NAME = {"FEM-T3": "FEM T3 (선형 삼각형)", "FEM-T6": "FEM T6 (2차 삼각형)", "CH_1_2_2.5": "C-HiDeNN (s=1, p=2, a=2.5)",
        "CH_2_3_2.5": "C-HiDeNN (s=2, p=3, a=2.5)", "CH_1_1_1.5": "C-HiDeNN (s=1, p=1, a=1.5)",
        "HiDeNN-r(T3)": "HiDeNN r-적응 (T3, 절점 위치 학습)"}


def load(p):
    p = REP / p
    return json.loads(p.read_text()) if p.exists() else None


def sec_e1():
    rows = load("e1/results.json")
    rad = load("e1/results_r_adapt.json") or []
    out = []
    for r in rows:
        if r["n"] in (8, 32, 64):
            out.append(dict(m=NAME[r["method"]], bc={"nodal": "절점 고정", "nitsche": "Nitsche"}[r["bc"]], n=r["n"],
                            dof=r["dof"], nnz=r["nnz"], L2=r["L2"], en=r["energy"], scf=r["scf"], t=r["t_solve"]))
    for r in rad:
        out.append(dict(m=NAME["HiDeNN-r(T3)"], bc="절점 고정", n=r["n"], dof=r["dof"], nnz=None, L2=r["L2"], en=r["energy"],
                        scf=r["scf"], t=r["train_seconds"]))
    out.sort(key=lambda r: (r["n"], r["m"], r["bc"]))
    cols = [("m", "방법", "s"), ("bc", "경계조건", "s"), ("n", "분할 n", "i"), ("dof", "자유도", "i"), ("nnz", "강성 비영 항", "i"),
            ("L2", "변위 L2 상대오차", "e"), ("en", "에너지 노름 상대오차", "e"), ("scf", "응력집중계수 (정해 3.0)", "f3"),
            ("t", "해석 시간 (s)", "f2")]
    return table(out, cols)


def sec_e2():
    d = load("e2/results.json")
    rows = []
    for r in d["rows"]:
        rows.append(dict(m={"TD (data-free, INN/TAPS-style)": "TD 무데이터 솔버 (12모드)",
                            "POD+RBF (data-driven)": "데이터 기반 POD+RBF", "Q1 FEM per query": "Q1 FEM (조회마다 해석)"}[r["method"]],
                         n=r["n_sims"] if r["n_sims"] is not None else "-", off=r["offline_s"], q=r["query_s"],
                         mean=r["mean"], mx=r["max"]))
    cols = [("m", "방법", "s"), ("n", "사용한 FE 해석 수", "s"), ("off", "사전 계산 시간 (s)", "f2"),
            ("q", "조회 1회 시간 (s)", "e"), ("mean", "평균 상대오차", "pct"), ("mx", "최대 상대오차", "pct")]
    return table(rows, cols)


def sec_generic(path, cols, mapper):
    d = load(path)
    if d is None:
        return '<p class="warn">결과 파일이 아직 없습니다.</p>', None
    return table([mapper(r) for r in d["rows"]], cols), d


def build(out_path: Path):
    parts = [f"<!DOCTYPE html><html lang='ko'><head><meta charset='utf-8'><title>{T.TITLE}</title>",
             f"<style>{CSS}</style>",
             "<script>window.MathJax={tex:{inlineMath:[['\\\\(','\\\\)']]}};</script>",
             "<script async src='https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js'></script></head><body>",
             f"<h1>{T.TITLE}</h1><p class='sub'>{T.SUBTITLE}</p>", T.TOC, T.SUMMARY,
             (ROOT / "docs" / "theory_ko.html.part").read_text(), T.SCOPE, T.METHOD]
    # results
    parts.append(T.E1_INTRO + sec_e1() + img("e1_convergence.png", T.E1_FIG) + T.E1_TEXT
                 + img("e1_r_adapt_mesh.png", T.E1B_FIG) + T.E1B_TEXT)
    parts.append(T.E2_INTRO + sec_e2() + img("e2_td_vs_data.png", T.E2_FIG) + img("e2_worst_case.png", T.E2_FIG2) + T.E2_TEXT)
    t3, _ = sec_generic("e3/results.json",
                        [("m", "방법", "s"), ("mesh", "메시(셀)", "s"), ("dof", "자유도", "i"), ("nnz", "강성 비영 항", "i"),
                         ("tip", "끝단 처짐 오차", "pct"), ("mde", "평균 절점 변위 오차 (mm)", "f3"), ("rl2", "변위 L2 상대오차", "pct"),
                         ("it", "Newton 반복", "i"), ("t", "시간 (s)", "f2")],
                        lambda r: dict(m=NAME[r["method"]], mesh=r["mesh"], dof=r["dof"], nnz=r["nnz"], tip=r["tip_err"],
                                       mde=r["mean_disp_err"], rl2=r["rel_L2"], it=r["newton_iters"], t=r["wall_s"]))
    parts.append(T.E3_INTRO + t3 + img("e3_deformed.png", T.E3_FIG) + T.E3_TEXT)
    t4, _ = sec_generic("e4/results.json",
                        [("m", "방법", "s"), ("mesh", "메시(셀)", "s"), ("dof", "자유도", "i"), ("dt", "시간 간격", "e"),
                         ("steps", "스텝 수", "i"), ("h", "끝단 이력 L2 오차", "pct"), ("pk", "최대 처짐 오차", "pct"),
                         ("m1", "하중 제거 시점 평균 변위 오차", "f3"), ("t", "시간 (s)", "f1")],
                        lambda r: dict(m=NAME[r["method"]], mesh=r["mesh"], dof=r["dof"], dt=r["dt"], steps=r["steps"],
                                       h=r["tip_hist_relL2"], pk=r["tip_min_err"], m1=r["mean_disp_err_t1"], t=r["wall_s"]))
    parts.append(T.E4_INTRO + t4 + img("e4_tip_history.png", T.E4_FIG) + T.E4_TEXT)
    t5, _ = sec_generic("e5/results.json",
                        [("m", "방법", "s"), ("mesh", "메시(셀)", "s"), ("dof", "자유도", "i"), ("steps", "스텝 수", "i"),
                         ("L", "최종 길이 (mm)", "f2"), ("le", "길이 감소량 오차", "pct"), ("w", "최대 반폭 (mm)", "f2"),
                         ("we", "옆 퍼짐량 오차", "pct"), ("mde", "평균 절점 변위 오차 (mm)", "f3"), ("ep", "최대 소성변형률", "f2"),
                         ("t", "시간 (s)", "f1")],
                        lambda r: dict(m=NAME[r["method"]], mesh=r["mesh"], dof=r["dof"], steps=r["steps"], L=r["final_length"],
                                       le=r["length_err"], w=r.get("max_halfwidth"), we=r.get("spread_err"), mde=r["mean_disp_err"],
                                       ep=r["ep_max"], t=r["wall_s"]))
    parts.append(T.E5_INTRO + t5 + img("e5_taylor_4x40.png", T.E5_FIG1) + img("e5_taylor_8x81.png", T.E5_FIG2) + T.E5_TEXT)
    t6, _ = sec_generic("e6/results.json",
                        [("m", "방법", "s"), ("h", "요소 크기 (mm)", "f3"), ("dof", "자유도", "i"), ("steps", "스텝 수", "i"),
                         ("hist", "보 중앙 처짐 이력 L2 오차", "pct"), ("pk", "최대 처짐 오차", "pct"),
                         ("bm", "보 평균 절점 오차 (mm)", "f3"), ("pm", "발사체 평균 절점 오차 (mm)", "f3"), ("t", "시간 (s)", "f1")],
                        lambda r: dict(m=NAME[r["method"]], h=r["h"], dof=r["dof"], steps=r["steps"], hist=r["mid_hist_relL2"],
                                       pk=r["mid_max_err"], bm=r["beam_mean_disp_err"], pm=r["proj_mean_disp_err"], t=r["wall_s"]))
    parts.append(T.E6_INTRO + t6 + img("e6_deformed.png", T.E6_FIG) + img("e6_history.png", T.E6_FIG2) + T.E6_TEXT)
    t7, _ = sec_generic("e7/results.json",
                        [("m", "방법", "s"), ("nr", "두께 방향 셀 수", "i"), ("dof", "자유도", "i"), ("steps", "스텝 수", "i"),
                         ("E", "흡수 에너지 오차", "pct"), ("F", "평균 압궤력 (N/mm)", "f1"), ("Fr", "기준 평균 압궤력", "f1"),
                         ("fh", "하중-변위 곡선 L2 오차", "pct"), ("mde", "평균 절점 변위 오차 (mm)", "f3"), ("t", "시간 (s)", "f1")],
                        lambda r: dict(m=NAME[r["method"]], nr=r["cells_thru_wall"], dof=r["dof"], steps=r["steps"],
                                       E=r["energy_err"], F=r["mean_force"], Fr=r["mean_force_ref"], fh=r["force_hist_relL2"],
                                       mde=r["mean_disp_err"], t=r["wall_s"]))
    parts.append(T.E7_INTRO + t7 + img("e7_ring_deformed.png", T.E7_FIG) + img("e7_force_disp.png", T.E7_FIG2) + T.E7_TEXT)
    parts += [T.OVERALL, T.APPLICABILITY, T.LIMITS, T.REFERENCES, "</body></html>"]
    out_path.write_text("\n".join(parts), encoding="utf-8")


if __name__ == "__main__":
    build(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "hidenn_report_ko.html")
