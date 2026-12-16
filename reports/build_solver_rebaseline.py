"""Add the re-baselined results (references and general FE rows from CalculiX and
OpenCourant) and the element study (E10) to the Korean report.

  * section 8.8: references and FE rows of E1, E3-E7 recomputed with established
    solvers; C-HiDeNN (the method under study, in-house) scored against them
  * section 9: summary table rebuilt from the same numbers
  * section 11.x: element types on the chip and housing (E10)

Idempotent: earlier insertions (between the marker comments) are replaced.

usage: python reports/build_solver_rebaseline.py <report.html> <out.html>
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

R = Path(__file__).resolve().parent


def J(p):
    return json.loads((R / p).read_text())


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def tab(head, rows):
    h = "".join(f"<th>{c}</th>" for c in head)
    b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table class='t'><tr>{h}</tr>{b}</table>"


NAME = {"FEM-T3": "FEM T3", "FEM-T6": "FEM T6", "FEM-HEX8": "FEM HEX8", "CH_1_2_2.5": "C-HiDeNN (s=1, p=2)",
        "CH_2_3_2.5": "C-HiDeNN (s=2, p=3)"}


def solver_of(r):
    s = r.get("solver", "")
    if "CalculiX" in s:
        return "CalculiX"
    if "OpenCourant" in s:
        return "OpenCourant"
    return "자체 코드(연구 대상)"


def sec88():
    e1 = [r for r in J("e1/results_ccx.json") if r["n"] == 64]
    e1h = [r for r in J("e1/results.json") if r["n"] == 64 and r["method"].startswith("CH")]
    e3 = J("e3/results_ccx.json")
    e4 = J("e4/results_ccx.json")
    e5, e6, e7 = J("e5/results_oc.json"), J("e6/results_oc.json"), J("e7/results_oc.json")
    o = ["<!--REBASE-88-START-->", "<h3>8.8 기존 해석 솔버로 다시 계산한 기준해와 일반 FE 결과</h3>",
         "<p>8.1~8.7의 기준해와 일반 FE 행은 처음에 자체 코드로 계산했습니다. 검증의 독립성을 위해 이를 모두 "
         "공인된 오픈소스 솔버로 다시 계산했습니다. 정적·준정적 문제(E1, E3)와 초탄성 동해석(E4)은 CalculiX 2.21, "
         "소성 충돌과 접촉(E5~E7)은 OpenCourant(OpenRadioss 계열 공개 솔버)를 사용했습니다. 자체 코드는 연구 대상인 "
         "C-HiDeNN에만 쓰고, 그 결과는 같은 CalculiX·OpenCourant 기준해와 비교했습니다.</p>",
         "<p>OpenCourant에는 LS-DYNA 형식 입력으로 쓸 수 있는 평면 변형률 요소가 없습니다. 그래서 2차원 사각형 메시를 "
         "두께 0.1 mm의 육면체 한 층으로 돌출하고 모든 절점의 z 변위를 고정했습니다(완전 적분 육면체, ELFORM 2). "
         "3차원 양해법 코드에서 평면 변형률을 푸는 통상적인 방법입니다. 따라서 E5~E7의 일반 FE 행은 같은 절점 배치의 "
         "HEX8(OpenCourant)이고, 처음 보고서의 T3/T6(자체 코드) 행을 대체합니다.</p>"]
    # E1
    rows = [[NAME[r["method"]], "CalculiX", f"{r['dof']:,}", pct(r["energy"], 3), pct(r["scf_err"], 2),
             f"{r['diff_vs_inhouse']['energy']:.1e}"] for r in e1]
    rows += [[NAME[r["method"]] + f" ({'Nitsche' if r['bc'] == 'nitsche' else '절점 고정'})", "자체 코드",
              f"{r['dof']:,}", pct(r["energy"], 3), pct(r["scf_err"], 2), "-"] for r in e1h
             if r["method"] in NAME]
    o += ["<h4>E1 Kirsch 판 (해석해 기준, 자유도 16,770)</h4>",
          tab(["방법", "솔버", "자유도", "에너지 노름 오차", "응력집중계수 오차", "자체 FE와의 차이"], rows),
          "<p>CalculiX의 CPE3/CPE6 결과는 처음 보고서의 T3/T6 값과 상대차 2e-4 이내로 같았습니다. "
          "E1의 결론은 바뀌지 않습니다.</p>"]
    # E3
    rows = [[NAME.get(r["method"], r["method"]), solver_of(r), r["mesh"], r["dof"], pct(r["tip_err"]),
             pct(r["rel_L2"])] for r in e3["rows"]]
    o += [f"<h4>E3 Neo-Hookean 외팔보 대변형 (기준해: {e3['reference']}, 끝단 처짐 {e3['ref_tip'][1]:.4f} mm)</h4>",
          tab(["방법", "솔버", "셀", "자유도", "끝단 처짐 오차", "변위장 상대 L2 오차"], rows)]
    # E4
    rows = [[NAME.get(r["method"], r["method"]), solver_of(r), r["mesh"], r["dof"], pct(r["tip_hist_relL2"]),
             pct(r["tip_min_err"]), f"{r['mean_disp_err_t1']:.3f}", f"{r['mean_disp_err_end']:.3f}"]
            for r in e4["rows"]]
    o += [f"<h4>E4 하중 제거 외팔보 동해석 (기준해: {e4['reference']}, 끝단 최소 변위 {e4['ref']['tip_min']:.3f} mm)</h4>",
          "<p>CalculiX의 암시적 동해석(*DYNAMIC)을 썼습니다. 수치 감쇠가 없는 사다리꼴 규칙(α=0)에서는 기준 메시의 "
          "고주파 성분 때문에 증분이 7e-5까지 줄어 계산이 지나치게 길어졌습니다. 그래서 HHT α=-0.05를 적용했습니다. "
          "C-HiDeNN은 같은 비압축성 분리형 Neo-Hookean 법칙(CalculiX NEO HOOKE)을 쓰는 자체 양해법으로 풀었습니다. "
          "따라서 시간적분 방식의 차이가 오차에 일부 포함됩니다.</p>",
          tab(["방법", "솔버", "셀", "자유도", "끝단 이력 오차", "끝단 최소 변위 오차", "평균 절점 오차 t=1 (mm)",
               "평균 절점 오차 t=3 (mm)"], rows)]
    # E5
    rows = [[NAME.get(r["method"], r["method"]), solver_of(r), r["mesh"], r["dof"], f"{r['mean_disp_err']:.3f}",
             pct(r["length_err"]), pct(r["spread_err"]), f"{r['ep_max']:.2f}"] for r in e5["rows"]]
    o += [f"<h4>E5 Taylor 충돌 (기준해: {e5['reference']}; 최종 길이 {e5['ref']['final_length']:.3f} mm, "
          f"최대 반폭 {e5['ref']['max_halfwidth']:.3f} mm)</h4>",
          tab(["방법", "솔버", "셀", "자유도", "평균 절점 오차 (mm)", "길이 변화 오차", "퍼짐 오차", "최대 소성변형률"], rows)]
    # E6
    rows = [[NAME.get(r["method"], r["method"]), solver_of(r), r["h"], r["dof"], pct(r["mid_hist_relL2"]),
             pct(r["mid_max_err"]), f"{r['beam_mean_disp_err']:.3f}", f"{r['proj_mean_disp_err']:.3f}"]
            for r in e6["rows"]]
    o += [f"<h4>E6 발사체-보 접촉 (기준해: {e6['reference']}; 보 중앙 최대 처짐 {e6['ref']['mid_max']:.3f} mm)</h4>",
          "<p>OpenCourant에서는 두 부품 사이에 자동 면-면 접촉(*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE, 마찰 없음)을 "
          "정의했습니다. 발사체의 최종 평균 속도는 초기 속도(100 m/s)의 1% 수준인 작은 값이라 방법마다 크게 흩어집니다. "
          "그래서 비교 지표에서 뺐습니다.</p>",
          tab(["방법", "솔버", "셀 크기 (mm)", "자유도", "보 중앙 처짐 이력 오차", "최대 처짐 오차",
               "보 평균 절점 오차 (mm)", "발사체 평균 절점 오차 (mm)"], rows)]
    # E7
    rows = [[NAME.get(r["method"], r["method"]), solver_of(r), r["cells_thru_wall"], r["dof"], pct(r["energy_err"]),
             pct(abs(r["mean_force"] - r["mean_force_ref"]) / r["mean_force_ref"]), f"{r['mean_disp_err']:.4f}"]
            for r in e7["rows"]]
    o += [f"<h4>E7 링 압궤 (기준해: {e7['reference']}; 흡수에너지 {e7['ref']['absorbed_energy']:.1f} N·mm/mm, "
          f"평균 압궤력 {e7['ref']['mean_force']:.2f} N/mm)</h4>",
          "<p>판은 OpenCourant의 이동 강체벽(*RIGIDWALL_PLANAR_MOVING, 질량 1 t로 속도 일정)으로 모델링했습니다. "
          "압궤력은 강체벽 반력 이력에서 얻었습니다. 페널티 접촉의 반력은 순간값이 크게 진동합니다. 그래서 순간 이력 "
          "오차 대신, 4 mm 이후 평균 압궤력과 흡수에너지(힘-변위 적분)로 비교했습니다.</p>",
          tab(["방법", "솔버", "벽 두께 방향 셀", "자유도", "흡수에너지 오차", "평균 압궤력 오차",
               "평균 절점 오차 (mm)"], rows),
          "<p><b>해석.</b> 기존 솔버로 기준해를 바꿔도 결론의 방향은 같았습니다. C-HiDeNN은 같은 절점 수의 선형 요소보다 "
          "변위장이 더 정확한 경우가 많았습니다(E7 변위장 오차는 HEX8의 약 절반). 그러나 흡수에너지·압궤력 같은 적분량은 "
          "OpenCourant HEX8이 더 정확했고, 계산 시간은 C-HiDeNN이 수 배에서 수십 배 길었습니다. E6의 처짐 지표는 "
          "두 방법이 모두 1% 이내로 비슷했습니다.</p>",
          "<!--REBASE-88-END-->"]
    return "\n".join(o)


def sec9():
    e1 = {r["method"]: r for r in J("e1/results_ccx.json") if r["n"] == 64}
    e1h = {(r["method"], r["bc"]): r for r in J("e1/results.json") if r["n"] == 64}
    e3 = {(r["method"], r["mesh"]): r for r in J("e3/results_ccx.json")["rows"]}
    e4 = {(r["method"], r["mesh"]): r for r in J("e4/results_ccx.json")["rows"]}
    e5 = {(r["method"], r["mesh"]): r for r in J("e5/results_oc.json")["rows"]}
    e6 = {(r["method"], r["h"]): r for r in J("e6/results_oc.json")["rows"]}
    e7 = {(r["method"], r["cells_thru_wall"]): r for r in J("e7/results_oc.json")["rows"]}
    ch = "CH_1_2_2.5"
    mf = lambda r: pct(abs(r["mean_force"] - r["mean_force_ref"]) / r["mean_force_ref"])
    rows = [
        ["E1 선형 정적", "자유도 16,770", "에너지 노름 오차", "T3 " + pct(e1["FEM-T3"]["energy"], 2) + " / T6 " +
         pct(e1["FEM-T6"]["energy"], 3) + " (CalculiX)",
         pct(e1h[(ch, "nitsche")]["energy"], 3) + " (Nitsche)", "해석해"],
        ["E3 비선형 정적", "20×2 셀", "끝단 처짐 오차", "T3 " + pct(e3[("FEM-T3", "20x2")]["tip_err"]) + " / T6 " +
         pct(e3[("FEM-T6", "20x2")]["tip_err"], 2) + " (CalculiX)", pct(e3[(ch, "20x2")]["tip_err"], 2),
         "CalculiX CPE6 160×16"],
        ["E4 비선형 동적", "40×4 셀", "끝단 이력 오차", "T3 " + pct(e4[("FEM-T3", "40x4")]["tip_hist_relL2"]) + " / T6 " +
         pct(e4[("FEM-T6", "40x4")]["tip_hist_relL2"]) + " (CalculiX)", pct(e4[(ch, "40x4")]["tip_hist_relL2"]),
         "CalculiX CPE6 160×16 동해석"],
        ["E5 소성 충돌", "8×81 셀", "평균 절점 오차 (mm)", f"HEX8 {e5[('FEM-HEX8', '8x81')]['mean_disp_err']:.2f} (OpenCourant)",
         f"{e5[(ch, '8x81')]['mean_disp_err']:.2f}", "OpenCourant 32×324"],
        ["E6 두 물체 접촉", "h = 0.5 mm", "보 평균 절점 오차 (mm) / 최대 처짐 오차",
         f"HEX8 {e6[('FEM-HEX8', 0.5)]['beam_mean_disp_err']:.3f} / {pct(e6[('FEM-HEX8', 0.5)]['mid_max_err'])} (OpenCourant)",
         f"{e6[(ch, 0.5)]['beam_mean_disp_err']:.3f} / {pct(e6[(ch, 0.5)]['mid_max_err'])}", "OpenCourant h = 0.0625 mm"],
        ["E7 링 압궤", "두께 4셀", "평균 압궤력 오차 / 흡수에너지 오차 / 형상 오차 (mm)",
         f"HEX8 {mf(e7[('FEM-HEX8', 4)])} / {pct(e7[('FEM-HEX8', 4)]['energy_err'])} / "
         f"{e7[('FEM-HEX8', 4)]['mean_disp_err']:.4f} (OpenCourant)",
         f"{mf(e7[(ch, 4)])} / {pct(e7[(ch, 4)]['energy_err'])} / {e7[(ch, 4)]['mean_disp_err']:.4f}",
         "OpenCourant 두께 16셀"],
    ]
    return ("<!--REBASE-9-START--><p>각 예제의 대표 지표를 같은 자유도 조건에서 모았습니다. 일반 FE와 기준해는 모두 "
            "CalculiX 또는 OpenCourant로 계산했고, C-HiDeNN만 자체 코드입니다(8.8절).</p>"
            + tab(["예제", "조건", "지표", "일반 FE (솔버)", "C-HiDeNN", "기준해"], rows) + "<!--REBASE-9-END-->")


def sec_e10():
    h, c = J("e10/results_housing.json"), J("e10/results_chip.json")
    LAB = {"TET4": "TET4 (C3D4)", "TET10": "TET10 (C3D10)", "HEX8": "HEX8 완전 적분 (C3D8)",
           "HEX8I": "HEX8 비적합 모드 (C3D8I)", "HEX20R": "HEX20 감차 적분 (C3D20R)"}
    rh = [[LAB[r["element"]], r["h"], f"{r['dof']:,}", pct(r["d_centre_err"]), pct(r["d_side_err"]), pct(r["rel_L2"]),
           f"{r['wall_s']:.1f}"] for r in h["rows"]]
    rc = [[LAB[r["element"]], r["h"], f"{r['dof']:,}", pct(r["warpage_err"], 2), pct(r["rel_L2"], 2),
           f"{r['wall_s']:.1f}"] for r in c["rows"]]
    href, cref = h["ref"], c["ref"]
    o = ["<!--REBASE-E10-START-->", "<h3>11.7 요소 종류 비교: 사면체와 육면체 (E10, CalculiX)</h3>",
         "<p>칩 패키지와 하우징의 공칭 설계를 여러 요소로 풀어, 같은 자유도에서 정확도를 비교했습니다. 모든 해석은 "
         "CalculiX입니다. 사면체 메시는 gmsh 자유 메시이고, 육면체 메시는 전부 헥사인 메시입니다. 칩은 블록 구조 격자, "
         "하우징은 사각형 바닥 메시를 높이별로 쌓은 층 돌출 메시입니다. 사용자의 caelab-mesher hex-dominant 모드는 두 "
         "부품에서 헥사 메시를 만들지 못했습니다(칩 2×2×3 적층은 검증 실패, 하우징은 헥사 0%). 이 사례는 메셔 저장소 "
         "이슈 #24에 재현 파일과 함께 등록했습니다. 하우징의 하중 원판 경계는 모든 메시에 메시선으로 넣어, 모든 모델의 "
         "하중이 정확히 같습니다.</p>",
         f"<p>하우징 기준해: C3D10 {href['TET10']['dof']:,} 자유도(원판 중심 최대 처짐 {href['TET10']['d_centre']:.3f} mm)와 "
         f"C3D20R {href['HEX20R']['dof']:,} 자유도({href['HEX20R']['d_centre']:.3f} mm). 두 기준해의 차이는 0.6%이고, "
         "아래 오차는 C3D10 기준입니다. 따라서 1% 미만의 차이는 기준해 불확실성 범위 안입니다.</p>",
         tab(["요소", "목표 크기 h (mm)", "자유도", "중앙 원판 처짐 오차", "측면 원판 처짐 오차", "변위장 상대 L2 오차",
              "CalculiX 시간 (초)"], rh),
         f"<p>칩 기준해: C3D10 {cref['TET10']['dof']:,} 자유도(휨 {1e3 * cref['TET10']['warpage']:.2f} µm)와 C3D20R "
         f"{cref['HEX20R']['dof']:,} 자유도({1e3 * cref['HEX20R']['warpage']:.2f} µm), 차이 2e-5.</p>",
         tab(["요소", "목표 크기 h (mm)", "자유도", "휨 오차", "변위장 상대 L2 오차", "CalculiX 시간 (초)"], rc),
         "<p><b>해석.</b> 얇은 바닥(1 mm)의 굽힘이 지배하는 하우징에서 TET4는 메시를 줄여도 처짐을 60% 이상 작게 "
         "계산했습니다(전단·체적 잠김). 완전 적분 HEX8도 14~42% 강하게 나왔습니다. 2차 요소(TET10, HEX20R)와 비적합 "
         "모드 HEX8(C3D8I)은 1~4% 이내였습니다. 열 휨이 지배하는 칩에서도 순서는 같지만, 층이 두꺼워 잠김이 약하므로 "
         "차이가 작았습니다(TET4 22~29%, HEX8 3~13%, 나머지 0.1% 미만). C-HiDeNN이 비교 대상으로 삼아야 하는 것은 실무에서 "
         "쓰는 TET10·HEX20·C3D8I 수준의 요소이며, TET4와 비교하면 장점이 과장됩니다.</p>",
         "<!--REBASE-E10-END-->"]
    return "\n".join(o)


def replace_block(s, tag, new, anchor):
    a, b = f"<!--REBASE-{tag}-START-->", f"<!--REBASE-{tag}-END-->"
    if a in s:
        return s[:s.index(a)] + new + s[s.index(b) + len(b):]
    return s.replace(anchor, new + "\n" + anchor, 1)


def main(src, dst):
    s = Path(src).read_text()
    s = replace_block(s, "88", sec88(), "<h2>9. 종합 비교")
    # section 9: replace the old summary table (first table after the heading) once
    i = s.index("<h2>9. 종합 비교")
    if "<!--REBASE-9-START-->" in s:
        s = replace_block(s, "9", sec9(), "")
    else:
        t0 = s.index("<p>", i)
        t1 = s.index("</table>", t0) + len("</table>")
        s = s[:t0] + sec9() + s[t1:]
    s = replace_block(s, "E10", sec_e10(), "<h2>12.")
    Path(dst).write_text(s)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
