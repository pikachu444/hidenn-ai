"""Insert the chapter on product-like 3D parts (E8, E9, OpenCourant E5 check)
into the Korean report. Numbers come from results/*.json; figures are embedded.

usage: python reports/build_products_chapter.py <report.html> <out.html>
"""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def img(name, cap):
    p = ROOT / "figures" / name
    if not p.exists():
        return ""
    b = base64.b64encode(p.read_bytes()).decode()
    return f'<figure><img src="data:image/png;base64,{b}" style="max-width:100%"><figcaption>{cap}</figcaption></figure>'


def load(tag):
    p = ROOT / "results" / f"{tag}.json"
    return json.loads(p.read_text()) if p.exists() else None


def at_modes(curve, ms):
    return [c for c in curve if c["modes"] in ms]


def pct(x):
    return f"{100 * x:.1f}%"


def result_table(d, qlabel, unit_scale=1.0, qunit="µm"):
    rows = ["<table class='t'><tr><th>방법</th><th>설정</th><th>사전 계산 시간(초)</th>"
            "<th>FE 해석 환산 횟수</th><th>변위 상대오차 평균 / 최대(CalculiX 대비)</th>"
            f"<th>{qlabel} 오차 평균 / 최대({qunit})</th></tr>"]
    fs = d["full_solve_s"]
    last = d["td"]["curve"][-1]["modes"]
    marks = sorted({5, 10, 20, 30, last} & {c["modes"] for c in d["td"]["curve"]})
    for c in at_modes(d["td"]["curve"], marks):
        rows.append(f"<tr><td>TD(분리형 평가)</td><td>{c['modes']}모드</td><td>{c['offline_s']:.0f}</td>"
                    f"<td>{c['offline_s'] / fs:.0f}</td><td>{pct(c['rel_l2_mean'])} / {pct(c['rel_l2_max'])}</td>"
                    f"<td>{unit_scale * c['warp_abs_um_mean']:.2f} / {unit_scale * c['warp_abs_um_max']:.2f}</td></tr>")
    c = d["td"]["curve"][-1]
    rows.append(f"<tr><td>TD + 축소 Galerkin</td><td>{c['modes']}모드</td><td>{c['offline_s']:.0f}</td>"
                f"<td>{c['offline_s'] / fs:.0f}</td><td>{pct(c['galerkin_rel_l2_mean'])} / "
                f"{pct(c['galerkin_rel_l2_max'])}</td><td>{unit_scale * c['galerkin_warp_abs_um_mean']:.2f} / "
                f"{unit_scale * c['galerkin_warp_abs_um_max']:.2f}</td></tr>")
    for c in d["ccx"]["pod_rbf"]:
        rows.append(f"<tr><td>POD+RBF</td><td>CalculiX {c['N']}회, 기저 {c['rank']}개</td><td>{c['offline_s']:.0f}</td>"
                    f"<td>{c['N']}</td><td>{pct(c['rel_l2_mean'])} / {pct(c['rel_l2_max'])}</td>"
                    f"<td>{unit_scale * c['warp_abs_um_mean']:.2f} / {unit_scale * c['warp_abs_um_max']:.2f}</td></tr>")
    rows.append("</table>")
    return "\n".join(rows)


def chapter():
    e8 = load("e8_chip_warpage")
    e9 = load("e9_housing")
    oc = json.loads((ROOT / "reports" / "e5" / "opencourant.json").read_text())
    H = []
    H.append("<h2>11. 확장 실험: 제품형 3차원 형상과 형상 설계 변수</h2>")
    H.append("""<p>앞 장까지의 매개변수 실험(E2, E2b)은 구멍 뚫린 평판과 분할 외팔보처럼 형상이 단순한 2차원 문제였습니다.
실제 설계 변경 검토는 자동차 브래킷, 가전·모바일 기기의 하우징, 반도체 패키지처럼 여러 부품과 얇은 형상 요소(리브, 보스, 개구부, 적층)가 섞인
3차원 형상에서 이루어집니다. 이 장에서는 TD를 비정형 3차원 메시로 확장하고 형상 변수를 메시 모핑으로 다룬 뒤,
제품을 닮은 두 가지 3차원 문제에서 데이터 없는 TD, 데이터 기반 POD+RBF, 전체 유한요소 해석(FE)을 같은 시험 설계에서 비교합니다.
양해법 기준해 확인을 위해 E5 Taylor 충돌 문제를 OpenCourant로 다시 풀었고, 그 결과도 함께 정리합니다.</p>""")

    H.append("<h3>11.1 공간-매개변수 텐서 분해의 3차원 확장</h3>")
    H.append("""<p>TAPS(Guo 외, arXiv 2503.13933)와 HiDeNN-TD는 공간 좌표 x, y, z까지 각각 분리해 1차원 함수의 곱으로 표현합니다.
이 방식은 직육면체에 가까운 영역에서는 매우 효율적이지만, 리브나 보스가 있는 비정형 형상에는 그대로 쓸 수 없습니다.
이 연구에서는 공간 인자를 분리하지 않고 하나의 유한요소 변위장으로 둔, 이른바 공간-매개변수 분리(PGD; Chinesta, Ladevèze, Cueto,
Arch. Comput. Methods Eng. 18, 2011)를 구현했습니다.</p>
<p style="text-align:center">u(x, μ) ≈ Σ<sub>m</sub> U<sub>m</sub>(x) · Π<sub>p</sub> F<sub>mp</sub>(μ<sub>p</sub>)</p>
<ul>
<li><b>공간 인자 U<sub>m</sub>:</b> TET10 요소의 절점 변위 벡터입니다. 임의의 3차원 메시를 그대로 씁니다.</li>
<li><b>매개변수 인자 F<sub>mp</sub>:</b> 각 설계 변수 구간의 Gauss-Legendre 점에서 정의한 값이며, 점 사이는 Lagrange 보간으로 평가합니다.
Gauss 점은 매개변수 공간 적분의 구적점과 보간점을 겸합니다.</li>
<li><b>재료·하중 변수(아핀 변수):</b> 강성 행렬과 하중 벡터가 해당 변수에 선형으로 의존하므로(K = Σ E<sub>i</sub> K<sub>i</sub>) 추가 비용 없이 분리됩니다.</li>
<li><b>형상 변수:</b> 행렬이 변수에 비선형으로 의존하므로, 형상 변수의 Gauss 격자점마다 모핑한 메시에서 강성 행렬과 하중을 미리 조립해 표로 둡니다.
연결 관계가 같으므로 모든 행렬이 같은 희소 구조를 공유합니다.</li>
</ul>
<p>풀이는 에너지 최소화에 따른 탐욕적 모드 추가입니다. 새 모드마다 공간 문제 한 번(공칭 형상의 분해를 전처리로 쓰는 공액경사법)과
매개변수 인자의 점별 닫힌 해 갱신을 번갈아 반복하고, 모드를 추가한 뒤에는 공간 모드를 고정한 채 모든 매개변수 인자를 다시 최적화합니다.
앞 장의 2차원 구현에서 쓴 전체 Newton 갱신은 공간 모드가 수만 자유도인 3차원 문제에서는 비용이 맞지 않아 이 방식으로 대체했습니다.
온라인 평가는 두 가지를 제공합니다. 하나는 분리형 식을 그대로 계산하는 방법이고, 다른 하나는 구한 공간 모드를 축소 기저로 삼아
설계점마다 작은 Galerkin 방정식을 푸는 방법입니다(형상 변수 방향은 축소 행렬을 Gauss 점 사이에서 보간).</p>
<p><b>비용 구조에 대한 주의.</b> 형상 변수의 격자 조립 횟수는 형상 변수 개수에 대해 지수적으로 늘어납니다(변수당 5점이면 2개 25회, 3개 125회, 6개 15,625회).
재료·하중 변수는 몇 개를 추가해도 조립 비용이 늘지 않습니다. 형상 변수가 많은 경우에는 연산자 자체를 경험적 보간(EIM/DEIM)으로 분리해야 하며,
이 부분은 이번 구현에 포함하지 않았습니다. 공개된 HiDeNN 계열 문헌에도 형상 변수 다수를 이렇게 처리한 3차원 예는 찾지 못했습니다.</p>""")

    H.append("<h3>11.2 형상 변화의 표현: 메시 모핑</h3>")
    H.append("""<p>형상 변수 θ는 기준 메시의 절점을 x(θ) = X + Σ(θ<sub>p</sub> − θ<sub>p0</sub>) D<sub>p</sub>(X)로 옮겨 표현합니다.
재메싱하지 않으므로 모든 설계에서 절점 대응이 유지되고, 변위장을 설계끼리 직접 비교할 수 있습니다.
변위 모드 D<sub>p</sub>를 만드는 일반적 방법은 움직일 경계면의 이동량을 Laplace 방정식으로 내부에 퍼뜨리는 조화 확장(ALE 메시 이동에서 쓰는 방식)입니다.
이를 먼저 구현했으나, 하우징 예제에서 리브 윗면이 벽과 만나는 모서리, 개구부 모서리처럼 <b>움직이는 면과 고정된 면이 모서리를 공유하는 곳에서 해가 특이해져
요소가 뒤집혔습니다</b>(최소 체적비 −1.56). 요소 체적 기반 강성화(Stein·Tezduyar·Benney 2003)를 넣어도 해결되지 않았습니다.
그래서 자유형상변형(FFD; Sederberg & Parry 1986)과 같은 계열인 상자형 사상, 즉 이동 방향 좌표에 대해 구간별 선형이고 직교 방향으로 선형 혼합하는 사상을 사용했습니다.
사상이 삼각 구조이므로 Jacobian 행렬식이 이동 방향 신장비와 같아, 설계 범위 전체에서 요소가 뒤집히지 않음을 손으로 확인할 수 있습니다.
하우징의 설계 범위 꼭짓점 8개에서 최소 체적비는 0.29였습니다.</p>""")

    H.append("<h3>11.3 기준해 검증</h3>")
    H.append(f"""<table class='t'><tr><th>항목</th><th>비교 대상</th><th>결과</th></tr>
<tr><td>칩 패키지 열 휨(다재료, 열팽창)</td><td>CalculiX 2.21, 같은 TET10(C3D10) 메시와 재료</td><td>절점 변위 최대 상대차 4.7×10<sup>−7</sup>, 모서리 휨 −104.158 µm 일치</td></tr>
<tr><td>하우징 누름 시험(모핑된 형상)</td><td>CalculiX 2.21, 같은 메시와 절점 하중</td><td>절점 변위 최대 상대차 1.2×10<sup>−7</sup></td></tr>
<tr><td>E5 Taylor 충돌(평면변형률, 탄소성 대변형)</td><td>OpenCourant latest-20261011(Linux), 같은 메시를 LS-DYNA 형식 입력으로 작성</td>
<td>최종 길이 {oc['final_length_mm']:.3f} mm(자체 기준해 {oc['inhouse_ref']['final_length_mm']:.3f} mm, 차이 {abs(100 * oc['diff']['length_rel']):.1f}%),
측면 최대 폭 {oc['max_halfwidth_mm']:.3f} mm(기준 {oc['inhouse_ref']['max_halfwidth_mm']:.3f} mm, 퍼짐량 기준 {100 * oc['diff']['spread_rel']:.1f}%)</td></tr>
</table>
<p>OpenCourant는 엔진 {oc['cycles']:,}사이클, {oc['engine_s'] / 60:.0f}분(2 스레드)이 걸렸습니다. 큰 변형으로 안정 시간 간격이 7×10<sup>−9</sup> s에서 3.5×10<sup>−10</sup> s로 줄었기 때문입니다.
이 결과로 8장의 E5 기준해(자체 양해법 코드)가 독립된 상용급 공개 코드와 1% 안팎에서 일치함을 확인했습니다.</p>""")

    if e8:
        H.append("<h3>11.4 E8 칩 패키지 열 휨(설계 변수 6개)</h3>")
        H.append(f"""<p>플립칩 몰드 패키지의 1/4 대칭 모델입니다. 유기 기판(두께 0.4 mm) 위에 실리콘 다이(두께 0.3 mm)가 있고, 에폭시 몰드가 다이를 덮습니다.
몰드 경화 온도(175 °C)에서 상온으로 식을 때(ΔT = −150 K) 재료 간 열팽창계수 차이로 생기는 휨을 계산합니다.
메시는 TET10 요소 {e8['mesh']['tets']:,}개, 자유도 {e8['mesh']['free_dofs']:,}개입니다.</p>
<table class='t'><tr><th>설계 변수</th><th>범위</th><th>종류</th></tr>
<tr><td>다이 반폭</td><td>3 ~ 6 mm</td><td>형상(모핑, 평면 방향)</td></tr>
<tr><td>다이 위 몰드 두께</td><td>0.2 ~ 0.6 mm</td><td>형상(모핑, 두께 방향)</td></tr>
<tr><td>기판 탄성계수 / 열팽창계수</td><td>15 ~ 35 GPa / 12 ~ 18 ppm/K</td><td>재료(아핀)</td></tr>
<tr><td>몰드 탄성계수 / 열팽창계수</td><td>10 ~ 30 GPa / 6 ~ 14 ppm/K</td><td>재료(아핀)</td></tr>
</table>
<p>TD는 형상 변수 격자 5×5(조립 25회, {e8['td']['tabulate_s']:.0f}초)와 재료 변수당 Gauss 5점을 썼습니다. POD+RBF는 Sobol 표본 N개를 FE로 풀어 학습했습니다.
시험 설계는 범위 안의 무작위 40개이며, 휨(모서리와 중심의 z 변위 차)은 {e8['qoi_um_range'][0]:.0f} ~ {e8['qoi_um_range'][1]:.0f} µm로 설계에 따라 부호가 바뀝니다.
FE 1회는 평균 {e8['full_solve_s']:.1f}초입니다.</p>""")
        H.append(result_table(e8, "모서리 휨"))
        H.append(img("e8_chip_warpage_convergence.png", "그림 11-1. E8 사전 계산 시간에 따른 시험 오차. 왼쪽은 변위장 상대오차, 오른쪽은 모서리 휨 오차."))
        H.append(img("e8_chip_warpage_bottom.png", "그림 11-2. E8 기판 바닥면 z 변위. 왼쪽 두 그림은 휨이 가장 큰 설계와 가장 작은 설계의 FE 해, 오른쪽은 오차가 중앙값인 설계의 TD 오차."))
        c40 = e8["td"]["curve"][-1]
        p100 = next(c for c in e8["ccx"]["pod_rbf"] if c["N"] == 100)
        H.append(f"""<p><b>해석.</b></p><ul>
<li>같은 FE 해석 환산 횟수(약 100~130회)로 비교하면 TD와 POD+RBF는 대등합니다. TD {c40['modes']}모드({c40['offline_s']:.0f}초)는 변위 오차 {pct(c40['rel_l2_mean'])}, 휨 오차 평균 {c40['warp_abs_um_mean']:.1f} µm이고,
POD+RBF(CalculiX 100회, {p100["offline_s"]:.0f}초)는 {pct(p100['rel_l2_mean'])}, {p100['warp_abs_um_mean']:.1f} µm입니다. TD의 사전 계산은 자체 FE 약 {c40['offline_s'] / e8['full_solve_s']:.0f}회 분량입니다.
벽시계 시간은 CalculiX가 빨라(1회 {e8['ccx']['ccx_solve_s']:.1f}초) POD+RBF가 유리합니다. 이 문제에서는 TD가 "데이터 없이" 만든다는 점이 비용상 이점으로 이어지지 않았습니다.</li>
<li>TD는 모드 수에 대해 느리게, 계단 모양으로 수렴했습니다. 원인은 정식화에 있습니다. TD는 매개변수 공간 전체의 포텐셜 에너지를 최소화하므로 에너지가 큰 응답부터 맞춥니다.
열 하중에서는 각 재료가 자유 팽창하려는 것을 서로 구속하는 평면 내 응력 상태가 에너지 대부분을 차지하고, 설계자가 보는 휨은 에너지가 작은 굽힘 변형입니다.
작은 격자(64점) 점검에서 TD 16모드는 에너지 노름 오차 1.9%였지만 변위 오차는 12%였고, 같은 점들의 최적 기저(POD) 12개로 Galerkin 풀이를 하면 0.6%였습니다.
<b>에너지 기준으로 수렴하더라도 관심량(휨)의 정확도는 따로 확인해야 한다</b>는 뜻입니다.</li>
<li>축소 Galerkin 평가는 모드가 적을 때 분리형 평가보다 훨씬 정확하지만(10모드 {pct(e8['td']['curve'][9]['galerkin_rel_l2_mean'])} 대 {pct(e8['td']['curve'][9]['rel_l2_mean'])}) 약 5%에서 멈춥니다.
Galerkin은 에너지 최적이라 같은 이유로 굽힘 성분의 오차를 남깁니다. 형상 변수 방향의 보간 오차는 Gauss 5점에서 10<sup>−4</sup> 수준으로 확인해, 원인이 아님을 배제했습니다.</li>
<li>최대 오차(변위 상대오차 최대값)는 두 방법 모두 휨이 0 근처인 설계에서 커집니다. 휨 자체가 작아 상대값이 과장되므로, 표에는 µm 단위 절대오차를 함께 적었습니다.</li>
</ul>""")

    if e9:
        H.append("<h3>11.5 E9 모바일 하우징 누름 시험(설계 변수 6개)</h3>")
        H.append(f"""<p>모바일 기기 후면 하우징의 한 구획(60×40 mm)입니다. 바닥판, 둘레 벽(두께 1.2 mm, 높이 6 mm), 바닥을 가로지르는 리브 2개(두께 0.8 mm),
나사 보스 4개(외경 5 mm, 구멍 2 mm), 카메라 개구부를 갖습니다. 재료는 PC/ABS(포아송비 0.38)이고, 나사 구멍 내면을 고정한 채
바닥 바깥면의 두 원형 영역(중앙 반경 5 mm, 개구부 옆 반경 4 mm)에 누름 압력을 줍니다. TET10 요소 {e9['mesh']['tets']:,}개, 자유도 {e9['mesh']['free_dofs']:,}개입니다.</p>
<table class='t'><tr><th>설계 변수</th><th>범위</th><th>종류</th></tr>
<tr><td>바닥 두께</td><td>0.7 ~ 1.3 mm</td><td>형상(모핑)</td></tr>
<tr><td>리브 높이</td><td>1.0 ~ 4.0 mm</td><td>형상(모핑)</td></tr>
<tr><td>카메라 개구부 폭</td><td>5 ~ 11 mm</td><td>형상(모핑)</td></tr>
<tr><td>탄성계수</td><td>1.8 ~ 3.0 GPa</td><td>재료(아핀, 응답은 1/E)</td></tr>
<tr><td>중앙 누름 압력 / 측면 누름 압력</td><td>0 ~ 1 MPa / 0 ~ 1 MPa</td><td>하중(아핀)</td></tr>
</table>
<p>형상 변수가 3개이므로 TD는 격자 4×4×4(조립 64회, {e9['td']['tabulate_s']:.0f}초)를 썼습니다. 관심량은 중앙 누름점의 처짐이며,
시험 설계 40개에서 {e9['qoi_um_range'][0] / 1000:.2f} ~ {e9['qoi_um_range'][1] / 1000:.2f} mm입니다. FE 1회는 평균 {e9['full_solve_s']:.1f}초입니다.</p>""")
        H.append(result_table(e9, "중앙 처짐", unit_scale=1.0))
        H.append(img("e9_housing_convergence.png", "그림 11-3. E9 사전 계산 시간에 따른 시험 오차."))
        H.append(img("e9_housing_bottom.png", "그림 11-4. E9 바닥면 z 변위(모핑된 형상). 왼쪽 두 그림은 처짐이 가장 작은 설계와 가장 큰 설계의 FE 해, 오른쪽은 오차가 중앙값인 설계의 TD 오차."))
        H.append("<!--E9_DISCUSSION-->")
    H.append("<!--PRODUCTS_SUMMARY-->")
    return "\n".join(H)


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    s = src.read_text(encoding="utf-8")
    if "<h2>11. 확장 실험" in s:
        a = s.index("<h2>11. 확장 실험")
        b = s.index("<h2>12. 이 연구의 한계")
        s = s[:a] + s[b:]
        s = s.replace("<h2>12. 이 연구의 한계", "<h2>11. 이 연구의 한계").replace("<h2>13. 참고문헌", "<h2>12. 참고문헌")
    ch = chapter()
    extra = Path(ROOT / "reports" / "products_discussion_ko.html")
    if extra.exists():
        parts = extra.read_text(encoding="utf-8").split("<!--SPLIT-->")
        ch = ch.replace("<!--E9_DISCUSSION-->", parts[0]).replace("<!--PRODUCTS_SUMMARY-->", parts[1] if len(parts) > 1 else "")
    s = s.replace("<h2>11. 이 연구의 한계", "<h2>12. 이 연구의 한계").replace("<h2>12. 참고문헌", "<h2>13. 참고문헌")
    i = s.index("<h2>12. 이 연구의 한계")
    s = s[:i] + ch + "\n" + s[i:]
    dst.write_text(s, encoding="utf-8")
    print("written", dst, len(s))


if __name__ == "__main__":
    main()
