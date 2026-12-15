"""Korean narrative of the report. Numbers quoted here were read from
reports/*/results.json; tables in the report are generated from those files."""

TITLE = "HiDeNN-AI 계열 기법 해설과 FEM 대비 검증"
SUBTITLE = ("대상: FEM 솔버를 개발해 본 경험은 있으나 AI 전문가는 아닌 엔지니어 · "
            "근거: 공개 논문과 이 연구의 독립 재구현(hidenn-study, JAX) · 작성: 2026년 12월 16일")

TOC = """<nav><b>목차</b><ol>
<li><a href="#s0">요약</a></li><li><a href="#s1">대상 기술의 정체</a></li>
<li><a href="#s2">"사전 학습이 필요 없다"는 말의 정확한 의미</a></li><li><a href="#s3">HiDeNN: 형상함수의 신경망 표현과 r-적응</a></li>
<li><a href="#s4">C-HiDeNN: 합성곱 패치 보간</a></li><li><a href="#s5">INN과 텐서 분해(TD, TAPS)</a></li>
<li><a href="#s6">공개 자료가 보여 준 범위</a></li><li><a href="#s7">구현과 검증 방법</a></li>
<li><a href="#s8">예제별 결과</a></li><li><a href="#s9">종합 비교</a></li>
<li><a href="#s10">충돌·다파트 접촉 해석에 대한 적용 가능성</a></li><li><a href="#s11">이 연구의 한계</a></li>
<li><a href="#s12">참고문헌</a></li></ol></nav>"""

SUMMARY = "@@SUMMARY@@"

SCOPE = """<section id="s6"><h2>6. 공개 자료가 보여 준 범위와 보여 주지 않은 범위</h2>
<p>사용자께서 궁금해하신 "충돌해석이나 다파트 접촉 문제에서 사용성을 제대로 증명했는가"에 대해, 확인한 공개 자료를 문제 유형별로 정리하면 다음과 같습니다.</p>
<table class="t"><tr><th>문제 유형</th><th>공개 자료에서 확인한 내용</th><th>판단</th></tr>
<tr><td>선형 정적(탄성, 열전도)</td><td>HiDeNN, C-HiDeNN, INN 논문 다수. 같은 메시 FEM 대비 정확도 향상, 수렴 차수 확인</td><td>충분히 검증됨</td></tr>
<tr><td>매개변수 대리모델(데이터 없음)</td><td>TAPS, INN-TD: 금속 적층 제조 열해석, 고차원 매개변수 PDE. 기존 해석 대비 1,370배 속도, 수십억 자유도 주장</td><td>열전달 계열에서 강한 결과. 구조 비선형에는 미확인</td></tr>
<tr><td>초탄성 대변형 정적·동적</td><td>C-HiDeNN 비선형(2026): Neo-Hookean, Mooney-Rivlin, 중앙차분 동해석. 같은 메시 FEM 대비 오차 5% 미만 대 15~78%</td><td>검증됨. 단 비교 대상이 같은 메시의 선형 FEM이며, 일부 예제는 FEM이 더 빠르고 메모리도 적게 씀</td></tr>
<tr><td>소성</td><td>COMPLAS 2023 초록: DIC 데이터로 소성 물성 보정. 소성 동해석 결과는 찾지 못함</td><td>미검증</td></tr>
<tr><td>접촉(단일·다파트)</td><td>찾지 못함</td><td>미검증</td></tr>
<tr><td>충돌(셸, 파단, 다파트, 고속 대변형)</td><td>찾지 못함. 셸 요소 정식화 자체가 공개 문헌에 없음</td><td>미검증</td></tr>
</table>
<p>따라서 "충돌·접촉에서 사용성을 증명했는가"에 대한 답은 <b>공개 자료 기준으로는 아니오</b>입니다. 이 연구가 4·5단계 예제(Taylor 충돌, 두 물체 접촉, 링 압궤)를 직접 만든 이유입니다. 이 예제들의 결과는 논문의 주장을 재현한 것이 아니라, 같은 원리를 충돌형 문제로 확장했을 때의 거동을 처음 확인한 것으로 읽어 주십시오.</p>
<p class="note">회사(HIDENN-AI LLC)의 상용 제품에 비공개 기능이 있을 수 있으나, 공개되지 않은 내용은 평가하지 않았습니다.</p>
</section>"""

METHOD = """<section id="s7"><h2>7. 구현과 검증 방법</h2>
<h3>7.1 코드 구성</h3>
<p>공개 코드는 INN의 일부(<code>pyinn</code>, JAX 기반)뿐이고 C-HiDeNN 비선형·TAPS 코드는 공개되어 있지 않아, 논문의 수식을 따라 독립적으로 재구현했습니다. 저장소 <code>hidenn-study</code>는 다음과 같이 나뉩니다.</p>
<table class="t"><tr><th>모듈</th><th>역할</th></tr>
<tr><td><code>mesh.py</code></td><td>삼각형 메시 생성(사각형, 구멍 뚫린 판, 링)</td></tr>
<tr><td><code>interp/fem.py</code>, <code>interp/chidenn.py</code></td><td>보간: FEM T3·T6, C-HiDeNN(패치, RBF, 다항식). 모든 방법이 "적분점에서의 지지 절점·형상함수·기울기"라는 같은 형식으로 결과를 내도록 통일</td></tr>
<tr><td><code>mechanics.py</code></td><td>에너지, 내력, 접선 강성, 집중 질량, 하중, Nitsche 항. 보간과 무관하게 동일 코드</td></tr>
<tr><td><code>materials.py</code></td><td>선형 탄성, Neo-Hookean, 유한 변형 J2 소성(로그 변형률 반경 복귀, LS-DYNA MAT_024·OpenRadioss LAW36과 같은 계열)</td></tr>
<tr><td><code>solvers/static.py</code>, <code>solvers/explicit.py</code></td><td>선형 해석, 증분 Newton, 중앙차분 양해법(집중 질량, 반 스텝 속도, 요소 크기에 따른 시간 간격 갱신)</td></tr>
<tr><td><code>contact.py</code></td><td>질량 비례 벌칙 접촉: 강체벽, 절점-선분(양방향)</td></tr>
<tr><td><code>hidenn_r.py</code>, <code>td.py</code></td><td>HiDeNN r-적응, 공간·매개변수 텐서 분해 솔버</td></tr>
</table>
<h3>7.2 공정한 비교를 위한 원칙</h3>
<ul>
<li><b>차이는 보간 하나만</b>: 같은 메시, 같은 재료 모델, 같은 시간 적분, 같은 접촉 알고리즘을 쓰고 형상함수만 바꿨습니다. C-HiDeNN의 결과가 좋거나 나쁘면 그 원인은 보간입니다.</li>
<li><b>같은 자유도의 2차 요소와도 비교</b>: 논문들은 주로 "같은 메시의 선형 FEM"과 비교합니다. FEM 개발자라면 당연히 물을 "같은 자유도의 2차 요소(T6)와 비교하면?"을 함께 넣었습니다. T6는 셀 수를 절반으로 해서 절점 수를 맞췄습니다.</li>
<li><b>기준해</b>: 해석해가 있으면 해석해(Kirsch 판), 없으면 훨씬 조밀한 T6 메시의 같은 해석입니다. 4·5단계 기준해는 이 연구의 코드로 계산했으므로, 독립 검증을 위해 Taylor 충돌의 LS-DYNA 형식 입력 파일을 만들어 두었습니다(노트북에서 OpenCourant로 실행 예정).</li>
<li><b>지표</b>: Crashtral·PhysicsNeMo 연구와 같은 정의를 썼습니다. 평균 절점 변위 오차(각 절점에서 기준해와의 변위 차이 크기의 평균, mm), 최대 절점 오차, 변위 L2 상대오차, 하중·에너지 같은 스칼라 지표의 상대오차, 계산 시간입니다.</li>
<li><b>2차원 평면 변형률</b>: 클라우드 CPU 4코어에서 계산할 수 있도록 모든 예제를 2차원으로 했습니다. 3차원 셸 충돌은 HiDeNN 계열에 셸 정식화가 없어 직접 비교할 수 없습니다.</li>
</ul>
</section>
<section id="s8"><h2>8. 예제별 결과</h2>"""

E1_INTRO = """<h3>8.1 E1 선형 정적: 원형 구멍이 있는 판 (Kirsch 문제)</h3>
<p>무한 판에 원형 구멍(반지름 1)이 있고 원거리에서 \\(\\sigma_0\\)로 인장하는 문제입니다. 해석해가 있고 구멍 가장자리에서 \\(\\sigma_{xx}=3\\sigma_0\\)인 응력 집중이 생겨, 새 요소의 수렴을 확인하는 표준 문제입니다. 1/4 모델(한 변 5)의 바깥 경계에 해석해 표면력을 주고, 대칭면에는 법선 변위를 구속했습니다. 구멍 쪽으로 조밀해지는 사상 메시를 n=4~64로 세분했습니다. 아래 표는 n=8, 32, 64를 발췌한 것입니다(평면 변형률, E=210 GPa, ν=0.3).</p>"""
E1_FIG = ("왼쪽: 자유도 대비 에너지 노름 오차. 가운데: 강성행렬 비영 항(계산·메모리 비용의 대리 지표) 대비 오차. "
          "오른쪽: 구멍 가장자리 응력 집중 계수(정해 3.0). 점선은 C-HiDeNN에 경계조건을 절점에만 준 경우입니다.")
E1_TEXT = """<div class="box"><b>해석.</b>
<ul><li><b>같은 자유도에서는 C-HiDeNN이 선형 FEM보다 훨씬 정확합니다.</b> 자유도 16,770에서 에너지 노름 오차는 T3가 1.0%, C-HiDeNN(p=2)가 0.12%, C-HiDeNN(p=3)이 0.087%로 8~12배 차이가 납니다. 논문의 핵심 주장은 이 의미에서 재현됩니다.</li>
<li><b>같은 자유도의 2차 요소 T6와 비교하면 우위가 거의 없습니다.</b> T6는 0.098%로 C-HiDeNN(p=2)보다 약간 좋고 p=3과 비슷합니다. 반면 강성행렬 비영 항은 T6가 38만 개, C-HiDeNN(p=2) 204만 개, p=3은 377만 개로 5~10배이며, 직접 해법 시간도 0.5초 대 5.6초·12.9초였습니다. 가운데 그림처럼 <b>같은 비용 기준으로는 T6가 가장 효율적</b>입니다.</li>
<li><b>경계조건 처리가 결과를 좌우합니다.</b> 경계조건을 절점에만 준 C-HiDeNN(점선)은 메시를 세분해도 오차가 더 내려가지 않고, 응력 집중 계수가 3.25~3.40으로 정해보다 8~13% 높게 수렴했습니다. Nitsche 법을 쓰면 3.002~3.004로 정확해집니다(4.3절).</li></ul></div>"""
E1B_FIG = "HiDeNN r-적응 전후의 메시(n=8, 구멍 주변 확대). 내부 절점이 에너지를 낮추는 방향으로 이동했습니다."
E1B_TEXT = """<div class="box"><b>HiDeNN r-적응 결과.</b> 절점 수를 그대로 두고 내부 절점 위치만 200회 갱신한 결과, 에너지 노름 오차가 n=4에서 23%, n=8에서 31%, n=16에서 20% 줄었습니다. 그러나 매 반복마다 선형 해를 다시 구하므로 계산 시간은 약 33초로, 한 번의 해석(약 0.3초)보다 100배 이상 깁니다. 같은 시간이면 메시를 두 배 세분하는 것이 오차를 더 크게(약 45%) 줄입니다. r-적응은 메시 생성이 어려운 문제에서 의미가 있지만, 충돌 해석처럼 매 스텝 형상이 바뀌는 문제에 그대로 쓰기는 어렵습니다.</div>"""

E2_INTRO = """<h3>8.2 E2 매개변수 해석: 데이터 없는 TD 대리모델과 데이터 기반 대리모델</h3>
<p>"사전 학습 없이 대리모델을 만든다"는 주장을 직접 확인하는 예제입니다. 길이 4, 높이 1인 외팔보(왼쪽 고정, 평면 응력)의 위쪽 절반 강성 비율 \\(\\theta_1\\in[0.2,5]\\)와 위면에 작용하는 가우스 분포 하중(합력 1, 폭 0.25)의 중심 위치 \\(\\theta_2\\in[0.5,3.5]\\)를 설계 변수로 둡니다. 공간 격자는 33×9, 매개변수 격자는 \\(\\theta_1\\) 17점(로그 간격), \\(\\theta_2\\) 33점입니다.</p>
<ul><li><b>TD 무데이터 솔버</b>: 5.2절의 손실을 FE 해석 데이터 없이 최소화했습니다. 12개 모드까지 2개씩 늘리며 교대 최소제곱과 감쇠 Newton으로 풀었습니다.</li>
<li><b>데이터 기반 대리모델</b>: N개의 설계점에서 Q1 FEM을 돌려 결과를 모으고, 고유직교분해(POD)로 모드를 뽑은 뒤 모드 계수를 방사 기저함수(RBF)로 보간했습니다. Crashtral처럼 데이터로 학습하는 방식의 가장 단순한 형태입니다.</li>
<li><b>정답</b>: 같은 33×9 격자의 Q1 FEM을 각 시험점에서 직접 푼 결과(시험점 36개, 무작위).</li></ul>"""
E2_FIG = "왼쪽: 데이터 기반 대리모델의 오차(학습에 쓴 FE 해석 수에 따라)와 TD 무데이터 솔버의 오차(수평선). 오른쪽: TD 모드 수에 따른 오차."
E2_FIG2 = "TD의 최대 오차 시험점에서 Q1 FEM(검정)과 TD(빨강)의 변형 형상 비교."
E2_TEXT = """<div class="box"><b>해석.</b>
<ul><li><b>"데이터 없이" 대리모델을 만들 수 있다는 것은 사실입니다.</b> TD는 FE 해석 결과를 한 건도 쓰지 않고 평균 1.0%, 최대 5.1% 오차의 매개변수 해를 만들었고, 이후 조회 한 번은 0.13 ms로 같은 모델의 FE 해석(2.7 ms)보다 20배 빨랐습니다.</li>
<li><b>그러나 이 규모에서는 데이터 기반 방식이 훨씬 쌉니다.</b> TD의 사전 계산에는 274초가 들었는데, 같은 정확도(평균 1~2%)는 FE 해석 16~25건(총 0.05초)으로 만든 POD+RBF가 냅니다. 81건이면 평균 0.2%로 TD보다 5배 정확합니다. 매개변수가 2개이고 모델이 작으면 "해석 몇십 건을 돌리는 것"이 가장 싼 방법입니다.</li>
<li><b>TD가 유리해지는 조건</b>은 (1) 해석 한 건이 매우 비싸고(수억~수십억 자유도), (2) 설계 변수가 많아(5개 이상) 데이터 기반 방식이 필요한 해석 수가 기하급수적으로 늘어나며, (3) 형상이 텐서곱 격자로 표현되고 해가 낮은 랭크로 근사될 때입니다. TAPS의 적층 제조 열해석이 정확히 이 조건입니다. 이 연구의 TD 구현은 조밀 Hessian을 쓰는 단순한 형태라 최적화된 TAPS 구현보다 느리다는 점도 감안해야 합니다.</li>
<li><b>오차가 남는 곳</b>은 하중이 매개변수 격자 사이에 있거나 강성비가 작은(부드러운) 쪽이었습니다. 해가 매개변수에 대해 비선형(1/E 꼴)이면 매개변수 방향 격자도 촘촘해야 합니다. 이는 FEM의 공간 이산화 오차와 같은 성격의 "매개변수 이산화 오차"입니다.</li></ul></div>"""

E3_INTRO = """<h3>8.3 E3 비선형 정적: Neo-Hookean 외팔보의 대변형</h3>
<p>길이 10, 두께 1인 외팔보(평면 변형률, E=1000, ν=0.3, 압축성 Neo-Hookean)의 끝단에 아래 방향 표면력을 10단계로 가해 끝단이 길이의 약 70%만큼 처지게 했습니다. 기하·재료 비선형이 모두 있는 문제입니다. 기준해는 160×16 셀 T6, 시험 메시는 20×2와 40×4 셀입니다. 모든 방법을 같은 Newton법(접선 강성은 자동 미분)으로 풀었습니다. 이 예제에서는 고정단 경계조건을 절점에 직접 주었습니다.</p>"""
E3_FIG = "20×2 셀 메시의 최종 변형 형상(색 선)과 기준해(회색). T3는 굽힘에서 과도하게 강성이 커져(전단 잠김) 처짐이 작습니다."
E3_TEXT = """<div class="box"><b>해석.</b> 두께 방향으로 요소가 2개뿐인 거친 메시에서 T3는 끝단 처짐을 15% 작게 계산했습니다(선형 삼각형의 굽힘 잠김). C-HiDeNN(p=2)은 0.87%, T6는 0.75%로 둘 다 정확했습니다. 대변형 비선형에서도 C-HiDeNN의 장점(같은 메시에서 선형 FEM보다 훨씬 정확)은 그대로이고, 2차 요소와는 비슷한 수준입니다. 두께 방향 절점이 3줄뿐이라 p=3 패치를 만들 수 없는 절점은 자동으로 차수를 낮추도록 구현했으며, 그래서 p=3이 p=2보다 나아지지 않았습니다. Newton 수렴 횟수는 방법과 관계없이 같았습니다(보간이 달라도 정식화가 같기 때문).</div>"""

E4_INTRO = """<h3>8.4 E4 비선형 동해석: 하중을 가했다가 제거하는 외팔보</h3>
<p>E3와 같은 보(밀도 \\(10^{-3}\\))에 끝단 표면력 2를 t=0에 갑자기 가하고 t=1.0에 제거한 뒤 t=3.0까지 자유 진동시켰습니다. C-HiDeNN 비선형 논문의 하중-제하 동해석 예제와 같은 구성입니다. 모든 방법을 중앙차분 양해법(CFL 0.8, 집중 질량)으로 풀었고, 기준해는 80×8 셀 T6입니다.</p>"""
E4_FIG = "끝단 처짐 이력. 왼쪽 20×2 셀, 오른쪽 40×4 셀. 점선은 하중 제거 시점입니다."
E4_TEXT = """<div class="box"><b>해석.</b>
<ul><li>20×2 메시에서 끝단 처짐 이력의 L2 오차는 T3 134%, T6 13%, C-HiDeNN 18%였습니다. T3는 강성이 과대평가되어 진동 주기 자체가 틀리고, T6와 C-HiDeNN은 최대 처짐을 0.6~0.7% 오차로 맞췄습니다.</li>
<li>40×4 메시에서는 끝단 이력 오차가 T6 2.4%, C-HiDeNN 3.6%였지만, 보 전체의 평균 절점 오차는 하중 제거 시점에 C-HiDeNN 0.006, T6 0.023으로 C-HiDeNN이 4배 작았습니다. 즉 한 점의 이력은 T6가, 장 전체는 C-HiDeNN이 조금 더 정확했습니다.</li>
<li><b>양해법에서의 비용이 큽니다.</b> C-HiDeNN은 형상함수가 매끄러워 최고 고유진동수가 높아지므로 안정 시간 간격이 T6의 70%, T3의 50% 수준으로 줄고, 적분점당 연산도 많아 실행 시간이 T6의 6~7배였습니다(40×4: 93초 대 12초). 집중 질량은 행 합으로 만들었고 음수가 생기지 않는 것을 확인했습니다.</li></ul></div>"""

E5_INTRO = """<h3>8.5 E5 소성 충돌: 강체벽에 부딪히는 구리 막대 (평면 변형률 Taylor 시험)</h3>
<p>Wilkins·Guinan 이후 소성 충돌 코드 검증에 쓰이는 Taylor 시험을 평면 변형률로 바꾼 예제입니다. 반폭 3.2 mm, 길이 32.4 mm의 구리 막대(E=117 GPa, ν=0.35, 항복응력 400 MPa, 선형 경화 100 MPa)가 227 m/s로 강체벽에 충돌합니다. 80 μs 동안 바닥이 버섯 모양으로 퍼지며 소성변형률이 100%를 넘습니다. 강체벽 접촉, 대변형 소성, 응력파 전파가 함께 있어 충돌 해석의 기본 요소를 모두 포함합니다. 유한 변형 J2 소성, 질량 비례 벌칙 접촉을 썼고, 기준해는 12×121 셀 T6입니다.</p>"""
E5_FIG1 = "최종 형상과 등가 소성변형률(요소 평균). 4×40 셀 메시."
E5_FIG2 = "같은 비교, 8×81 셀 메시."
E5_TEXT = "@@E5_TEXT@@"

E6_INTRO = """<h3>8.6 E6 두 물체 접촉: 강철 발사체와 양단 고정 알루미늄 보</h3>
<p>공개 문헌에서 다루지 않은 <b>변형체 간 접촉</b>을 확인하기 위한 예제입니다. 반폭 2 mm, 높이 4 mm의 강철 발사체가 100 m/s로 두께 2 mm, 반경간 20 mm인 알루미늄 보의 중앙을 때립니다(대칭 반 모델, 120 μs). 두 물체 모두 유한 변형 J2 소성이고, 발사체 바닥 절점과 보 윗면, 보 윗면 절점과 발사체 바닥면 사이에 양방향 절점-선분 벌칙 접촉을 적용했습니다. 기준해는 요소 크기 0.125 mm 상당의 T6입니다.</p>"""
E6_FIG = "120 μs에서의 변형 형상과 보의 소성변형률(발사체는 회색). 요소 크기 0.5 mm 메시."
E6_FIG2 = "보 중앙(대칭면, 두께 중앙)의 처짐 이력."
E6_TEXT = """<div class="box"><b>해석.</b>
<ul><li><b>보의 전체 거동(중앙 처짐)은 세 방법 모두 잘 맞췄습니다.</b> 요소 0.5 mm에서 중앙 처짐 이력 오차는 T3 1.4%, T6 1.3%, C-HiDeNN 1.9%, 최대 처짐 오차는 모두 1% 안팎입니다. 이 문제는 보의 굽힘·막 거동이 지배하고, 두께 방향 4개 요소면 T3도 크게 잠기지 않기 때문입니다.</li>
<li><b>접촉부를 포함한 장 전체 정확도는 T6가 가장 좋았습니다.</b> 평균 절점 변위 오차(0.5 mm 메시)는 보에서 T6 0.038 mm, C-HiDeNN 0.074 mm, T3 0.089 mm, 발사체에서 T6 0.038 mm, C-HiDeNN 0.099 mm, T3 0.123 mm였습니다. C-HiDeNN은 T3보다는 낫지만 같은 자유도의 T6보다 2배 정도 부정확했습니다. 접촉면 근처는 소성 국부화와 접촉 압력이 집중되는 곳이라, 매끄러운 고차 보간의 이점이 줄고 절점 다각형으로 근사한 접촉면과 실제 보간 경계의 불일치가 영향을 줍니다.</li>
<li><b>비용은 C-HiDeNN이 T6의 약 10배</b>였습니다(0.5 mm: 36초 대 3.4초, 0.25 mm: 299초 대 23초). 안정 시간 간격이 T6의 70%로 줄어 스텝 수가 많고, 스텝당 연산도 많습니다.</li>
<li>두 물체 모두 소성 변형하는 접촉 문제가 별도의 처리 없이 <b>안정적으로 풀린다는 것</b>은 확인했습니다(에너지 보존 오차 0.3% 이내). 즉 C-HiDeNN을 양해법 접촉 코드에 넣는 것은 기술적으로 가능하지만, 이 예제에서는 정확도·비용 모두에서 이점이 나타나지 않았습니다.</li></ul></div>"""

E7_INTRO = """<h3>8.7 E7 충돌형 에너지 흡수: 얇은 강철 링의 횡방향 압궤</h3>
<p>에너지 흡수 부재의 교과서적 문제입니다. 바깥 반지름 20 mm, 두께 1.5 mm의 강철 링(평면 변형률, 항복 300 MPa, 경화 1 GPa)을 강체판으로 20 m/s의 속도로 눌러 지름의 30%(12 mm)까지 압궤합니다. 소성 힌지가 생기며 하중이 일정 수준에서 유지되는 거동을 보며, crashbench의 튜브·레일 압궤 예제의 2차원 판에 해당합니다. 1/4 모델(두 대칭면)을 썼고 결과는 링 전체 기준으로 환산했습니다(단위 깊이당 하중). 기준해는 두께 방향 8셀 T6입니다.</p>"""
E7_FIG = "최종 형상과 등가 소성변형률. 두께 방향 2셀 메시."
E7_FIG2 = "하중-압궤 거리 곡선(링 전체, 단위 깊이당). 왼쪽 두께 방향 2셀, 오른쪽 4셀."
E7_TEXT = "@@E7_TEXT@@"

OVERALL = "@@OVERALL@@"
APPLICABILITY = "@@APPLICABILITY@@"
LIMITS = "@@LIMITS@@"

REFERENCES = """<section id="s12"><h2>12. 참고문헌과 자료</h2><ol class="note">
<li>Zhang L., Cheng L., Li H., Gao J., Yu C., Domel R., Yang Y., Tang S., Liu W.K., "Hierarchical deep-learning neural networks: finite elements and beyond", Computational Mechanics 67, 207–230 (2021).</li>
<li>Saha S., Gan Z., Cheng L., Gao J., Kafka O.L., Xie X., Li H., Tajdari M., Kim H.A., Liu W.K., "Hierarchical Deep Learning Neural Network (HiDeNN): An artificial intelligence (AI) framework for computational science and engineering", CMAME 373, 113452 (2021).</li>
<li>Zhang L., Lu Y., Tang S., Liu W.K., "HiDeNN-TD: Reduced-order hierarchical deep learning neural networks", CMAME 389, 114414 (2022).</li>
<li>Lu Y., Li H., Zhang L., Park C., Mojumder S., Knapik S., Sang Z., Tang S., Apley D.W., Wagner G.J., Liu W.K., "Convolution Hierarchical Deep-learning Neural Networks (C-HiDeNN): finite elements, isogeometric analysis, tensor decomposition, and beyond", Computational Mechanics 72, 333–362 (2023).</li>
<li>Park C., Lu Y., Saha S., Xue T., Guo J., Mojumder S., Apley D.W., Wagner G.J., Liu W.K., "Convolution hierarchical deep-learning neural network (C-HiDeNN) with graphics processing unit (GPU) acceleration", Computational Mechanics 72, 383–409 (2023).</li>
<li>Park C., Saha S., Guo J., Zhang H., Xie X., Bessa M.A., Qian D., Chen W., Wagner G.J., Cao J., Liu W.K., "Unifying machine learning and interpolation theory via interpolating neural networks", Nature Communications (2025). arXiv:2404.10296. 코드: github.com/hachanook/pyinn</li>
<li>Guo J., Xie X., Park C., Zhang H., Politis M.J., Domel G., Liu W.K., "Interpolating Neural Network-Tensor Decomposition (INN-TD): a scalable and interpretable approach for large-scale physics-based problems", ICML 2025, PMLR 267.</li>
<li>Guo J., Domel G., Park C., et al., Liu W.K., "Tensor-decomposition-based A Priori Surrogate (TAPS) modeling for ultra large-scale simulations", arXiv:2503.13933 (2025).</li>
<li>Liu Y., Pabbala M.Y., Guo J., Park C., Domel G., Liu W.K., Qian D., "A convolutional hierarchical deep-learning neural network (C-HiDeNN) framework for non-linear finite element analysis", Engineering with Computers 42, 128 (2026). arXiv:2509.02435.</li>
<li>Batley R.T., Park C., Liu W.K., Saha S., "Explainable Hierarchical Deep Learning Neural Networks (Ex-HiDeNN)", arXiv:2507.05498 (2025).</li>
<li>Liu W.K., Guo J., Mojumder S., Qian D., "Convolution Hierarchical Deep Learning Neural Network (C-HiDeNN) for Plasticity", COMPLAS 2023 발표 초록.</li>
<li>Northwestern CAMSIM, "HiDeNN-AI" 소개 페이지 (camsim.northwestern.edu/hidenn-ai); Northwestern INQBATION Lab, "HIDENN-AI Summer Scholars 2026" 공고.</li>
<li>참고(같은 계열의 고전 기법): Chinesta F., Ladevèze P., Cueto E., "A short review on model order reduction based on Proper Generalized Decomposition", Arch. Comput. Methods Eng. 18 (2011); Nitsche J., Abh. Math. Sem. Univ. Hamburg 36 (1971); Simo J.C., CMAME 99 (1992) (유한 변형 J2 반경 복귀).</li>
</ol>
<p class="note">arXiv:2509.11447("LLM-empowered next-generation CAE", HiDeNN 계열 연구진 관련으로 검색됨)은 열람 서비스 제한으로 본문을 읽지 못해 내용을 반영하지 않았습니다.</p></section>"""

APPLICABILITY = """<section id="s10"><h2>10. 충돌·다파트 접촉 해석에 대한 적용 가능성</h2>
<p>HiDeNN 계열을 충돌 해석에 쓰는 길은 세 가지로 나눠 볼 수 있습니다. 결론부터 말씀드리면, <b>현재 공개된 기술 수준으로는 세 가지 모두 차량 충돌 해석을 대체하거나 Crashtral 같은 데이터 기반 대리모델을 대신하기 어렵고</b>, 부품 단위의 매끄러운 문제나 설계 변수 탐색 일부에서만 쓸모가 있다고 판단합니다. 근거는 다음과 같습니다.</p>
<h3>10.1 양해법 충돌 코드의 요소 기술로 쓰는 경우 (C-HiDeNN)</h3>
<table class="t"><tr><th>항목</th><th>관찰 또는 근거</th><th>충돌 해석에 대한 의미</th></tr>
<tr><td>거친 메시 정확도</td><td>E1, E3, E4에서 같은 메시 선형 FEM보다 크게 정확. 단 같은 자유도의 2차 요소와는 비슷</td><td>충돌 코드는 저차 저감 적분 요소와 모래시계 제어를 씁니다. 2차 요소보다 크게 낫지 않다면 이점이 제한적입니다.</td></tr>
<tr><td>요소당 계산량</td><td>요소당 결합 절점 14~34개(T3는 3개), 적분점 6~12개(충돌용 요소는 보통 1개)</td><td>충돌 해석 비용은 "요소 수 × 스텝 수 × 요소당 연산"입니다. 요소당 연산이 수십 배면 정확도 이득을 상쇄합니다.</td></tr>
<tr><td>안정 시간 간격</td><td>E4에서 T6의 70%, T3의 55% 수준</td><td>스텝 수가 1.5~2배로 늘어납니다. 질량 스케일링으로 보정하면 정확도 이득이 다시 줄어듭니다.</td></tr>
<tr><td>셸 정식화</td><td>공개 문헌에 없음</td><td>차체는 대부분 셸입니다. 현재로서는 적용 대상이 고체 요소 부품으로 한정됩니다.</td></tr>
<tr><td>접촉면 정의</td><td>절점 사이의 실제 경계가 곡선이며 내부 절점의 영향을 받음. 이 연구는 절점 다각형으로 근사</td><td>충돌 코드의 접촉 알고리즘(선분·사각형 면 기반)과 정합되지 않습니다. 접촉 정확도에 대한 검증이 별도로 필요합니다.</td></tr>
<tr><td>경계조건·구속</td><td>절점 고정만으로는 일관성이 깨짐(E1). Nitsche 등 약형식 처리 필요</td><td>점용접, 강체 연결, 구속 조건 등 절점 기반 연결 요소가 많은 차량 모델에 그대로 쓰기 어렵습니다.</td></tr>
<tr><td>요소 삭제·파단</td><td>패치 함수가 기준 형상 위에서 만들어지므로 요소가 삭제되면 주변 패치를 다시 계산해야 함</td><td>파단과 요소 침식이 있는 충돌 해석에 추가 개발이 필요합니다.</td></tr>
</table>
<h3>10.2 데이터 없는 매개변수 대리모델로 쓰는 경우 (TD, TAPS)</h3>
<ul>
<li>충돌 응답은 이력 의존(소성), 분기(설계 변수에 따라 좌굴 모드가 바뀜), 접촉의 개폐가 있어, 변수 분리 표현에 필요한 모드 수가 매우 큽니다. 5.3절의 전제(낮은 랭크, 분리 가능한 계수, 텐서곱 형상)를 거의 모두 벗어납니다.</li>
<li>시간까지 분리할 경우 접힘(fold)이나 응력파처럼 움직이는 특징은 낮은 랭크로 표현되지 않습니다. 이는 PGD 분야에서도 잘 알려진 한계입니다.</li>
<li>E2에서 보듯 매개변수가 적은 문제에서는 해석 수십 건으로 만든 데이터 기반 대리모델이 더 싸고 정확합니다. 충돌처럼 해석 한 건이 비싸고 변수가 많은 경우에도, 위의 랭크 문제 때문에 TD의 이점이 나타날지는 미지수입니다.</li>
</ul>
<h3>10.3 데이터 기반 회귀 모델로 쓰는 경우 (INN 학습 모드)</h3>
<p>INN은 데이터가 있을 때 일반 신경망(MLP)처럼 학습하는 모드도 있으며, 논문은 같은 정확도에 더 적은 변수와 더 빠른 학습을 보고합니다. 이 모드는 "설계 변수 몇 개 → 최대 하중, 흡수 에너지, 침입량" 같은 스칼라 지표 회귀에는 바로 쓸 수 있습니다. 다만 Crashtral·Transolver·MeshGraphNet처럼 "임의 메시 형상 → 전체 변형장"을 예측하는 구조는 아니므로, 같은 과제를 두고 경쟁하는 모델로 보기는 어렵습니다. crashbench 데이터셋에 INN 스칼라 회귀를 추가해 MLP와 비교하는 것은 적은 비용으로 할 수 있는 다음 단계입니다.</p>
<h3>10.4 실무적으로 의미가 있는 영역</h3>
<ul>
<li>응력 집중부처럼 매끄럽지만 구배가 큰 정적·준정적 문제에서, 메시를 다시 만들지 않고 국부 정확도를 높이는 용도(논문의 "선택적 적용"과 같은 취지).</li>
<li>열전달, 적층 제조 공정처럼 형상이 단순하고 해가 매끄러우며 공정 변수가 많은 문제의 데이터 없는 대리모델(TAPS가 실제 성과를 보인 영역).</li>
<li>자동 미분 기반 구현 자체의 장점: 접선 강성을 손으로 유도하지 않아도 되고(이 연구에서도 모든 접선이 자동 미분), 역해석·물성 보정이 쉽습니다. 이는 HiDeNN 고유의 장점이라기보다 JAX 같은 미분 가능 프로그래밍의 장점이며, 기존 FEM 코드에도 도입할 수 있습니다.</li>
</ul></section>"""

LIMITS = """<section id="s11"><h2>11. 이 연구의 한계</h2>
<ul>
<li><b>독립 재구현</b>: 원저자 코드가 아니라 논문 수식을 따라 새로 구현했습니다. 패치 함수의 방사 기저함수 종류(3차 스플라인), 팽창 계수의 정의(패치 반경의 a배), 경계조건 처리(Nitsche), 집중 질량 방식(행 합)은 공개 문헌에서 세부 사항이 명확하지 않아 이 연구에서 정한 것입니다. 원저자 구현과 수치가 다를 수 있습니다.</li>
<li><b>2차원</b>: 모든 예제가 2차원 평면 변형률(또는 평면 응력)입니다. 3차원에서는 C-HiDeNN의 패치가 더 커져(결합 절점 수 증가) 비용 차이가 더 벌어질 것으로 예상합니다.</li>
<li><b>기준해</b>: 4·5단계의 기준해는 이 연구의 코드로 계산한 고밀도 T6 해입니다. 코드 자체의 오류를 배제하기 위해 Taylor 충돌의 LS-DYNA 형식 입력 파일(<code>e5_taylor_planestrain.k</code>)을 준비했으며, 노트북의 Crashtral 일괄 해석이 끝나는 대로(12월 17일 새벽 예상) OpenCourant로 돌려 비교할 예정입니다.</li>
<li><b>계산 시간</b>: 클라우드 CPU 4코어에서 JAX로 측정했습니다. 상용 코드의 절대 속도와 비교할 수 있는 값이 아니며, 같은 코드 안에서 방법 간 상대 비교로만 읽어 주십시오.</li>
<li><b>TD 최적화기</b>: 조밀 Hessian을 쓰는 감쇠 Newton과 교대 최소제곱으로 구현했습니다. TAPS의 부분공간 반복법보다 느리므로 E2의 사전 계산 시간은 TD에 불리한 쪽으로 치우쳐 있을 수 있습니다. 다만 결론(작은 문제에서는 데이터 기반이 더 쌈)이 바뀔 정도는 아니라고 봅니다.</li>
</ul></section>"""
