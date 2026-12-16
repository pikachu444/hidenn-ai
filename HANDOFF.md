# 인계 문서 (2026-12-16 23:20 KST 기준)

Claude 사용 한도 소진으로 2026-12-21(월) 08:00 KST까지 Claude가 작업할 수 없습니다. 그동안 Codex(노트북 또는 서버)가 이어서 진행할 수 있도록 현재 상태와 재개 방법을 정리합니다.

## 0. 반드시 지킬 규칙 (사용자 지시)

- 기준해와 일반 FE 결과는 **반드시 공인 솔버**로 계산합니다. 정적·열은 CalculiX(`ccx`), 양해법·충돌·접촉은 **OpenCourant**를 씁니다. **OpenRadioss는 쓰지 않습니다.** 자체 코드는 연구 대상 알고리즘(C-HiDeNN, TD/HiDeNN)에만 씁니다.
- 메싱은 사용자 메셔 `pikachu444/caelab-mesher`를 우선합니다. 실패하면 gmsh로 우회하고, 실패 사례는 메셔 저장소 이슈로 남깁니다(현재 #24).
- 기밀: 사용자가 공유한 HIDENN-AI 소개 자료(PDF)와 거기서 나온 내용은 이 저장소를 포함해 **어떤 저장소·공개 문서에도 넣지 않습니다**.
- 보고서는 자연스러운 격식체 한국어로 씁니다. 근거와 출처를 밝히고, 제목은 정식 문서 제목으로 씁니다.
- 링크나 경로는 웹 검색과 실행으로 확인한 뒤에만 사용자에게 전달합니다.

## 1. 실행 환경

| 위치 | 용도 | 비고 |
|---|---|---|
| Claude 클라우드 컨테이너 | 지금까지 모든 계산 | 세션이 끝나면 사라집니다. 결과는 GitHub와 `/mnt/project-files`에만 남습니다 |
| 사용자 노트북 (Windows, `C:\SourceCodes`) | Codex 실행 가능, OpenCourant win64 설치됨 (`C:\SourceCodes\.tools\opencourant-20261011\win64\OpenCourant\exec`) | Crashtral FE 배치와 CPU·RAM을 함께 쓰므로, 배치가 끝난 뒤 실행 |
| 사용자 서버 (Oracle, Linux, GPU 없음) | Codex 실행 가능, CPU 계산에 적합 | **권장 실행 위치** |

Linux 환경 준비 (서버):

```bash
git clone https://github.com/pikachu444/hidenn-study && cd hidenn-study
python3 -m venv .venv && . .venv/bin/activate
pip install -e . meshio gmsh scipy matplotlib jax   # pyproject 의존성 + 보조
sudo apt-get install -y calculix-ccx                # ccx 2.21 이상
# OpenCourant (Linux): 공식 릴리스 zip
#   https://github.com/OpenCourant/OpenCourant/releases/download/latest-20261011/OpenCourant_linux64.zip
mkdir -p ~/tools/opencourant && cd ~/tools/opencourant && unzip OpenCourant_linux64.zip   # -> ~/tools/opencourant/OpenCourant
export OPENCOURANT_HOME=~/tools/opencourant/OpenCourant
```

`src/hidennbench/references/opencourant.py`가 실행 환경 변수(`OPENRADIOSS_PATH`, `RAD_CFG_PATH`, `LD_LIBRARY_PATH` 등)를 자동으로 설정합니다. 메모리는 8 GB 이상이 필요합니다(E10 C3D20R 기준해는 약 5 GB 사용).

## 2. 실험별 현황

| 실험 | 내용 | 상태 | 결과 파일 |
|---|---|---|---|
| E1 | Kirsch 판, CalculiX CPE3/CPE6 | 완료 | `reports/e1/results_ccx.json` |
| E3 | Neo-Hookean 외팔보 NLGEOM, CalculiX 기준해 | 완료 | `reports/e3/results_ccx.json` |
| E4 | 하중 제거 외팔보 동해석, CalculiX *DYNAMIC (HHT α=-0.05) | **완료** | `reports/e4/results_ccx.json` |
| E5 | Taylor 충돌, OpenCourant 기준해(32×324)와 HEX8 행 | **실행 중 중단 예정, 재실행 필요** | `reports/e5/results_oc.json` (아직 없음) |
| E6 | 발사체-보 접촉, OpenCourant | 완료 | `reports/e6/results_oc.json` |
| E7 | 링 압궤, OpenCourant | 완료 | `reports/e7/results_oc.json` |
| E8/E9 | 칩·하우징 TD 대 POD+RBF (CalculiX 기준) | 완료, 보고서 11장 반영됨 | `results/e8_*.json`, `results/e9_*.json` |
| E10 | 칩·하우징 요소 비교 TET4/TET10/HEX8/HEX8I/HEX20R (CalculiX) | 완료, 보고서 미반영 | `reports/e10/results_{chip,housing}.json` |
| E10 + 3D C-HiDeNN | 하우징 TET4 h=3.2(7,533 자유도)에서 C-HiDeNN(s=1, p=2) | **미완료**: 강성 조립에 25분 이상, 메모리 5.7 GB | `tests/check_chidenn3d_housing.py` |

E5에서 C-HiDeNN 행은 기존 결과(`reports/e5/CH_1_2_2.5_*.npz`)를 재채점하므로, 다시 계산할 필요가 없습니다.

## 3. 재개 명령 (순서대로)

```bash
cd hidenn-study/examples && export PYTHONPATH=../src
# (1) E5: OpenCourant 기준해 + HEX8 행 (2스레드 약 30~40분)
python -u e5_opencourant.py > /tmp/e5_oc.log 2>&1
# (2) 보고서 반영: 8.8절(기존 솔버 재계산), 9장 표, 11.7절(E10)
#     원본: 프로젝트 파일 hidenn_report_ko.html (Claude 프로젝트 /mnt/project-files/hidenn-study/)
python ../reports/build_solver_rebaseline.py hidenn_report_ko.html hidenn_report_ko_new.html
```

`build_solver_rebaseline.py`는 여러 번 실행해도 결과가 같습니다(이전 삽입분을 표식 주석 사이에서 교체). 실행하면 표 숫자를 JSON에서 직접 가져옵니다. 결과 HTML의 8.8절 '해석' 문단과 11.7절 '해석' 문단은 E5 수치가 나온 뒤 숫자와 맞는지 확인하고 필요하면 고칩니다. 현재 문단은 E5 이전 결과를 기준으로 썼습니다.

필요하면 다시 돌릴 수 있는 명령:

```bash
python -u e6_opencourant.py      # 약 25분 (기준해 h=0.0625)
python -u e7_opencourant.py      # 약 5분
python -u e4_calculix.py         # 약 20분
python -u e10_element_study.py --case housing   # 약 3분
python -u e10_element_study.py --case chip      # 약 6분, 메모리 약 5 GB
```

## 4. 남은 계획 (우선순위 순)

1. **E5 재실행 → 보고서 갱신** (3절). 갱신한 보고서를 사용자에게 전달합니다.
2. **3D C-HiDeNN 비용 문제**: `CHiDeNN(mesh, s=1, p=2, a=2.5, support="patch")`는 3D에서 요소당 패치 절점이 많아(작은 정육면체에서 행당 비영 원소 약 500개) `Discretization` 173초, `linear_stiffness` 25분 이상이 걸립니다. 할 일:
   - `src/hidennbench/interp/chidenn.py`와 `mechanics.py`의 조립 경로를 프로파일링합니다. JAX를 요소마다 호출하는지, 묶음(batch) 크기, 희소 패턴 생성 방식을 확인합니다.
   - 묶음 벡터화와 float32를 적용합니다.
   - 그래도 느리면 작은 하우징(h=4~5) 또는 칩(h=1.2)에서만 C-HiDeNN 행을 만들고, 비용 자체를 결과로 보고합니다.
   - 검증: `tests/check_chidenn3d_housing.py 3.2 T4`는 자체 3D FE와 CalculiX C3D4가 6e-8로 일치해야 합니다(이미 확인됨).
3. **caelab-mesher 이슈 #24 후속** (사용자가 원하면): 다층 스윕(위아래 cap 면 메시 공유)과 2.5D 형상의 z 띠 자동 분해. 재현 파일은 메셔 저장소 브랜치 `fixtures/hex-dominant-known-failures`, `tests/fixtures/known_failures/hex_dominant/`에 있습니다. 메셔 저장소 `AGENTS.md` 규칙(Codex Astra가 알고리즘 주도, main 병합은 사용자 승인)을 따릅니다.
4. Crashtral 스레드와의 연계: E8/E9 데이터셋(`/mnt/project-files/hidenn-study/datasets/hidenn_e8_e9_crashbench_zarr.tar`)은 Kaggle 벤치마크용으로 이미 전달했습니다. 이 스레드에서 추가로 할 일은 없습니다.
5. 선택 과제: INN 학습형 회귀, E2b D=8 재실행, E2d 비선형 매개변수 예제, CI.

## 5. 주요 결과 요약 (보고서 작성용)

- **E7** (OpenCourant 기준, 흡수에너지 760.6): 흡수에너지 오차는 HEX8 0.3%/0.7%, C-HiDeNN 1.5%/3.2%(두께 방향 2/4셀). 변위장 오차는 C-HiDeNN이 약 절반입니다.
- **E6** (기준 최대 처짐 -4.612 mm): 최대 처짐 오차는 HEX8 0.7%/0.9%, C-HiDeNN 0.9%/1.0%. 보 평균 절점 오차와 시간은 표를 참고합니다.
- **E4** (기준 끝단 최소 변위 -8.162): `reports/e4/results_ccx.json`을 봅니다.
- **E10 하우징** (기준 C3D10 3.530 mm, C3D20R 3.550 mm, 차이 0.6%): TET4는 약 64% 강성 과대(잠김), C3D8은 16~42%, C3D8I·TET10·HEX20R은 1~4%입니다.
- **E10 칩** (휨 -104.15 µm, 두 기준해 차이 2e-5): TET4 22~29%, C3D8 3~13%, 나머지 0.1% 미만입니다.
- **caelab-mesher**: 칩(2×2×3 적층)은 검증 실패, 하우징은 헥사 0% 또는 시간 초과 → 이슈 #24. 대신 `hidennbench/hexmesh.py`의 층 돌출 방식으로 전부 헥사 메시를 만들었습니다(최소 SJ 0.35).

## 6. 코드 위치

- `src/hidennbench/references/planestrain.py`: OpenCourant용 1층 육면체 평면 변형률 덱 생성과 결과 읽기
- `src/hidennbench/references/calculix.py`, `opencourant.py`: 솔버 실행
- `src/hidennbench/hexmesh.py`: 2.5D 층 돌출 헥사 메시. `Housing.hex_mesh`, `Housing.tet_mesh`, `ChipPackage.hex_mesh`
- `examples/e{4,5,6,7}_*{calculix,opencourant}.py`, `examples/e10_element_study.py`
- `reports/build_solver_rebaseline.py`: 보고서 갱신

## 진행 기록

### 2026-12-17 00:39~00:42 KST — 서버 인계 및 환경 점검

- 00:39 — 빈 작업 폴더에 `main`의 `13c5a6d`를 복제하고 인계 문서를 전부 읽었습니다. 2절에서 완료로 표시한 실험의 JSON 9개를 읽어 확인했습니다. E10 칩과 하우징은 각각 12행입니다. 3D C-HiDeNN 하우징은 미완료입니다.
- 00:39 — Ubuntu 24.04 ARM64 서버에서 CPU 2개, 메모리 총 11.6 GiB, 가용 약 7.5 GiB, 스왑 0을 확인했습니다. 기존 CalculiX는 `ccx -v`에서 2.21을 반환했습니다. 작업은 최대 2스레드로 제한하고, 이후 계산 직전에 가용 메모리와 부하를 다시 확인합니다.
- 00:40~00:41 — Python 3.12.3으로 `.venv`를 만들고 프로젝트와 의존성을 설치했습니다. pip에서 ARM64용 gmsh를 찾지 못해 Ubuntu의 python3-gmsh와 관련 라이브러리를 `~/tools/hidenn-setup`에 풀어 가상환경에 연결했습니다. Gmsh 4.12.1 초기화·종료, JAX 0.12.1 CPU 인식, 모듈 불러오기와 `pip check`를 통과했습니다.
- 00:41 — 1절의 공식 ZIP(83,933,903바이트)을 받아 Python zipfile로 지정 위치에 풀었습니다. 공식 실행 파일은 x86-64라 직접 실행 시 오류 8이 발생했습니다. 시스템 설정과 원본 바이너리를 유지하고 `~/tools`에 QEMU 8.2.2와 x86-64 라이브러리를 별도로 설치했습니다. 이 서버에서 `export OPENCOURANT_HOME="$HOME/tools/opencourant/OpenCourant-qemu"`를 적용해 저장소의 환경 설정 함수로 Starter와 Engine의 `-version`을 확인했습니다. 두 프로그램 모두 2026-10-11 빌드이며 종료 코드는 0입니다. 실제 해석과 변환기 동작, 소요 시간은 미검증입니다.
- 00:42 — E5의 `results_oc.json`은 아직 없습니다. 기존 `reports/e5/opencourant.json`의 길이 21.573 mm와 최대 반폭 12.675 mm는 이전 계산값입니다. 재채점에 필요한 `reports/e5/CH_1_2_2.5_4x40.npz`와 `reports/e5/CH_1_2_2.5_8x81.npz`는 Git 제외 대상이며 복제본과 저장소 이력에 없습니다. 재실행 전에 두 파일을 확보하거나 C-HiDeNN 두 행의 재계산 여부를 결정해야 합니다.
- 00:42 — 3절의 E5 로그는 `/tmp/e5_oc.log`, 요청문은 `~/hidenn_e5.log`이며 스크립트 작업 경로는 `/tmp/oc_e5b`입니다. 모두 쓰기 허용 범위 밖이므로 추후 실행 시 경로 조정이 필요합니다. 저장소의 `docs/hidenn_report_ko.html`은 11장이 연구의 한계인 구판입니다. 최신 원본은 전달 대기 중입니다. 4절의 float32 적용은 결과 보존 여부를 검증해야 합니다. 실험·보고서 갱신·프로파일링은 시작하지 않았습니다.
