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

### 2026-12-17 06:05 KST — 재개 준비

- 06:05 — 서버에 Git 작성자 기본값이 없어 pull의 병합 단계가 중단되었습니다. 명령별 작성자 정보로 로컬 진행 기록 커밋을 가져온 `1ff2dc4` 위에 재배치했습니다. 4×40과 8×81의 C-HiDeNN NPZ에서 각각 205개와 738개 절점의 좌표·변위와 3,840개와 15,552개의 소성변형률 값이 모두 유한함을 확인했습니다. 재채점 입력 누락은 해결됐습니다.
- 06:05 — E5·E6·E7에 `HIDENN_WORK_DIR`를 도입하고 기본 경로와 지정 경로를 모두 확인했습니다. E5의 기본 제한은 14,400초이며 이번에는 `HIDENN_E5_TIMEOUT_S=0`으로 제한을 해제합니다. 로그는 저장소의 `logs/`, 해석 작업과 임시 파일은 `work/` 아래로 지정했습니다.
- 06:16 — E7 두께 2셀 1건을 공식 OpenCourant의 QEMU 환경에서 실행했습니다. 흡수에너지 762.7611002299693은 저장된 x86 값과 일치하며, 제시한 762.76과의 차이는 0.000144%로 0.5% 기준을 통과했습니다. 솔버 644.294초(기존 13.195초의 48.83배), 후처리를 포함한 전체 653.044초입니다.
- 06:16~06:17 — 두 계산의 합이 2스레드를 넘지 않도록 tmux `hidenn`에서 1코어 프로파일링을 먼저 마친 뒤 E5를 실행했습니다. 사용자 메셔가 이 서버에 없어 Gmsh 4.12.1로 단위 정육면체 h=0.25 하나만 생성했습니다. 절점 338개, 사면체 1,119개, 자유도 1,014개입니다. C-HiDeNN(s=1, p=2, a=2.5, patch), 4차 적분, E=1000, ν=0.3에서 보간 구성 0.574초, Discretization 4.620초(2,048점 단위 15묶음, _rpi 3.228초), linear_stiffness 21.917초, 최대 RSS 886.7 MiB입니다.
- 06:17 — JAX는 전체 적분점을 묶어 접선 텐서를 구합니다. 요소마다 JAX를 호출하지 않습니다. 조립 21.043초 중 NumPy의 BᵀDB 축약이 17.911초(85.1%), COO→CSR 변환이 2.117초였습니다. 요소당 평균 42.25개 지지 절점을 최대 75개로 맞춘 결과, 실제 조합 약 1,886만 개에 대해 5,665만 개 항목을 처리했습니다. 117요소씩 10묶음, 최종 행당 비영 원소 500.61개입니다. 향후에는 지지 절점 수별 묶음과 행렬 곱을 검토할 수 있습니다.
- 06:17 — x=0 면 고정, x=1 면에 합계 −1인 z방향 절점 하중을 균등 분배했습니다. 기존 float64 적분 자료·재료 텐서를 사용해 별도 float32 조립을 비교했습니다. 강성 행렬의 상대 Frobenius 차이 7.98e−8, 조립만 float32면 변위 상대 L2 차이 1.879e−4, 선형계 풀이도 float32면 6.821e−4였습니다. 연구 코드의 정밀도나 조립 방식은 바꾸지 않았습니다. 로컬 측정 자료는 `work/cube025.json`, `work/cube025.prof`, `logs/cube025.log`에 있습니다.
- 06:17:20 — 가용 메모리 약 7.5 GiB에서 E5를 QEMU로 시작했습니다. `work/hidenn_job.sh`가 E5 종료 후 JSON과 기준해 NPZ, 해석 3건의 정상 종료를 확인하고 지정한 비공개 원본이 있을 때만 보고서를 갱신합니다. 시작 당시 원본은 없었습니다.
- 06:26 — E5 기준해 Starter 오류 0건, 경고 2건(1573 요소 속성, 312 경계조건·강체벽 중복 가능성)입니다. E7에서도 동일한 경고가 발생했습니다. Engine은 2스레드로 100사이클에 493.32초를 사용했고 물리 시간은 1.1097/80 µs입니다. 최초 시간 간격 1.6595e−8초가 9.5044e−9초로 줄어 엔진의 초기 잔여 추정 9.74시간은 변동될 수 있습니다. 이전 113,544사이클에 이번 사이클당 4.9332초를 적용하면 기준해만 155.6시간으로 12월 21일 08시 KST 이후가 될 가능성이 있습니다. 사용자 지시대로 제한 시간 없이 계속 실행합니다. 상세 진도는 `work/oc_e5b/32x324/engine.log`, 단계별 로그는 `logs/hidenn_session.log`, 결과 출력은 `logs/hidenn_e5.log`, 종료 후 검증 기록은 `logs/e5_check.log`입니다.

### 2026-12-17 14:21~14:25 KST — Windows PC 실행 준비와 자원 점검

- 14:21 — E5 스크립트의 모델 생성 경로로 4×40, 8×81, 32×324 입력을 만들었습니다. 32×324 입력과 서버에서 실행 중인 기준해 입력이 바이트 단위로 일치합니다.
- 14:22~14:25 — 기존 원격 연결을 이용해 노트북 상태를 읽기 전용으로 확인했습니다. CPU 16논리 스레드, 최근 10회 평균 사용률 23.4%, 메모리 15.68 GiB 중 2.21~2.23 GiB 가용, C 드라이브 267.9 GiB 여유입니다. 활성 FE 해석 프로세스는 보이지 않았고 Crashtral 관련 Python 프로세스 4개는 그대로 두었습니다. 여유 메모리가 적어 PC 해석은 시작하지 않았습니다. 서버 E5도 그대로 유지했습니다.
- 14:25 — Windows용 OpenCourant 배정밀도 Starter·Engine, 라이브러리 경로와 Python 3.13.5를 확인했습니다. 서버의 로컬 전용 패키지 `work/e5_pc.zip`은 세 입력을 2스레드로 순차 해석하고 종료 기록과 최종 프레임을 `e5_return.zip`에 모읍니다. 실행 전 6 GiB 확인은 여유 메모리 확보를 위한 보수적인 기준입니다. `work/import_e5_pc.py`는 원본 입력·출력·종료·최종 시각을 확인하고 기존 C-HiDeNN 결과를 별도 폴더에서 재채점합니다. 입력 3건과 ZIP 무결성, 기존 E7 정상 종료 및 미완료 E5 판별을 확인했습니다. Windows 실해석과 반환 파일을 이용한 전체 검증은 남았습니다.

### 2026-12-17 14:31 KST — E5를 Windows PC로 이전

- 14:31~14:33 — 사용자의 이전 지시에 따라 활성 FE 작업 0건, 가용 메모리 2,354 MiB를 확인하고 소규모 E5에만 실행 전 메모리 확인 기준을 512 MiB로 조정했습니다. 첫 Starter 시도에서 Windows DLL 로드 오류 0xC0000135가 발생했습니다. 설치본에 포함된 Intel oneAPI 런타임 경로를 프로세스별로 추가하고 기존 시도 파일을 보존한 채 별도 폴더에서 재개했습니다. WIN64 Starter와 Engine은 모두 2026-10-11 빌드입니다. Windows 버전 표시는 User Build로, Linux용 커밋 ID 대신 각 실행 파일의 빌드 날짜와 플랫폼·배정밀도 출력으로 확인합니다.
- 14:34 — 기존 Win64 OpenCourant를 2스레드, 낮은 우선순위로 실행했습니다. 4×40과 8×81은 각각 13.82초와 21.16초에 정상 종료했습니다. 32×324 기준해의 Starter 오류 0건과 Engine 200→900사이클 진행을 확인하고 14:34:42에 서버의 중복 해석 프로세스 그룹만 종료했습니다. 중간 결과는 보존했고 crashtral-watch는 정상입니다.
- 14:35 — 5,800사이클에서 QEMU와 Windows의 해석 물리 시간은 각각 29.031 µs와 29.030 µs, Engine 경과 시간은 29,357.50초와 58.41초입니다. PC 기준해 Starter 메모리 기록 232 MB, Engine 관측 RSS 82.6 MiB입니다. 두 거친 메시의 최종 프레임을 먼저 전송해 205개 및 738개 절점의 변위와 160개 및 648개 요소의 소성변형률이 유한함을 확인했습니다.
- 14:51~14:52 — Windows PC E5 3건 정상 종료. 32×324 기준해는 113,544사이클, Engine 1,052.68초, 전처리 포함 실측 1,054.30초입니다. 4×40과 8×81은 각각 9,911과 30,725사이클입니다. 기준해 Starter에서 속성 및 구속 조건 경고 1573·312가 재현됐고 오류는 0건입니다. Windows PC에서 반환한 ZIP(983,690바이트)의 SHA-256과 서버 수신본이 일치합니다. 입력 3건의 해시, 종료 기록, 최종 프레임의 시간(약 80 µs), 변위·소성변형률 데이터도 확인했습니다.
- 14:52 — 기준해 길이 21.572500 mm, 최대 반폭 12.675470 mm로 이전 x86 기록과 차이는 각각 −0.000500 mm와 +0.000470 mm입니다. 기존 C-HiDeNN 2건을 재채점했습니다. 평균 절점 변위 오차는 4×40에서 HEX8 0.6841 mm, C-HiDeNN 1.2320 mm, 8×81에서 각각 0.4110 mm, 0.8385 mm입니다. 8×81 퍼짐 오차는 HEX8 2.90%, C-HiDeNN 1.63%입니다. 두 방법의 실행 환경이 달라 E5 시간은 직접 비교하지 않습니다.
- 14:52 — 독립적인 격자 열별 선형 보간 계산으로 4행의 평균·최대·상대 L2 오차 및 형상·소성 지표를 검산했습니다. 최종 결과는 `reports/e5/results_oc.json`, `reference_oc.npz`, `oc_HEX8_4x40.npz`, `oc_HEX8_8x81.npz`입니다. NPZ와 원본 반환 ZIP(`work/e5_inbox/e5_return.zip`)은 서버에 보존합니다. E5는 완료됐으며 재실행할 필요가 없습니다. `private/hidenn_report_ko.html`이 아직 없어 보고서 갱신은 보류했습니다.

### 2026-12-17 16:21~16:34 KST — 서버 3D C-HiDeNN 최적화와 E10 검증

- 16:21~16:23 — E5는 완료 상태로 유지했습니다. 서버에서 E10 하우징 h=3.2를 생성하니 2,512절점·7,958요소·7,536자유도로 인계 기록보다 1절점 많았습니다. 요소 지지 절점 수는 중앙값 47개, 최대 208개였습니다. 같은 환경에서 정밀 CalculiX C3D10(h=0.8)을 다시 풀어 중앙 3.528847 mm, 측면 1.578111 mm를 얻었습니다.
- 16:24~16:26 — 3차원 단일 등방 선형탄성 C-HiDeNN에만 지지 절점 수별 묶음, 적분점 벡터화, 3×3 희소 블록 조립을 적용했습니다. 사용자 지시대로 float64를 유지했습니다. 재사용할 강성 행렬을 선형 풀이에 전달해 이중 조립을 피했습니다. 첫 하우징 계산은 조립 67.96초, 총 91.82초, 프로세스 최대 RSS 1,340,216 KiB, 자유 방정식의 상대 잔차 8.13e−9입니다. C-HiDeNN 처짐은 중앙 2.209463 mm, 측면 0.967965 mm였습니다.
- 16:30 — 전체 테스트 13건 통과(228.43초). 추가로 같은 h에서 육면체를 재생성하려고 했으나 서버의 Housing.hex_mesh 호출 중 첫 메시 반환 전에 프로세스가 종료됐습니다(종료 코드 139, work/housing/hex.py). 같은 시도는 반복하지 않았습니다. 이번 재계산은 사면체로 한정하고 육면체 비교는 기존 reports/e10/results_housing.json을 사용합니다. 육면체 재생성 실패의 세부 원인은 미확인입니다.
- 16:33 — 최종 코드로 동일한 정육면체 h=0.25를 1코어에서 재검증했습니다. 구성부터 선형 풀이까지 24.61→4.83초, 최대 RSS 844.7→383.7 MiB, 기존 대비 강성 상대 Frobenius 차이 2.03e−16, 변위 상대 L2 차이 3.32e−13입니다. tests/check_chidenn3d_housing.py 3.2 T4에서 CalculiX와 최대 변위 차이/최대 절대 변위는 6.28e−8이었습니다.
- 16:35~16:36 — examples/e10_chidenn_housing.py로 정밀 기준해, TET4, TET10, C-HiDeNN을 연속 실행했습니다. 총 126.70초, 프로세스 최대 RSS 1,947,316 KiB입니다. C-HiDeNN은 조립 68.08초, 총 92.59초입니다. 2,512개 공통 꼭짓점에서 TET4, C-HiDeNN, TET10 순으로 변위장 상대 L2 오차 73.80%, 38.07%, 3.07%, 중앙 처짐 오차 77.68%, 37.39%, 3.10%입니다. TET10은 45,927자유도입니다. 두 번 계산한 C-HiDeNN 절점 변위가 일치하고 E10의 field_errors로 검산한 세 모델의 오차도 일치했습니다.
- 16:36 — reports/e10/chidenn_housing_ko.md, results_chidenn_housing.json, results_chidenn_housing.png를 작성하고 그래프와 링크를 확인했습니다. 원자료 NPZ는 서버에 보존했습니다. 2절 인계 당시 미완료로 표시된 E5와 E10 3D C-HiDeNN 해석은 모두 완료했습니다. private/hidenn_report_ko.html이 없어 통합 보고서의 재생성과 8.8절·11.7절 해석 검토는 대기 중입니다. 푸시는 하지 않았습니다.

### 2026-12-17 22:23 KST 이후 — 3D 비선형 확장

- 22:23~22:25 — Liu 등(2026, DOI 10.1007/s00366-026-02345-x) 4.6절과 그림 25·26을 대조했습니다. 사용자 메셔가 없는 서버에서 Gmsh를 사용했습니다. 원형 경계의 태그를 찾는 첫 시도는 실패했습니다. 원을 70° 회전시켜 이음점에 관측 절점을 배치했습니다. h=17.7 mm, 17,935개 사면체, 12,897자유도입니다. 논문에 없는 밀도는 1,000 kg/m³, 오른쪽 면은 x 방향만 구속, 앞면 구멍 관측점 각도는 70°로 가정했습니다.
- 22:26~22:28 — 40 ms까지 CalculiX 동해석 TET4 68.52초, TET10 h=38 mm 71.32초였습니다. C-HiDeNN의 질량 행합에 음수가 있어 기존 코드와 동일한 HRZ 대각 스케일링을 사용했습니다. s=p=a=1, 대칭 4점 적분, float64로 480스텝 16.70초, 960스텝 26.03초입니다. 최종 압축 방향 변위 크기는 0.540374 mm와 0.540666 mm였습니다. 논문 원본 메시와 ABAQUS 원시 이력은 없어 재구성한 모델로 검증합니다.
- 22:28 — Crashbench의 예제 정의와 저장 결과를 읽기 전용으로 확인했습니다. 강재·알루미늄 소성 유동곡선과 마찰 접촉, 10개 충돌 사례 및 Crashtral-lite·PhysicsNeMo 예측 기록이 있습니다. 다른 세션 작업에는 변경이 없습니다.
- 22:28~22:31 — 하우징은 E10의 치수, 구멍 구속 및 원형 하중 영역을 유지하고 소변형 E=2,400 MPa, ν=0.38에 맞춘 압축성 Neo-Hookean 법칙으로 비선형 비교를 구성했습니다. 초기 면적 기준 +z 고정 방향 1 MPa, 하중 4단계입니다. CalculiX TET4(h=3.2) 중앙 0.794323 mm, TET10(h=3.2, 2.4, 1.6)은 2.256387, 2.269776, 2.276322 mm입니다.
- 22:31~22:32 — C-HiDeNN 하우징은 초기 접선강성 분해를 재사용하는 BFGS로 4단계 수렴했습니다. 91.21초, RSS 1,231,420 KiB, 최종 잔차 5.32e−7, 중앙·측면 1.855754·0.874526 mm입니다. h=1.6 TET10 기준 공통 절점 변위장 오차는 TET4 61.14%, C-HiDeNN 22.69%, TET10 0.98%입니다.
- 22:31~22:33 — 추가 3D 구리 블록의 OpenCourant 첫 실행은 마지막 저장 프레임이 1.5788 µs로 목표 1.8 µs에 못 미쳤습니다. 종료 시간을 연장하고 프레임 간격을 줄여 1.8 µs 양쪽 출력을 보간했습니다. 시각화용 강체벽 ID 0 때문에 처음에 절점 수 검증이 실패해 실물 ID만 선별한 후 원본 출력을 다시 읽었습니다. 오류 0, 속성 경고 1573 재현. 3×3×3과 6×6×6 HEX8, 마찰계수 0과 0.2 모두 정상 종료했습니다.
- 22:33 — 비선형 커널의 에너지·내력·강체회전·질량·평형 및 기존 선형 경로 검증 총 4건 통과. 162 사면체 정육면체 2단계 시험에서 기존 Newton 10.00초, 최적화 후 0.635초, 변위 상대 차이 6.80e−9, 내력 상대 차이 6.09e−14입니다.
- 22:34~22:36 — 경사 충돌에서 마찰계수 0.2, 한 변 6분할일 때 OpenCourant와 C-HiDeNN의 평균 접선 변위는 0.080373/0.080114 mm, 전체 변위장 상대 차이는 9.08%, 최대 등가소성변형률은 0.13073/0.13578입니다. 3분할 대비 국부 소성값이 크게 달라 격자 수렴을 주장할 수 없습니다. 3분할 마찰 사례의 OpenCourant 벽시계 시간은 후처리 오류 후 원본을 읽어 복구했으므로 미기록입니다.
- 22:36 — Cook 보 기준 비교 TET10 h=32 mm는 20,397자유도, 167.69초입니다. TET4와 C-HiDeNN(480단계)의 축변위 이력 상대 L2 오차는 1.15%와 0.79%입니다. TET10 h=38 mm의 시간 간격을 절반으로 줄였을 때 차이는 0.71%입니다. 160단계 실행의 외부 셸이 종료 코드 143을 반환했으나 ccx의 Job finished, 160/160단계, 최종 0.04초와 JSON 전체 이력을 확인했습니다. 논문 원본과의 완전 일치 및 국부 응력 개선은 확인하지 못했습니다.
- 22:36~22:38 — 새 비선형 시험 4건과 관련 선형 회귀 1건 모두 통과(13.58초). reports/nonlinear/README.md, comparison.png, 비교 JSON과 개별 이력을 작성했습니다. private/hidenn_report_ko.html은 미전달 상태입니다. 새 연구 결과는 서버에만 저장하며 푸시하지 않았습니다.

### 2026-12-17 23:52 KST 이후 — 통합본과 후속 시험

- 23:52 — 사용자가 이번 연구의 검증된 변경을 비공개 main에 푸시하도록 승인했고 통합 HTML도 올리도록 지시했습니다. 기준 커밋 1ff2dc4부터 기존 연구와 경로 수정까지 11개 커밋을 푸시하여 서버와 원격의 31dd3b2 일치를 확인했습니다. 솔버 입력, 원시 배열 및 로그는 제외했습니다.
- 23:54~23:57 — 별도의 최신 HTML이 없어 저장소의 이전 이론 장, 제품 장 생성기와 기준해 갱신기를 이용해 docs/hidenn_integrated_ko.html을 새로 작성했습니다. 8.8절의 E5~E7 해석, 11.7절 하중·오차 범위, E9 형상 격자 27건을 실제 기록으로 교정했습니다. 비공개 임시 HTML은 포함하지 않았습니다.
- 23:55~23:56 — 3×3×15 원형 봉, 80 µs의 최종 길이는 OpenCourant 21.7367 mm, C-HiDeNN 21.6206 mm였습니다. 3차원 구리 블록 두 개의 경사 충돌도 마찰계수 0과 0.2에서 해석했습니다. 마찰 0.2에서 두 블록 간 평균 상대 접선 변위는 0.09824 mm와 0.09354 mm입니다.
