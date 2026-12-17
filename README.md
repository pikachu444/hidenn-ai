# HiDeNN 계열 기법과 유한요소법의 비교 검증

[한국어 통합 보고서 (HTML)](docs/hidenn_integrated_ko.html) · [3차원 비선형 해석](reports/nonlinear/README.md) · [충돌·압입·셸 및 학습 모델 비교](reports/followup/README.md)

통합 보고서는 HTML 파일을 내려받아 브라우저에서 열 수 있습니다. 그림은 파일에 포함되어 있으며 수식 표시에 쓰는 MathJax는 네트워크 연결이 필요합니다.

## 결과를 읽을 때

계산 방법의 선택은 평가할 물리량에 따라 달라집니다. 예를 들어 탄소성 하우징에서 C-HiDeNN의 변위장 오차는 3.73%였지만 반력 오차는 63.77%였습니다. 자세한 조건과 비교 기준은 통합 보고서 14장에 있습니다.

![3차원 충돌 결과와 하우징 반력, 정적 셸 처짐의 비교](reports/followup/additional.png)

## 보고서 생성

저장소 루트에서 프로젝트 의존성을 설치한 환경으로 `python reports/build_integrated.py`를 실행합니다. 기초 실험 E1~E10을 비롯해 [선형 하우징](reports/e10/chidenn_housing_ko.md), 3차원 비선형 해석 및 후속 시험의 결과를 읽어 통합 보고서를 만듭니다. 개별 계산을 다시 수행하는 방법은 각 실험 문서에 있습니다.
