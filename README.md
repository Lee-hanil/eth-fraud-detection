# eth-fraud-detection

이더리움 지갑 거래 통계로 사기 지갑을 분류하는 R 프로젝트입니다.
k-NN, 나이브 베이즈, 의사결정나무, 로지스틱 회귀 4개 모델(추가 실험으로 랜덤포레스트)을 같은 데이터·같은 분할·같은 임계값 규칙으로 비교합니다.

- 데이터: Kaggle "Ethereum Fraud Detection Dataset" (vagifa), `data/raw/transaction_dataset.csv` (9,841행 × 51열)
- 사기 비율 22.2% (기준선 정확도 77.8%)

## 최종 결과 (v2, test, 임계값 = OOF F1 최대)

| 모델 | 임계값 | Accuracy | Precision | Recall | F1 | AUC |
| --- | --- | --- | --- | --- | --- | --- |
| k-NN | 0.40 | 0.954 | 0.868 | 0.873 | 0.871 | 0.969 |
| 나이브 베이즈 | 0.90 | 0.900 | 0.706 | 0.755 | 0.730 | 0.927 |
| 의사결정나무 | 0.25 | 0.934 | 0.821 | 0.803 | 0.812 | 0.936 |
| 로지스틱 회귀 | 0.50 | 0.941 | 0.846 | 0.817 | 0.831 | 0.970 |
| 랜덤포레스트 (추가 실험) | 0.40 | 0.964 | 0.916 | 0.881 | 0.898 | 0.986 |

v1 결과는 `results/compare_main.csv`, v2 결과는 `results/v2/`에 있습니다.

![모델별 ROC](results/compare_roc.png)

## 데이터에서 찾은 문제 (누수)

점수를 올리기 전에 정답이 새어 나가는 경로부터 막았습니다. 이걸 두면 정확도가 쉽게 높게 나오지만 실제 지갑에는 통하지 않습니다.

| 발견한 것 | 처리 |
| --- | --- |
| 첫 번째 행번호 컬럼이 라벨 순서대로 정렬됨 (정상 0~7661, 사기 7662~) | 컬럼 제거 |
| ERC20 토큰 이름 컬럼: 특정 토큰(`Blockwell say NOTSAFU`) 779개가 전부 사기 | 토큰 이름 2개 컬럼 제거 |
| ERC20 숫자 컬럼 21개가 동시에 비어 있는 829행이 전부 사기 | 결측 표시 변수를 만들지 않고 0으로 채움 |
| test의 5.8%가 train과 변수값이 완전히 같은 행, 그중 98.8%가 사기 | 변수 37개가 전부 같은 행은 1개만 남김 |
| 같은 지갑 주소 25건 중복 | 첫 행만 남김 |

![행 순서 누수](output/eda/03_row_order_leak.png)

## 결과 해석

- 랜덤포레스트가 F1 0.898, AUC 0.986으로 가장 좋았고, 단일 모델 중에서는 k-NN(F1 0.871)이 가장 높았습니다.
- 랜덤포레스트 permutation 중요도 상위 변수는 첫 거래~마지막 거래 시간 차, 서로 다른 수신 주소 수, ERC20 최소 수신액 순입니다 (`results/v2/rf_importance.csv`).
- 나이브 베이즈가 F1 0.730으로 가장 낮았습니다. v2에서 상관 필터와 PCA로 변수 독립 가정 위반을 줄여 봤지만 다른 모델과의 차이는 남았습니다.

## v1 → v2에서 바꾼 것

평가 규칙(5-fold OOF로 선택, test는 1회)은 그대로 두고 탐색 범위만 넓혔습니다.

| 모델 | v1 | v2 |
| --- | --- | --- |
| k-NN | 유클리드 거리, 단순 다수결, k 1~31 | L1/L2 거리 × 단순·거리 역수·순위 가중 투표 × k 1~51 |
| 나이브 베이즈 | 정규분포, 상관 0.9 필터 | 정규/커널 밀도 × 상관 필터(0.7·0.8·0.9) 또는 PCA |
| 의사결정나무 | gini, cp만 튜닝 | gini/information × minsplit × minbucket × maxdepth × cp |
| 로지스틱 회귀 | 선형항 | 상관 필터(0.9·0.95·없음) × 선형/제곱항 |
| 랜덤포레스트 | ntree 500, mtry 5개 | ntree 1000, mtry 9개 × nodesize 4개 |

## 폴더 구조

```
R/              전처리·모델·비교 스크립트 (v1)
R/v2/           성능 개선 실험 (v2)
data/raw/       원본 데이터
data/processed/ 전처리된 train/test, folds
results/        모델별 결과 (CSV, 예측 확률 RDS, 그림)
results/v2/     v2 결과
output/eda/     EDA 그림
```

## 실행 방법

프로젝트 폴더에서 순서대로 실행합니다.

```bash
Rscript R/01_preprocess.R     # 전처리 → data/processed/
Rscript R/01b_eda_plots.R     # EDA 그림
Rscript R/02_knn.R
Rscript R/03_nb.R
Rscript R/04_tree.R
Rscript R/05_logit.R
Rscript R/07_rf.R             # 추가 실험
Rscript R/06_compare.R        # 최종 비교표 + ROC
```

v2는 `R/v2/` 안의 스크립트를 같은 방식으로 실행합니다 (결과는 `results/v2/`).

## 평가 규칙 요약

- `set.seed(42)`, train 5-fold CV로만 하이퍼파라미터 튜닝, test는 마지막 1회만 사용
- 임계값: 0.05~0.95 중 OOF F1이 최대인 값을 골라 test에 적용
- 불균형은 샘플링·가중치 없이 임계값 조정으로 대응
