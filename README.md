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
