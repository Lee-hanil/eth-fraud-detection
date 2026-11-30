# =====================================================================
# 03_nb.R : 나이브 베이즈
#  - 입력 : data/processed/train.rds, test.rds, folds.rds + R/00_common.R
#  - 출력 : results/nb_test_result.csv, nb_oof.rds, nb_test_pred.rds,
#           nb_tuning.csv, nb_test_roc.png
#  - 실행 : 프로젝트 폴더에서  Rscript R/03_nb.R
#  - 사용 패키지 : e1071, caret(findCorrelation만), pROC, ggplot2
#
#  ※ 원본과 달라진 점
#   1) laplace 보정은 '범주형' 변수에만 적용되고, 이 데이터는 변수 37개가 전부 숫자라
#      효과가 없음 → 사용하지 않음 (튜닝 항목에서 제외)
#   2) 대신 실제로 성능이 달라지는 비교 실험 1개를 넣음:
#      "전체 변수" vs "상관 0.9 이상인 변수 제거" (NB는 변수 독립을 가정하므로 상관이 문제)
# =====================================================================

# ---- 0. 준비 -------------------------------------------------------
source("R/00_common.R", encoding = "UTF-8")
need_pkgs(c("e1071", "caret"))

d <- load_data()
train <- d$train; test <- d$test; folds <- d$folds
x_cols <- setdiff(names(train), "FLAG")

# ---- 1. NB 사기 확률 함수 ---------------------------------------------
# drop_cor = TRUE면 학습 데이터 안에서 상관 0.9 이상인 변수를 먼저 제거
# (제거 대상은 학습 데이터로만 정함 → 검증/테스트 정보가 새지 않음)
cols_to_use <- function(tr, drop_cor, cutoff = 0.9) {
  if (!drop_cor) return(x_cols)
  X <- tr[x_cols]
  X <- X[, sapply(X, function(v) sd(v) > 0), drop = FALSE]     # 분산 0 제거
  drop <- caret::findCorrelation(cor(X), cutoff = cutoff, names = TRUE)
  setdiff(x_cols, drop)
}
nb_prob <- function(tr, new, drop_cor) {
  cols  <- cols_to_use(tr, drop_cor)
  model <- naiveBayes(FLAG ~ ., data = tr[c("FLAG", cols)])    # 숫자 변수는 클래스별 정규분포
  predict(model, new[cols], type = "raw")[, "1"]               # 사기(1) 사후확률
}

# ---- 2. 5-Fold CV로 설정 비교 (test는 사용하지 않음) -------------------
#  선택 기준: OOF에서 임계값을 맞춘 F1이 최대인 설정
settings <- c(all_vars = FALSE, drop_corr_0.9 = TRUE)
oof_list <- list()
tuning <- do.call(rbind, lapply(names(settings), function(s) {
  oof <- oof_predict(train, folds, function(tr, va) nb_prob(tr, va, settings[[s]]))
  oof_list[[s]] <<- oof
  cbind(setting = s, oof_summary(train$FLAG, oof))
}))
cat("\n=== 설정별 5-Fold OOF 성능 (임계값은 설정마다 F1 최대로 선택) ===\n")
print(tuning, digits = 4, row.names = FALSE)

best_setting <- tuning$setting[which.max(tuning$OOF_F1)]
cat("\n선택된 설정:", best_setting, "\n")
cat("최종 모델 사용 변수 수:", length(cols_to_use(train, settings[[best_setting]])),
    "/", length(x_cols), "\n")
save_tuning("nb", tuning)

# ---- 3. 최종 모델: train 전체로 학습 → test 확률 → 저장 ----------------
test_prob <- nb_prob(train, test, settings[[best_setting]])
save_model_result("nb", "Naive Bayes", oof_list[[best_setting]],
                  train$FLAG, test_prob, test$FLAG)

# ---- 4. 결과 그래프 -----------------------------------------------
save_plot(plot_roc(test$FLAG, test_prob, "나이브 베이즈"), "nb_test_roc.png", w = 5, h = 5)

cat("\n완료: results/ 폴더를 확인하세요.\n")