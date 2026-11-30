# =====================================================================
# 07_rf.R : 랜덤포레스트 (추가 실험)
#  - 04_tree.R(의사결정나무)을 '여러 그루 숲'으로 확장. 규칙은 다른 4개 모델과 동일
#  - 입력 : data/processed/train.rds, test.rds, folds.rds + R/00_common.R
#  - 출력 : results/rf_test_result.csv, rf_oof.rds, rf_test_pred.rds,
#           rf_tuning.csv, rf_importance.png, rf_test_roc.png
#  - 실행 : 프로젝트 폴더에서  Rscript R/07_rf.R
#  - 사용 패키지 : randomForest, pROC, ggplot2
#
#  ※ 튜닝: mtry(나무마다 후보로 보는 변수 수) ∈ {3, 6, 10, 15, 20}, ntree = 500 고정
#  ※ 튜닝은 folds 5-fold OOF로만 (RF 자체의 OOB 예측은 쓰지 않음 → 다른 모델과 방식 통일)
#  ※ 불균형 처리(오버/언더샘플링, classwt, sampsize, strata) 사용 안 함
# =====================================================================

# ---- 0. 준비 -------------------------------------------------------
source("R/00_common.R", encoding = "UTF-8")
need_pkgs(c("randomForest"))

d <- load_data()
train <- d$train; test <- d$test; folds <- d$folds
stopifnot(identical(levels(train$FLAG), c("0", "1")))   # 양성 클래스 "1" 확인

# ---- 1. 랜덤포레스트 학습 / 사기 확률 함수 -----------------------------
#  변수는 FLAG를 뺀 37개 전부 (FLAG ~ .)
#  importance = TRUE 는 최종 모델에서만 사용 (permutation 중요도 계산용)
fit_rf <- function(tr, mtry, importance = FALSE) {
  randomForest(FLAG ~ ., data = tr, ntree = 500, mtry = mtry, importance = importance)
}
rf_prob <- function(tr, new, mtry) {
  set.seed(42)                                 # fit 직전 시드 고정 → 매번 같은 결과
  predict(fit_rf(tr, mtry), new, type = "prob")[, "1"]
}

# ---- 2. 5-Fold CV로 mtry 튜닝 (test는 사용하지 않음) --------------------
#  선택 기준: oof_summary()의 OOF_F1 최대 (동점이면 더 작은 mtry)
mtrys <- c(3, 6, 10, 15, 20)
oof_list <- list()
tuning <- do.call(rbind, lapply(seq_along(mtrys), function(i) {
  cat(sprintf("mtry = %2d 교차검증 중...\n", mtrys[i]))
  oof <- oof_predict(train, folds, function(tr, va) rf_prob(tr, va, mtrys[i]))
  oof_list[[i]] <<- oof
  cbind(mtry = mtrys[i], oof_summary(train$FLAG, oof))
}))
cat("\n[mtry별 5-Fold OOF 성능]\n"); print(cbind(mtry = tuning$mtry, round(tuning[, -1], 4)), row.names = FALSE)

best_i    <- which.max(tuning$OOF_F1)
best_mtry <- mtrys[best_i]
cat(sprintf("\n최적 mtry: %d / OOF F1: %.4f / OOF 기준 임계값: %.2f\n",
            best_mtry, tuning$OOF_F1[best_i], tuning$Threshold[best_i]))
save_tuning("rf", tuning)

# ---- 3. 최종 모델: train 전체로 학습 → test 확률 → 저장 ----------------
#  importance = TRUE로 학습한 이 모델 하나로 test 예측과 변수 중요도를 모두 계산
#  (평가한 모델 = 중요도를 본 모델)
set.seed(42)
fit <- fit_rf(train, best_mtry, importance = TRUE)
test_prob <- predict(fit, test, type = "prob")[, "1"]
save_model_result("rf", "Random Forest", oof_list[[best_i]],
                  train$FLAG, test_prob, test$FLAG)

# ---- 4. 변수 중요도: Gini vs permutation --------------------------------
imp <- importance(fit)
imp_df <- data.frame(variable = rownames(imp),
                     Gini = imp[, "MeanDecreaseGini"],
                     Permutation = imp[, "MeanDecreaseAccuracy"])
top_gini <- head(imp_df[order(-imp_df$Gini), "variable"], 10)
top_perm <- head(imp_df[order(-imp_df$Permutation), "variable"], 10)
both_top <- intersect(top_gini, top_perm)

cat("\n[Gini 중요도 Top 10]\n");        print(head(imp_df[order(-imp_df$Gini), c("variable", "Gini")], 10), row.names = FALSE)
cat("\n[Permutation 중요도 Top 10]\n"); print(head(imp_df[order(-imp_df$Permutation), c("variable", "Permutation")], 10), row.names = FALSE)
cat(sprintf("\n[둘 다 Top 10인 변수: %d개]\n", length(both_top))); print(both_top)

# 그림: 왼쪽 Gini / 오른쪽 Permutation (색 team_colors["fraud"])
#  변수 이름 앞의 ★ = 두 방식 모두 Top 10인 변수
plot_df <- rbind(
  data.frame(type = "Gini 중요도", variable = top_gini,
             value = imp_df$Gini[match(top_gini, imp_df$variable)]),
  data.frame(type = "Permutation 중요도", variable = top_perm,
             value = imp_df$Permutation[match(top_perm, imp_df$variable)]))
plot_df$label <- ifelse(plot_df$variable %in% both_top,
                        paste0("\u2605 ", plot_df$variable), plot_df$variable)
plot_df$key   <- paste(plot_df$label, plot_df$type, sep = "___")   # 패널마다 따로 정렬

g_imp <- ggplot(plot_df, aes(reorder(key, value), value)) +
  geom_col(fill = team_colors["fraud"]) + coord_flip() +
  facet_wrap(~ type, scales = "free") +
  scale_x_discrete(labels = function(x) sub("___.*$", "", x)) +
  labs(title = sprintf("랜덤포레스트 변수 중요도 Top 10 (mtry = %d)", best_mtry),
       subtitle = "\u2605 = Gini와 Permutation 모두 Top 10",
       x = NULL, y = "importance") +
  theme_team
save_plot(g_imp, "rf_importance.png", w = 12, h = 5)

# ---- 5. test ROC ---------------------------------------------------------
save_plot(plot_roc(test$FLAG, test_prob, "랜덤포레스트"), "rf_test_roc.png", w = 5, h = 5)

# ---- 6. 기존 4개 모델과 비교 메모 (compare_main.csv가 있으면) --------------
cmp_path <- file.path(RES_DIR, "compare_main.csv")
if (file.exists(cmp_path)) {
  cmp <- read.csv(cmp_path)
  rf  <- read.csv(file.path(RES_DIR, "rf_test_result.csv"))
  rf  <- rf[rf$Rule == "oof_f1", ]
  cat("\n[test F1 비교 (OOF F1 임계값 기준)]\n")
  print(rbind(cmp[, c("Model", "Threshold", "F1", "Recall", "Precision", "AUC")],
              rf[, c("Model", "Threshold", "F1", "Recall", "Precision", "AUC")]), row.names = FALSE)
  for (m in c("Decision Tree", "k-NN")) {
    if (m %in% cmp$Model) {
      f <- cmp$F1[cmp$Model == m]
      cat(sprintf("RF F1 %.3f vs %s F1 %.3f → %+.3f\n", rf$F1, m, f, rf$F1 - f))
    }
  }
}

cat("\n완료: results/ 폴더를 확인하세요.\n")
