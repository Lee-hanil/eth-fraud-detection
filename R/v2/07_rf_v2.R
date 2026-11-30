# =====================================================================
# R/v2/07_rf_v2.R : 랜덤포레스트 성능 개선 (v2)
#  - v1: ntree 500, mtry ∈ {3,6,10,15,20}, nodesize 기본(1)
#  - v2: ntree 1000, mtry ∈ {2,3,4,6,8,10,12,15,20} × nodesize ∈ {1,3,5,10}
#        (불균형 처리·가중치 없음 — v1과 같은 조건)
#  - 출력: results/v2/rf_* (+ rf_importance.csv: Gini·Permutation 중요도)
# =====================================================================
source("R/v2/00_v2_common.R", encoding = "UTF-8")
need_pkgs("randomForest")
NTREE <- 1000
configs <- expand.grid(mtry = c(2, 3, 4, 6, 8, 10, 12, 15, 20), nodesize = c(1, 3, 5, 10))
cfg_name <- with(configs, sprintf("mtry%d_node%d", mtry, nodesize))
rf_fit <- function(tr, mtry, nodesize, importance = FALSE) {
  set.seed(SEED)
  randomForest(FLAG ~ ., data = tr, ntree = NTREE, mtry = mtry, nodesize = nodesize, importance = importance)
}
# 설정 × fold 조합을 한꺼번에 병렬 처리
jobs <- expand.grid(cfg = seq_len(nrow(configs)), f = sort(unique(folds)))
res <- mclapply(seq_len(nrow(jobs)), function(j) {
  i <- jobs$cfg[j]; f <- jobs$f[j]
  m <- rf_fit(train[folds != f, ], configs$mtry[i], configs$nodesize[i])
  predict(m, train[folds == f, ], type = "prob")[, "1"]
}, mc.cores = max(1, detectCores() - 1), mc.preschedule = FALSE)
if (any(vapply(res, inherits, logical(1), "try-error"))) stop("RF 학습 실패")
oof <- matrix(NA_real_, nrow(train), nrow(configs), dimnames = list(NULL, cfg_name))
for (j in seq_len(nrow(jobs))) oof[folds == jobs$f[j], jobs$cfg[j]] <- res[[j]]
tuning <- cbind(configs, summarise_oof(oof)[, -1])
best <- which.max(tuning$OOF_F1)
cat("\n=== 랜덤포레스트 v2 OOF 상위 10개 ===\n")
print(head(tuning[order(-tuning$OOF_F1), ], 10), digits = 4, row.names = FALSE)
cat("선택:", cfg_name[best], "\n")
save_tuning("rf", tuning, res_dir = RES_V2)
fit <- rf_fit(train, configs$mtry[best], configs$nodesize[best], importance = TRUE)
test_prob <- predict(fit, test, type = "prob")[, "1"]
save_model_result("rf", "Random Forest", oof[, best], train$FLAG, test_prob, test$FLAG, res_dir = RES_V2)
imp <- randomForest::importance(fit)
write.csv(data.frame(variable = rownames(imp), gini = imp[, "MeanDecreaseGini"], permutation = imp[, "MeanDecreaseAccuracy"]),
          file.path(RES_V2, "rf_importance.csv"), row.names = FALSE)
writeLines(c(cfg_name[best], paste("ntree", NTREE)), file.path(RES_V2, "rf_best.txt"))
