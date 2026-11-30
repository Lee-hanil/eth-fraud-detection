# =====================================================================
# R/v2/04_tree_v2.R : 의사결정나무 성능 개선 (v2)
#  - v1: minsplit 20, gini, cp만 튜닝
#  - v2: 분할 기준(gini / information) × minsplit × minbucket × maxdepth × cp
#        구조마다 cp = 0으로 크게 키운 뒤 prune()으로 cp별 나무를 만든다 (같은 결과, 빠름)
#  - 출력: results/v2/tree_* (+ tree_importance.csv, tree_model.rds)
# =====================================================================
source("R/v2/00_v2_common.R", encoding = "UTF-8")
need_pkgs("rpart")
v1_cps <- read.csv("results/tree_tuning.csv")$cp
CP_GRID <- sort(unique(c(0, 1e-4, 2e-4, 5e-4, 1e-3, 1.5e-3, 2e-3, 3e-3, 5e-3, 7e-3, 0.01, 0.02, v1_cps)))
structs <- expand.grid(split = c("gini", "information"), minsplit = c(5, 10, 20, 40),
                       minbucket = c(2, 5, 7, 15), maxdepth = c(6, 10, 30), stringsAsFactors = FALSE)
structs <- structs[structs$minbucket <= structs$minsplit, ]

fit_big <- function(dat, s) rpart(FLAG ~ ., data = dat, method = "class", parms = list(split = s$split),
  control = rpart.control(cp = 0, minsplit = s$minsplit, minbucket = s$minbucket, maxdepth = s$maxdepth, xval = 0))
cfg <- merge(structs, data.frame(cp = CP_GRID))
cfg_name <- with(cfg, sprintf("%s_ms%d_mb%d_md%d_cp%.6f", split, minsplit, minbucket, maxdepth, cp))

predict_all <- function(tr, new) {
  out <- matrix(NA_real_, nrow(new), nrow(cfg))
  for (i in seq_len(nrow(structs))) {
    big <- fit_big(tr, structs[i, ])
    rows <- which(cfg$split == structs$split[i] & cfg$minsplit == structs$minsplit[i] &
                  cfg$minbucket == structs$minbucket[i] & cfg$maxdepth == structs$maxdepth[i])
    for (r in rows) out[, r] <- predict(prune(big, cp = cfg$cp[r]), new, type = "prob")[, "1"]
  }
  out
}
oof <- oof_multi(function(f) {
  pr <- predict_all(train[folds != f, ], train[folds == f, ]); colnames(pr) <- cfg_name
  list(idx = which(folds == f), pred = pr)
})
tuning <- cbind(cfg, summarise_oof(oof)[, -1])
best <- which.max(tuning$OOF_F1)
cat("\n=== 의사결정나무 v2 OOF 상위 10개 ===\n")
print(head(tuning[order(-tuning$OOF_F1), ], 10), digits = 4, row.names = FALSE)
cat("선택:", cfg_name[best], "\n")
save_tuning("tree", tuning, res_dir = RES_V2)
s <- cfg[best, ]
fit <- prune(fit_big(train, s), cp = s$cp)
test_prob <- predict(fit, test, type = "prob")[, "1"]
save_model_result("tree", "Decision Tree", oof[, best], train$FLAG, test_prob, test$FLAG, res_dir = RES_V2)
saveRDS(fit, file.path(RES_V2, "tree_model.rds"))
imp <- sort(fit$variable.importance, decreasing = TRUE)
write.csv(data.frame(variable = names(imp), importance = as.numeric(imp)),
          file.path(RES_V2, "tree_importance.csv"), row.names = FALSE)
cat("리프 수:", sum(fit$frame$var == "<leaf>"), "\n")
writeLines(cfg_name[best], file.path(RES_V2, "tree_best.txt"))
