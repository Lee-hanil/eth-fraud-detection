# =====================================================================
# R/v2/05_logit_v2.R : 로지스틱 회귀 성능 개선 (v2)
#  - v1: 상관 0.9 이상 제거 + 표준화 + 선형항, 가중치 없음
#  - v2: 상관 필터(0.9 / 0.95 / 없음) × 식(선형 / 선형 + 제곱항)
#        제곱항: 값이 아주 작거나 아주 클 때 사기 쪽으로 휘는 관계를 잡는다
#        (가중치·샘플링은 쓰지 않음 — 불균형은 임계값으로 대응)
#  - 출력: results/v2/logit_* (+ logit_coef.csv: 선형 모델일 때만 해석용으로 저장)
# =====================================================================
source("R/v2/00_v2_common.R", encoding = "UTF-8")
need_pkgs("caret")
configs <- expand.grid(cut = c(0.9, 0.95, 1), form = c("linear", "quad"), stringsAsFactors = FALSE)
cfg_name <- with(configs, sprintf("cut%.2f_%s", cut, form))

design <- function(tr_X, new_X, cut, form) {
  X <- tr_X[, apply(tr_X, 2, sd) > 0, drop = FALSE]
  keep <- if (cut < 1) setdiff(colnames(X), caret::findCorrelation(cor(X), cutoff = cut, names = TRUE)) else colnames(X)
  p <- std_fit(tr_X[, keep, drop = FALSE])
  mk <- function(Z) {
    Z <- std_apply(Z[, keep, drop = FALSE], p)
    if (form == "quad") { Q <- Z^2; colnames(Q) <- paste0(colnames(Z), "_sq"); Z <- cbind(Z, Q) }
    as.data.frame(Z)
  }
  list(tr = mk(tr_X), new = mk(new_X))
}
fit_pred <- function(tr_X, tr_y, new_X, cut, form) {
  ds <- design(as.matrix(tr_X), as.matrix(new_X), cut, form)
  ds$tr$FLAG <- tr_y
  m <- suppressWarnings(glm(FLAG ~ ., data = ds$tr, family = binomial, control = glm.control(maxit = 100)))
  list(prob = as.numeric(suppressWarnings(predict(m, ds$new, type = "response"))), model = m)
}
oof <- oof_multi(function(f) {
  tr <- folds != f
  pr <- sapply(seq_len(nrow(configs)), function(i)
    fit_pred(train[tr, x_cols], train$FLAG[tr], train[!tr, x_cols], configs$cut[i], configs$form[i])$prob)
  colnames(pr) <- cfg_name
  list(idx = which(!tr), pred = pr)
})
tuning <- cbind(configs, summarise_oof(oof)[, -1])
best <- which.max(tuning$OOF_F1)
cat("\n=== 로지스틱 v2 OOF 성능 ===\n"); print(tuning, digits = 4, row.names = FALSE)
cat("선택:", cfg_name[best], "\n")
save_tuning("logit", tuning, res_dir = RES_V2)
fp <- fit_pred(train[x_cols], train$FLAG, test[x_cols], configs$cut[best], configs$form[best])
save_model_result("logit", "Logistic Regression", oof[, best], train$FLAG, fp$prob, test$FLAG, res_dir = RES_V2)
writeLines(cfg_name[best], file.path(RES_V2, "logit_best.txt"))
