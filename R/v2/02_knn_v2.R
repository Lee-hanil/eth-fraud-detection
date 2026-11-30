# =====================================================================
# R/v2/02_knn_v2.R : k-NN 성능 개선 (v2)
#  - v1: 표준화 + 유클리드 거리 + 단순 다수결, k ∈ 1~31 홀수
#  - v2: 거리(L2 / L1) × 투표 방식(단순 / 거리 역수 / 순위 가중) × k ∈ 1~51
#        가중 투표는 확률이 촘촘해져 임계값을 더 잘 맞출 수 있다
#  - 출력: results/v2/knn_test_result.csv, knn_oof.rds, knn_test_pred.rds, knn_tuning.csv
# =====================================================================
source("R/v2/00_v2_common.R", encoding = "UTF-8")
K_GRID <- c(1, 3, 5, 7, 9, 11, 13, 15, 19, 25, 31, 41, 51)
KMAX <- max(K_GRID)
ytr_all <- as.integer(train$FLAG == "1")

neighbors <- function(Xtr, Xnew, metric) {
  if (metric == "L2") {
    D <- outer(rowSums(Xnew^2), rowSums(Xtr^2), "+") - 2 * tcrossprod(Xnew, Xtr)
    D[D < 0] <- 0; D <- sqrt(D)
  } else {
    D <- matrix(0, nrow(Xnew), nrow(Xtr))
    for (j in seq_len(ncol(Xtr))) D <- D + abs(outer(Xnew[, j], Xtr[, j], "-"))
  }
  idx  <- t(apply(D, 1, function(r) order(r)[1:KMAX]))
  dist <- matrix(D[cbind(rep(seq_len(nrow(D)), KMAX), as.vector(idx))], nrow(D))
  list(idx = idx, dist = dist)
}

vote <- function(nb, y, k, kernel) {
  lab <- matrix(y[nb$idx[, 1:k, drop = FALSE]], ncol = k)
  w <- switch(kernel,
    uniform = matrix(1, nrow(lab), k),
    inverse = 1 / (nb$dist[, 1:k, drop = FALSE] + 1e-6),
    rank    = matrix(rep(k:1, each = nrow(lab)), nrow(lab)))
  rowSums(w * lab) / rowSums(w)
}

configs <- expand.grid(k = K_GRID, kernel = c("uniform", "inverse", "rank"),
                       metric = c("L2", "L1"), stringsAsFactors = FALSE)
configs <- configs[!(configs$k == 1 & configs$kernel != "uniform"), ]
cfg_name <- with(configs, sprintf("%s_%s_k%d", metric, kernel, k))

predict_all <- function(tr_X, tr_y, new_X) {
  p  <- std_fit(tr_X)
  A  <- std_apply(tr_X, p); B <- std_apply(new_X, p)
  nbs <- list(L2 = neighbors(A, B, "L2"), L1 = neighbors(A, B, "L1"))
  sapply(seq_len(nrow(configs)), function(i)
    vote(nbs[[configs$metric[i]]], tr_y, configs$k[i], configs$kernel[i]))
}

oof <- oof_multi(function(f) {
  tr <- folds != f
  pr <- predict_all(train[tr, x_cols], ytr_all[tr], train[!tr, x_cols])
  colnames(pr) <- cfg_name
  list(idx = which(!tr), pred = pr)
})
tuning <- cbind(configs, summarise_oof(oof)[, -1])
best <- which.max(tuning$OOF_F1)
cat("\n=== k-NN v2 OOF 상위 10개 설정 ===\n")
print(head(tuning[order(-tuning$OOF_F1), ], 10), digits = 4, row.names = FALSE)
cat("선택:", cfg_name[best], "\n")
save_tuning("knn", tuning, res_dir = RES_V2)

test_all <- predict_all(train[x_cols], ytr_all, test[x_cols])
save_model_result("knn", "k-NN", oof[, best], train$FLAG, test_all[, best], test$FLAG, res_dir = RES_V2)
writeLines(cfg_name[best], file.path(RES_V2, "knn_best.txt"))
