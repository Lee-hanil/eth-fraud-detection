# =====================================================================
# R/v2/03_nb_v2.R : 나이브 베이즈 성능 개선 (v2)
#  - v1: 변수별 정규분포, 상관 0.9 이상 변수 제거 여부 비교
#  - v2: 분포 가정(정규 / 커널 밀도) × 변수 처리(전체 / 상관 필터 0.7·0.8·0.9 / PCA 상위 q개)
#        · 커널 밀도: 로그 변환 뒤에도 0에 몰린 분포를 정규분포보다 잘 따라감
#        · PCA: 서로 상관 없는 축으로 바꿔 '변수끼리 독립' 가정을 덜 어긴다
#        · 밀도 바닥값: e1071처럼 아주 작은 밀도를 0.001로 막는 경우(v1과 같은 방식)도 비교
#  - 출력: results/v2/nb_*
# =====================================================================
source("R/v2/00_v2_common.R", encoding = "UTF-8")
need_pkgs("caret")

class_density <- function(x_cls, x_new, kernel, lo, hi) {
  if (!kernel) {
    s <- max(sd(x_cls), 1e-3)
    return(dnorm(x_new, mean(x_cls), s))
  }
  if (sd(x_cls) == 0) return(ifelse(abs(x_new - x_cls[1]) < 1e-9, 1, 1e-6))
  de <- density(x_cls, bw = "nrd0", n = 512, from = lo, to = hi)
  approx(de$x, de$y, x_new, yleft = 1e-12, yright = 1e-12)$y
}

nb_predict <- function(Xtr, ytr, Xnew, kernel, floor) {
  prior1 <- mean(ytr == 1)
  l1 <- rep(log(prior1), nrow(Xnew)); l0 <- rep(log(1 - prior1), nrow(Xnew))
  for (j in seq_len(ncol(Xtr))) {
    r  <- range(c(Xtr[, j], Xnew[, j])); pad <- diff(r) * 0.1 + 1e-6
    d1 <- class_density(Xtr[ytr == 1, j], Xnew[, j], kernel, r[1] - pad, r[2] + pad)
    d0 <- class_density(Xtr[ytr == 0, j], Xnew[, j], kernel, r[1] - pad, r[2] + pad)
    l1 <- l1 + log(pmax(d1, floor)); l0 <- l0 + log(pmax(d0, floor))
  }
  m <- pmax(l1, l0)
  exp(l1 - m) / (exp(l1 - m) + exp(l0 - m))
}

transform_fit <- function(Xtr, how) {
  p <- std_fit(Xtr)
  if (how == "all") return(list(p = p, cols = colnames(Xtr)))
  if (grepl("^corr", how)) {
    cut <- as.numeric(sub("corr", "", how))
    X <- Xtr[, apply(Xtr, 2, sd) > 0, drop = FALSE]
    drop <- caret::findCorrelation(cor(X), cutoff = cut, names = TRUE)
    return(list(p = p, cols = setdiff(colnames(X), drop)))
  }
  q <- as.integer(sub("pca", "", how))
  pc <- prcomp(std_apply(Xtr, p), center = FALSE, scale. = FALSE)
  list(p = p, rot = pc$rotation[, 1:q, drop = FALSE])
}
transform_apply <- function(X, t) {
  Z <- std_apply(X, t$p)
  if (!is.null(t$rot)) return(Z %*% t$rot)
  Z[, t$cols, drop = FALSE]
}

configs <- expand.grid(kernel = c(FALSE, TRUE), floor = c(1e-12, 1e-3),
                       how = c("all", "corr0.9", "corr0.8", "corr0.7", "pca5", "pca10", "pca15", "pca20", "pca25", "pca30"),
                       stringsAsFactors = FALSE)
cfg_name <- with(configs, sprintf("%s_%s_floor%g", ifelse(kernel, "kernel", "gauss"), how, floor))

predict_all <- function(tr_X, tr_y, new_X) {
  sapply(seq_len(nrow(configs)), function(i) {
    t <- transform_fit(as.matrix(tr_X), configs$how[i])
    nb_predict(transform_apply(tr_X, t), tr_y, transform_apply(new_X, t), configs$kernel[i], configs$floor[i])
  })
}
ytr_all <- as.integer(train$FLAG == "1")
oof <- oof_multi(function(f) {
  tr <- folds != f
  pr <- predict_all(train[tr, x_cols], ytr_all[tr], train[!tr, x_cols]); colnames(pr) <- cfg_name
  list(idx = which(!tr), pred = pr)
})
tuning <- cbind(configs, summarise_oof(oof)[, -1])
best <- which.max(tuning$OOF_F1)
cat("\n=== 나이브 베이즈 v2 OOF 성능 ===\n")
print(tuning[order(-tuning$OOF_F1), ], digits = 4, row.names = FALSE)
cat("선택:", cfg_name[best], "\n")
save_tuning("nb", tuning, res_dir = RES_V2)
test_all <- predict_all(train[x_cols], ytr_all, test[x_cols])
save_model_result("nb", "Naive Bayes", oof[, best], train$FLAG, test_all[, best], test$FLAG, res_dir = RES_V2)
writeLines(cfg_name[best], file.path(RES_V2, "nb_best.txt"))
