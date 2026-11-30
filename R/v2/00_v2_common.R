# =====================================================================
# R/v2/00_v2_common.R : 성능 개선(v2) 공통 설정
#  - 기존 R/00_common.R 함수(평가·임계값·저장)를 그대로 쓰고, 저장 폴더만 results/v2로 바꾼다
#  - 기존 results/ 파일은 건드리지 않는다
#  - 튜닝 규칙은 v1과 같다: 설정 선택 = train 5-fold OOF F1 최대, 임계값 = OOF F1 최대, test는 마지막 1회
# =====================================================================
source("R/00_common.R", encoding = "UTF-8")
RES_V2 <- "results/v2"
dir.create(RES_V2, showWarnings = FALSE, recursive = TRUE)
suppressMessages(library(parallel))
N_CORES <- max(1, min(5, detectCores() - 1))

d <- load_data()
train <- d$train; test <- d$test; folds <- d$folds
x_cols <- setdiff(names(train), "FLAG")

# fold별 계산을 병렬로: fold_fun(f) → list(idx = 검증 행 번호, pred = 설정별 확률 행렬(열 = 설정))
# 한 번의 학습으로 여러 설정(k, cp 등)을 같이 예측해 시간을 줄인다
oof_multi <- function(fold_fun) {
  fs  <- sort(unique(folds))
  out <- mclapply(fs, fold_fun, mc.cores = N_CORES, mc.preschedule = FALSE)
  bad <- vapply(out, inherits, logical(1), "try-error")
  if (any(bad)) stop("fold 계산 실패: ", as.character(out[[which(bad)[1]]]))
  cfg <- colnames(out[[1]]$pred)
  oof <- matrix(NA_real_, nrow(train), length(cfg), dimnames = list(NULL, cfg))
  for (o in out) oof[o$idx, ] <- o$pred[, cfg, drop = FALSE]
  stopifnot(!anyNA(oof))
  oof
}

# 설정별 OOF 확률 행렬 → 설정별 성능 표 (OOF F1 기준 정렬 전 원래 순서)
summarise_oof <- function(oof_mat) {
  do.call(rbind, lapply(colnames(oof_mat), function(cf)
    cbind(config = cf, oof_summary(train$FLAG, oof_mat[, cf]))))
}

std_fit <- function(X) { mu <- colMeans(X); s <- apply(X, 2, sd); s[s == 0] <- 1; list(mu = mu, s = s) }
std_apply <- function(X, p) sweep(sweep(as.matrix(X), 2, p$mu, "-"), 2, p$s, "/")
