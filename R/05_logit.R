# =====================================================================
# 05_logit.R : 로지스틱 회귀
#  - 입력 : data/processed/train.rds, test.rds, folds.rds + R/00_common.R
#  - 출력 : results/ 폴더
#      logit_test_result.csv / logit_oof.rds / logit_test_pred.rds : 비교표·앙상블용 (공통 형식)
#      logit_tuning.csv   : 설정별(가중치 없음 / 클래스 가중치) 5-fold OOF 성능
#      logit_coef.csv     : 계수 / 오즈비 / 95% 신뢰구간 / p값 (해석용, 가중치 없는 모델 기준)
#      logit_model.rds    : 최종 모델 + 전처리 정보 + 임계값 (시연용 → R/01c_preprocess_new.R의 score_wallet)
#      logit_w_*          : [추가 실험] 클래스 가중치 모델의 같은 형식 결과 (본표에는 쓰지 않음)
#      logit_test_roc.png, logit_coef.png : 결과 그래프
#  - 사용 패키지 : pROC, caret(findCorrelation만), ggplot2
#
#  ※ 원본과 달라진 점
#   1) 본표는 '가중치 없는 모델 + OOF F1 임계값'. 가중치 모델은 추가 실험으로 분리
#   2) 계수·p값 해석은 가중치 없는 모델 기준 (가중치를 주면 p값이 부정확해짐)
#   3) suppressWarnings 제거 → 완전분리·수렴 경고를 세어서 마지막에 출력
# =====================================================================

# ---- 0. 준비 -------------------------------------------------------
source("R/00_common.R", encoding = "UTF-8")
need_pkgs("caret")

d <- load_data()
train <- d$train; test <- d$test; folds <- d$folds

# ---- 1. train 기준 전처리 함수 (fold 안에서도 학습 부분으로만 계산) -----
#  (1) 상관 0.9 이상인 변수 중 하나 제거: 다중공선성 때문에 계수가 NA가 되거나
#      부호가 뒤집히는 것을 막음 (계수 해석을 위해 필요)
#  (2) 표준화: 계수 크기를 서로 비교할 수 있게 (오즈비 = 1 표준편차 증가당)
fit_prep <- function(dat, cutoff = 0.9) {
  X <- dat[, setdiff(names(dat), "FLAG"), drop = FALSE]
  X <- X[, sapply(X, function(v) sd(v) > 0), drop = FALSE]      # 분산 0 제거
  drop <- caret::findCorrelation(cor(X), cutoff = cutoff, names = TRUE)
  keep <- setdiff(names(X), drop)
  list(keep = keep, mu = sapply(X[keep], mean), s = sapply(X[keep], sd))
}
apply_prep <- function(dat, p) {
  X <- as.data.frame(scale(dat[, p$keep, drop = FALSE], center = p$mu, scale = p$s))
  X$FLAG <- dat$FLAG
  X
}

# 클래스 가중치: 사기:정상 = 1:1 효과 (추가 실험용, train에만 적용)
class_w <- function(y) ifelse(y == "1", 0.5 / mean(y == "1"), 0.5 / mean(y == "0"))

# ---- 2. 로지스틱 학습 (경고를 숨기지 않고 기록) -------------------------
warn_log <- character(0)
fit_logit <- function(dat, weighted = FALSE) {
  withCallingHandlers({
    if (weighted) {
      # 가중치가 소수라 binomial은 경고를 내므로 quasibinomial 사용 (계수·예측은 동일)
      glm(FLAG ~ ., data = dat, family = quasibinomial, weights = class_w(dat$FLAG))
    } else {
      glm(FLAG ~ ., data = dat, family = binomial)
    }
  }, warning = function(w) {
    warn_log <<- c(warn_log, conditionMessage(w))
    invokeRestart("muffleWarning")
  })
}
logit_prob <- function(tr, new, weighted = FALSE) {
  p <- fit_prep(tr)
  m <- fit_logit(apply_prep(tr, p), weighted)
  predict(m, apply_prep(new, p), type = "response")
}

# ---- 3. 5-Fold CV로 설정 비교 (test는 아직 사용하지 않음) ---------------
#  본표 = 가중치 없음(none) / 추가 실험 = 클래스 가중치(weighted)
settings <- c(none = FALSE, weighted = TRUE)
oof_list <- lapply(settings, function(w)
  oof_predict(train, folds, function(tr, va) logit_prob(tr, va, w)))
tuning <- do.call(rbind, lapply(names(settings), function(s)
  cbind(setting = s, oof_summary(train$FLAG, oof_list[[s]]))))
cat("\n=== 설정별 5-Fold OOF 성능 (임계값은 설정마다 F1 최대로 선택) ===\n")
print(tuning, digits = 4, row.names = FALSE)
save_tuning("logit", tuning)

# ---- 4. 최종 모델 (본표): 가중치 없음, train 전체로 학습 ---------------
prep    <- fit_prep(train)
train_s <- apply_prep(train, prep)
test_s  <- apply_prep(test, prep)
cat("\n상관 0.9 이상으로 제거된 변수:",
    paste(setdiff(setdiff(names(train), "FLAG"), prep$keep), collapse = ", "), "\n")
cat("최종 사용 변수 수:", length(prep$keep), "\n")

final     <- fit_logit(train_s, weighted = FALSE)
test_prob <- as.numeric(predict(final, test_s, type = "response"))

# 임계값 선택 + test 평가(딱 1번) + 파일 저장
res <- save_model_result("logit", "Logistic Regression", oof_list$none,
                         train$FLAG, test_prob, test$FLAG)
thr <- res$Threshold[res$Rule == "oof_f1"]

# 시연용: 모델 + 전처리 정보 + 임계값 (score_wallet이 읽음)
saveRDS(list(model = final, prep = prep, threshold = thr),
        file.path(RES_DIR, "logit_model.rds"))

# ---- 5. [추가 실험] 클래스 가중치 모델 — 본표에는 쓰지 않음 --------------
final_w <- fit_logit(train_s, weighted = TRUE)
test_prob_w <- as.numeric(predict(final_w, test_s, type = "response"))
cat("\n--- [추가 실험] 클래스 가중치 모델 ---\n")
save_model_result("logit_w", "Logistic Regression (weighted)", oof_list$weighted,
                  train$FLAG, test_prob_w, test$FLAG)

# ---- 6. 경고 점검 (완전분리·수렴 문제가 있으면 계수 해석이 불안정) ---------
n_sep  <- sum(grepl("fitted probabilities numerically 0 or 1", warn_log))
n_conv <- sum(grepl("did not converge", warn_log))
cat(sprintf("\n[경고 점검] 완전분리 경고 %d회 / 수렴 실패 경고 %d회 (CV·최종 학습 전체 포함)\n",
            n_sep, n_conv))
if (n_sep + n_conv > 0)
  cat("→ 0이 아니면 계수·오즈비가 불안정할 수 있음: 해석 때 극단적으로 큰 계수는 조심해서 인용\n")

# ---- 7. 계수 해석 (어떤 특성이 사기와 관련 있는지) ------------------------
# 가중치 없는 최종 모델 기준 → p값과 신뢰구간이 유효함
co <- summary(final)$coefficients
ci <- suppressMessages(confint.default(final))
coef_tab <- data.frame(
  variable   = rownames(co),
  coef       = co[, "Estimate"],
  odds_ratio = exp(co[, "Estimate"]),              # 1 표준편차 증가 시 사기 오즈가 몇 배
  or_low     = exp(ci[, 1]), or_high = exp(ci[, 2]),
  p_value    = co[, "Pr(>|z|)"]
)
coef_tab <- coef_tab[coef_tab$variable != "(Intercept)", ]
coef_tab <- coef_tab[order(-abs(coef_tab$coef)), ]
write.csv(coef_tab, file.path(RES_DIR, "logit_coef.csv"), row.names = FALSE)
cat("\n[계수 상위 10개] (표준화 기준, 양수 = 사기 쪽)\n")
print(head(coef_tab, 10), row.names = FALSE, digits = 3)

# ---- 8. 결과 그래프 ---------------------------------------------------
# (1) ROC 곡선
save_plot(plot_roc(test$FLAG, test_prob, "로지스틱 회귀"), "logit_test_roc.png", w = 5, h = 5)

# (2) 계수 상위 10개 (유의한 것만; 유의한 변수가 없으면 전체에서)
sig <- subset(coef_tab, p_value < 0.05)
top <- head(if (nrow(sig) > 0) sig else coef_tab, 10)
top$direction <- ifelse(top$coef > 0, "사기 위험 증가", "사기 위험 감소")
g2 <- ggplot(top, aes(reorder(variable, coef), coef, fill = direction)) +
  geom_col() + coord_flip() +
  scale_fill_manual(values = c("사기 위험 증가" = unname(team_colors["fraud"]),
                               "사기 위험 감소" = "grey60")) +
  labs(title = "사기와 관련된 주요 변수 (표준화 계수)", x = NULL, y = "계수", fill = NULL) +
  theme_team
save_plot(g2, "logit_coef.png", w = 7, h = 5)

cat("\n완료: results/ 폴더를 확인하세요.\n")
