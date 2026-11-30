# =====================================================================
# 02_knn.R : k-NN
#  - 입력 : data/processed/train.rds, test.rds, folds.rds + R/00_common.R
#  - 출력 : results/knn_test_result.csv, knn_oof.rds, knn_test_pred.rds,
#           knn_tuning.csv, knn_k_tuning.png, knn_test_roc.png
#  - 실행 : 프로젝트 폴더(data/, R/ 가 있는 곳)에서  Rscript R/02_knn.R
#  - 사용 패키지 : class, pROC, ggplot2 (00_common.R이 불러옴)
# =====================================================================

# ---- 0. 준비 -------------------------------------------------------
source("R/00_common.R", encoding = "UTF-8")   # 공통 함수 (평가·임계값·저장·테마)
need_pkgs("class")                            # knn() 함수

d <- load_data()
train <- d$train; test <- d$test; folds <- d$folds
x_cols <- setdiff(names(train), "FLAG")

# ---- 1. k-NN 사기 확률 함수 ------------------------------------------
# 표준화는 반드시 '학습 데이터'의 평균·표준편차로 계산해서 예측 데이터에 적용
# (검증/테스트 정보가 새지 않게). 확률 = 이웃 중 사기(1) 득표 비율
knn_prob <- function(tr, new, k) {
  mu <- sapply(tr[x_cols], mean)
  s  <- sapply(tr[x_cols], sd); s[s == 0] <- 1       # 분산 0 컬럼 대비
  set.seed(SEED)                                      # 거리 동점 처리 난수 고정
  pred <- knn(train = scale(tr[x_cols],  center = mu, scale = s),
              test  = scale(new[x_cols], center = mu, scale = s),
              cl = tr$FLAG, k = k, prob = TRUE)
  p_win <- attr(pred, "prob")                         # 이긴 클래스의 득표 비율
  ifelse(pred == "1", p_win, 1 - p_win)               # 사기(1)일 확률로 변환
}

# ---- 2. 5-Fold CV로 k 튜닝 (test는 사용하지 않음) ----------------------
#  후보 k: 1~31 홀수 / 선택 기준: OOF에서 임계값을 맞춘 F1이 최대인 k
#  (최종 평가와 같은 방식으로 비교해야 공정함)
k_grid <- seq(1, 31, by = 2)
oof_list <- list()
tuning <- do.call(rbind, lapply(k_grid, function(k) {
  oof <- oof_predict(train, folds, function(tr, va) knn_prob(tr, va, k))
  oof_list[[as.character(k)]] <<- oof
  cbind(k = k, oof_summary(train$FLAG, oof))
}))
cat("\n=== k별 5-Fold OOF 성능 (임계값은 k마다 F1 최대로 선택) ===\n")
print(round(tuning, 4), row.names = FALSE)

best_k <- tuning$k[which.max(tuning$OOF_F1)]
cat("\n선택된 k:", best_k, "\n")
save_tuning("knn", tuning)

# ---- 3. 최종 모델: train 전체로 학습 → test 확률 → 저장 ----------------
test_prob <- knn_prob(train, test, best_k)
save_model_result("knn", "k-NN", oof_list[[as.character(best_k)]],
                  train$FLAG, test_prob, test$FLAG)

# ---- 4. 결과 그래프 -----------------------------------------------
# (1) k별 성능 곡선
long <- rbind(data.frame(k = tuning$k, metric = "F1",        value = tuning$OOF_F1),
              data.frame(k = tuning$k, metric = "Recall",    value = tuning$OOF_Recall),
              data.frame(k = tuning$k, metric = "Precision", value = tuning$OOF_Precision))
g1 <- ggplot(long, aes(k, value, colour = metric)) +
  geom_line(linewidth = 1) + geom_point(size = 2) +
  geom_vline(xintercept = best_k, linetype = "dashed", colour = "grey40") +
  scale_colour_manual(values = c(F1 = "#2F6FD0", Recall = "#D9534F", Precision = "grey50")) +
  labs(title = sprintf("k-NN: k별 5-Fold 성능 (선택 k = %d)", best_k),
       x = "k (이웃 수)", y = "OOF 성능", colour = NULL) +
  theme_team
save_plot(g1, "knn_k_tuning.png")

# (2) test ROC
save_plot(plot_roc(test$FLAG, test_prob, "k-NN"), "knn_test_roc.png", w = 5, h = 5)

cat("\n완료: results/ 폴더를 확인하세요.\n")