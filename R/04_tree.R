# =====================================================================
# 04_tree.R : 의사결정나무
#  - 입력 : data/processed/train.rds, test.rds, folds.rds + R/00_common.R
#  - 출력 : results/tree_test_result.csv, tree_oof.rds, tree_test_pred.rds,
#           tree_tuning.csv, tree_model.rds, tree_cp_tuning.png,
#           tree_importance.png, tree_plot.png, tree_test_roc.png
#  - 실행 : 프로젝트 폴더에서  Rscript R/04_tree.R
#  - 사용 패키지 : rpart, rpart.plot, pROC, ggplot2
#
#  ※ 원본과 달라진 점: 평가한 트리(fit)와 그림 트리를 일치시킴
#     (리프가 너무 많아 그림이 복잡하면 '상위 4단계 축약 트리'라고 그림 제목에 명시)
# =====================================================================

# ---- 0. 준비 -------------------------------------------------------
source("R/00_common.R", encoding = "UTF-8")
need_pkgs(c("rpart", "rpart.plot"))

d <- load_data()
train <- d$train; test <- d$test; folds <- d$folds

# ---- 1. 트리 학습 / 사기 확률 함수 -----------------------------------
fit_tree <- function(tr, cp, maxdepth = 30) {
  rpart(FLAG ~ ., data = tr, method = "class",
        control = rpart.control(cp = cp, minsplit = 20, xval = 0, maxdepth = maxdepth))
}
tree_prob <- function(tr, new, cp) predict(fit_tree(tr, cp), new, type = "prob")[, "1"]

# ---- 2. cp(가지치기 강도) 후보 만들기: 큰 나무의 cp 표에서 분위수로 40개 -------
big <- fit_tree(train, cp = 0)
cps <- sort(unique(c(0, quantile(big$cptable[, "CP"], seq(0, 0.995, length.out = 40)))))

# ---- 3. 5-Fold CV로 cp 튜닝 (test는 사용하지 않음) ---------------------
#  선택 기준: OOF에서 임계값을 맞춘 F1이 최대인 cp (동점이면 더 단순한 트리 = 큰 cp)
oof_list <- list()
tuning <- do.call(rbind, lapply(seq_along(cps), function(i) {
  oof <- oof_predict(train, folds, function(tr, va) tree_prob(tr, va, cps[i]))
  oof_list[[i]] <<- oof
  cbind(cp = cps[i], oof_summary(train$FLAG, oof))
}))
best_i  <- max(which(tuning$OOF_F1 >= max(tuning$OOF_F1) - 1e-12))
best_cp <- cps[best_i]
cat(sprintf("\n최적 cp: %.6f / OOF F1: %.4f\n", best_cp, tuning$OOF_F1[best_i]))
save_tuning("tree", tuning)

# ---- 4. 최종 모델: train 전체로 학습 → test 확률 → 저장 ----------------
fit <- fit_tree(train, best_cp)
n_leaf <- sum(fit$frame$var == "<leaf>")
cat("최종 트리 리프 수:", n_leaf, "\n")
test_prob <- predict(fit, test, type = "prob")[, "1"]
save_model_result("tree", "Decision Tree", oof_list[[best_i]],
                  train$FLAG, test_prob, test$FLAG)
saveRDS(fit, file.path(RES_DIR, "tree_model.rds"))

# ---- 5. 결과 그림 ---------------------------------------------------
# (1) cp 튜닝 곡선
g1 <- ggplot(tuning, aes(cp + 1e-5, OOF_F1)) +      # log축에서 cp=0을 그리려고 아주 작은 값을 더함
  geom_line(colour = team_colors["fraud"], linewidth = 1) + geom_point() +
  geom_vline(xintercept = best_cp + 1e-5, linetype = "dashed", colour = "grey40") +
  scale_x_log10() +
  labs(title = "의사결정나무: cp별 5-Fold OOF F1", x = "cp (log)", y = "OOF F1") +
  theme_team
save_plot(g1, "tree_cp_tuning.png")

# (2) 변수 중요도 Top 10 (평가에 쓴 fit 기준)
imp <- sort(fit$variable.importance, decreasing = TRUE)
if (length(imp) > 0) {
  top <- head(data.frame(variable = names(imp), importance = as.numeric(imp)), 10)
  g2 <- ggplot(top, aes(reorder(variable, importance), importance)) +
    geom_col(fill = team_colors["fraud"]) + coord_flip() +
    labs(title = "변수 중요도 Top 10", x = NULL, y = "importance") + theme_team
  save_plot(g2, "tree_importance.png", w = 7, h = 5)
  cat("\n[변수 중요도 Top 10]\n"); print(top, row.names = FALSE)
}

# (3) 트리 그림: 리프가 12개 이하면 평가에 쓴 트리 그대로, 많으면 상위 4단계 축약본
if (n_leaf <= 12) {
  plot_fit  <- fit
  plot_note <- "의사결정나무 (평가에 쓴 트리 전체)"
} else {
  plot_fit  <- fit_tree(train, best_cp, maxdepth = 4)
  plot_note <- "의사결정나무 (상위 4단계만 표시한 축약 트리 · 성능 평가는 전체 트리)"
}
png(file.path(RES_DIR, "tree_plot.png"), width = 2200, height = 1000, res = 130, family = kfont)
rpart.plot(plot_fit, type = 4, extra = 104, box.palette = "BuOr", tweak = 1.1, main = plot_note)
dev.off()

# (4) test ROC
save_plot(plot_roc(test$FLAG, test_prob, "의사결정나무"), "tree_test_roc.png", w = 5, h = 5)

cat("\n완료: results/ 폴더를 확인하세요.\n")