# =====================================================================
# 06_compare.R : 4개 모델 최종 비교 (표 + 그래프)
#  - 입력 : results/{knn,nb,tree,logit}_test_result.csv, *_test_pred.rds (02~05를 먼저 실행)
#  - 출력 : results/compare_main.csv        최종 비교표 (본표: 임계값 = OOF F1 최대)
#           results/compare_thr0.5.csv      보조표 (임계값 0.5 고정)
#           results/compare_excl_dup.csv    보조표 (train과 똑같은 test 행을 뺀 지표, 중복이 있을 때만)
#           results/compare_metrics.png     5개 지표 비교 막대그래프
#           results/compare_roc.png         4개 모델 ROC 겹쳐 그리기
#  - 실행 : 프로젝트 폴더에서  Rscript R/06_compare.R
# =====================================================================

# ---- 0. 준비 -------------------------------------------------------
source("R/00_common.R", encoding = "UTF-8")
d <- load_data()
train <- d$train; test <- d$test

ids <- c(knn = "k-NN", nb = "Naive Bayes", tree = "Decision Tree", logit = "Logistic Regression")
metric_cols <- c("Accuracy", "Precision", "Recall", "F1", "AUC")
model_cols  <- setNames(c("#2F6FD0", "#D9534F", "#2CA25F", "#8E6BBF"), ids)   # 모델별 색 (그림 2개에서 공통)

# 02~05 결과가 모두 있는지 확인
need <- c(paste0(names(ids), "_test_result.csv"), paste0(names(ids), "_test_pred.rds"))
miss <- need[!file.exists(file.path(RES_DIR, need))]
if (length(miss) > 0) stop("results/에 없는 파일: ", paste(miss, collapse = ", "),
                           "\n→ 02~05 스크립트를 먼저 실행하세요.")

# ---- 1. 결과 모으기 + 같은 test인지 확인 ---------------------------------
res_list  <- lapply(names(ids), function(i)
  read.csv(file.path(RES_DIR, paste0(i, "_test_result.csv")), check.names = FALSE))
pred_list <- lapply(names(ids), function(i) readRDS(file.path(RES_DIR, paste0(i, "_test_pred.rds"))))
names(res_list) <- names(pred_list) <- names(ids)

# 4개 모델이 같은 test(같은 행, 같은 순서)로 평가됐는지 확인 → 공정 비교의 전제
for (i in names(ids)) {
  stopifnot(identical(pred_list[[i]]$FLAG, test$FLAG))
  res_list[[i]]$Model <- ids[[i]]
}
res <- do.call(rbind, res_list)
res$Model <- factor(res$Model, levels = ids)

cat(sprintf("\n기준선 정확도(전부 정상으로 찍기): %.1f%%  ← Accuracy는 이 값과 비교해서 해석\n",
            100 * mean(test$FLAG == "0")))

# ---- 2. 비교표 ---------------------------------------------------------
tab_cols <- c("Model", "Threshold", metric_cols, "TP", "FP", "FN", "TN")
main <- res[res$Rule == "oof_f1", tab_cols]
aux  <- res[res$Rule == "0.5",    tab_cols]
fmt  <- function(x) { x[metric_cols] <- round(x[metric_cols], 4); x }

cat("\n===== 최종 비교표 (본표: 임계값 = OOF F1 최대) =====\n")
print(fmt(main), row.names = FALSE)
cat("\n===== 보조표 (임계값 0.5 고정) =====\n")
print(fmt(aux), row.names = FALSE)
write.csv(fmt(main), file.path(RES_DIR, "compare_main.csv"),    row.names = FALSE)
write.csv(fmt(aux),  file.path(RES_DIR, "compare_thr0.5.csv"), row.names = FALSE)

# ---- 3. 보조표: train과 똑같은 test 행을 뺀 지표 --------------------------
#  변수가 전부 같은 행이 train/test에 걸쳐 있으면 k-NN·트리가 외워서 맞히므로 점수가 부풀 수 있음
#  (01_preprocess.R에서 DEDUP_FEATURES = TRUE로 처리했다면 겹치는 행이 없어서 이 표는 만들어지지 않음)
feat   <- setdiff(names(train), "FLAG")
key    <- function(x) do.call(paste, c(x[feat], sep = "|"))
dup_te <- key(test) %in% key(train)
if (sum(dup_te) == 0) {
  cat("\n[중복 점검] test 중 train과 똑같은 행 0개 → 중복 제외 표는 만들지 않음\n")
} else {
  excl <- do.call(rbind, lapply(names(ids), function(i) {
    thr <- res_list[[i]]$Threshold[res_list[[i]]$Rule == "oof_f1"]
    p   <- pred_list[[i]]
    cbind(Model = ids[[i]], N_test = sum(!dup_te), N_fraud = sum(p$FLAG[!dup_te] == "1"),
          calc_metrics(p$FLAG[!dup_te], p$prob[!dup_te], thr))
  }))
  excl[, metric_cols] <- round(excl[, metric_cols], 4)
  cat(sprintf("\n===== 보조표: train과 똑같은 test %d행을 뺀 지표 (임계값은 본표와 동일) =====\n", sum(dup_te)))
  print(excl[, c("Model", "N_test", "N_fraud", "Threshold", metric_cols)], row.names = FALSE)
  write.csv(excl, file.path(RES_DIR, "compare_excl_dup.csv"), row.names = FALSE)
}

# ---- 4. 그래프 1: 5개 지표 비교 막대그래프 ---------------------------------
long <- do.call(rbind, lapply(metric_cols, function(m)
  data.frame(Model = main$Model, metric = m, value = main[[m]])))
long$metric <- factor(long$metric, levels = metric_cols)
g1 <- ggplot(long, aes(metric, value, fill = Model)) +
  geom_col(position = position_dodge(width = 0.8), width = 0.75) +
  geom_text(aes(label = sprintf("%.2f", value)), position = position_dodge(width = 0.8),
            vjust = -0.4, size = 3) +
  scale_fill_manual(values = model_cols) +
  scale_y_continuous(limits = c(0, 1.08), expand = c(0, 0)) +
  labs(title = "모델별 test 성능 비교", subtitle = "임계값은 OOF F1 최대 기준",
       x = NULL, y = NULL, fill = NULL) +
  theme_team
save_plot(g1, "compare_metrics.png", w = 9, h = 5)

# ---- 5. 그래프 2: ROC 겹쳐 그리기 -----------------------------------------
roc_df <- do.call(rbind, lapply(names(ids), function(i) {
  p <- pred_list[[i]]
  r <- pROC::roc(p$FLAG, p$prob, levels = c("0", "1"), direction = "<", quiet = TRUE)
  data.frame(Model = sprintf("%s (AUC = %.3f)", ids[[i]], as.numeric(pROC::auc(r))),
             FPR = 1 - r$specificities, TPR = r$sensitivities)
}))
roc_df$Model <- factor(roc_df$Model, levels = unique(roc_df$Model))
g2 <- ggplot(roc_df, aes(FPR, TPR, colour = Model)) +
  geom_abline(linetype = "dashed", colour = "grey60") +
  geom_path(linewidth = 1) +
  scale_colour_manual(values = unname(model_cols)) +
  coord_equal() +
  labs(title = "ROC 곡선 비교 (test)", x = "위양성률 (1 - 특이도)", y = "재현율 (민감도)", colour = NULL) +
  theme_team + theme(legend.position = "bottom") + guides(colour = guide_legend(nrow = 2))
save_plot(g2, "compare_roc.png", w = 6.5, h = 6.5)

cat("\n완료: results/compare_*.csv, compare_metrics.png, compare_roc.png\n")
