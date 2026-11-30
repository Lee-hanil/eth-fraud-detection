# =====================================================================
# 00_common.R : 공통 함수
#  - 모든 모델 스크립트(02~05)가 맨 위에서 이 파일을 불러서 쓴다.
#    → 평가지표·임계값 선택·결과 저장 방식이 4개 모델에서 완전히 같아짐
#  - 평가 규칙 요약: README.md
#
# [사용법] 모델 스크립트 맨 위에 (프로젝트 폴더에서 실행):
#   source("R/00_common.R", encoding = "UTF-8")
#   d <- load_data();  train <- d$train;  test <- d$test;  folds <- d$folds
#
# [모델 스크립트 뼈대]
#   # (1) 튜닝은 folds로만 → 최적 설정(k, cp 등) 결정
#   # (2) 그 설정으로 OOF 확률 만들기 (fit_predict는 모델마다 직접 작성)
#   oof <- oof_predict(train, folds, function(tr, va) {
#     ... tr로 학습 → va의 '사기(1) 확률' 벡터를 return ...
#   })
#   # (3) train 전체로 최종 학습 → test 사기 확률
#   test_prob <- ...
#   # (4) 저장 (임계값 선택 + test 평가 + 파일 저장을 한 번에)
#   save_model_result("knn", "k-NN", oof, train$FLAG, test_prob, test$FLAG)
#
# 출력 파일 (results/ 폴더):
#   {id}_test_result.csv  / {id}_oof.rds / {id}_test_pred.rds / {id}_tuning.csv
# =====================================================================

# ---- 0. 공통 설정 ----------------------------------------------------
SEED     <- 42                                   # 공통 시드
THR_GRID <- round(seq(0.05, 0.95, by = 0.05), 2) # 임계값 후보 (모든 모델 동일)
RES_DIR  <- "results"                            # 결과는 이 폴더 하나만 사용
dir.create(RES_DIR, showWarnings = FALSE, recursive = TRUE)

# 패키지: 없을 때만 설치하고 불러오기
need_pkgs <- function(pkgs) {
  for (p in pkgs) {
    if (!requireNamespace(p, quietly = TRUE)) install.packages(p)
    library(p, character.only = TRUE)
  }
}
need_pkgs(c("pROC", "ggplot2"))

# ---- 1. 데이터 불러오기 + 검증 ---------------------------------------
# train/test/folds를 읽고, 형식이 맞는지 검사한 뒤 시드를 고정한다.
load_data <- function(dir = "data/processed") {
  train <- readRDS(file.path(dir, "train.rds"))
  test  <- readRDS(file.path(dir, "test.rds"))
  folds <- readRDS(file.path(dir, "folds.rds"))

  # FLAG는 factor(0/1), 양성 클래스는 "1"
  train$FLAG <- factor(train$FLAG, levels = c("0", "1"))
  test$FLAG  <- factor(test$FLAG,  levels = c("0", "1"))

  # folds는 train 행 순서와 1:1 대응하는 정수 벡터(1~5)여야 함
  if (is.list(folds)) stop("folds.rds는 정수 벡터여야 합니다 (배포본을 다시 받으세요).")
  folds <- as.integer(folds)

  stopifnot(length(folds) == nrow(train),
            all(folds %in% 1:5),
            identical(names(train), names(test)),
            !anyNA(train), !anyNA(test))

  set.seed(SEED)
  cat(sprintf("train %d행 / test %d행 / 변수 %d개\n",
              nrow(train), nrow(test), ncol(train) - 1))
  cat(sprintf("사기 비율 train %.1f%% / test %.1f%%  (전부 정상으로 찍는 기준선 정확도 %.1f%%)\n",
              100 * mean(train$FLAG == "1"), 100 * mean(test$FLAG == "1"),
              100 * mean(test$FLAG == "0")))
  list(train = train, test = test, folds = folds)
}

# ---- 2. 평가지표 (양성 = "1") ----------------------------------------
# 반환: 1행짜리 data.frame (Threshold, Accuracy, Precision, Recall, F1, AUC, TP, FP, FN, TN)
# AUC는 확률만으로 계산하므로 임계값과 무관
calc_metrics <- function(y, prob, thr = 0.5) {
  y    <- factor(y, levels = c("0", "1"))
  pred <- ifelse(prob >= thr, "1", "0")
  TP <- sum(pred == "1" & y == "1"); FP <- sum(pred == "1" & y == "0")
  FN <- sum(pred == "0" & y == "1"); TN <- sum(pred == "0" & y == "0")
  precision <- if (TP + FP == 0) 0 else TP / (TP + FP)
  recall    <- if (TP + FN == 0) 0 else TP / (TP + FN)
  f1        <- if (precision + recall == 0) 0 else 2 * precision * recall / (precision + recall)
  auc_val   <- as.numeric(pROC::auc(pROC::roc(y, prob, levels = c("0", "1"),
                                              direction = "<", quiet = TRUE)))
  data.frame(Threshold = thr, Accuracy = (TP + TN) / length(y),
             Precision = precision, Recall = recall, F1 = f1, AUC = auc_val,
             TP = TP, FP = FP, FN = FN, TN = TN)
}

# 혼동행렬: 행 = 실제, 열 = 예측
confusion <- function(y, prob, thr = 0.5) {
  table(실제 = factor(y, levels = c("0", "1")),
        예측 = factor(ifelse(prob >= thr, "1", "0"), levels = c("0", "1")))
}

# ---- 3. 임계값 선택 (OOF F1 최대) ------------------------------------
# train의 OOF 확률만 사용 (test는 절대 사용하지 않음)
pick_threshold <- function(y, oof, grid = THR_GRID) {
  y <- factor(y, levels = c("0", "1"))
  f1s <- sapply(grid, function(t) {
    p1 <- oof >= t
    tp <- sum(p1 & y == "1"); fp <- sum(p1 & y == "0"); fn <- sum(!p1 & y == "1")
    if (tp == 0) 0 else 2 * tp / (2 * tp + fp + fn)
  })
  list(threshold = grid[which.max(f1s)],
       table = data.frame(Threshold = grid, OOF_F1 = f1s))
}

# 튜닝용 요약: 한 설정(k, cp 등)의 OOF 확률 → 임계값을 맞췄을 때의 성능 1행
# 설정 비교 기준 = OOF_F1 (최종 평가 방식과 똑같이 '임계값 튜닝 후 F1'으로 비교)
oof_summary <- function(y, oof) {
  pk <- pick_threshold(y, oof)
  m  <- calc_metrics(y, oof, pk$threshold)
  data.frame(Threshold = pk$threshold, OOF_F1 = m$F1, OOF_Precision = m$Precision,
             OOF_Recall = m$Recall, OOF_AUC = m$AUC)
}

# ---- 4. OOF(fold 밖) 확률 만들기 ---------------------------------------
# fit_predict(tr, va): tr로 학습해서 va의 '사기(1) 확률'(0~1 숫자 벡터)을 return하는 함수
# 반환: train 행 순서와 같은 길이의 확률 벡터
# ※ 모델에 난수가 들어가면(k-NN 동점 등) fit_predict 안에서 set.seed(SEED)를 부를 것
oof_predict <- function(train, folds, fit_predict) {
  oof <- rep(NA_real_, nrow(train))
  for (f in sort(unique(folds))) {
    tr <- train[folds != f, , drop = FALSE]
    va <- train[folds == f, , drop = FALSE]
    p  <- as.numeric(fit_predict(tr, va))
    stopifnot(length(p) == nrow(va))
    oof[folds == f] <- p
  }
  stopifnot(!anyNA(oof))
  oof
}

# ---- 5. 결과 저장 (임계값 선택 + test 평가 + 파일 4종) -----------------
#  id         : "knn" / "nb" / "tree" / "logit"
#  model_name : 비교표에 표시할 이름 (예: "k-NN")
#  oof        : train OOF 사기 확률 (oof_predict 결과)
#  train_y    : train$FLAG
#  test_prob  : test 사기 확률 (train 전체로 학습한 최종 모델)
#  test_y     : test$FLAG
# test는 여기서 처음이자 마지막으로 평가에 쓰인다 (임계값은 oof로만 결정).
save_model_result <- function(id, model_name, oof, train_y, test_prob, test_y,
                              res_dir = RES_DIR) {
  stopifnot(length(oof) == length(train_y), length(test_prob) == length(test_y),
            !anyNA(oof), !anyNA(test_prob),
            all(oof >= 0 & oof <= 1), all(test_prob >= 0 & test_prob <= 1))
  dir.create(res_dir, showWarnings = FALSE, recursive = TRUE)

  pk  <- pick_threshold(train_y, oof)
  out <- rbind(cbind(Model = model_name, Rule = "0.5",
                     calc_metrics(test_y, test_prob, 0.5)),
               cbind(Model = model_name, Rule = "oof_f1",
                     calc_metrics(test_y, test_prob, pk$threshold)))

  write.csv(out, file.path(res_dir, paste0(id, "_test_result.csv")), row.names = FALSE)
  saveRDS(as.numeric(oof), file.path(res_dir, paste0(id, "_oof.rds")))
  saveRDS(data.frame(FLAG = factor(test_y, levels = c("0", "1")),
                     prob = as.numeric(test_prob)),
          file.path(res_dir, paste0(id, "_test_pred.rds")))

  cat(sprintf("\n===== [%s] TEST 결과 (임계값은 OOF F1 최대: %.2f) =====\n",
              model_name, pk$threshold))
  cat("혼동행렬 (행=실제, 열=예측), 임계값", pk$threshold, "\n")
  print(confusion(test_y, test_prob, pk$threshold))
  print(cbind(out[, 1:2], round(out[, -(1:2)], 4)), row.names = FALSE)
  cat(sprintf("저장: %s/%s_test_result.csv, %s_oof.rds, %s_test_pred.rds\n",
              res_dir, id, id, id))
  invisible(out)
}

# 튜닝 기록 저장 (k별 / cp별 / 설정별 CV 성능 표)
save_tuning <- function(id, tuning_df, res_dir = RES_DIR) {
  dir.create(res_dir, showWarnings = FALSE, recursive = TRUE)
  write.csv(tuning_df, file.path(res_dir, paste0(id, "_tuning.csv")), row.names = FALSE)
  invisible(tuning_df)
}

# ---- 6. 그래프 공통 테마 (01b_eda_plots.R와 동일) ---------------
team_colors <- c(normal = "grey70", fraud = "#2F6FD0")   # 정상 / 사기

# 한글 폰트 (그림에서 글자가 네모로 깨지지 않게)
#  - 맥: AppleGothic은 한글+숫자가 섞인 제목에서 숫자가 빈칸으로 나오는 문제가 있어
#        모든 맥에 기본 설치된 "Apple SD Gothic Neo"를 사용
kfont <- if (.Platform$OS.type == "windows") {
  windowsFonts(kfont = windowsFont("Malgun Gothic")); "kfont"
} else if (Sys.info()[["sysname"]] == "Darwin") {
  "Apple SD Gothic Neo"
} else {
  "NanumGothic"
}

theme_team <- theme_minimal(base_size = 13, base_family = kfont) +
  theme(plot.title = element_text(face = "bold"),
        panel.grid.minor = element_blank(),
        legend.position = "top")

# 그림 저장: save_plot(p, "knn_k_tuning.png") → results/ 에 저장
#  - ragg 패키지가 있으면 ragg로 저장 (한글+숫자가 섞인 글자도 안 깨짐, 맥에서 특히 안정적)
#    없으면 기본 장치로 저장. 맥 사용자는 한 번만:  install.packages("ragg")
save_plot <- function(p, name, w = 7, h = 4.5, res_dir = RES_DIR) {
  dev <- if (requireNamespace("ragg", quietly = TRUE)) ragg::agg_png else NULL
  ggsave(file.path(res_dir, name), p, width = w, height = h, dpi = 200,
         bg = "white", device = dev)
}

# ROC 곡선 그림 (test 확률 기준): ggsave는 save_plot()으로
#   p <- plot_roc(test$FLAG, test_prob, "k-NN"); save_plot(p, "knn_test_roc.png", w = 5, h = 5)
plot_roc <- function(y, prob, title) {
  r  <- pROC::roc(factor(y, levels = c("0", "1")), prob, levels = c("0", "1"),
                  direction = "<", quiet = TRUE)
  df <- data.frame(FPR = 1 - r$specificities, TPR = r$sensitivities)
  ggplot(df, aes(FPR, TPR)) +
    geom_abline(linetype = "dashed", colour = "grey60") +
    geom_path(colour = team_colors["fraud"], linewidth = 1) +
    coord_equal() +
    labs(title = sprintf("%s ROC (AUC = %.3f)", title, as.numeric(pROC::auc(r))),
         x = "위양성률 (1 - 특이도)", y = "재현율 (민감도)") +
    theme_team
}
