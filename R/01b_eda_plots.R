# ==========================================
# 파일명: 01b_eda_plots.R
# 작성자: 이진우
# 내용: 데이터 탐색(EDA) 플롯 — 전처리 전후 데이터를 그림으로 확인
#  - 01_preprocess.R을 실행한 뒤 이어서 실행 (또는 01_preprocess.R 맨 아래에 붙여넣기)
#  - 결과 그림은 output/eda/ 폴더에 png로 저장됨
# ==========================================

# 0. 패키지 (처음 한 번만 설치)
# install.packages("ggplot2")
library(ggplot2)

# 1. 경로 설정 (본인 폴더 구조에 맞게 수정)
raw_path   <- "data/raw/transaction_dataset.csv"   # Kaggle 원본
train_path <- "data/processed/train.rds"           # 전처리 결과 (train)
out_dir    <- "output/eda"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

# 2. 한글 폰트 설정 (그림에서 한글이 네모로 깨지지 않게)
if (.Platform$OS.type == "windows") {
  windowsFonts(kfont = windowsFont("Malgun Gothic"))
  kfont <- "kfont"
} else {
  kfont <- "AppleGothic"   # 맥. 리눅스라면 "NanumGothic" 등 설치된 한글 폰트로
}

# 3. 공통 그래프 테마 (모든 그림 모양 통일)
col_normal <- "grey70"     # 정상
col_fraud  <- "#2F6FD0"    # 사기(강조색)
theme_team <- theme_minimal(base_size = 13, base_family = kfont) +
  theme(plot.title    = element_text(face = "bold"),
        panel.grid.minor = element_blank(),
        legend.position  = "top")
save_plot <- function(p, name, w = 7, h = 4.5) {
  ggsave(file.path(out_dir, name), p, width = w, height = h, dpi = 200, bg = "white")
}

# 4. 데이터 불러오기
raw   <- read.csv(raw_path)
train <- readRDS(train_path)
raw$FLAG_lab <- factor(raw$FLAG, levels = c(0, 1), labels = c("정상", "사기"))

# 숫자 컬럼만 추리기 (행번호·Index·FLAG 제외)
num_cols <- names(raw)[sapply(raw, is.numeric)]
num_cols <- setdiff(num_cols, c("X", "Index", "FLAG"))

# ------------------------------------------
# 플롯 1. 라벨 비율 + 기준선
# ------------------------------------------
lab_df <- as.data.frame(table(raw$FLAG_lab))
names(lab_df) <- c("class", "n")
lab_df$pct <- lab_df$n / sum(lab_df$n) * 100
baseline <- max(lab_df$pct)

p1 <- ggplot(lab_df, aes(x = class, y = n, fill = class)) +
  geom_col(width = 0.6) +
  geom_text(aes(label = sprintf("%s개 (%.1f%%)", format(n, big.mark = ","), pct)),
            vjust = -0.5, family = kfont, size = 4.5) +
  scale_fill_manual(values = c("정상" = col_normal, "사기" = col_fraud), guide = "none") +
  scale_y_continuous(expand = expansion(mult = c(0, 0.15))) +
  labs(title = sprintf("사기 지갑 %.1f%% — 불균형 데이터", 100 - baseline),
       subtitle = sprintf("전부 '정상'으로 찍어도 정확도 %.1f%% (기준선)", baseline),
       x = NULL, y = "지갑 수") +
  theme_team
save_plot(p1, "01_label_ratio.png", w = 6)

# ------------------------------------------
# 플롯 2. 결측치가 있는 행은 정상/사기 중 어디에 있나
# ------------------------------------------
raw$has_na <- factor(ifelse(rowSums(is.na(raw[num_cols])) > 0, "결측 있음", "결측 없음"),
                     levels = c("결측 없음", "결측 있음"))
na_df <- as.data.frame(table(class = raw$FLAG_lab, na = raw$has_na))

p2 <- ggplot(na_df, aes(x = class, y = Freq, fill = na)) +
  geom_col(width = 0.6) +
  geom_text(data = subset(na_df, Freq > 0 & na == "결측 있음"),
            aes(label = paste0("결측 ", Freq, "행")),
            position = position_stack(vjust = 0.5), colour = "white", family = kfont) +
  scale_fill_manual(values = c("결측 없음" = col_normal, "결측 있음" = col_fraud)) +
  labs(title = sprintf("결측 %d행은 전부 사기 지갑", sum(raw$has_na == "결측 있음")),
       subtitle = "결측 여부가 곧 정답(누수) → 0으로 채움",
       x = NULL, y = "지갑 수", fill = NULL) +
  theme_team
save_plot(p2, "02_missing_by_flag.png", w = 7)

# ------------------------------------------
# 플롯 3. 행 번호 순서 = 정답 순서 (누수 확인)
# ------------------------------------------
raw$row_no <- seq_len(nrow(raw))
p3 <- ggplot(raw, aes(x = row_no, y = FLAG_lab, colour = FLAG_lab)) +
  geom_jitter(height = 0.15, size = 0.4, alpha = 0.5) +
  scale_colour_manual(values = c("정상" = col_normal, "사기" = col_fraud), guide = "none") +
  labs(title = "행 번호만 봐도 정상/사기가 갈림",
       subtitle = "원본이 정상 → 사기 순으로 정렬돼 있음 → 행 번호·Index 컬럼 제거",
       x = "원본 행 번호", y = NULL) +
  theme_team
save_plot(p3, "03_row_order_leak.png", w = 7, h = 3.5)

# ------------------------------------------
# 플롯 4. 로그 변환 전후 분포 (가장 치우친 변수 하나)
# ------------------------------------------
skew <- function(x) { x <- x[!is.na(x)]; s <- sd(x); if (s == 0) 0 else mean((x - mean(x))^3) / s^3 }
skews   <- sapply(raw[num_cols], skew)
var_sk  <- names(which.max(skews))
x_raw   <- raw[[var_sk]][!is.na(raw[[var_sk]])]
sk_df <- rbind(data.frame(stage = "변환 전 (원본)", value = x_raw),
               data.frame(stage = "변환 후 sign(x)·log(1+|x|)", value = sign(x_raw) * log1p(abs(x_raw))))
sk_df$stage <- factor(sk_df$stage, levels = unique(sk_df$stage))

p4 <- ggplot(sk_df, aes(x = value)) +
  geom_histogram(bins = 40, fill = col_fraud, colour = "white") +
  facet_wrap(~ stage, scales = "free") +
  labs(title = "한쪽으로 쏠린 분포를 로그 변환으로 펴줌",
       subtitle = paste0("예시 변수: ", var_sk),
       x = NULL, y = "지갑 수") +
  theme_team
save_plot(p4, "04_log_transform.png", w = 8)

# ------------------------------------------
# 플롯 5. 정상 vs 사기 차이가 큰 변수 6개 (전처리 후 train)
# ------------------------------------------
feat <- setdiff(names(train)[sapply(train, is.numeric)], "FLAG")
is_fraud <- train$FLAG == "1"
gap <- sapply(feat, function(v) {
  x <- train[[v]]; s <- sd(x)
  if (s == 0) 0 else abs(mean(x[is_fraud]) - mean(x[!is_fraud])) / s
})
top6 <- head(names(sort(gap, decreasing = TRUE)), 6)

box_df <- do.call(rbind, lapply(top6, function(v)
  data.frame(var = v, value = train[[v]],
             class = factor(train$FLAG, levels = c("0", "1"), labels = c("정상", "사기")))))
box_df$var <- factor(box_df$var, levels = top6)

p5 <- ggplot(box_df, aes(x = class, y = value, fill = class)) +
  geom_boxplot(outlier.size = 0.4, outlier.alpha = 0.3, width = 0.6) +
  facet_wrap(~ var, scales = "free_y", ncol = 3) +
  scale_fill_manual(values = c("정상" = col_normal, "사기" = col_fraud), guide = "none") +
  labs(title = "정상과 사기 지갑이 가장 다른 변수 6개",
       subtitle = "전처리 후 train 기준 (로그 변환 값) · 차이 = |평균 차| / 표준편차",
       x = NULL, y = NULL) +
  theme_team + theme(strip.text = element_text(size = 9))
save_plot(p5, "05_top_features_box.png", w = 9, h = 6)

# 6. 콘솔에 요약 출력
cat("\n=== EDA 요약 ===\n")
cat("원본 크기:", nrow(raw), "행 ×", ncol(raw) - 3, "열\n")   # 위에서 만든 보조 컬럼 3개 제외
print(lab_df)
cat("결측 있는 행:", sum(raw$has_na == "결측 있음"), "\n")
cat("가장 치우친 변수:", var_sk, "\n")
cat("차이 큰 변수 Top6:", paste(top6, collapse = ", "), "\n")
cat("그림 저장 위치:", normalizePath(out_dir), "\n")
