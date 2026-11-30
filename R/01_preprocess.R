# =====================================================================
# 01_preprocess.R  —  공통 전처리
# 데이터: Kaggle "Ethereum Fraud Detection Dataset" (vagifa)
#         원본 파일 transaction_dataset.csv  (9,841행 × 51열)
# 결과물: data/processed/train.rds, test.rds (+ 같은 내용의 .csv)
#
# ※ 모든 모델은 이 스크립트가 만든 train/test 파일만 읽어서 쓴다
#    → 4개 모델 모두 같은 데이터·같은 분할로 공정하게 비교하기 위함
# ※ base R만 사용 (추가 패키지 불필요)
# 실행: 프로젝트 폴더(data/, R/ 가 있는 곳)에서  Rscript R/01_preprocess.R
#
# [2026-11-18 추가]
#   (a) 전처리 결과를 시연용 함수 preprocess_new()가 똑같이 재현하는지 자동 검증 (R/01c_preprocess_new.R)
#   (b) 중복 행 진단: 변수 37개가 모두 같은 행이 있는지, train/test에 걸쳐 있는지 출력
#   (c) 변수 목록·순서를 data/processed/feature_names.rds로 저장 (시연용)
#   (d) 변수 중복 행 제거 (DEDUP_FEATURES = TRUE일 때): 변수 37개가 전부 같은 행은 1개만 남김
#       진단 결과 test의 5.8%가 train과 똑같은 행이었고 그중 98.8%가 사기였음 → 모델이 외워서 맞히는
#       효과로 점수가 부풀고 k-NN·트리가 유리해지는 문제. 또 '변수 전부 0'인 274행은 전부 사기(정상 0)
#       DEDUP_FEATURES = FALSE로 두면 (a)~(c)만 적용되고 train/test/folds는 이전과 완전히 같음
#       TRUE면 분할이 새로 만들어지므로 모든 모델 결과를 다시 만들어야 함
# =====================================================================

SEED        <- 42     # 공통 시드 (바꾸면 모든 모델 재실행 필요)
TRAIN_RATIO <- 0.7    # train:test = 7:3
DEDUP_FEATURES <- TRUE  # TRUE: 변수 37개가 전부 같은 행은 1개만 남김 (아래 7-2 참고)
RAW_PATH    <- "data/raw/transaction_dataset.csv"
OUT_DIR     <- "data/processed"
dir.create(OUT_DIR, showWarnings = FALSE, recursive = TRUE)

# ---------------------------------------------------------------------
# 1. 데이터 읽기 + 컬럼명 정리
#    원본 컬럼명 앞에 공백이 붙은 것들이 있어서 trimws 후 R용 이름으로 변환
# ---------------------------------------------------------------------
raw <- read.csv(RAW_PATH, check.names = FALSE, stringsAsFactors = FALSE,
                na.strings = c("", "NA"))
names(raw) <- make.names(trimws(names(raw)), unique = TRUE)
cat("원본 크기:", nrow(raw), "행 ×", ncol(raw), "열\n")

df <- raw

# ---------------------------------------------------------------------
# 2. 중복 지갑 주소 제거
#    같은 Address가 2번 나오는 경우가 25건 (라벨 충돌은 없음)
#    → train/test 양쪽에 같은 지갑이 들어가는 것을 막기 위해 첫 행만 남김
# ---------------------------------------------------------------------
dup_addr <- duplicated(df$Address)
cat("중복 주소 제거:", sum(dup_addr), "행\n")
df <- df[!dup_addr, ]
raw_dedup <- df    # (a) 검증용: 컬럼 정리 전 상태 보관

# ---------------------------------------------------------------------
# 3. 데이터 누수 / 불필요 컬럼 제거
#   - 첫 번째 행번호 컬럼(X / Unnamed..0): 정상 0~7661, 사기 7662~ 로
#     라벨 순서대로 정렬되어 있음 → 그대로 두면 정답이 새어 나감 (누수!)
#   - Index: 클래스별로 다시 매긴 번호라 의미 없음
#   - Address: 지갑 ID
#   - ERC20 토큰 이름 2개(most sent / most rec token type):
#     범주가 466개 이상인 고카디널리티 + 'Blockwell say NOTSAFU' 토큰은
#     779개 전부 사기 지갑 → 사실상 정답 라벨 역할을 하므로 제거
#   - ERC20.uniq.sent.addr.1: 원본의 이름 중복 컬럼(의미 불명확)
# ---------------------------------------------------------------------
drop_cols <- c("X", "Unnamed..0", "Index", "Address",
               "ERC20.most.sent.token.type", "ERC20_most_rec_token_type",
               "ERC20.uniq.sent.addr.1")
drop_cols <- intersect(drop_cols, names(df))
df <- df[, setdiff(names(df), drop_cols)]
cat("누수/ID/범주 컬럼 제거:", paste(drop_cols, collapse = ", "), "\n")

# ---------------------------------------------------------------------
# 4. 결측치 처리
#    ERC20 관련 숫자 컬럼 21개가 829행에서 동시에 결측 → 829행 전부 사기 지갑
#    (= 수집 과정의 흔적. '결측 여부' 자체를 변수로 쓰면 누수)
#    → ERC20 거래가 없다는 뜻으로 보고 0으로 채움 (결측 표시 변수는 만들지 않음)
#    0으로 채운 뒤에는 ERC20=0 그룹에 정상 4,399 + 사기 829가 섞여서
#    '결측 여부와 라벨이 완전히 겹치는' 누수는 사라짐
#    (단, 사기 비율이 다른 그룹이라는 흔적은 남음 → 한계로 남음)
# ---------------------------------------------------------------------
na_before <- sum(is.na(df))
for (col in names(df)) {
  if (is.numeric(df[[col]])) df[[col]][is.na(df[[col]])] <- 0
}
cat("결측치", na_before, "개 → 0으로 대체, 남은 결측:", sum(is.na(df)), "\n")

# ---------------------------------------------------------------------
# 5. 상수(분산 0) 컬럼 제거
#    ERC20 시간 간격 4개, ERC20 컨트랙트 송금액 3개 등은 전 행이 0 → 정보 없음
# ---------------------------------------------------------------------
feat_cols  <- setdiff(names(df), "FLAG")
const_cols <- feat_cols[sapply(df[feat_cols], function(x) length(unique(x)) <= 1)]
df <- df[, setdiff(names(df), const_cols)]
cat("상수 컬럼 제거:", length(const_cols), "개\n")

# ---------------------------------------------------------------------
# 6. 부호 보존 로그 변환  sign(x) * log(1 + |x|)
#    금액·시간 변수가 극단적으로 치우쳐 있음(최댓값이 중앙값의 수만 배)
#    → k-NN 거리, 나이브베이즈 정규분포 가정, 로지스틱 계수 안정성에 도움
#    → 단조 변환이라 의사결정나무 결과(분기 순서)는 바뀌지 않음
#    (total.ether.balance 처럼 음수가 있는 변수도 있어서 부호를 보존)
# ---------------------------------------------------------------------
feat_cols <- setdiff(names(df), "FLAG")
for (col in feat_cols) df[[col]] <- sign(df[[col]]) * log1p(abs(df[[col]]))

# ---------------------------------------------------------------------
# 7. 타깃 변수: factor로 변환 (0 = 정상, 1 = 사기, 양성 클래스는 "1")
#    caret::confusionMatrix 쓸 때 positive = "1" 꼭 지정
# ---------------------------------------------------------------------
df$FLAG <- factor(df$FLAG, levels = c(0, 1))
df <- df[, c("FLAG", feat_cols)]   # FLAG를 맨 앞으로
rownames(df) <- NULL

# ---------------------------------------------------------------------
# 7-1. [추가] 시연용 전처리 함수 검증
#    새 지갑 입력에 쓸 preprocess_new()가, 위에서 한 전처리(컬럼 선택·결측 0·로그 변환)와
#    똑같은 결과를 내는지 원본 전체로 확인. 다르면 여기서 멈춤
# ---------------------------------------------------------------------
source("R/01c_preprocess_new.R", encoding = "UTF-8")
chk <- preprocess_new(raw_dedup, feat_cols)
stopifnot(isTRUE(all.equal(chk, df[feat_cols], check.attributes = FALSE)))
cat("preprocess_new() 검증 통과: 원본 → 전처리 결과가 완전히 동일\n")

# ---------------------------------------------------------------------
# 7-2. [추가] 변수 중복 행 제거 (DEDUP_FEATURES = TRUE일 때)
#    변수 37개가 전부 같은 행은 정보가 같은데, 분할 후 train/test에 갈라져 들어가면
#    k-NN·트리가 '똑같은 행을 외워서' 맞히게 됨 → 사전에 1개만 남김
#    - 같은 변수값인데 라벨이 다른 그룹이 있으면 어느 라벨이 맞는지 알 수 없으므로 그룹 전체 제거
#    - 변수가 전부 0인 행(모두 사기)도 이 단계에서 1행으로 줄어듦
# ---------------------------------------------------------------------
if (DEDUP_FEATURES) {
  key0     <- do.call(paste, c(df[feat_cols], sep = "|"))
  n_lab    <- tapply(as.character(df$FLAG), key0, function(f) length(unique(f)))
  conflict <- names(n_lab)[n_lab > 1]
  all_zero <- rowSums(abs(df[feat_cols])) == 0
  cat("\n[변수 중복 제거]\n")
  cat("변수 전부 0인 행 — 정상:", sum(all_zero & df$FLAG == "0"),
      "/ 사기:", sum(all_zero & df$FLAG == "1"), "\n")
  cat("같은 변수값인데 라벨이 다른 그룹:", length(conflict), "개 (해당 그룹 행은 전부 제거)\n")
  drop_dup <- duplicated(key0) | (key0 %in% conflict)
  cat("제거:", sum(drop_dup), "행 (", nrow(df), "→", nrow(df) - sum(drop_dup), ")\n")
  df <- df[!drop_dup, ]
  rownames(df) <- NULL
}

cat("\n[클래스 분포 — 전체]\n"); print(table(df$FLAG))
cat("사기 비율:", round(mean(df$FLAG == "1") * 100, 1), "%\n")

# ---------------------------------------------------------------------
# 8. 층화 train/test 분할 (7:3)
#    클래스별로 따로 70%씩 뽑아서 train/test의 사기 비율을 동일하게 유지
#    ※ 오버/언더샘플링·가중치는 여기서 하지 않음 — 각 모델 스크립트에서
#      train에만 적용하고, test는 원본 비율 그대로 평가할 것
# ---------------------------------------------------------------------
set.seed(SEED)
train_idx <- unlist(lapply(split(seq_len(nrow(df)), df$FLAG), function(idx) {
  sample(idx, size = round(length(idx) * TRAIN_RATIO))
}))
train_idx <- sort(train_idx)

train <- df[train_idx, ]
test  <- df[-train_idx, ]
rownames(train) <- NULL; rownames(test) <- NULL

cat("\n[분할 결과]\n")
cat("train:", nrow(train), "행 / 사기 비율", round(mean(train$FLAG == "1") * 100, 1), "%\n")
cat("test :", nrow(test),  "행 / 사기 비율", round(mean(test$FLAG  == "1") * 100, 1), "%\n")
cat("변수 개수(FLAG 제외):", length(feat_cols), "\n")

# ---------------------------------------------------------------------
# 8-1. 공통 fold 고정 (train 안에서 층화 5-fold)
#    k-NN의 k, 트리 가지치기(cp) 같은 하이퍼파라미터 튜닝은
#    반드시 이 fold로 교차검증할 것 → 4명이 같은 fold를 써야 비교가 공정함
#    test는 튜닝에 절대 쓰지 않고, 마지막 성능 비교표에만 1번 사용
#    ※ fold를 train 안의 컬럼으로 넣으면 FLAG ~ . 에 섞여 들어가므로
#      별도 파일(folds.rds, train 행 순서와 1:1 대응)로 저장
# ---------------------------------------------------------------------
K_FOLD <- 5
set.seed(SEED)
folds <- integer(nrow(train))
for (lv in levels(train$FLAG)) {
  idx <- which(train$FLAG == lv)
  folds[idx] <- sample(rep(seq_len(K_FOLD), length.out = length(idx)))
}
cat("\n[fold별 행 수 / 사기 비율]\n")
print(round(rbind(n = table(folds),
                  fraud_pct = tapply(train$FLAG == "1", folds, mean) * 100), 1))

# ---------------------------------------------------------------------
# 8-2. [추가] 중복 행 진단 (출력만 하고 데이터는 바꾸지 않음)
#    변수 37개가 전부 같은 행이 train/test에 걸쳐 있으면, 같은 문제를 이미 풀어본 셈이라
#    k-NN·의사결정나무 점수가 부풀려질 수 있음 → 결과를 보고 제거/유지 여부 결정
# ---------------------------------------------------------------------
key_all   <- do.call(paste, c(df[feat_cols], sep = "|"))
dup_rows  <- sum(duplicated(key_all))
conflict  <- sum(tapply(df$FLAG, key_all, function(f) length(unique(f)) > 1))
overlap   <- sum(key_all[-train_idx] %in% key_all[train_idx])
cat("\n[중복 행 진단]\n")
cat("변수가 전부 같은 중복 행:", dup_rows, "행 (전체", nrow(df), "행 중)\n")
cat("같은 변수값인데 라벨이 다른 그룹:", conflict, "개\n")
cat(sprintf("test 행 중 train에 똑같은 행이 있는 수: %d행 (%.1f%%)\n",
            overlap, 100 * overlap / nrow(test)))
if (overlap / nrow(test) > 0.05)
  cat("※ 5% 초과: k-NN·트리 점수가 부풀 수 있음 → 중복 제거 또는 중복을 한쪽으로 몰아넣는 분할 검토\n")

# ---------------------------------------------------------------------
# 9. 저장
#    .rds : R에서 factor 등 타입이 그대로 유지됨 (권장)
#    .csv : 확인용 / 다른 도구용 (읽은 뒤 FLAG를 factor로 다시 바꿔야 함)
# ---------------------------------------------------------------------
saveRDS(train, file.path(OUT_DIR, "train.rds"))
saveRDS(test,  file.path(OUT_DIR, "test.rds"))
saveRDS(folds, file.path(OUT_DIR, "folds.rds"))
write.csv(train, file.path(OUT_DIR, "train.csv"), row.names = FALSE)
write.csv(test,  file.path(OUT_DIR, "test.csv"),  row.names = FALSE)
saveRDS(feat_cols, file.path(OUT_DIR, "feature_names.rds"))   # (c) 시연용 변수 목록·순서
cat("\n저장 완료:", OUT_DIR, "/ train.rds, test.rds, folds.rds, train.csv, test.csv",
    "(+ feature_names.rds)\n")

# =====================================================================
# [참고] 모델 스크립트 첫 부분 — 이제는 R/00_common.R의 load_data()가 대신함
#   source("R/00_common.R", encoding = "UTF-8")
#   d <- load_data(); train <- d$train; test <- d$test; folds <- d$folds
#
# [교차검증] 00_common.R의 oof_predict(train, folds, fit_predict) 사용
#   (fold f를 검증용, 나머지를 학습용으로 나눠 fold 밖 예측 확률을 모아줌)
#
# [k-NN] 정규화는 반드시 train의 평균·표준편차로 계산해서 test에 적용
#   mu <- sapply(train[-1], mean); s <- sapply(train[-1], sd)
#   train_x <- scale(train[-1], center = mu, scale = s)
#   test_x  <- scale(test[-1],  center = mu, scale = s)
# =====================================================================
