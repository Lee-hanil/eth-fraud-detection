# =====================================================================
# 01c_preprocess_new.R : 시연용 — 새 지갑 1개(또는 여러 개)에 전처리 + 사기 점수 계산
#  - 01_preprocess.R이 학습 데이터에 한 전처리와 '똑같이' 새 입력에 적용하는 함수
#    (01_preprocess.R 실행 때 원본 raw를 이 함수에 통과시켜 결과가 같은지 자동 검증함)
#  - 사용 :  source("R/01c_preprocess_new.R", encoding = "UTF-8")
#            new <- read.csv("새지갑.csv", check.names = FALSE)   # 원본과 같은 컬럼명, check.names = FALSE 필수
#            score_wallet(new)                       # → 사기 확률(prob)과 판정(flag)
#  - 필요 파일 : data/processed/feature_names.rds (01_preprocess.R이 생성)
#               results/logit_model.rds           (05_logit.R이 생성)
# =====================================================================

# 새 입력(원본 형식의 data.frame) → 모델 입력 변수 (학습 때와 같은 순서·같은 변환)
#  1) 컬럼명 정리  2) 학습에 쓴 변수만 같은 순서로 선택  3) 결측 → 0  4) 부호 보존 로그 변환
preprocess_new <- function(new_df,
                           feat_cols = readRDS("data/processed/feature_names.rds")) {
  names(new_df) <- make.names(trimws(names(new_df)), unique = TRUE)
  miss <- setdiff(feat_cols, names(new_df))
  if (length(miss) > 0)
    stop("입력에 없는 컬럼이 있습니다: ", paste(miss, collapse = ", "))
  X <- new_df[, feat_cols, drop = FALSE]
  X[] <- lapply(X, function(v) {
    v <- suppressWarnings(as.numeric(v))
    v[is.na(v)] <- 0                          # ERC20 결측 = 거래 없음 → 0 (학습 때와 동일)
    sign(v) * log1p(abs(v))                   # 부호 보존 로그 변환 (학습 때와 동일)
  })
  X
}

# 로지스틱 회귀 모델로 점수화: 전처리 → (학습 때의 평균·표준편차로) 표준화 → 사기 확률 → 판정
score_wallet <- function(new_df, model_path = "results/logit_model.rds") {
  m <- readRDS(model_path)                    # list(model, prep, threshold)
  X <- preprocess_new(new_df)[, m$prep$keep, drop = FALSE]
  X <- as.data.frame(scale(X, center = m$prep$mu, scale = m$prep$s))
  prob <- as.numeric(predict(m$model, X, type = "response"))
  data.frame(prob = prob, flag = as.integer(prob >= m$threshold))
}
