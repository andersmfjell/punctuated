################################################################################
# 07_lifestyle_sociodemographic.R
#
# Sociodemographic, lifestyle, and health correlates of stable-performer
# status in SHARE (Methods: "Sociodemographic and lifestyle analyses";
# Figure 7b; SI Section 4).
#
#   - Contrast: conservative stable performers (1) vs lenient non-stable (0).
#   - Covariates are taken from the easySHARE interview closest in age to the
#     participant's median memory-assessment age. Recoding: negative codes
#     and codes >= 90 are set missing (except for continuous income, BMI);
#     two-level 1/5 variables are recoded 0/1; continuous predictors are
#     z-standardized, binary predictors left on the 0/1 scale.
#   - Primary models: univariate logistic regression per predictor,
#     age-adjusted, with inverse-prevalence class weights
#     (w = 0.5/p1 for cases, 0.5/p0 for controls) so that class imbalance
#     does not drive the estimates; the unweighted models are retained as a
#     sensitivity analysis. Benjamini-Hochberg FDR across predictors.
#   - Multivariable prediction: elastic-net logistic regression under
#     cross-validation (alpha search, class weights, age forced in),
#     with discrimination (AUC) compared against an age-only model.
#
# INPUT : easySHARE covariates merged onto the per-ID table. The script
#   expects a long covariate table `DT_cov` (mergeid, age, <covariates>) —
#   built from the same easySHARE release used in 01_prepare_data.R — plus
#   the per-ID flags from script 02. A helper to extract the covariates from
#   the raw easySHARE file is included below.
# OUTPUT: CONFIG$out_dir/lifestyle/
#   univariate_ORs_classweighted.csv, univariate_ORs_unweighted.csv,
#   elastic_net_AUC.csv
################################################################################

if (!exists("CONFIG")) stop("Source analysis/00_config_template.R first.")
suppressPackageStartupMessages({ library(data.table) })

## Predictors and display labels (easySHARE variable names)
PRETTY_LAB <- c(
  orienti = "Orientation", sphus = "Self-rated health probl",
  numeracy_1 = "Numeracy (Percentage)", numeracy_2 = "Numeracy (Subtraction)",
  eurod = "Depressive symptoms", iadlza = "ADL 3 limitations",
  adla = "ADL 5 limitations", mobilityind = "Mobility probl",
  grossmotor = "Gross motor probl", finemotor = "Fine motor probl",
  casp = "Well-being (CASP)", chronic_mod = "Chronic conditions",
  smoking = "Not current smoker", ever_smoked = "Never smoked",
  co007_ = "Social contact", thinc_m = "Household income",
  br010_mod = "Alcohol", bfi10_open_mod = "Openness (Big Five)",
  ch007_km = "Child within 1 km", bfi10_agree_mod = "Agreeableness (Big Five)",
  books_age10 = "Books in household age 10", bmi = "BMI",
  maths_age10 = "Math skills age 10", bfi10_extra_mod = "Extraversion (Big Five)",
  bfi10_neuro_mod = "Neuroticism (Big Five)", partnerinhh = "Living with partner",
  hc002_mod = "Physician last year", hhsize = "Household size",
  childhood_health = "Childhood health", female = "Female",
  br015_ = "Seldom vigorous activity",
  bfi10_consc_mod = "Conscientiousness (Big Five)",
  language_age10 = "Language skills age 10", hc029 = "Nursing home",
  isced1997_r = "Education (ISCED 1997)", maxgrip = "Grip strength",
  ch021_mod = "Grandchildren", ch001_ = "Children"
)
NO_HI_NA <- c("thinc_m", "bmi")   # continuous vars exempt from the >=90 rule

## Extract the covariate columns from the raw easySHARE .rda
load_share_covariates <- function(filepath = CONFIG$file_share) {
  e <- new.env(); load(filepath, envir = e)
  obj <- ls(e)
  sizes <- sapply(obj, function(nm) if (is.data.frame(e[[nm]])) nrow(e[[nm]]) else 0L)
  DT <- as.data.table(e[[obj[which.max(sizes)]]]); rm(e)
  keep <- intersect(c("mergeid", "int_year", "dn003_mod",
                      names(PRETTY_LAB)), names(DT))
  DT <- DT[, ..keep]
  DT[, mergeid := as.character(mergeid)]
  DT[, birth_year := suppressWarnings(as.integer(as.character(dn003_mod)))]
  DT[, age := as.integer(int_year) - birth_year]
  DT[]
}

## Recode a covariate column per the rules above
recode_covariate <- function(x, v) {
  x <- suppressWarnings(as.numeric(x))
  x[is.finite(x) & x < 0] <- NA_real_
  if (!(v %in% NO_HI_NA)) x[is.finite(x) & x >= 90] <- NA_real_
  u <- sort(unique(x[is.finite(x)]))
  if (length(u) == 2 && all(u %in% c(1, 5)))
    x <- ifelse(x == 5, 1, ifelse(x == 1, 0, NA_real_))
  x
}

run_lifestyle <- function() {
  out_dir <- file.path(CONFIG$out_dir, "lifestyle")
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

  RES <- readRDS(file.path(CONFIG$out_dir, "SHARE",
                           "per_id_slopes_and_flags.rds"))
  RES[, mergeid := sub("^SHARE_", "", id)]

  DTc <- load_share_covariates()
  wanted <- intersect(names(PRETTY_LAB), names(DTc))
  for (v in wanted) set(DTc, j = v, value = recode_covariate(DTc[[v]], v))

  ## pick the observation closest to each participant's median memory age
  base <- RES[, .(mergeid, age_med)]
  cov_long <- rbindlist(lapply(wanted, function(v) {
    tmp <- DTc[is.finite(age), .(mergeid, age, value = get(v))][is.finite(value)]
    tmp <- base[tmp, on = "mergeid", nomatch = 0]
    tmp[, age_diff := abs(age - age_med)]
    pick <- tmp[order(mergeid, age_diff)][, .SD[1L], by = mergeid]
    pick[, .(mergeid, var = v, value)]
  }), use.names = TRUE)
  cov_wide <- dcast(cov_long, mergeid ~ var, value.var = "value")
  id_tbl <- merge(RES, cov_wide, by = "mergeid", all.x = TRUE)

  ## contrast sample and outcome
  D <- id_tbl[maint_conservative == TRUE | maint_lenient == FALSE]
  D[, y := as.integer(maint_conservative == TRUE)]
  avail <- intersect(wanted, names(D))
  for (v in avail)
    if (is.numeric(D[[v]]) && !is_binary01(D[[v]])) set(D, j = v, value = zscore(D[[v]]))
  D <- D[is.finite(age_med) & !is.na(y)]
  keep <- vapply(avail, function(v) {
    x <- D[[v]]
    if (sum(is.finite(x)) < 10) return(FALSE)
    if (is_binary01(x)) length(unique(x[is.finite(x)])) == 2 else sd(x, na.rm = TRUE) > 0
  }, logical(1))
  avail <- avail[keep]
  cat(sprintf("Contrast sample: %d (stable %d, non-stable %d); %d predictors\n",
              nrow(D), sum(D$y == 1), sum(D$y == 0), length(avail)))

  ## inverse-prevalence class weights (primary analysis)
  p1 <- mean(D$y == 1); w <- ifelse(D$y == 1, 0.5 / p1, 0.5 / (1 - p1))

  fit_uni <- function(weights = NULL) {
    rbindlist(lapply(avail, function(v) {
      f <- as.formula(paste0("y ~ age_med + `", v, "`"))
      fit <- try(glm(f, data = D, family = binomial(), weights = weights),
                 silent = TRUE)
      if (inherits(fit, "try-error")) return(NULL)
      ct <- summary(fit)$coef
      hit <- grep(paste0("^`?", gsub("([][{}()^$.|*+?\\\\-])", "\\\\\\1", v), "`?$"),
                  rownames(ct), value = TRUE)
      if (length(hit) != 1) return(NULL)
      data.table(var = v, label = unname(PRETTY_LAB[v]),
                 beta = unname(ct[hit, "Estimate"]),
                 se = unname(ct[hit, "Std. Error"]),
                 p = unname(ct[hit, "Pr(>|z|)"]),
                 n = length(fit$y))
    }), use.names = TRUE, fill = TRUE)
  }
  finish <- function(UR) {
    UR <- UR[is.finite(beta) & is.finite(se)]
    UR[, `:=`(or = exp(beta), lcl = exp(beta - 1.96 * se),
              ucl = exp(beta + 1.96 * se), q_bh = p.adjust(p, method = "BH"))]
    setorder(UR, -or); UR
  }

  UR_w <- finish(fit_uni(weights = w))
  UR_u <- finish(fit_uni(weights = NULL))
  fwrite(UR_w, file.path(out_dir, "univariate_ORs_classweighted.csv"))
  fwrite(UR_u, file.path(out_dir, "univariate_ORs_unweighted.csv"))
  cat("\nClass-weighted univariate ORs (FDR < .05):\n")
  print(UR_w[q_bh < 0.05, .(label, OR = round(or, 2),
                            CI = sprintf("[%.2f, %.2f]", lcl, ucl),
                            q_BH = signif(q_bh, 2))])

  ## ---- Elastic net + AUC vs age-only --------------------------------------
  if (requireNamespace("glmnet", quietly = TRUE) &&
      requireNamespace("pROC", quietly = TRUE)) {
    Dcc <- D[, c("y", "age_med", avail), with = FALSE]
    Dcc <- Dcc[complete.cases(Dcc)]
    X <- as.matrix(Dcc[, c("age_med", avail), with = FALSE])
    yv <- Dcc$y
    wcc <- ifelse(yv == 1, 0.5 / mean(yv == 1), 0.5 / mean(yv == 0))
    pf <- c(0, rep(1, length(avail)))     # force age in (no penalty)
    set.seed(20250103)
    alphas <- seq(0, 1, by = 0.25)
    cvs <- lapply(alphas, function(a)
      glmnet::cv.glmnet(X, yv, family = "binomial", alpha = a,
                        weights = wcc, penalty.factor = pf,
                        type.measure = "auc", nfolds = 10))
    best <- which.max(vapply(cvs, function(cv) max(cv$cvm), numeric(1)))
    cv_best <- cvs[[best]]
    auc_full <- max(cv_best$cvm)
    cv_age <- glmnet::cv.glmnet(cbind(X[, "age_med"], 0), yv,
                                family = "binomial", alpha = 0,
                                weights = wcc, type.measure = "auc",
                                nfolds = 10)
    auc_age <- max(cv_age$cvm)
    out <- data.table(model = c("elastic_net_full", "age_only"),
                      alpha = c(alphas[best], 0),
                      cv_auc = c(auc_full, auc_age),
                      n = nrow(Dcc))
    fwrite(out, file.path(out_dir, "elastic_net_AUC.csv"))
    print(out)
  } else {
    cat("glmnet/pROC not installed; skipping the elastic-net step.\n")
  }
  invisible(UR_w)
}

if (isTRUE(getOption("punctuated.autorun"))) run_lifestyle()
