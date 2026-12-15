################################################################################
# 08_mortality_SHARE.R
#
# Mortality analyses in SHARE (Methods: "Mortality analyses"; SI Section 4).
#
#   Landmark Cox models on the age timescale: entry at each participant's
#   classification age (observed visit closest to the median memory age),
#   exit at death or censoring, stratified by country, adjusted for sex.
#   Differential dropout addressed with stabilized, truncated inverse
#   probability of censoring weights modelling attrition (reaching the next
#   visit alive), not death. Primary predictors: memory level at
#   classification and Theil-Sen slope (per SD), with a prespecified
#   slope-by-level interaction; sensitivity specification standardizes level
#   within 5-year birth cohorts. Models including the binary stable-performer
#   label are reported in SI Section 4.
#
# INPUT :
#   - DAT_SHARE.rds and the SHARE per-ID table from scripts 01-02
#   - A SHARE end-of-life table (CONFIG$file_share_eol) with columns
#     mergeid, age_at_death, country_chr (deaths ascertained from SHARE
#     end-of-life interviews and linked records)
#   - Censoring-model covariates (education, self-rated health, ADL/IADL,
#     depressive symptoms) merged from easySHARE via the helper in
#     analysis/07_lifestyle_sociodemographic.R
#
# The modelling code below is the analysis script used for the paper,
# unchanged except for path handling and this adapter, which constructs the
# objects it expects (DT, id_tbl, df.eolbywave).
################################################################################

if (!exists("CONFIG")) stop("Source analysis/00_config_template.R first.")
suppressPackageStartupMessages({ library(data.table); library(survival) })

## ---- Adapter: build DT, id_tbl, df.eolbywave from repo outputs -------------
DAT <- readRDS(file.path(CONFIG$out_dir, "DAT_SHARE.rds"))
DT <- DAT[, .(mergeid = sub("^SHARE_", "", id), age = as.numeric(age),
              recall_total = score)]            # practice-corrected
setkey(DT, mergeid, age)

id_tbl <- readRDS(file.path(CONFIG$out_dir, "SHARE",
                            "per_id_slopes_and_flags.rds"))
id_tbl[, mergeid := sub("^SHARE_", "", id)]

## sex and censoring-model covariates from easySHARE (closest to age_med)
source(file.path(CONFIG$repo_dir, "analysis",
                 "07_lifestyle_sociodemographic.R"))  # for load_share_covariates()
COV <- load_share_covariates()
cov_want <- intersect(c("female", "isced1997_r", "sphus", "adla", "iadlza",
                        "eurod"), names(COV))
base <- id_tbl[, .(mergeid, age_med)]
cov_long <- rbindlist(lapply(cov_want, function(v) {
  tmp <- COV[is.finite(age), .(mergeid, age, value = get(v))][is.finite(suppressWarnings(as.numeric(value)))]
  tmp <- base[tmp, on = "mergeid", nomatch = 0]
  tmp[, age_diff := abs(age - age_med)]
  pick <- tmp[order(mergeid, age_diff)][, .SD[1L], by = mergeid]
  pick[, .(mergeid, var = v, value = as.numeric(value))]
}), use.names = TRUE)
cov_wide <- dcast(cov_long, mergeid ~ var, value.var = "value")
drop <- intersect(setdiff(names(cov_wide), "mergeid"), names(id_tbl))
if (length(drop)) id_tbl[, (drop) := NULL]
id_tbl <- merge(id_tbl, cov_wide, by = "mergeid", all.x = TRUE)

df.eolbywave <- as.data.table(readRDS(CONFIG$file_share_eol))
ROOT <- CONFIG$out_dir
PUB_DIR <- file.path(CONFIG$out_dir, "mortality")
dir.create(PUB_DIR, recursive = TRUE, showWarnings = FALSE)

## ---- Original analysis script follows --------------------------------------

suppressPackageStartupMessages({
  library(data.table)
  library(survival)
  library(ggplot2)
  library(patchwork)
  library(cowplot)
})

# df.eolbywave already loaded by the adapter above
data.table::setDT(df.eolbywave)


stopifnot(exists("DT"), exists("id_tbl"), exists("df.eolbywave"))
setDT(DT); setDT(id_tbl); setDT(df.eolbywave)

# Output directory --------------------------------------------------------------
if (!exists("PUB_DIR")) PUB_DIR <- file.path(getwd(), "output_figs")
dir.create(PUB_DIR, showWarnings = FALSE, recursive = TRUE)

# Aesthetics -------------------------------------------------------------------
COLS <- c("Non-maintainer" = "#D55E00",    # orange
          "Maintainer (Conservative)" = "#0072B2")  # blue
theme_set(
  theme_minimal(base_size = 10) +
    theme(panel.grid = element_blank(),
          axis.line  = element_line(linewidth = 0.4, colour = "black"),
          legend.position = "bottom")
)

# Small helpers ----------------------------------------------------------------
hr_line <- function(fit, term){
  s <- summary(fit); r <- s$coef[term, , drop = FALSE]
  HR <- exp(r[,"coef"]); SE <- r[,"se(coef)"]; p <- r[,"Pr(>|z|)"]
  sprintf("%s: HR=%.3f (%.3f–%.3f), p=%s",
          term, HR,
          exp(r[,"coef"] - 1.96*SE),
          exp(r[,"coef"] + 1.96*SE),
          ifelse(p < 1e-3, format.pval(p, eps=1e-3, digits=2), signif(p,3)))
}
nearest_to_age_med <- function(id_tbl, DT){
  NX <- merge(
    id_tbl[, .(mergeid, age_med)],
    DT[is.finite(age), .(mergeid, age)],
    by = "mergeid", allow.cartesian = TRUE
  )[, d := abs(age - age_med)
  ][ , .SD[which.min(d)], by = mergeid]
  setnames(NX, "age", "t_class")
  NX[, .(mergeid, t_class)]
}
sf_to_dt <- function(sf){
  ss <- summary(sf)
  data.table(
    time  = ss$time,
    surv  = ss$surv,
    lower = ss$lower,
    upper = ss$upper,
    strata = factor(ss$strata, levels = names(sf$strata))
  )
}
mm_breaks_min_max <- function(){ function(x){ x <- x[is.finite(x)]; if (!length(x)) numeric(0) else range(pretty(x)) } }

# ------------------------------------------------------------------------------
# 1) Core cohort & landmark frame (start = classification age)
# ------------------------------------------------------------------------------
# Classification age (t_class) = observed visit closest to age_med
VCLS <- merge(
  id_tbl[, .(mergeid, age_med, maint_conservative, female,
             slope_ts = get0("slope_ts", ifnotfound = NA_real_),
             loo_lb_50 = get0("loo_lb_50", ifnotfound = NA_real_))],
  DT[is.finite(age), .(mergeid, age)],
  by = "mergeid", allow.cartesian = TRUE
)[, d := abs(age - age_med)
][ , .SD[which.min(d)], by = mergeid][
][ , .(mergeid, t_class = age, maint_conservative, female, slope_ts, loo_lb_50)]

# Death age (max per ID) and last observed age
DEATH <- df.eolbywave[is.finite(age_at_death),
                      .(mergeid, age_death = as.numeric(age_at_death))
][, .(age_death = max(age_death, na.rm=TRUE)), by = mergeid]
LAST  <- DT[is.finite(age), .(age_last = max(age)), by = mergeid]

# Country mode per ID (for strata)
COUNTRY <- df.eolbywave[
  , .(country = names(sort(table(country_chr), decreasing=TRUE))[1L]), by = mergeid]

# Assemble landmark (LM)
LM <- Reduce(function(a,b) merge(a, b, by="mergeid", all.x=TRUE),
             list(VCLS, LAST, DEATH, COUNTRY))

# --- INSERT OPTION A HERE (two-step) ---
# 1) Flag event (death after classification)
LM[, event := as.integer(is.finite(age_death) & age_death > t_class)]

# 2) Exit age: death age if event; otherwise last observed age
LM[, age_exit := fifelse(event == 1L, age_death, age_last)]
# --- END INSERT ---

# Keep valid landmark intervals
LM <- LM[ is.finite(t_class) & is.finite(age_exit) & age_exit > t_class ]

# Landmark event/exit: start=t_class; event if death after t_class; else censor at last
LM <- LM[is.finite(t_class) & is.finite(age_exit) & age_exit > t_class & !is.na(maint_conservative)]
LM[, female := factor(female, levels=c(0,1), labels=c("Male","Female"))]
LM[, country := factor(country)]

cat("\n[Landmark composition]\n")
print(LM[, .(n=.N, deaths=sum(event), cens=sum(event==0)),
         by = maint_conservative][order(maint_conservative)])

# =============================================================================
# Enhanced IPCW for landmark mortality Cox (classification anchor)
# - Models censoring as "not reaching the next visit alive" (dropout), not death
# - Uses visit-to-visit intervals after each person's classification age (t_class)
# - Stabilized + truncated weights; richer covariate set for censoring model
# Requires: DT, id_tbl, df.eolbywave, LM (already built), plus: female, country in LM
# Produces: W (person-level weights), LMw (LM with weights), fit_ipcw (weighted Cox)
# =============================================================================

suppressPackageStartupMessages({ library(data.table); library(survival) })
setDT(DT); setDT(id_tbl); setDT(df.eolbywave); setDT(LM)

# ---------- 1) Post-classification intervals (start at/after t_class) ----------
VCLS_ipcw <- LM[, .(mergeid, t_class)]
VIS <- DT[is.finite(age), .(mergeid, age)][order(mergeid, age)]
VIS <- VCLS_ipcw[VIS, on = "mergeid"][age >= t_class]
VIS[, age_next := shift(age, type = "lead"), by = mergeid]
INTER2 <- VIS[!is.na(age_next)]
INTER2[, age_mid := (age + age_next)/2]   # midpoint age (predictor)

# ---------- 2) Person-level info needed for retention + predictors ----------
# Country mode per ID (as character label)
COUNTRY_chr <- df.eolbywave[
  , .(country_chr = names(sort(table(country_chr), decreasing=TRUE))[1L]), by = mergeid]

# Maintainer + sex from id_tbl
KEEP_ipcw  <- id_tbl[, .(mergeid, maint_conservative, female)]

# Baseline covariates (only if present)
want <- c("isced1997_r","sphus","adla","iadlza","eurod")
have <- intersect(want, names(id_tbl))
BASEW <- id_tbl[, c("mergeid", have), with = FALSE]

# Merge predictors onto intervals
INTER2 <- COUNTRY_chr[INTER2, on = "mergeid"]
INTER2 <- KEEP_ipcw [INTER2, on = "mergeid"]
INTER2 <- BASEW     [INTER2, on = "mergeid"]

# Tidy predictors
if ("female" %in% names(INTER2))      INTER2[, female := factor(female, levels = c(0,1), labels = c("Male","Female"))]
if ("country_chr" %in% names(INTER2)) INTER2[, country_chr := factor(country_chr)]
INTER2[, maint := as.integer(maint_conservative == TRUE)]

# Optional: coerce numeric covariates
if ("isced1997_r" %in% names(INTER2)) INTER2[, isced1997_r := as.factor(isced1997_r)]
if ("sphus"       %in% names(INTER2)) INTER2[, sphus       := as.factor(sphus)]
if ("adla"        %in% names(INTER2)) INTER2[, adla        := suppressWarnings(as.numeric(adla))]
if ("iadlza"      %in% names(INTER2)) INTER2[, iadlza      := suppressWarnings(as.numeric(iadlza))]
if ("eurod" %in% names(INTER2)) {
  if (is.numeric(INTER2$eurod)) {
    q75 <- quantile(INTER2$eurod, 0.75, na.rm = TRUE)
    INTER2[, dep_ind := as.integer(eurod >= q75)]
  } else {
    INTER2[, eurod := droplevels(as.factor(eurod))]
    if (nlevels(INTER2$eurod) == 2) {
      INTER2[, dep_ind := as.integer(eurod == levels(eurod)[2L])]
    } else {
      INTER2[, dep_ind := as.integer(eurod == tail(levels(eurod), 1L))]
    }
  }
}

# ---------- 3) Bring in terminal time + event; define retention CORRECTLY ----------
LM_trim <- LM[, .(mergeid, t_class, age_exit, event, maint_conservative, female, country)]
LM_trim[, t_terminal := age_exit]

# attach per-person terminal info to each interval and keep intervals that end by terminal time
INTER2 <- LM_trim[, .(mergeid, t_terminal, event)][INTER2, on = "mergeid"]
INTER2 <- INTER2[age_next <= t_terminal]

# Terminal interval flag
INTER2[, is_term := abs(age_next - t_terminal) < 1e-8]

# Retention models *censoring*, not death:
# - non-terminal intervals (between real visits): retained = 1 (they reached the next visit)
# - terminal interval: retained = 1 if event==1 (death), else 0 (censored/dropout)
INTER2[, retained := fifelse(is_term, as.integer(event == 1L), 1L)]

# ---------- 4) Censoring (retention) model ----------
cand <- c("age_mid","female","maint","country_chr","isced1997_r","sphus","adla","iadlza","dep_ind")
cand <- intersect(cand, names(INTER2))
keep_pred <- Filter(function(v) {
  x <- INTER2[[v]]
  if (all(is.na(x))) return(FALSE)
  if (is.factor(x)) return(nlevels(droplevels(x)) >= 2)
  isTRUE(var(as.numeric(x), na.rm = TRUE) > 0)
}, cand)
if (!("age_mid" %in% keep_pred) && "age_mid" %in% names(INTER2)) keep_pred <- c("age_mid", keep_pred)

form_cens <- as.formula(paste("retained ~", paste(keep_pred, collapse = " + ")))
fit_cens  <- glm(form_cens, data = INTER2, family = binomial())

# Predicted retention per interval + truncation
p_hat <- predict(fit_cens, type = "response")
p_hat <- pmin(pmax(p_hat, 0.01), 0.99)

# Stabilized numerator (overall retention)
p_bar <- mean(INTER2$retained, na.rm = TRUE)

# Interval weights: only intervals with retained==1 contribute
INTER2[, sw_i := ifelse(retained == 1L, p_bar / p_hat, 1)]
INTER2[sw_i > 10,  sw_i := 10]
INTER2[sw_i < 0.1, sw_i := 0.1]

# ---------- 5) Collapse to person-level weights and fit weighted Cox ----------
setorder(INTER2, mergeid, age)
INTER2[, w_ic_cum := cumprod(sw_i), by = mergeid]
W <- INTER2[, .(w_ic = ifelse(.N > 0, tail(w_ic_cum, 1), 1)), by = mergeid]
W[is.na(w_ic), w_ic := 1]
W[w_ic > 20,  w_ic := 20]
W[w_ic < 0.05, w_ic := 0.05]

cat("\n[IPCW weight summary]\n"); print(summary(W$w_ic))
cat("Percentiles:", paste(round(quantile(W$w_ic, c(.01,.05,.5,.95,.99), na.rm=TRUE), 3), collapse=", "), "\n")

LMw <- merge(LM_trim, W, by = "mergeid", all.x = TRUE)
LMw[is.na(w_ic), w_ic := 1]
fit_ipcw <- coxph(Surv(t_class, age_exit, event) ~ maint_conservative + female + strata(country),
                  data = LMw, weights = w_ic, ties = "efron")
cat("\n[IPCW Cox — classification anchor]\n"); print(summary(fit_ipcw))

# ---------- (Optional) sanity checks ----------
#Terminal rows: retained==0 should now count censored cases, not deaths
table(INTER2$is_term, INTER2$retained, useNA="ifany")
sum(INTER2$retained == 0, na.rm=TRUE); LM[, sum(event==0)]
#ESS:
ess <- (sum(LMw$w_ic)^2) / sum(LMw$w_ic^2); cat("ESS:", round(ess), "of", nrow(LMw), "\n")


# =============================================================================
# C) Weighted “label vs features” models
#     Compare maintainer label vs continuous level & slope
# Requires: LM, DT, id_tbl, W, hr_line()
# LM must have: mergeid, t_class, age_exit, event, country, female, maint_conservative
# DT must have: mergeid, age, recall_total   (practice-corrected)
# id_tbl must have: mergeid, slope_ts        (Theil–Sen slope)
# W must have: mergeid, w_ic                 (IPCW weights)
# =============================================================================

suppressPackageStartupMessages({ library(data.table); library(survival) })
stopifnot(exists("LM"), exists("DT"), exists("id_tbl"), exists("W"))
setDT(LM); setDT(DT); setDT(id_tbl); setDT(W)

# 1) Level at classification: nearest DT row to t_class for each ID
LEV <- merge(
  LM[, .(mergeid, t_class)],
  DT[, .(mergeid, age, recall_total)],
  by = "mergeid", allow.cartesian = TRUE
)[, d := abs(age - t_class)
][, .SD[which.min(d)], by = mergeid
][, .(mergeid, level_tclass = recall_total)]

# 2) Assemble landmark frame with level, slope, label, covars
LM_lvl <- merge(
  LM[, .(mergeid, t_class, age_exit, event, country, female, maint_conservative)],
  LEV, by = "mergeid", all.x = TRUE
)
LM_lvl <- merge(LM_lvl, id_tbl[, .(mergeid, slope_ts)], by = "mergeid", all.x = TRUE)

# 3) Filter to finite features, then z-score within analysis set
LM_lvl <- LM_lvl[is.finite(level_tclass) & is.finite(slope_ts)]
LM_lvl[, zlevel_tclass := as.numeric(scale(level_tclass))]
LM_lvl[, zslope        := as.numeric(scale(slope_ts))]

# 4) Factors tidy + merge IPCW weights
if (!is.factor(LM_lvl$female))  LM_lvl[, female  := factor(female, levels = c("Male","Female"))]
if (!is.factor(LM_lvl$country)) LM_lvl[, country := factor(country)]
LM_lvl_w <- merge(LM_lvl, W, by = "mergeid", all.x = TRUE)
LM_lvl_w[is.na(w_ic), w_ic := 1]

# ---------- QC ----------
cat("\n[Label vs features — QC]\n")
cat("N rows:", nrow(LM_lvl_w), 
    "  events:", LM_lvl_w[, sum(event)], 
    "  countries:", nlevels(LM_lvl_w$country), "\n")
print(LM_lvl_w[, .(N=.N, events=sum(event)), by = maint_conservative][order(maint_conservative)])

# ---------- C1) Features-only (level + slope), weighted ----------
fit_feats_w <- coxph(
  Surv(t_class, age_exit, event) ~ zlevel_tclass + zslope + female + strata(country),
  data = LM_lvl_w, weights = w_ic, ties = "efron"
)
cat("\n[Weighted features-only]\n")
cat(hr_line(fit_feats_w, "zlevel_tclass"), "\n")
cat(hr_line(fit_feats_w, "zslope"), "\n")

# ---------- C2) Label + features (incremental value of the label), weighted ----------
fit_label_vs_feats_w <- coxph(
  Surv(t_class, age_exit, event) ~ maint_conservative + zlevel_tclass + zslope + female + strata(country),
  data = LM_lvl_w, weights = w_ic, ties = "efron"
)
cat("\n[Weighted label + features]\n")
cat(hr_line(fit_label_vs_feats_w, "maint_conservativeTRUE"), "\n")
cat(hr_line(fit_label_vs_feats_w, "zlevel_tclass"), "\n")
cat(hr_line(fit_label_vs_feats_w, "zslope"), "\n")

# ---------- Likelihood-ratio test & AIC ----------
lr_test <- function(fit_small, fit_big) {
  ll0 <- as.numeric(logLik(fit_small))
  ll1 <- as.numeric(logLik(fit_big))
  df  <- attr(logLik(fit_big), "df") - attr(logLik(fit_small), "df")
  chisq <- 2 * (ll1 - ll0)
  p <- pchisq(chisq, df = df, lower.tail = FALSE)
  list(chisq = chisq, df = df, p = p)
}
cat("\nLR test: features-only vs label+features (weighted):\n")
print(lr_test(fit_feats_w, fit_label_vs_feats_w))

cat("\nAIC (features-only vs label+features):\n")
print(c(AIC(fit_feats_w), AIC(fit_label_vs_feats_w)))

# ---------- C3) Age subsets (≥70, ≥80), weighted ----------
LM_lvl_w70 <- LM_lvl_w[t_class >= 70]
if (nrow(LM_lvl_w70)) {
  fit_label_70_w <- coxph(Surv(t_class, age_exit, event) ~ maint_conservative + female + strata(country),
                          data = LM_lvl_w70, weights = w_ic, ties = "efron")
  cat("\n[Weighted maintainer effect ≥70]\n", hr_line(fit_label_70_w, "maint_conservativeTRUE"), "\n", sep="")
}

LM_lvl_w80 <- LM_lvl_w[t_class >= 80]
if (nrow(LM_lvl_w80)) {
  fit_label_80_w <- coxph(Surv(t_class, age_exit, event) ~ maint_conservative + female + strata(country),
                          data = LM_lvl_w80, weights = w_ic, ties = "efron")
  cat("\n[Weighted maintainer effect ≥80]\n", hr_line(fit_label_80_w, "maint_conservativeTRUE"), "\n", sep="")
}

# (Optional) save objects
# saveRDS(list(LM_lvl_w=LM_lvl_w, fit_feats_w=fit_feats_w, fit_label_vs_feats_w=fit_label_vs_feats_w),
#         file.path(PUB_DIR, "label_vs_features_models.rds"))




library(data.table); library(survival); library(ggplot2)

# 1) Is the label coded as we think? Crude rates + t_class by group
LM_lvl_w[, .(N=.N,
             deaths = sum(event),
             death_rate = mean(event),
             tclass_med = median(t_class),
             tclass_IQR = IQR(t_class),
             fu_med = median(age_exit - t_class),
             fu_IQR = IQR(age_exit - t_class)),
         by = maint_conservative][order(maint_conservative)]

# 2) KM by maintainer on time-since-classification (not age-scale)
sf <- survfit(Surv(age_exit - t_class, event) ~ maint_conservative, data = LM_lvl_w, weights = w_ic)
if (requireNamespace("survminer", quietly = TRUE)) print(survminer::ggsurvplot(sf, risk.table = TRUE))  # optional
# or base:
plot(sf, col=c("#D55E00","#0072B2"), xlab="Years since classification", ylab="Survival")

# 3) Fit on time-since-classification and adjust for baseline age (as covariate)
fit_tstudy <- coxph(Surv(age_exit - t_class, event) ~ maint_conservative + ns(t_class, df=4) +
                      female + strata(country), data = LM_lvl_w, weights = w_ic)
summary(fit_tstudy)

# 4) PH assumption on your age-scale model with label+features
ph <- try(cox.zph(fit_label_vs_feats_w))
print(ph);  # check the term and global p-values
# Optional: plot(ph)

# 5) Collinearity check (label vs features)
cor(LM_lvl_w[, .(maint = as.integer(maint_conservative), zlevel_tclass, zslope)],
    use="pairwise.complete.obs")

library(survival); library(splines)

# Safe time transform for tt(): uses attained age (t), avoids log(0)
tt_log <- function(x, t, ...) {
  tt <- log(pmax(t, 50))   # ages are >50 in your data
  as.numeric(x) * tt
}

fit_tvc <- coxph(
  Surv(t_class, age_exit, event) ~
    maint_conservative +
    zlevel_tclass + tt(zlevel_tclass) +  # time-varying effect for level
    zslope +                             # keep slope time-constant
    strata(country) + strata(female),    # handle PH for sex via stratification
  data    = LM_lvl_w[is.finite(zlevel_tclass) & is.finite(zslope)],
  weights = w_ic,
  ties    = "efron",
  tt      = tt_log
)

summary(fit_tvc)
try(cox.zph(fit_tvc))  # PH should look better now (errors on tt() models in some survival versions)

# --- Time-varying HR for zlevel_tclass over attained age ---
library(ggplot2)

# Extract coefficients and variance for the two terms:
b <- coef(fit_tvc)
V <- vcov(fit_tvc)

# Names should match; grab the two relevant betas
b0 <- b["zlevel_tclass"]
bt <- b["tt(zlevel_tclass)"]

# Build a grid of attained ages (the 't' in your Surv object)
age_grid <- seq(55, 90, by = 0.5)
logt <- log(pmax(age_grid, 50))

# Linear predictor contribution for a +1 SD in zlevel across age
lp <- b0 + bt * logt

# Delta method for SE: var = [1, logt] %*% V_sub %*% [1, logt]^T
Vsub <- V[c("zlevel_tclass","tt(zlevel_tclass)"),
          c("zlevel_tclass","tt(zlevel_tclass)")]
se <- sqrt( Vsub[1,1] + 2*logt*Vsub[1,2] + (logt^2)*Vsub[2,2] )

HR  <- exp(lp)
lo  <- exp(lp - 1.96*se)
hi  <- exp(lp + 1.96*se)

df_hr <- data.frame(age = age_grid, HR = HR, lo = lo, hi = hi)

# Plot (clean style similar to your other figs)
p_tvc <- ggplot(df_hr, aes(age, HR)) +
  geom_ribbon(aes(ymin = lo, ymax = hi), alpha = 0.15) +
  geom_line(linewidth = 1.2) +
  geom_hline(yintercept = 1, linetype = "dashed") +
  labs(x = "Attained age (years)",
       y = "Hazard ratio per +1 SD in level",
       title = "Time-varying effect of level at classification") +
  theme_minimal(base_size = 16) +
  theme(
    panel.grid = element_blank(),
    axis.line  = element_line(linewidth = 0.6, colour = "black"),
    axis.ticks = element_line(linewidth = 0.6)
  )

print(p_tvc)

fit_const <- coxph(Surv(t_class, age_exit, event) ~ maint_conservative +
                     zlevel_tclass + zslope + strata(country) + strata(female),
                   data = LM_lvl_w, weights = w_ic, ties = "efron")
lrt <- function(f0, f1){
  2*(as.numeric(logLik(f1)) - as.numeric(logLik(f0)))
}
chisq <- lrt(fit_const, fit_tvc); pval <- pchisq(chisq, df = 1, lower.tail = FALSE)
c(chisq = chisq, df = 1, p = pval)


# HR (+ 95% CI) for a +1 SD higher level at specific ages
hr_at_ages <- function(fit, ages, floor_age = 50) {
  b <- coef(fit); V <- vcov(fit)
  b0 <- b["zlevel_tclass"]
  bt <- b["tt(zlevel_tclass)"]
  Vsub <- V[c("zlevel_tclass","tt(zlevel_tclass)"),
            c("zlevel_tclass","tt(zlevel_tclass)")]
  logt <- log(pmax(ages, floor_age))
  lp   <- b0 + bt * logt
  se   <- sqrt(Vsub[1,1] + 2*logt*Vsub[1,2] + (logt^2)*Vsub[2,2])
  data.frame(
    age = ages,
    HR  = exp(lp),
    lo  = exp(lp - 1.96*se),
    hi  = exp(lp + 1.96*se)
  )
}

print( hr_at_ages(fit_tvc, c(60,70,80)) )

library(splines)
tt_ns <- function(x, t, ...) {
  Z <- ns(log(pmax(t, 55)), df = 2)          # 2 df is usually enough
  cbind(x * Z[,1], x * Z[,2])                # two basis interactions
}
fit_tvc_ns <- coxph(
  Surv(t_class, age_exit, event) ~ maint_conservative + zlevel_tclass +
    tt(zlevel_tclass) + zslope + strata(country) + strata(female),
  data = LM_lvl_w, weights = w_ic, ties = "efron",
  tt = tt_ns
)
# Compare to constant model (Δdf = 2 now)
chisq <- 2*(as.numeric(logLik(fit_tvc_ns)) - as.numeric(logLik(fit_const)))
pval  <- pchisq(chisq, df = 2, lower.tail = FALSE)
c(chisq = chisq, df = 2, p = pval)

# ------------------------------------------------------------------------------
# 2) Primary landmark Cox (attained-age time scale)
# ------------------------------------------------------------------------------
fit_primary <- coxph(Surv(t_class, age_exit, event) ~ maint_conservative + female,
                     data = LM, ties = "efron")
cat("\nPrimary (classification anchor):\n",
    hr_line(fit_primary, "maint_conservativeTRUE"), "\n",
    hr_line(fit_primary, "femaleFemale"), "\n", sep="")

# Country-stratified variant
fit_strat <- coxph(Surv(t_class, age_exit, event) ~ maint_conservative + female + strata(country),
                   data = LM, ties = "efron")
cat("\nPrimary + country strata:\n",
    hr_line(fit_strat, "maint_conservativeTRUE"), "\n",
    hr_line(fit_strat, "femaleFemale"), "\n", sep="")

# --------------------------------------------------------------------
# 3) Last-visit–anchored sensitivity (same cohort), with epsilon
# --------------------------------------------------------------------
# Rebuild the minimal frame for this analysis
LM_last <- merge(LM[, .(mergeid, maint_conservative, female, country, age_last)],
                 DEATH, by = "mergeid", all.x = TRUE)

# Ensure factors are set
if (!is.factor(LM_last$female)) {
  if (is.numeric(LM_last$female)) {
    LM_last[, female := factor(female, levels = c(0,1), labels = c("Male","Female"))]
  } else {
    LM_last[, female := factor(female)]
  }
}
LM_last[, country := factor(country)]

# --- Two-step assignment (don't reference a newly-created column in the same :=) ---
LM_last[, event := as.integer(is.finite(age_death) & age_death > age_last)]
LM_last[, age_exit := fifelse(event == 1L, age_death, age_last)]

# Epsilon to avoid zero-length intervals for coxph
eps <- 1/365  # one day in years
LM_last[event == 0L & age_exit <= age_last, age_exit := age_last + eps]
LM_last[event == 1L & (age_exit - age_last) <= (eps/10), age_exit := age_last + eps]

# Keep strictly positive intervals
LM_last <- LM_last[is.finite(age_last) & is.finite(age_exit) & age_exit > age_last]

cat("Last-visit anchor — rows:", nrow(LM_last),
    " events:", sum(LM_last$event == 1L, na.rm = TRUE),
    " censored:", sum(LM_last$event == 0L, na.rm = TRUE), "\n")

# Fit Cox (age time scale, last-visit anchored)
fit_last <- coxph(Surv(age_last, age_exit, event) ~ maint_conservative + female + strata(country),
                  data = LM_last, ties = "efron", timefix = FALSE)
fit_last_nostrata <- coxph(Surv(age_last, age_exit, event) ~ maint_conservative + female,
                           data = LM_last, ties = "efron", timefix = FALSE)

# Pretty lines
hr_line <- function(fit, term){
  s <- summary(fit); r <- s$coef[term, , drop = FALSE]
  HR <- exp(r[,"coef"]); SE <- r[,"se(coef)"]
  sprintf("%s: HR=%.3f (%.3f–%.3f), p=%s",
          term, HR,
          exp(r[,"coef"] - 1.96*SE),
          exp(r[,"coef"] + 1.96*SE),
          format.pval(r[,"Pr(>|z|)"], eps = 1e-3, digits = 2))
}

cat("\nLast-visit, country strata:\n",
    hr_line(fit_last, "maint_conservativeTRUE"), "\n",
    hr_line(fit_last, "femaleFemale"), "\n", sep = "")

cat("\nLast-visit, no strata:\n",
    hr_line(fit_last_nostrata, "maint_conservativeTRUE"), "\n",
    hr_line(fit_last_nostrata, "femaleFemale"), "\n", sep = "")

# (Optional) PH check
try(print(cox.zph(fit_last)))


# ------------------------------------------------------------------------------
# 4) Max-separation contrast (A0): Maint_Cons vs Lenient NonMaint
# ------------------------------------------------------------------------------
# Ensure lenient non-maintainer flag
if (!("nm_lenient" %in% names(id_tbl))) {
  id_tbl[, nm_lenient := FALSE]
  if ("slope_ts" %in% names(id_tbl))   id_tbl[is.finite(slope_ts) & slope_ts <= -0.10, nm_lenient := TRUE]
  if ("loo_lb_50" %in% names(id_tbl))  id_tbl[is.finite(loo_lb_50) & loo_lb_50 <= -0.10, nm_lenient := TRUE]
}
LM <- merge(LM, id_tbl[, .(mergeid, nm_lenient)], by="mergeid", all.x=TRUE)

# Keep all conservative maintainers + all lenient non-maintainers
LM_A <- LM[ maint_conservative == TRUE | nm_lenient == TRUE ]
LM_A[, group := factor(ifelse(maint_conservative, "Maint_Cons", "NonMaint_Len"),
                       levels=c("NonMaint_Len","Maint_Cons"))]

cat("\n[Contrast A0 counts]\n")
print(LM_A[, .(n=.N, events=sum(event), cens=sum(event==0)), by=group][order(group)])

fit_A0 <- coxph(Surv(t_class, age_exit, event) ~ group + female + strata(country),
                data = LM_A, ties = "efron")
cat(hr_line(fit_A0, "groupMaint_Cons"), "\n")

# Age-banded HRs (55–70, 70–80, 80–90, 90–100), stratified by country
LM_A[, age_band := cut(t_class, c(55,70,80,90,100), right = FALSE)]
BAND_A0 <- LM_A[!is.na(age_band), {
  f <- coxph(Surv(t_class, age_exit, event) ~ group + female + strata(country),
             data = .SD, ties = "efron")
  s <- summary(f)$coef["groupMaint_Cons",]
  data.table(HR = exp(s["coef"]),
             LCL = exp(s["coef"] - 1.96*s["se(coef)"]),
             UCL = exp(s["coef"] + 1.96*s["se(coef)"]),
             p = s["Pr(>|z|)"])
}, by = age_band]

# ------------------------------------------------------------------------------
# 5) Memory level and slope models (continuous)
# ------------------------------------------------------------------------------

# Helper: robust intercept per ID: b0 = median(y - slope*age)
robust_intercept <- function(age, y, slope) median(y - slope*age, na.rm = TRUE)

# Safety: make sure we have these helper tables from earlier; if not, build them
if (!exists("DEATH")) {
  DEATH <- df.eolbywave[is.finite(age_at_death),
                        .(mergeid, age_death = as.numeric(age_at_death))
  ][, .(age_death = max(age_death, na.rm=TRUE)), by = mergeid]
}
if (!exists("LAST")) {
  LAST  <- DT[is.finite(age), .(age_last = max(age)), by = mergeid]
}
if (!exists("COUNTRY")) {
  COUNTRY <- df.eolbywave[, .(country = names(sort(table(country_chr), decreasing=TRUE))[1L]),
                          by = mergeid]
}

# Core IDs used for cognitive trajectories (≥4 visits with memory)
core_ids <- DT[is.finite(age) & is.finite(recall_total), .N, by = mergeid][N >= 4, mergeid]

# Per-ID slope (prefer stored slope_ts in id_tbl) and robust intercept from raw DT
DD <- DT[mergeid %in% core_ids & is.finite(age) & is.finite(recall_total),
         .(mergeid, age, recall_total)]
SLOPE <- unique(id_tbl[mergeid %in% core_ids, .(mergeid, slope_ts)])
DD    <- SLOPE[DD, on="mergeid", nomatch=0]
B0    <- DD[, .(b0 = robust_intercept(age, recall_total, slope_ts)), by = mergeid]
LEV   <- merge(SLOPE, B0, by="mergeid")

# Classification age (t_class) = observed visit closest to age_med (core only)
VCLS_core <- nearest_to_age_med(
  id_tbl[mergeid %in% core_ids, .(mergeid, age_med)],
  DT[mergeid %in% core_ids & is.finite(age), .(mergeid, age)]
)

# Join pieces; compute level at t_class and at age 70
LEV1 <- merge(LEV, VCLS_core, by="mergeid", all.x=TRUE)
LEV1[, level_at_tclass := b0 + slope_ts * t_class]
LEV1[, level_at_70     := b0 + slope_ts * 70]

# Build landmark frame for level/slope analyses (start = t_class)
LM_lvl <- merge(LEV1, DEATH,   by="mergeid", all.x=TRUE)
LM_lvl <- merge(LM_lvl, LAST,  by="mergeid", all.x=TRUE)
LM_lvl <- merge(LM_lvl, COUNTRY, by="mergeid", all.x=TRUE)
cov_cols <- intersect(c("female","isced1997_r","sphus","chronic_mod","adla","iadlza"),
                      names(id_tbl))
LM_lvl <- merge(LM_lvl, id_tbl[, c("mergeid", cov_cols), with = FALSE],
                by="mergeid", all.x=TRUE)

# Two-step: event then age_exit (DO NOT combine in one :=)
LM_lvl[, event := as.integer(is.finite(age_death) & age_death > t_class)]
LM_lvl[, age_exit := fifelse(event == 1L, age_death, age_last)]

# Keep valid intervals and variables we need
LM_lvl <- LM_lvl[
  is.finite(t_class) & is.finite(age_exit) & age_exit > t_class &
    is.finite(level_at_tclass) & !is.na(female)
]

# Country & sex as factors
LM_lvl[, country := factor(country)]
LM_lvl[, female  := factor(female, levels=c(0,1), labels=c("Male","Female"))]

# Z-standardize predictors
LM_lvl[, zlevel_tclass := as.numeric(scale(level_at_tclass))]
LM_lvl[, zlevel_70     := as.numeric(scale(level_at_70))]
LM_lvl[, zslope        := as.numeric(scale(slope_ts))]

# Helper to print neat HR lines
hr_line <- function(fit, term){
  s <- summary(fit); r <- s$coef[term, , drop = FALSE]
  HR <- exp(r[,"coef"]); SE <- r[,"se(coef)"]; p <- r[,"Pr(>|z|)"]
  sprintf("%s: HR=%.3f (%.3f–%.3f), p=%s",
          term, HR,
          exp(r[,"coef"] - 1.96*SE),
          exp(r[,"coef"] + 1.96*SE),
          format.pval(p, eps = 1e-3, digits = 2))
}

cat("\n[Level/slope landmark dataset] Rows:", nrow(LM_lvl),
    " | events:", sum(LM_lvl$event),
    " | censored:", sum(LM_lvl$event==0), "\n")

# ---------------------------
# 5a) Level at classification age (sex-adjusted, country-stratified)
# ---------------------------
fit_lvl_tclass <- coxph(Surv(t_class, age_exit, event) ~ zlevel_tclass + female + strata(country),
                        data = LM_lvl, ties = "efron")
cat("\nLevel @ t_class (per SD), sex-adjusted + country strata:\n",
    hr_line(fit_lvl_tclass, "zlevel_tclass"), "\n", sep="")

# Adjusted variant (education/health/function if available)
covars <- intersect(c("isced1997_r","sphus","chronic_mod","adla","iadlza"), names(LM_lvl))
if (length(covars)) {
  form_adj_t <- as.formula(
    paste("Surv(t_class, age_exit, event) ~ zlevel_tclass + female +",
          paste(covars, collapse=" + "), "+ strata(country)")
  )
  fit_lvl_tclass_adj <- coxph(form_adj_t, data = LM_lvl, ties = "efron")
  cat("Level @ t_class (per SD), adjusted:\n",
      hr_line(fit_lvl_tclass_adj, "zlevel_tclass"), "\n", sep="")
}

# ---------------------------
# 5b) Level at common age 70 (sex-adjusted, country-stratified)
# ---------------------------
LM70 <- LM_lvl[is.finite(zlevel_70)]
if (nrow(LM70)) {
  fit_lvl_70 <- coxph(Surv(t_class, age_exit, event) ~ zlevel_70 + female + strata(country),
                      data = LM70, ties = "efron")
  cat("\nLevel @ age 70 (per SD), sex-adjusted + country strata:\n",
      hr_line(fit_lvl_70, "zlevel_70"), "\n", sep="")
  if (length(covars)) {
    form_adj_70 <- as.formula(
      paste("Surv(t_class, age_exit, event) ~ zlevel_70 + female +",
            paste(covars, collapse=" + "), "+ strata(country)")
    )
    fit_lvl_70_adj <- coxph(form_adj_70, data = LM70, ties = "efron")
    cat("Level @ age 70 (per SD), adjusted:\n",
        hr_line(fit_lvl_70_adj, "zlevel_70"), "\n", sep="")
  }
}

# ---------------------------
# 5c) Joint model: Level (t_class) + Slope (per SD)
# ---------------------------
fit_both <- coxph(Surv(t_class, age_exit, event) ~ zlevel_tclass + zslope + female + strata(country),
                  data = LM_lvl, ties = "efron")
cat("\nJoint model (Level @ t_class + Slope, per SD):\n",
    hr_line(fit_both, "zlevel_tclass"), "\n",
    hr_line(fit_both, "zslope"), "\n", sep="")

# ---------------------------
# 5d) Within-age-band standardization (optional robustness)
# ---------------------------
LM_lvl[, age_band := cut(t_class, c(50,60,70,80,90,100), right = FALSE)]
LM_lvl[, zlevel_within := ave(level_at_tclass, age_band, FUN = function(x) as.numeric(scale(x)))]
fit_within <- coxph(Surv(t_class, age_exit, event) ~ zlevel_within + female + strata(country),
                    data = LM_lvl[is.finite(zlevel_within)], ties = "efron")
cat("\nWithin-age-band level (per SD), sex-adjusted + country strata:\n",
    hr_line(fit_within, "zlevel_within"), "\n", sep = "")


# ------------------------------------------------------------------------------
# 6) Retention & Any-attrition KMs (years since classification)
# ------------------------------------------------------------------------------
# Build per-ID terminal record
TERM <- Reduce(function(x,y) merge(x, y, by="mergeid", all.x=TRUE),
               list(VCLS[, .(mergeid, t_class, maint_conservative, female)],
                    LAST, DEATH, COUNTRY))
TERM <- TERM[is.finite(t_class) & is.finite(age_last) & age_last >= t_class]
TERM[, `:=`(
  terminal_death   = as.integer(is.finite(age_death) & age_death > age_last),
  terminal_dropout = as.integer(!is.finite(age_death) | age_death <= age_last),
  time_to_last     = pmax(0, age_last - t_class),
  time_to_death    = ifelse(is.finite(age_death), pmax(0, age_death - t_class), NA_real_)
)]
TERM[, group := factor(ifelse(maint_conservative, "Maintainer (Conservative)", "Non-maintainer"),
                       levels = c("Non-maintainer","Maintainer (Conservative)"))]

# Retention (event=dropout; death censored)
RET <- copy(TERM)
RET[, time_ret := fifelse(terminal_death==1L & is.finite(time_to_death),
                          time_to_death, time_to_last)]
RET[, event_ret := as.integer(terminal_dropout == 1L)]
RET <- RET[time_ret > 0]
sf_ret <- survfit(Surv(time_ret, event_ret) ~ group, data = RET)

# Any-attrition (event = death OR dropout)
ATT <- copy(TERM)
ATT[, time_any := fifelse(is.finite(time_to_death),
                          pmin(time_to_death, time_to_last),
                          time_to_last)]
ATT[, event_any := as.integer(terminal_death==1L | terminal_dropout==1L)]
ATT <- ATT[time_any > 0]
sf_any <- survfit(Surv(time_any, event_any) ~ group, data = ATT)

# 1/3/5-year point summaries
km_points <- function(sf, tt = c(1,3,5)){
  s <- summary(sf, times = tt)
  data.table(
    group = sub("^group=", "", s$strata),
    t_years = s$time, surv = s$surv, lcl = s$lower, ucl = s$upper
  )
}
RET_pts <- km_points(sf_ret)[, .(
  Group = group, Time_years = t_years,
  Retention_pct = sprintf("%.1f (%.1f–%.1f)", 100*surv, 100*lcl, 100*ucl)
)]
ANY_pts <- km_points(sf_any)[, .(
  Group = group, Time_years = t_years,
  AnyAttrition_pct = sprintf("%.1f (%.1f–%.1f)", 100*(1-surv), 100*(1-ucl), 100*(1-lcl))
)]
cat("\n[Retention 1/3/5y]\n"); print(RET_pts[order(Group, Time_years)])
cat("\n[Any attrition 1/3/5y]\n"); print(ANY_pts[order(Group, Time_years)])

# ------------------------------------------------------------------------------
# 7) Figures  
# ------------------------------------------------------------------------------

# Global font scale (unchanged from your current values)
FONT_BASE  <- 10
FONT_TITLE <- 11
FONT_AXIS  <- 9
FONT_LEG   <- 9
FONT_STRIP <- 9

theme_set(
  theme_minimal(base_size = FONT_BASE) +
    theme(
      text         = element_text(colour = "black"),
      plot.title   = element_text(size = FONT_TITLE, face = "plain", hjust = 0, colour = "black"),
      axis.title   = element_text(size = FONT_AXIS, colour = "black"),
      axis.text    = element_text(size = FONT_AXIS, colour = "black"),
      legend.title = element_text(size = FONT_LEG,  colour = "black"),
      legend.text  = element_text(size = FONT_LEG,  colour = "black"),
      strip.text   = element_text(size = FONT_STRIP, colour = "black"),
      panel.grid   = element_blank(),
      axis.line    = element_line(linewidth = 0.5, colour = "black"),
      axis.ticks   = element_line(colour = "black")
    )
)


# ---- FIGURE 1: Forest (Level, Slope, Label) with bright colors ----
suppressPackageStartupMessages({ library(data.table); library(ggplot2) })

pick_row <- function(fit, term, nice){
  s <- summary(fit)$coef[term, , drop=FALSE]
  data.table(
    term_nice = nice,
    HR   = exp(s[,"coef"]),
    LCL  = exp(s[,"coef"] - 1.96*s[,"se(coef)"]),
    UCL  = exp(s[,"coef"] + 1.96*s[,"se(coef)"])
  )
}

# Build rows (unchanged)
row_lvl   <- pick_row(fit_feats_w, "zlevel_tclass", "Level (per SD @ t_class)")
row_slope <- pick_row(fit_feats_w, "zslope",        "Slope (per SD)")
row_lab   <- pick_row(fit_ipcw,    "maint_conservativeTRUE", "Maintainer (IPCW, stratified)")

FOREST <- rbindlist(list(row_lvl, row_slope, row_lab))

# New: display-friendly labels
FOREST[, term_disp := fcase(
  term_nice == "Level (per SD @ t_class)",       "Level",
  term_nice == "Slope (per SD)",                 "Slope",
  term_nice == "Maintainer (IPCW, stratified)",  "Maintainer",
  rep(TRUE, .N),                                 term_nice
)]
FOREST[, term_disp := factor(term_disp, levels = rev(c("Level","Slope","Maintainer")))]

# Matching cheerful palette for the simple labels
cols_happy_disp <- c(
  "Level"      = "green",
  "Slope"      = "red",
  "Maintainer" = "#1f77b4"
)

p_forest <- ggplot(FOREST, aes(x = term_disp, y = HR, color = term_disp)) +
  geom_hline(yintercept = 1, linetype = "dashed") +
  geom_pointrange(aes(ymin = LCL, ymax = UCL), size = 0.9, linewidth = 0.6) +
  coord_flip() +
  scale_y_log10() +
  scale_color_manual(values = cols_happy_disp, guide = "none") +
  labs(x = NULL, y = "Hazard ratio", title = "") +
  theme(panel.grid.minor = element_blank())


ggsave(file.path(PUB_DIR, "fig1_forest_level_slope_label.png"),
       p_forest, width = 9, height = 5, units = "in", dpi = 300, bg = "white")
ggsave(file.path(PUB_DIR, "fig1_forest_level_slope_label.pdf"),
       p_forest, width = 9, height = 5, units = "in", device = cairo_pdf, bg = "white")


# ---- FIGURE 2A: Maintainer HRs by classification-age band (weighted) ----
# Uses BAND_W (built when the age-band analyses have been run interactively);
# skipped automatically if BAND_W is not present.
maint_col <- "#1f77b4"

if (exists("BAND_W")) {
  BAND_W2 <- copy(BAND_W)
  BAND_W[, age_band := factor(as.character(age_band),
                              levels = c("[55,70)","[70,80)","[80,90)","[90,100)"))]

  p_band <- ggplot(BAND_W, aes(x = age_band, y = HR)) +
    geom_hline(yintercept = 1, linetype = "dashed") +
    geom_errorbar(aes(ymin = LCL, ymax = UCL), width = 0.15, linewidth = 0.7, color = maint_col) +
    geom_point(shape = 21, size = 3.8, stroke = 0.9, color = maint_col, fill = maint_col) +
    coord_flip() +
    scale_y_log10() +
    labs(x = "Classification age band (years)", y = "Hazard ratio",
         title = "") +
    theme(panel.grid.minor = element_blank())
}

# ---- FIGURE 2B: IPCW-weighted survival curves: Maint_Cons vs Lenient NonMaint ----
suppressPackageStartupMessages({ library(survival) })

# ---- Clean two-curve survival plot (country as covariate, not strata) ----
# Build the same A0 contrast frame with weights if you haven't already:
if (!"nm_lenient" %in% names(id_tbl)) {
  id_tbl[, nm_lenient := FALSE]
  if ("slope_ts" %in% names(id_tbl))   id_tbl[is.finite(slope_ts) & slope_ts <= -0.10, nm_lenient := TRUE]
  if ("loo_lb_50" %in% names(id_tbl))  id_tbl[is.finite(loo_lb_50) & loo_lb_50 <= -0.10, nm_lenient := TRUE]
}
# Factor with human-readable labels
LMwA <- merge(LMw, unique(id_tbl[, .(mergeid, nm_lenient)]), by="mergeid", all.x=TRUE)
LMwA <- LMwA[maint_conservative == TRUE | nm_lenient == TRUE]
LMwA[, group := factor(
  ifelse(maint_conservative, "Maintainer", "Non-maintainer"),
  levels = c("Non-maintainer","Maintainer"))
]

# Fit with country as covariate (unchanged idea)
fit_ipcw_groups_cov <- coxph(
  Surv(t_class, age_exit, event) ~ group + female + country,
  data = LMwA, weights = w_ic, ties = "efron"
)

# Typical profile for prediction (modal sex & country)
ref_female  <- names(sort(table(LMwA$female),  decreasing = TRUE))[1]
ref_country <- names(sort(table(LMwA$country), decreasing = TRUE))[1]
NDg <- data.frame(
  group   = factor(c("Non-maintainer","Maintainer"), levels = levels(LMwA$group)),
  female  = factor(ref_female,  levels = levels(LMwA$female)),
  country = factor(ref_country, levels = levels(LMwA$country))
)

sf_g_clean <- survfit(fit_ipcw_groups_cov, newdata = NDg)

DTg <- data.table(
  time  = rep(sf_g_clean$time, 2L),
  surv  = c(sf_g_clean$surv[,1], sf_g_clean$surv[,2]),
  group = rep(levels(LMwA$group), each = length(sf_g_clean$time))
)

p_surv <- ggplot(DTg, aes(time, surv, color = group)) +
  geom_step(linewidth = 1.1) +
  scale_color_manual(
    values = c("Non-maintainer"="#ff7f0e", "Maintainer"="#1f77b4"),
    name = NULL
  ) +
  labs(x = "Age", y = "Survival probability", title = "") +
  theme(legend.position = "bottom", panel.grid.minor = element_blank())


# ---- Arrange and export (side-by-side; needs p_band from the age-band block) ----
suppressPackageStartupMessages(library(cowplot))
if (exists("p_band")) {
fig2 <- cowplot::plot_grid(p_band, p_surv, nrow = 1, rel_widths = c(1, 1.2), align = "h")
ggsave(file.path(PUB_DIR, "fig2_ageband_and_group_survival.png"),
       fig2, width = 12, height = 5.5, units = "in", dpi = 300, bg = "white")
ggsave(file.path(PUB_DIR, "fig2_ageband_and_group_survival.pdf"),
       fig2, width = 12, height = 5.5, units = "in", device = cairo_pdf, bg = "white")
}



# ---- Merge into one 3-panel figure (A: Forest, B: Age-banded, C: Survival) ----
suppressPackageStartupMessages(library(patchwork))

if (exists("p_band")) {
p_forest2 <- p_forest + theme(legend.position = "none")
p_band2   <- p_band   + theme(legend.position = "none")
p_surv2   <- p_surv   + theme(legend.position = "bottom")

fig3 <- (p_forest2 | p_band2 | p_surv2) +
  plot_layout(widths = c(1, 1, 1.25), guides = "collect") +
  plot_annotation(
    tag_levels = "A",
    theme = theme(
      legend.position = "bottom",
      plot.tag = element_text(size = FONT_TITLE, face = "plain", hjust = 0)
    )
  )

# Save (same sizes you used)
w_in <- 17.8/2.54
h_in <- (17.8*0.60)/2.54

ggsave(file.path(PUB_DIR, "fig_all_three_panels.png"),
       fig3, width = w_in, height = h_in, units = "in", dpi = 600, bg = "white")

ggsave(file.path(PUB_DIR, "fig_all_three_panels.pdf"),
       fig3, width = w_in, height = h_in, units = "in", device = cairo_pdf, bg = "white")
}




# ------------------------------------------------------------------------------
# 9) Compact tables used in text (last-visit anchor summary)
# ------------------------------------------------------------------------------
to_row <- function(fit, term, label){
  s <- summary(fit)$coef
  co <- s[term, "coef"]; se <- s[term, "se(coef)"]; p  <- s[term, "Pr(>|z|)"]
  data.frame(
    Model   = label,
    Term    = term,
    HR      = round(exp(co), 3),
    LCL95   = round(exp(co - 1.96*se), 3),
    UCL95   = round(exp(co + 1.96*se), 3),
    p_value = signif(p, 3),
    N       = fit$n,
    Events  = fit$nevent,
    check.names = FALSE
  )
}
tab_last <- rbind(
  to_row(fit_last,          "maint_conservativeTRUE", "Last-visit, country strata"),
  to_row(fit_last_nostrata, "maint_conservativeTRUE", "Last-visit, no strata")
)
cat("\n[Last-visit anchor table]\n"); print(tab_last, row.names = FALSE)

# ==============================================================================
# End
# ==============================================================================





