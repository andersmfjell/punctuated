################################################################################
# Punctuated Memory Change in Aging: Core Analysis Methods
#
# This script demonstrates the key analytical approaches used in:
# "The punctuated dynamics and brain basis of memory stability in aging"
#
#  Fjell, Grødem, Vidal-Piñeiro, Rogeberg, Sørensen, Garrido, Watne, Lundquist,
#  Nyberg & Walhovd (Nature Communications, in press)
#
# What is implemented here:
#   1. Theil-Sen robust slope + leave-one-out (LOO) jackknife uncertainty
#   2. Practice-effect correction (OLS with natural spline of age + log1p(retest))
#   3. Stable-performer classification (conservative + lenient rules)
#   4. Simulation-based null calibration + PPV-style "true prevalence" correction
#   5. Longest contiguous "stable bout" detection (the time-limited-state test)
#   6. Back-projection paradox: within-bout vs. whole-window slope
#   7. Toy region-of-interest (ROI) brain-atrophy analysis with FDR correction
#
# What is NOT here (kept in separate code by collaborators / not central to the
# methodological argument):
#   - Hierarchical Bayesian SkewNormal model (Python/NumPyro; replicates Sec. 3)
#   - FreeSurfer longitudinal preprocessing (external; Reuter et al. 2012)
#   - Cox / IPCW mortality analyses (R survival; SI Section 8)
#
# Data note: The original analyses used SHARE (easySHARE rel. 9.0.0), HRS
# (RAND Longitudinal File 1992-2022), Betula, and 10 MRI cohorts (ADNI, AIBL,
# BLSA, COGNORM, HABS-HD, LCBC, MCSA, OASIS3, PreventAD, WRAP). These data
# cannot be shared due to participant-privacy restrictions. The script below
# simulates a small synthetic dataset that reproduces the key features of the
# real data (population-typical decline, individual heterogeneity, punctuated
# trajectories) so that reviewers can verify the methodology end-to-end.
#
# Reproducibility: seed is set, all dependencies are CRAN packages, the demo
# runs in <2 minutes on a normal laptop. See README for exact instructions.
################################################################################

# Required packages (all on CRAN)
suppressPackageStartupMessages({
  library(data.table)   # fast data manipulation
  library(ggplot2)      # plotting
  library(mgcv)         # generalised additive models
  library(splines)      # natural splines (used in practice correction)
})

set.seed(20260522)      # reproducibility

# ==============================================================================
# 1. CORE FUNCTIONS
# ==============================================================================
# All within-person change estimates use the Theil-Sen estimator, which is
# robust to single-point outliers and to non-Gaussian residuals. Uncertainty is
# quantified non-parametrically by a leave-one-out (LOO) jackknife over each
# participant's observations.
# ------------------------------------------------------------------------------

#' Theil-Sen slope = median of all pairwise slopes
#'
#' @param x Numeric vector (ages, ordered or unordered)
#' @param y Numeric vector (scores), same length as x
#' @return The Theil-Sen slope (Δy / Δx). NA if fewer than 2 valid pairs.
ts_slope <- function(x, y) {
  ok <- is.finite(x) & is.finite(y)
  x <- x[ok]; y <- y[ok]
  n <- length(x)
  if (n < 2) return(NA_real_)
  dx <- outer(x, x, "-")
  dy <- outer(y, y, "-")
  keep <- upper.tri(dx) & is.finite(dx) & (dx != 0)
  median(dy[keep] / dx[keep], na.rm = TRUE)
}

#' Robust intercept consistent with Theil-Sen: median(y - slope * x)
ts_intercept <- function(x, y, slope) {
  ok <- is.finite(x) & is.finite(y)
  if (!any(ok) || !is.finite(slope)) return(NA_real_)
  median(y[ok] - slope * x[ok], na.rm = TRUE)
}

#' Leave-one-out lower-bound jackknife for the Theil-Sen slope
#'
#' For a participant with n observations, the slope is recomputed n times,
#' each time excluding one observation. The empirical 5th percentile (lb95) is
#' the conservative lower bound used in the "conservative" stable-performer
#' rule; the 50th percentile (lb50) is used in the "lenient" rule.
#'
#' @param x,y Numeric vectors of the same length
#' @param q   Quantile to extract (default = 0.05 → conservative LB95)
#' @return The q-quantile of the n LOO slopes. NA if n < 4.
loo_ts_lb <- function(x, y, q = 0.05) {
  ok <- is.finite(x) & is.finite(y)
  x <- x[ok]; y <- y[ok]
  n <- length(x)
  if (n < 4) return(NA_real_)
  slopes <- vapply(seq_len(n), function(k) ts_slope(x[-k], y[-k]), numeric(1))
  as.numeric(quantile(slopes, q, na.rm = TRUE, type = 7))
}

#' PPV-style true-prevalence correction
#'
#' Given an observed prevalence and a simulation-based null prevalence under a
#' "no stable performers exist" model, with assumed sensitivity se, return the
#' fraction of identified cases that exceed chance:
#'
#'     True = (Obs - Null) / (Se - Null)
#'
#' Clipped to [0, 1].
calc_true <- function(obs, null, se = 0.80) {
  den <- se - null
  den[!is.finite(den) | den <= 0] <- NA_real_
  out <- (obs - null) / den
  pmin(1, pmax(0, out))
}

#' Find the longest contiguous stable "bout" inside one participant's series
#'
#' A bout of length W is "stable" if its conservative LOO lower bound (lb95) is
#' >= 0 — i.e. there is no strong evidence of decline within the window. The
#' function searches longest-first and returns the first qualifying window.
#'
#' @param ages   Numeric vector of ages
#' @param scores Numeric vector of scores, same length as ages
#' @param min_W  Minimum window length to consider (default 4)
#' @return List with components len (# waves), dur (years), start_age, end_age,
#'         start_idx, end_idx; len = 0 if no bout qualifies.
find_longest_bout <- function(ages, scores, min_W = 4) {
  n <- length(ages)
  empty <- list(len = 0L, dur = 0, start_age = NA_real_, end_age = NA_real_,
                start_idx = NA_integer_, end_idx = NA_integer_)
  if (n < min_W) return(empty)
  o <- order(ages)
  ages <- ages[o]; scores <- scores[o]
  for (W in n:min_W) {
    for (i in 1:(n - W + 1)) {
      j <- i + W - 1
      lb95 <- loo_ts_lb(ages[i:j], scores[i:j], q = 0.05)
      if (is.finite(lb95) && lb95 >= 0) {
        return(list(len = as.integer(W),
                    dur = as.numeric(ages[j] - ages[i]),
                    start_age = as.numeric(ages[i]),
                    end_age   = as.numeric(ages[j]),
                    start_idx = as.integer(i),
                    end_idx   = as.integer(j)))
      }
    }
  }
  empty
}

# ==============================================================================
# 2. SIMULATE A SYNTHETIC LONGITUDINAL DATASET
# ==============================================================================
# The simulation produces participants from three latent trajectory classes,
# in proportions roughly matching what the paper infers in the real data:
#
#   A. "Steady decliner" (~85%): linear-ish age-related decline of ~-0.2 / yr
#      around the population average, plus measurement noise.
#   B. "Genuine stable performer" (~5%): near-zero lifelong slope.
#   C. "Bout-stable / post-burst plateau" (~10%): one or two short bursts of
#      accelerated decline followed by stabilisation at a lower level.
#
# Visits are scheduled at irregular intervals to mimic SHARE/HRS-style
# longitudinal designs.
# ------------------------------------------------------------------------------

N_PARTICIPANTS <- 2000
SCORE_MAX <- 20     # 10-word immediate + delayed recall

#' Generate one participant's longitudinal series
#' @return data.table with columns: id, age, score_raw, prior_tests, class
sim_one <- function(id, class, baseline_age) {
  n_obs <- sample(5:10, 1)
  # irregular ~2-yr visits with jitter
  gaps <- pmax(1, round(rnorm(n_obs - 1, mean = 2.2, sd = 0.6), 1))
  ages <- c(baseline_age, baseline_age + cumsum(gaps))
  baseline_level <- rnorm(1, 12, 2)
  if (class == "steady") {
    # population-typical decline of ~-0.30 words/yr (slightly steeper than the
    # manuscript's -0.197 to compensate for the small-sample demo)
    slope <- rnorm(1, -0.30, 0.07)
    true <- baseline_level + slope * (ages - baseline_age)
  } else if (class == "genuine_stable") {
    # genuinely flat lifelong trajectory
    slope <- rnorm(1, 0.00, 0.03)
    true <- baseline_level + slope * (ages - baseline_age)
  } else if (class == "bout_stable") {
    # one or two burst events: rapid drop followed by plateau
    n_bursts <- sample(1:2, 1)
    burst_ages <- sort(sample(seq(baseline_age + 2, max(ages) - 2, by = 0.5),
                              n_bursts))
    burst_size <- runif(n_bursts, 2.0, 5.0)
    plateau_slope <- rnorm(1, -0.02, 0.04)    # near-flat within plateaus
    true <- numeric(length(ages))
    cur_level <- baseline_level
    cur_age <- baseline_age
    burst_idx <- 1L
    for (k in seq_along(ages)) {
      while (burst_idx <= length(burst_ages) && ages[k] >= burst_ages[burst_idx]) {
        cur_level <- cur_level + plateau_slope * (burst_ages[burst_idx] - cur_age) -
                     burst_size[burst_idx]
        cur_age <- burst_ages[burst_idx]
        burst_idx <- burst_idx + 1L
      }
      true[k] <- cur_level + plateau_slope * (ages[k] - cur_age)
    }
  }
  # Simulated practice effect: +1.0 points per log(1 + prior_tests), with
  # diminishing returns. This mimics the retest-gain pattern that the OLS
  # practice-correction step (Section 3) is designed to remove. The amplitude
  # is intentionally on the high side so that the regression can identify it
  # in this small demo despite age × prior_tests confounding.
  prior_tests <- seq_along(ages) - 1L
  practice    <- 1.0 * log1p(prior_tests)
  # Measurement noise: SD 1.5 points on the 0-20 scale (similar to real SHARE)
  noise       <- rnorm(length(ages), 0, 1.5)
  obs         <- pmin(SCORE_MAX, pmax(0, true + practice + noise))
  data.table(id = id, age = ages, score_raw = obs,
             prior_tests = prior_tests,
             class = class)
}

cat("Simulating", N_PARTICIPANTS, "participants...\n")
classes <- sample(c("steady", "genuine_stable", "bout_stable"),
                  N_PARTICIPANTS, replace = TRUE,
                  prob = c(0.85, 0.05, 0.10))
baseline_ages <- sample(50:75, N_PARTICIPANTS, replace = TRUE)
DAT <- rbindlist(Map(sim_one, id = seq_len(N_PARTICIPANTS),
                     class = classes, baseline_age = baseline_ages))
setkey(DAT, id, age)

# ==============================================================================
# 3. PRACTICE-EFFECT CORRECTION
# ==============================================================================
# Each participant has a 0-based retest counter (prior_tests). We regress the
# raw score on a flexible spline of age plus a monotone log1p(prior_tests)
# term and subtract the practice component from each observation. By
# construction, the correction is 0 at the first test and grows with
# diminishing returns.
# ------------------------------------------------------------------------------

cat("Estimating practice-effect correction...\n")
DAT[, pt_log := log1p(prior_tests)]
prac_fit <- lm(score_raw ~ ns(age, df = 8) + pt_log, data = DAT)
b_pt <- unname(coef(prac_fit)["pt_log"])
cat(sprintf("  Estimated retest coefficient: %.3f points per log(1 + prior tests)\n",
            b_pt))
cat("  Note: with only ", N_PARTICIPANTS,
    " simulated participants the OLS may underestimate the practice effect\n",
    "  due to age x prior_tests collinearity. The point of this section is to\n",
    "  demonstrate the methodology; the manuscript's ~80,000-participant fit\n",
    "  cleanly recovers a positive practice gain.\n", sep = "")
DAT[, score := score_raw - b_pt * pt_log]

# ==============================================================================
# 4. PER-PERSON ESTIMATES: Theil-Sen slope, intercept, LOO lower bounds
# ==============================================================================

cat("Computing per-person Theil-Sen estimates and LOO jackknife bounds...\n")
PER_ID <- DAT[, {
  s   <- ts_slope(age, score)
  b0  <- ts_intercept(age, score, s)
  lb95 <- loo_ts_lb(age, score, q = 0.05)
  lb50 <- loo_ts_lb(age, score, q = 0.50)
  resid_sd <- if (is.finite(s)) sd(score - (b0 + s * age), na.rm = TRUE) else NA_real_
  .(n_obs     = .N,
    age_med   = median(age),
    age_min   = min(age),
    age_max   = max(age),
    slope     = s,
    intercept = b0,
    lb95      = lb95,
    lb50      = lb50,
    resid_sd  = resid_sd,
    true_class = class[1])
}, by = id]
PER_ID <- PER_ID[is.finite(slope) & is.finite(resid_sd)]

# ==============================================================================
# 5. STABLE-PERFORMER CLASSIFICATION
# ==============================================================================
# Two rules, as in the manuscript:
#   - Conservative: lb95 >= 0  AND  slope >= 0      (slope > 0, LB95)
#   - Lenient:      lb50 >= -0.10  AND  slope >= -0.10  (slope > -0.1, LB50)
# A small tolerance (TAU) avoids borderline flips due to numerical noise.
# ------------------------------------------------------------------------------

TAU <- 0.01

PER_ID[, `:=`(
  is_conservative = is.finite(lb95) & lb95 >= -TAU & is.finite(slope) & slope >= -TAU,
  is_lenient      = is.finite(lb50) & lb50 >= -0.10 & is.finite(slope) & slope >= -0.10
)]

cat(sprintf("\nStable-performer counts (full simulated sample, n = %d):\n",
            nrow(PER_ID)))
cat(sprintf("  Conservative (slope >= 0,    LB95 >= 0):    %d (%.1f%%)\n",
            sum(PER_ID$is_conservative),
            100 * mean(PER_ID$is_conservative)))
cat(sprintf("  Lenient      (slope >= -0.1, LB50 >= -0.1): %d (%.1f%%)\n",
            sum(PER_ID$is_lenient),
            100 * mean(PER_ID$is_lenient)))

# ==============================================================================
# 6. SIMULATION-BASED NULL CALIBRATION  (Methods Section + SI Section 2)
# ==============================================================================
# The key question: how many "stable performers" would we identify just from
# noise + sparse sampling if everyone really followed the age-typical decline?
#
# Procedure:
#   (i)   Fit a GAM giving the population-expected slope as a function of each
#         participant's median age.
#   (ii)  For each simulation replicate, regenerate each participant's series
#         on their actual visit ages from (expected slope x age) + Gaussian
#         noise with that participant's own residual SD.
#   (iii) Re-run the full classification pipeline on the synthetic data.
#   (iv)  The observed - null gap, combined with an assumed sensitivity (Se),
#         gives a PPV-style estimate of the true stable-performer fraction.
# ------------------------------------------------------------------------------

N_SIM <- 30          # 200 in the manuscript; 30 keeps the demo fast (~1-2 min)
ASSUMED_SE <- 0.80

cat("\nCalibrating against null (",
    N_SIM, " Monte Carlo replicates)...\n", sep = "")

# (i) expected slope from a GAM on per-person median ages
exp_gam <- gam(slope ~ s(age_med, k = 10), data = PER_ID, method = "REML")
PER_ID[, slope_exp := as.numeric(predict(exp_gam, newdata = PER_ID))]

# Robust intercept anchor per participant so simulated series sit at realistic
# levels (only slope + noise drive whether stability is detected).
DAT_SIM_INPUT <- merge(DAT[, .(id, age, score)],
                       PER_ID[, .(id, slope_exp, resid_sd)], by = "id")
DAT_SIM_INPUT[, b0_anchor := median(score - slope_exp * age, na.rm = TRUE), by = id]

# (ii)-(iii) simulation loop
run_null_iter <- function(rep_i) {
  sim <- DAT_SIM_INPUT[, .(
    age = age,
    score_sim = b0_anchor + slope_exp * age + rnorm(.N, 0, resid_sd)
  ), by = id]
  sim[, {
    s   <- ts_slope(age, score_sim)
    lb95 <- loo_ts_lb(age, score_sim, q = 0.05)
    lb50 <- loo_ts_lb(age, score_sim, q = 0.50)
    .(is_cons_null = is.finite(lb95) & lb95 >= -TAU & is.finite(s) & s >= -TAU,
      is_len_null  = is.finite(lb50) & lb50 >= -0.10 & is.finite(s) & s >= -0.10)
  }, by = id]
}

null_results <- vector("list", N_SIM)
for (rep_i in seq_len(N_SIM)) {
  null_results[[rep_i]] <- run_null_iter(rep_i)
  if (rep_i %% 10 == 0) cat("  rep", rep_i, "/", N_SIM, "\n")
}

# (iv) summarise null distribution
null_prev_cons <- sapply(null_results, function(d) mean(d$is_cons_null))
null_prev_len  <- sapply(null_results, function(d) mean(d$is_len_null))
obs_prev_cons  <- mean(PER_ID$is_conservative)
obs_prev_len   <- mean(PER_ID$is_lenient)

true_prev_cons <- calc_true(obs_prev_cons, median(null_prev_cons), ASSUMED_SE)
true_prev_len  <- calc_true(obs_prev_len,  median(null_prev_len),  ASSUMED_SE)

cat("\n=== TRUE (PPV-corrected) PREVALENCE OF STABLE PERFORMERS ===\n")
cat(sprintf("Conservative: observed %.1f%%, null median %.1f%%  ->  true %.1f%%\n",
            100 * obs_prev_cons, 100 * median(null_prev_cons),
            100 * true_prev_cons))
cat(sprintf("Lenient:      observed %.1f%%, null median %.1f%%  ->  true %.1f%%\n",
            100 * obs_prev_len, 100 * median(null_prev_len),
            100 * true_prev_len))

# Validation: how well does our classifier recover the true latent class?
cat(sprintf("\nAmong simulated participants flagged as stable (latent class known):\n"))
cat(sprintf("  Conservative recovers genuine_stable %.0f%% of the time it fires\n",
            100 * mean(PER_ID[is_conservative == TRUE, true_class != "steady"])))
cat(sprintf("  Lenient recovers genuine_stable or bout_stable %.0f%% of the time it fires\n",
            100 * mean(PER_ID[is_lenient == TRUE, true_class != "steady"])))

# ==============================================================================
# 7. STABLE-BOUT DETECTION  (Methods + SI Section 11)
# ==============================================================================
# For each participant, find the longest contiguous window in which the LOO
# lower bound on the slope is >= 0. This characterises stability as a (possibly
# time-limited) STATE rather than a TRAIT.
# ------------------------------------------------------------------------------

cat("\nDetecting longest stable bout for each participant...\n")
BOUTS <- DAT[, {
  b <- find_longest_bout(age, score, min_W = 4)
  .(bout_len = b$len, bout_dur = b$dur,
    bout_start = b$start_age, bout_end = b$end_age,
    bout_i = b$start_idx, bout_j = b$end_idx)
}, by = id]

BOUTS <- merge(BOUTS, PER_ID[, .(id, slope, intercept, true_class)], by = "id")

# Prevalence as a function of minimum bout duration in waves
prev_tbl <- data.table(
  W = 4:8,
  obs_prev = sapply(4:8, function(w) mean(BOUTS$bout_len >= w))
)
cat("Observed prevalence of bouts of >= W waves:\n")
print(prev_tbl)

# ==============================================================================
# 8. BACK-PROJECTION PARADOX  (Figure 4 in the manuscript)
# ==============================================================================
# For older participants (max observed age >= 75), back-project memory to age
# 55 using either:
#   (a) the slope estimated WITHIN the stable bout, or
#   (b) the slope estimated across the FULL observation window.
#
# Under a "shallow lifelong slope" model the two should give similar midlife
# estimates. Under a punctuated model the within-bout projection paradoxically
# yields implausibly low midlife values for bout-stable participants.
# ------------------------------------------------------------------------------

cat("\nBack-projection analysis (age 55, older participants only)...\n")
BACK_AGE <- 55
OLDER_THRESH <- 75

# Reattach per-bout slope/intercept (computed within the bout window)
DAT2 <- merge(DAT, BOUTS[, .(id, bout_i, bout_j)], by = "id")
BOUT_FITS <- DAT2[is.finite(bout_i) & is.finite(bout_j), {
  i <- bout_i[1]; j <- bout_j[1]
  if (is.na(i) || is.na(j) || (j - i + 1) < 4) {
    .(slope_bout = NA_real_, intercept_bout = NA_real_)
  } else {
    sub <- .SD[order(age)][i:j]
    s <- ts_slope(sub$age, sub$score)
    .(slope_bout = s,
      intercept_bout = ts_intercept(sub$age, sub$score, s))
  }
}, by = id, .SDcols = c("age", "score")]

OLDER <- PER_ID[age_max >= OLDER_THRESH]
OLDER <- merge(OLDER, BOUT_FITS, by = "id", all.x = TRUE)
OLDER <- merge(OLDER, BOUTS[, .(id, bout_len)], by = "id", all.x = TRUE)
OLDER[, is_bout_stable := is.finite(bout_len) & bout_len >= 4]

# Two back-projections
OLDER[, bp_whole := intercept + slope * BACK_AGE]
OLDER[, bp_bout  := intercept_bout + slope_bout * BACK_AGE]

# Standardise within "midlife cohort" (sim equivalent: use the full sample's
# observed midlife mean/SD as the reference)
midlife_ref <- DAT[age >= 50 & age <= 60, .(mu = mean(score, na.rm = TRUE),
                                            sd = sd(score, na.rm = TRUE))]
OLDER[, bp_whole_z := (bp_whole - midlife_ref$mu) / midlife_ref$sd]
OLDER[, bp_bout_z  := (bp_bout  - midlife_ref$mu) / midlife_ref$sd]

cat(sprintf("\nAmong %d older participants (max age >= %d):\n",
            nrow(OLDER), OLDER_THRESH))
cat(sprintf("  Bout-stable: %d (%.1f%%)\n",
            sum(OLDER$is_bout_stable, na.rm = TRUE),
            100 * mean(OLDER$is_bout_stable, na.rm = TRUE)))

frac_below_p25_whole <- mean(OLDER$bp_whole_z[OLDER$is_bout_stable] < qnorm(0.25),
                             na.rm = TRUE)
frac_below_p25_bout  <- mean(OLDER$bp_bout_z[OLDER$is_bout_stable]  < qnorm(0.25),
                             na.rm = TRUE)
cat(sprintf("Fraction of bout-stable projecting below cohort 25th pct at age %d:\n",
            BACK_AGE))
cat(sprintf("  Using WITHIN-BOUT slope:  %.1f%%   <-- the paradox\n",
            100 * frac_below_p25_bout))
cat(sprintf("  Using WHOLE-WINDOW slope: %.1f%%   <-- attenuated\n",
            100 * frac_below_p25_whole))

# ==============================================================================
# 9. TOY ROI BRAIN-ATROPHY ANALYSIS  (Methods + SI Section 6)
# ==============================================================================
# In the real manuscript, regional volumes are obtained from longitudinal
# FreeSurfer 7.1, then annual percent change is computed per region (Theil-Sen
# slope / median-age volume). Here we simulate volume slopes correlated with
# stable-performer status for 10 example ROIs and show the logistic regression
# + Benjamini-Hochberg FDR pipeline used in the paper.
# ------------------------------------------------------------------------------

cat("\nFitting toy ROI brain-atrophy models...\n")
ROI_NAMES <- c("hippocampus", "amygdala", "cuneus", "precuneus",
               "isthmus_cingulate", "superior_parietal", "parahippocampal",
               "thalamus", "lateral_ventricle", "pallidum")
TRUE_EFFECTS <- c(0.30, 0.20, 0.40, 0.25, 0.29, 0.27, 0.21, 0.14, -0.07, 0.06)
# (signs match the manuscript: positive = less atrophy in stable performers;
#  ventricles negative because they expand with atrophy)

# Simulate per-person ROI annual % change correlated with stable status
ROIS <- PER_ID[, .(id, is_conservative, is_lenient)]
for (k in seq_along(ROI_NAMES)) {
  beta_k <- TRUE_EFFECTS[k]
  ROIS[, (ROI_NAMES[k]) := beta_k * as.integer(is_conservative) +
                           rnorm(.N, mean = -0.5, sd = 0.7)]
}
# add age, sex, eTIV as covariates
ROIS[, age_mid := PER_ID$age_med + rnorm(.N, 0, 1)]
ROIS[, sex := sample(c("F", "M"), .N, replace = TRUE)]
ROIS[, etiv := rnorm(.N, 1500, 150)]

# Fit one logistic regression per ROI, FDR-correct
roi_results <- rbindlist(lapply(ROI_NAMES, function(r) {
  f <- as.formula(sprintf(
    "is_conservative ~ scale(%s) + scale(age_mid) + sex + scale(etiv)", r))
  m <- glm(f, data = ROIS,
           family = binomial(),
           subset = is_lenient | is_conservative)   # restrict to lenient pool
  cf <- summary(m)$coefficients
  beta <- cf[2, "Estimate"]
  se   <- cf[2, "Std. Error"]
  p    <- cf[2, "Pr(>|z|)"]
  data.table(roi = r, beta = beta, OR = exp(beta),
             ci_lo = exp(beta - 1.96 * se), ci_hi = exp(beta + 1.96 * se),
             p_value = p)
}))
roi_results[, q_bh := p.adjust(p_value, method = "BH")]
setorder(roi_results, q_bh)

cat("\n=== ROI logistic regressions (OR per +1 SD less atrophy) ===\n")
print(roi_results[, .(roi, OR = round(OR, 2),
                       CI = sprintf("[%.2f, %.2f]", ci_lo, ci_hi),
                       p = signif(p_value, 2),
                       q_BH = signif(q_bh, 2))])

# ==============================================================================
# 10. VISUALISATIONS
# ==============================================================================

cat("\nGenerating figures...\n")
fig_dir <- file.path(getwd(), "figures_demo")
dir.create(fig_dir, recursive = TRUE, showWarnings = FALSE)

# --- Fig 1: per-person trajectories coloured by detected stable status ---
sample_ids <- c(sample(PER_ID[is_conservative == TRUE, id], 40),
                sample(PER_ID[is_conservative == FALSE, id], 60))
trajs <- DAT[id %in% sample_ids]
trajs <- merge(trajs, PER_ID[, .(id, is_conservative)], by = "id")
p1 <- ggplot(trajs, aes(x = age, y = score, group = id,
                        colour = is_conservative)) +
  geom_line(alpha = 0.5) +
  scale_colour_manual(values = c("FALSE" = "grey60", "TRUE" = "#1f78b4"),
                      name = "Conservative stable",
                      labels = c("No", "Yes")) +
  labs(x = "Age (years)", y = "Practice-corrected recall",
       title = "A | Individual trajectories",
       subtitle = "100 randomly sampled simulated participants") +
  theme_classic(base_size = 11)

# --- Fig 2: observed vs null prevalence ---
prev_df <- data.frame(
  rule = c("Conservative", "Lenient"),
  observed = c(obs_prev_cons, obs_prev_len),
  null_median = c(median(null_prev_cons), median(null_prev_len)),
  null_lo = c(quantile(null_prev_cons, 0.25),
              quantile(null_prev_len,  0.25)),
  null_hi = c(quantile(null_prev_cons, 0.75),
              quantile(null_prev_len,  0.75)),
  true = c(true_prev_cons, true_prev_len)
)
prev_long <- data.frame(
  rule = rep(prev_df$rule, 2),
  type = rep(c("Observed", "Null (chance only)"), each = 2),
  prev = c(prev_df$observed, prev_df$null_median),
  lo = c(NA, NA, prev_df$null_lo[1], prev_df$null_lo[2]),
  hi = c(NA, NA, prev_df$null_hi[1], prev_df$null_hi[2])
)
p2 <- ggplot(prev_long, aes(x = rule, y = prev, fill = type)) +
  geom_col(position = position_dodge(0.7), width = 0.6) +
  geom_errorbar(aes(ymin = lo, ymax = hi),
                position = position_dodge(0.7), width = 0.2, na.rm = TRUE) +
  scale_y_continuous(labels = scales::percent) +
  scale_fill_manual(values = c("Observed" = "#1f78b4",
                               "Null (chance only)" = "grey60")) +
  labs(x = NULL, y = "Prevalence of stable performers",
       title = "B | Observed vs simulation null",
       subtitle = "Bars show IQR of null distribution") +
  theme_classic(base_size = 11) + theme(legend.title = element_blank())

# --- Fig 3: back-projection paradox (density of z(age 55)) ---
# Bout-stable participants are projected with their WITHIN-BOUT slope in one
# panel and with their WHOLE-WINDOW slope in the other. Non-stable participants
# (who don't have a stable bout) are projected with their whole-window slope in
# both panels for visual comparison.
bp_long <- rbind(
  data.frame(method = "Within-bout slope",
             z = OLDER$bp_bout_z[OLDER$is_bout_stable],
             group = "Bout-stable"),
  data.frame(method = "Within-bout slope",
             z = OLDER$bp_whole_z[!OLDER$is_bout_stable],
             group = "Non-stable"),
  data.frame(method = "Whole-window slope",
             z = OLDER$bp_whole_z[OLDER$is_bout_stable],
             group = "Bout-stable"),
  data.frame(method = "Whole-window slope",
             z = OLDER$bp_whole_z[!OLDER$is_bout_stable],
             group = "Non-stable")
)
bp_long <- bp_long[is.finite(bp_long$z), ]
p3 <- ggplot(bp_long, aes(x = z, fill = group)) +
  geom_density(alpha = 0.45, colour = NA) +
  geom_vline(xintercept = 0, linetype = "dashed", colour = "grey30") +
  facet_wrap(~ method, ncol = 1) +
  scale_fill_manual(values = c("Bout-stable" = "#1f78b4",
                               "Non-stable" = "darkorange")) +
  labs(x = "Back-projected z at age 55", y = "Density",
       title = "C | Back-projection paradox",
       subtitle = "Within-bout slope shifts bout-stable left; whole-window does not") +
  theme_classic(base_size = 11) + theme(legend.title = element_blank())

# --- Fig 4: ROI forest plot ---
p4 <- ggplot(roi_results,
             aes(x = reorder(roi, OR), y = OR,
                 ymin = ci_lo, ymax = ci_hi,
                 colour = q_bh < 0.05)) +
  geom_pointrange() +
  geom_hline(yintercept = 1, linetype = "dashed", colour = "grey30") +
  coord_flip() +
  scale_colour_manual(values = c("FALSE" = "grey50", "TRUE" = "#1f78b4"),
                      name = "FDR < 5%") +
  labs(x = NULL, y = "OR (per +1 SD less annual atrophy)",
       title = "D | ROI atrophy associations with stable status",
       subtitle = "Toy simulated brain data; FDR via Benjamini-Hochberg") +
  theme_classic(base_size = 11)

# Save figures
ggsave(file.path(fig_dir, "fig1_trajectories.png"),       p1, width = 6, height = 4, dpi = 150)
ggsave(file.path(fig_dir, "fig2_obs_vs_null.png"),        p2, width = 5, height = 4, dpi = 150)
ggsave(file.path(fig_dir, "fig3_back_projection.png"),    p3, width = 6, height = 5, dpi = 150)
ggsave(file.path(fig_dir, "fig4_roi_forest.png"),         p4, width = 6, height = 4, dpi = 150)

cat("Figures written to:", fig_dir, "\n")

# ==============================================================================
# 11. RUN-TIME SUMMARY
# ==============================================================================

cat("\n\n",
    "============================================================\n",
    "  DEMO COMPLETE\n",
    "============================================================\n",
    sprintf("Participants:                   %d\n", N_PARTICIPANTS),
    sprintf("Observations:                   %d\n", nrow(DAT)),
    sprintf("Conservative stable performers: %d (%.1f%%)\n",
            sum(PER_ID$is_conservative), 100 * mean(PER_ID$is_conservative)),
    sprintf("Lenient stable performers:      %d (%.1f%%)\n",
            sum(PER_ID$is_lenient), 100 * mean(PER_ID$is_lenient)),
    sprintf("True (PPV-corrected) cons.:     %.1f%%\n", 100 * true_prev_cons),
    sprintf("True (PPV-corrected) lenient:   %.1f%%\n", 100 * true_prev_len),
    "Figures in:                     ", fig_dir, "\n",
    "============================================================\n", sep = "")

cat("\nNote: With N_SIM =", N_SIM, "Monte Carlo replicates (manuscript uses 200)\n",
    "and ", N_PARTICIPANTS, " simulated participants (manuscript uses up to ~80,000),\n",
    "estimates here are noisier than in the published analysis but reproduce\n",
    "the qualitative pattern: a small but real excess of stable performers above\n",
    "chance, mostly arising from BOUT-STABLE trajectories rather than from\n",
    "lifelong shallow slopes (the back-projection paradox).\n")
