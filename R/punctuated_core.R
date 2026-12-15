################################################################################
# punctuated_core.R
#
# Shared functions for all analyses in:
#   Fjell et al. "The punctuated dynamics and brain basis of memory stability
#   in aging" (Nature Communications).
#
# Everything here implements the specifications given in the Methods section
# of the manuscript ("Slope-based classification of stable performers",
# "Simulation experiment", "Stable-bout analyses", "Back-projection and
# birth-cohort standardization").
#
# All within-person change estimates use the Theil-Sen estimator (median of
# all pairwise slopes), with uncertainty quantified non-parametrically by a
# leave-one-out (LOO) jackknife over each participant's observations.
################################################################################

suppressPackageStartupMessages({
  library(data.table)
  library(splines)
  library(mgcv)
})

## ---------------------------------------------------------------------------
## Theil-Sen machinery
## ---------------------------------------------------------------------------

#' Theil-Sen slope: median of all pairwise slopes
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

#' Robust intercept consistent with the Theil-Sen line: median(y - slope * x)
ts_intercept <- function(x, y, slope) {
  ok <- is.finite(x) & is.finite(y)
  if (!any(ok) || !is.finite(slope)) return(NA_real_)
  median(y[ok] - slope * x[ok], na.rm = TRUE)
}

#' Leave-one-out jackknife quantile of the Theil-Sen slope.
#' q = 0.05 gives the conservative lower bound (lb95),
#' q = 0.25 gives lb75, q = 0.50 the median LOO slope (lb50).
loo_ts_lb <- function(x, y, q = 0.05) {
  ok <- is.finite(x) & is.finite(y)
  x <- x[ok]; y <- y[ok]
  n <- length(x)
  if (n < 4) return(NA_real_)
  slopes <- vapply(seq_len(n), function(k) ts_slope(x[-k], y[-k]), numeric(1))
  as.numeric(quantile(slopes, q, na.rm = TRUE, type = 7))
}

## ---------------------------------------------------------------------------
## Practice-effect correction (Methods: "Practice-effect correction")
##   score_raw ~ ns(age, df = 8) + log1p(prior_tests), OLS.
##   The estimated retest coefficient is subtracted from each observation.
## ---------------------------------------------------------------------------

#' @param dt data.table with columns id, age, score_raw (modified by reference)
#' @return the estimated retest coefficient (points per log(1 + prior tests));
#'         dt gains columns prior_tests, pt_log, score (corrected).
practice_correct <- function(dt, age_df = 8) {
  setorder(dt, id, age)
  dt[, prior_tests := seq_len(.N) - 1L, by = id]
  dt[, pt_log := log1p(pmax(prior_tests, 0L))]
  d_fit <- dt[is.finite(score_raw) & is.finite(age) & is.finite(pt_log),
              .(score_raw, age, pt_log)]
  fit <- lm(score_raw ~ ns(age, df = age_df) + pt_log, data = d_fit)
  b_pt <- unname(coef(fit)[["pt_log"]])
  if (!is.finite(b_pt)) stop("Non-finite pt_log coefficient in practice model.")
  dt[, score := score_raw - b_pt * pt_log]
  b_pt
}

## ---------------------------------------------------------------------------
## Per-person estimates and stable-performer classification
## (Methods: "Slope-based classification of stable performers")
##   Conservative: LB95 >= 0 - tau, tau = 0.01 units/year (and slope finite)
##   Lenient:      LB50 >= -0.10 units/year
## ---------------------------------------------------------------------------

#' Per-ID Theil-Sen slope, LOO bounds, residual SD, and classification flags.
#' @param dt long data.table with id, age, score (practice-corrected)
#' @param min_vis minimum number of observations (manuscript: 4)
per_id_estimates <- function(dt, min_vis = 4L,
                             lb_quantiles = c(lb95 = 0.05, lb75 = 0.25, lb50 = 0.50)) {
  keep_ids <- dt[is.finite(age) & is.finite(score), .N, by = id][N >= min_vis, id]
  d <- dt[id %in% keep_ids & is.finite(age) & is.finite(score)]
  res <- d[, {
    s  <- ts_slope(age, score)
    b0 <- ts_intercept(age, score, s)
    loo <- if (.N >= 4) vapply(seq_len(.N),
                               function(k) ts_slope(age[-k], score[-k]),
                               numeric(1)) else NA_real_
    lbs <- lapply(lb_quantiles,
                  function(q) as.numeric(quantile(loo, q, na.rm = TRUE, type = 7)))
    resid_sd <- if (is.finite(s)) sd(score - (b0 + s * age), na.rm = TRUE) else NA_real_
    c(list(n_vis    = .N,
           age_med  = as.numeric(median(age)),
           age_min  = as.numeric(min(age)),
           age_max  = as.numeric(max(age)),
           slope_ts = s,
           b0_med   = b0,
           resid_sd = resid_sd),
      lbs)
  }, by = id]
  res
}

#' Add the two primary classification flags (and the medium rule used in some
#' sensitivity analyses) to a per-ID table containing lb95 and lb50.
classify_stable <- function(res, tau = 0.01) {
  res[, `:=`(
    maint_conservative = is.finite(lb95) & lb95 >= (0.00 - tau),
    maint_medium       = is.finite(lb50) & lb50 >= -0.05,
    maint_lenient      = is.finite(lb50) & lb50 >= -0.10
  )]
  res
}

## ---------------------------------------------------------------------------
## Moving-window prevalence (ages 55-90, step 0.5 y, half-window 1.5 y,
## minimum n = 30), with Wilson CIs.
## ---------------------------------------------------------------------------

binom_ci_wilson <- function(k, n, conf.level = 0.95) {
  if (n == 0) return(c(NA_real_, NA_real_, NA_real_))
  z <- qnorm(1 - (1 - conf.level) / 2); p <- k / n; den <- 1 + z^2 / n
  center <- (p + z^2 / (2 * n)) / den
  half   <- z * sqrt(p * (1 - p) / n + z^2 / (4 * n^2)) / den
  c(p, center - half, center + half)
}

prev_by_age <- function(dt, flag, ages = seq(55, 90, by = 0.5),
                        hw = 1.5, min_n = 30) {
  out <- lapply(ages, function(a) {
    idx <- which(dt$age_med >= a - hw & dt$age_med <= a + hw)
    n <- length(idx); if (n < min_n) return(NULL)
    k <- sum(dt[[flag]][idx], na.rm = TRUE)
    ci <- binom_ci_wilson(k, n)
    data.table(age = a, n = n, prop = ci[1], lo = ci[2], hi = ci[3])
  })
  rbindlist(out)
}

## ---------------------------------------------------------------------------
## Null-by-chance simulation (Methods: "Simulation experiment")
##   Null model: every participant follows the age-typical slope (GAM of
##   per-person TS slopes on median age, REML), observed at their actual visit
##   ages, with Gaussian noise at their own residual SD around their TS line,
##   anchored at a robust per-person intercept.
## ---------------------------------------------------------------------------

#' Build the per-person simulation input table.
#' @param dat long data (id, age, score), restricted to the analysis sample
#' @param res per-ID table from per_id_estimates()
#' @param gam_k basis dimension for the expected-slope GAM
build_sim_input <- function(dat, res, gam_k = 15) {
  m_long <- mgcv::gam(slope_ts ~ s(age_med, k = gam_k), data = res,
                      method = "REML")
  per <- dat[id %in% res$id & is.finite(age) & is.finite(score),
             .(ages = list(age), y = list(score)), by = id]
  per <- res[, .(id, age_med, slope_ts, resid_sd)][per, on = "id", nomatch = 0]
  per[!is.finite(resid_sd) | resid_sd <= 0,
      resid_sd := median(per$resid_sd[per$resid_sd > 0], na.rm = TRUE)]
  per[, s0 := as.numeric(predict(m_long, newdata = data.frame(age_med = age_med)))]
  per[, b0_anchor := mapply(function(a, yy, s)
    median(unlist(yy) - s * unlist(a), na.rm = TRUE), ages, y, s0)]
  attr(per, "m_long") <- m_long
  per
}

#' One null replicate: simulate each person's series and reclassify.
#' Returns per-ID table with age_med and lb-quantile columns.
sim_null_once <- function(per, lb_quantiles = c(lb95 = 0.05, lb50 = 0.50),
                          seed = NULL) {
  if (!is.null(seed)) set.seed(seed)
  per[, {
    a <- unlist(ages)
    y_sim <- b0_anchor + s0 * a + rnorm(length(a), 0, resid_sd)
    s_full <- ts_slope(a, y_sim)
    loo <- vapply(seq_along(a), function(j) ts_slope(a[-j], y_sim[-j]), numeric(1))
    lbs <- lapply(lb_quantiles,
                  function(q) as.numeric(quantile(loo, q, na.rm = TRUE, type = 7)))
    c(list(age_med = age_med, slope_sim = s_full), lbs)
  }, by = id]
}

#' Full null calibration: n_sim replicates -> windowed null prevalence
#' summarized as median + IQR per age and rule.
#' @param rules named list; each element is list(lb = "lb95"|"lb50", delta =, tau =)
sim_chance_prevalence <- function(per, rules,
                                  n_sim = 200L,
                                  ages = seq(55, 90, by = 0.5),
                                  hw = 1.5, min_n = 30,
                                  seed_base = 20250103L,
                                  lb_quantiles = c(lb95 = 0.05, lb50 = 0.50)) {
  sims_prev <- vector("list", n_sim)
  for (b in seq_len(n_sim)) {
    S <- sim_null_once(per, lb_quantiles = lb_quantiles, seed = seed_base + b)
    for (rn in names(rules)) {
      r <- rules[[rn]]
      S[, (paste0("flag_", rn)) :=
          is.finite(get(r$lb)) & get(r$lb) >= (r$delta - r$tau)]
    }
    pr <- rbindlist(lapply(names(rules), function(rn)
      prev_by_age(S, paste0("flag_", rn), ages, hw, min_n)[, rule := rn]),
      use.names = TRUE)
    sims_prev[[b]] <- pr
    if (b %% 25 == 0) cat("  null replicate", b, "/", n_sim, "\n")
  }
  ALL <- rbindlist(sims_prev, idcol = "sim")
  ALL[, .(
    prop_med = median(prop, na.rm = TRUE),
    lo = quantile(prop, 0.25, na.rm = TRUE, type = 7),
    hi = quantile(prop, 0.75, na.rm = TRUE, type = 7)
  ), by = .(age, rule)]
}

## ---------------------------------------------------------------------------
## PPV-style "true prevalence" correction
##   True = (Obs - Null) / (Se - Null), clipped to [0, 1].
##   Conservative band uses the upper null quantile, lenient band the lower.
## ---------------------------------------------------------------------------

calc_true <- function(obs, null, se = 0.80) {
  den <- se - null
  den[!is.finite(den) | den <= 0] <- NA_real_
  out <- (obs - null) / den
  pmin(1, pmax(0, out))
}

## ---------------------------------------------------------------------------
## Stable-bout detection (Methods: "Stable-bout analyses")
##   A bout is the longest contiguous window of >= min_W waves whose
##   conservative LOO lower bound (lb95) is >= 0. Searches longest-first.
## ---------------------------------------------------------------------------

find_longest_bout <- function(ages, scores, min_W = 4L,
                              require_overlap = FALSE,
                              amin = NA_real_, amax = NA_real_) {
  n <- length(ages)
  empty <- list(len = 0L, dur = 0, start_age = NA_real_, end_age = NA_real_,
                mid_age = NA_real_, start_idx = NA_integer_,
                end_idx = NA_integer_, slope_bout = NA_real_,
                b0_bout = NA_real_)
  if (n < min_W) return(empty)
  o <- order(ages)
  ages <- ages[o]; scores <- scores[o]
  for (W in n:min_W) {
    for (i in 1:(n - W + 1)) {
      j <- i + W - 1
      x_sub <- ages[i:j]; y_sub <- scores[i:j]
      if (require_overlap) {
        if (!(x_sub[W] >= amin && x_sub[1] <= amax)) next
      }
      lb95 <- loo_ts_lb(x_sub, y_sub, q = 0.05)
      if (is.finite(lb95) && lb95 >= 0) {
        s_bout <- ts_slope(x_sub, y_sub)
        return(list(len = as.integer(W),
                    dur = as.numeric(x_sub[W] - x_sub[1]),
                    start_age = as.numeric(x_sub[1]),
                    end_age   = as.numeric(x_sub[W]),
                    mid_age   = (x_sub[1] + x_sub[W]) / 2,
                    start_idx = as.integer(i),
                    end_idx   = as.integer(j),
                    slope_bout = as.numeric(s_bout),
                    b0_bout   = ts_intercept(x_sub, y_sub, s_bout)))
      }
    }
  }
  empty
}

## ---------------------------------------------------------------------------
## Misc helpers
## ---------------------------------------------------------------------------

zscore <- function(z) {
  if (!is.numeric(z)) return(z)
  s <- sd(z, na.rm = TRUE); m <- mean(z, na.rm = TRUE)
  if (!is.finite(s) || s == 0) z else (z - m) / s
}

is_binary01 <- function(z) {
  u <- sort(unique(z[is.finite(z)]))
  length(u) == 2 && all(u %in% c(0, 1))
}
