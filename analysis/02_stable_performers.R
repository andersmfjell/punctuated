################################################################################
# 02_stable_performers.R
#
# Stable-performer classification and simulation-based null calibration,
# run per cohort (SHARE, HRS, BETULA, MRI subsample).
#
# Implements Methods sections "Slope-based classification of stable
# performers" and "Simulation experiment":
#   - Theil-Sen slope per participant (>= 4 assessments), LOO jackknife
#     lower bounds (lb95, lb75, lb50)
#   - Conservative rule: LB95 >= 0 - tau (tau = 0.01 units/year)
#     Lenient rule:      LB50 >= -0.10 units/year
#   - Moving-window prevalence (ages 55-90, step 0.5 y, half-window 1.5 y,
#     min n = 30) with Wilson CIs
#   - 200 Monte-Carlo null replicates preserving each participant's visit
#     ages and residual SD, expected slope from GAM (REML) of TS slopes on
#     median age; null summarized as median + IQR per age
#   - PPV-style true prevalence: True = (Obs - Null) / (Se - Null), with
#     Se in {0.70, 0.80, 0.90}; conservative/lenient bounds from the null
#     IQR quantiles
#
# INPUT : DAT_<cohort>.rds from analysis/01_prepare_data.R
# OUTPUT: per cohort, in CONFIG$out_dir/<cohort>/ :
#   per_id_slopes_and_flags.(csv|rds), prev_obs_by_age.csv,
#   prev_null_by_age.csv, true_prev_by_rule_window_Se.csv
################################################################################

if (!exists("CONFIG")) stop("Source analysis/00_config_template.R first.")
suppressPackageStartupMessages({ library(data.table); library(mgcv) })

RULES <- list(
  Conservative = list(lb = "lb95", delta =  0.00, tau = CONFIG$tau),
  Medium       = list(lb = "lb50", delta = -0.05, tau = 0),
  Lenient      = list(lb = "lb50", delta = -0.10, tau = 0)
)

run_stable_performers <- function(cohort,
                                  n_sim = CONFIG$n_sim,
                                  se_grid = CONFIG$se_grid) {
  cat("\n==============================\n Stable performers:", cohort,
      "\n==============================\n")
  DAT <- readRDS(file.path(CONFIG$out_dir, paste0("DAT_", cohort, ".rds")))
  out_dir <- file.path(CONFIG$out_dir, cohort)
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

  ## ---- Per-ID estimates and flags ----
  RES <- per_id_estimates(DAT, min_vis = CONFIG$min_vis)
  RES <- classify_stable(RES, tau = CONFIG$tau)
  cat(sprintf("  Analysis sample: %d participants (>= %d visits)\n",
              nrow(RES), CONFIG$min_vis))
  cat(sprintf("  Conservative: %d (%.1f%%) | Lenient: %d (%.1f%%)\n",
              sum(RES$maint_conservative), 100 * mean(RES$maint_conservative),
              sum(RES$maint_lenient), 100 * mean(RES$maint_lenient)))
  fwrite(RES, file.path(out_dir, "per_id_slopes_and_flags.csv"))
  saveRDS(RES, file.path(out_dir, "per_id_slopes_and_flags.rds"))

  ## ---- Observed windowed prevalence ----
  flag_cols <- c(Conservative = "maint_conservative",
                 Medium = "maint_medium", Lenient = "maint_lenient")
  prev_obs <- rbindlist(lapply(names(flag_cols), function(rn)
    prev_by_age(RES, flag_cols[[rn]], CONFIG$age_grid,
                CONFIG$half_window, CONFIG$min_win_n)[, rule := rn]),
    use.names = TRUE)
  fwrite(prev_obs, file.path(out_dir, "prev_obs_by_age.csv"))

  ## ---- Null calibration ----
  DAT4 <- DAT[id %in% RES$id & is.finite(age) & is.finite(score)]
  per <- build_sim_input(DAT4, RES)
  prev_null <- sim_chance_prevalence(
    per, RULES, n_sim = n_sim,
    ages = CONFIG$age_grid, hw = CONFIG$half_window,
    min_n = CONFIG$min_win_n)
  fwrite(prev_null, file.path(out_dir, "prev_null_by_age.csv"))

  ## ---- True prevalence (PPV-style) by rule, age window, and Se ----
  X0 <- merge(prev_obs[, .(age, rule, obs = prop)],
              prev_null[, .(age, rule, fp_med = prop_med, fp_lo = lo, fp_hi = hi)],
              by = c("age", "rule"))
  windows <- list("All ages" = quote(TRUE),
                  ">=70" = quote(age >= 70),
                  ">=80" = quote(age >= 80))
  PI <- rbindlist(lapply(se_grid, function(Se) {
    X <- copy(X0)
    X[, `:=`(Se = Se,
             pi_med = calc_true(obs, fp_med, Se),
             pi_lo  = calc_true(obs, fp_hi,  Se),   # conservative (larger null)
             pi_hi  = calc_true(obs, fp_lo,  Se))]  # optimistic (smaller null)
    X
  }), use.names = TRUE)
  PI_TAB <- rbindlist(lapply(names(windows), function(nm) {
    PI[eval(windows[[nm]]),
       .(pi_med = mean(pi_med, na.rm = TRUE),
         pi_lo  = mean(pi_lo,  na.rm = TRUE),
         pi_hi  = mean(pi_hi,  na.rm = TRUE),
         n_age_rows = .N),
       by = .(rule, Se)][, window := nm]
  }), use.names = TRUE)
  setorder(PI_TAB, rule, window, Se)
  print(PI_TAB[Se == CONFIG$assumed_se,
               .(rule, window, pi_med = sprintf("%.1f%%", 100 * pi_med),
                 pi_lo = sprintf("%.1f%%", 100 * pi_lo),
                 pi_hi = sprintf("%.1f%%", 100 * pi_hi))])
  fwrite(PI_TAB, file.path(out_dir, "true_prev_by_rule_window_Se.csv"))

  invisible(list(RES = RES, prev_obs = prev_obs, prev_null = prev_null,
                 PI_TAB = PI_TAB, per = per))
}

if (isTRUE(getOption("punctuated.autorun"))) {
  for (coh in c("SHARE", "HRS", "BETULA", "MRI")) run_stable_performers(coh)
}
