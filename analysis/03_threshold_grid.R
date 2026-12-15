################################################################################
# 03_threshold_grid.R
#
# Robustness of the stable-performer classification to the slope threshold
# (delta) and the jackknife lower-bound quantile (SI Sections 2 and 7).
#
# For every combination of
#   delta in {0.000, -0.025, -0.050, -0.075, -0.100} units/year
#   LB quantile in {95th, 75th, 50th}  (i.e. LOO quantiles 0.05, 0.25, 0.50)
# the full observed-vs-null calibration of 02_stable_performers.R is
# repeated: observed windowed prevalence, null envelope (median + IQR over
# n_sim replicates), and the PPV-style true-prevalence correction.
#
# INPUT : per-cohort outputs of 02_stable_performers.R (per-ID table + sim input
#         rebuilt here from DAT_<cohort>.rds)
# OUTPUT: CONFIG$out_dir/<cohort>/threshold_grid/
#   grid_obs_null_true_byAge.csv   (long table: combo x age x {obs, null, true})
#   grid_summary.csv               (one row per combo x age-window)
################################################################################

if (!exists("CONFIG")) stop("Source analysis/00_config_template.R first.")
suppressPackageStartupMessages({ library(data.table); library(mgcv) })

run_threshold_grid <- function(cohort, n_sim = CONFIG$n_sim) {
  cat("\n==============================\n Threshold grid:", cohort,
      "\n==============================\n")
  out_dir <- file.path(CONFIG$out_dir, cohort, "threshold_grid")
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

  DAT <- readRDS(file.path(CONFIG$out_dir, paste0("DAT_", cohort, ".rds")))
  RES <- readRDS(file.path(CONFIG$out_dir, cohort, "per_id_slopes_and_flags.rds"))

  ## Observed LOO bounds at all requested quantiles
  lb_quantiles <- setNames((100 - CONFIG$lb_qs) / 100,
                           paste0("lbq", CONFIG$lb_qs))
  DAT4 <- DAT[id %in% RES$id & is.finite(age) & is.finite(score)]
  OBS_LB <- DAT4[, {
    loo <- vapply(seq_len(.N), function(k) ts_slope(age[-k], score[-k]),
                  numeric(1))
    lapply(lb_quantiles, function(q)
      as.numeric(quantile(loo, q, na.rm = TRUE, type = 7)))
  }, by = id]
  OBS_LB <- RES[, .(id, age_med)][OBS_LB, on = "id"]

  ## Simulation input (same null model as the main analysis)
  per <- build_sim_input(DAT4, RES)

  ## Null replicates: store the LOO bounds per replicate, classify per combo
  cat("  Running", n_sim, "null replicates...\n")
  null_reps <- vector("list", n_sim)
  for (b in seq_len(n_sim)) {
    null_reps[[b]] <- sim_null_once(per, lb_quantiles = lb_quantiles,
                                    seed = 20250103L + b)
    if (b %% 25 == 0) cat("   replicate", b, "/", n_sim, "\n")
  }

  combos <- CJ(delta = CONFIG$slope_cuts, lb_q = CONFIG$lb_qs)
  grid_long <- vector("list", nrow(combos))

  for (ci in seq_len(nrow(combos))) {
    delta <- combos$delta[ci]; lb_q <- combos$lb_q[ci]
    lb_col <- paste0("lbq", lb_q)
    tau <- if (delta == 0 && lb_q == 95) CONFIG$tau else 0

    obs_dt <- copy(OBS_LB)
    obs_dt[, flag := is.finite(get(lb_col)) & get(lb_col) >= (delta - tau)]
    p_obs <- prev_by_age(obs_dt, "flag", CONFIG$age_grid,
                         CONFIG$half_window, CONFIG$min_win_n)

    null_prev <- rbindlist(lapply(null_reps, function(S) {
      S2 <- copy(S)
      S2[, flag := is.finite(get(lb_col)) & get(lb_col) >= (delta - tau)]
      prev_by_age(S2, "flag", CONFIG$age_grid,
                  CONFIG$half_window, CONFIG$min_win_n)
    }), idcol = "sim")
    p_null <- null_prev[, .(
      prop_med = median(prop, na.rm = TRUE),
      lo = quantile(prop, 0.25, na.rm = TRUE, type = 7),
      hi = quantile(prop, 0.75, na.rm = TRUE, type = 7)
    ), by = age]

    X <- merge(p_obs[, .(age, obs = prop)],
               p_null[, .(age, fp_med = prop_med, fp_lo = lo, fp_hi = hi)],
               by = "age")
    X[, `:=`(delta = delta, lb_q = lb_q,
             true_med = calc_true(obs, fp_med, CONFIG$assumed_se),
             true_lo  = calc_true(obs, fp_hi,  CONFIG$assumed_se),
             true_hi  = calc_true(obs, fp_lo,  CONFIG$assumed_se))]
    grid_long[[ci]] <- X
    cat(sprintf("  combo delta=%.3f, LB%d: mean obs %.1f%%, mean null %.1f%%, mean true %.1f%%\n",
                delta, lb_q, 100 * mean(X$obs), 100 * mean(X$fp_med),
                100 * mean(X$true_med, na.rm = TRUE)))
  }

  GRID <- rbindlist(grid_long, use.names = TRUE)
  fwrite(GRID, file.path(out_dir, "grid_obs_null_true_byAge.csv"))

  windows <- list("All ages" = quote(TRUE), ">=70" = quote(age >= 70),
                  ">=80" = quote(age >= 80))
  SUMM <- rbindlist(lapply(names(windows), function(nm)
    GRID[eval(windows[[nm]]),
         .(obs = mean(obs), null = mean(fp_med),
           true_med = mean(true_med, na.rm = TRUE),
           true_lo = mean(true_lo, na.rm = TRUE),
           true_hi = mean(true_hi, na.rm = TRUE)),
         by = .(delta, lb_q)][, window := nm]), use.names = TRUE)
  fwrite(SUMM, file.path(out_dir, "grid_summary.csv"))
  invisible(GRID)
}

if (isTRUE(getOption("punctuated.autorun"))) {
  for (coh in c("SHARE", "HRS")) run_threshold_grid(coh)
}
