################################################################################
# 04_stable_bouts.R
#
# Stable-bout analyses (Methods: "Stable-bout analyses"; SI Section 5),
# run on the pooled SHARE + HRS data and per cohort.
#
#   - A stable bout is a contiguous within-person window of >= W consecutive
#     waves (W = 4-13) satisfying the conservative criterion within the
#     window (LOO Theil-Sen lb95 >= 0).
#   - For each W, the prevalence of having at least one qualifying bout is
#     computed among participants with at least W assessments, both anywhere
#     in follow-up and restricted to bouts overlapping ages 75-85, and is
#     corrected for classification error with the same simulation-based
#     null + PPV approach as the main classification (cohort-stratified
#     expected-slope GAMs).
#   - "Time-limited state": pre- and post-bout Theil-Sen slopes for
#     participants with a qualifying bout (HRS, which has the longest
#     follow-up).
#   - Bout timing: probability that the first W waves, the last W waves, or
#     any window qualifies.
#
# INPUT : DAT_SHARE.rds, DAT_HRS.rds (+ per-ID tables from script 02)
# OUTPUT: CONFIG$out_dir/bouts/
#   obs_bouts_per_id.csv, TruePrev_{POOLED,BYCOHORT}_{ANYAGE,AGE75_85}_byWaves.csv,
#   HRS_TimeLimitedState_PerPerson.csv, HRS_TimeLimitedState_Summary.txt,
#   HRS_WindowTiming.csv
################################################################################

if (!exists("CONFIG")) stop("Source analysis/00_config_template.R first.")
suppressPackageStartupMessages({
  library(data.table); library(mgcv); library(parallel)
})

run_stable_bouts <- function(cohorts = c("SHARE", "HRS"),
                             n_sim = CONFIG$n_sim) {
  out_dir <- file.path(CONFIG$out_dir, "bouts")
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  AWIN <- CONFIG$age_win; W_THRESH <- CONFIG$w_thresholds

  ## ---- Pooled >=4-visit data ----
  ALL_DAT <- rbindlist(lapply(cohorts, function(coh) {
    D <- readRDS(file.path(CONFIG$out_dir, paste0("DAT_", coh, ".rds")))
    keep <- D[is.finite(age) & is.finite(score), .N, by = id][N >= CONFIG$min_vis, id]
    D[id %in% keep & is.finite(age) & is.finite(score),
      .(id, age, score, cohort)]
  }), use.names = TRUE)
  setkey(ALL_DAT, id, age)

  bout_fun <- function(a, y) {
    b_all <- find_longest_bout(a, y, min_W = 4L)
    b_win <- find_longest_bout(a, y, min_W = 4L, require_overlap = TRUE,
                               amin = AWIN[1], amax = AWIN[2])
    list(b_len_all = b_all$len, b_dur_all = b_all$dur,
         b_start_all = b_all$start_age, b_end_all = b_all$end_age,
         b_len_win = b_win$len, b_dur_win = b_win$dur,
         b_start_win = b_win$start_age, b_end_win = b_win$end_age)
  }

  cat("Computing observed bouts for", uniqueN(ALL_DAT$id), "participants...\n")
  OBS_BOUTS <- ALL_DAT[, c(list(cohort = cohort[1], n_waves_total = .N),
                           bout_fun(age, score)), by = id]
  fwrite(OBS_BOUTS, file.path(out_dir, "obs_bouts_per_id.csv"))

  ## ---- Stratified null model (expected-slope GAM per cohort) ----
  per_id <- ALL_DAT[, {
    s <- ts_slope(age, score)
    b0 <- ts_intercept(age, score, s)
    sigma <- if (is.finite(s)) sd(score - (b0 + s * age), na.rm = TRUE) else NA_real_
    .(age_med = median(age), slope_obs = s, sd_resid = sigma,
      cohort = cohort[1])
  }, by = id]
  per_id <- per_id[is.finite(slope_obs) & is.finite(sd_resid) & sd_resid > 0]
  per_id[, slope_exp := NA_real_]
  for (coh in unique(per_id$cohort)) {
    sub <- per_id[cohort == coh]
    m_gam <- gam(slope_obs ~ s(age_med, k = 10), data = sub)
    per_id[cohort == coh, slope_exp := predict(m_gam, newdata = sub)]
  }
  sim_input <- merge(ALL_DAT[, .(id, age, score, cohort)],
                     per_id[, .(id, slope_exp, sd_resid)], by = "id")
  sim_input[, b0_anchor := median(score - slope_exp * age, na.rm = TRUE), by = id]
  ids_sim <- unique(sim_input$id)
  OBS_BOUTS <- OBS_BOUTS[id %in% ids_sim]
  age_structure <- ALL_DAT[id %in% ids_sim, .(id, age)]

  ## ---- Null simulations (parallel) ----
  cat("Running", n_sim, "null bout simulations on", length(ids_sim),
      "IDs using", CONFIG$n_cores, "cores...\n")
  run_sim_iter <- function(iter) {
    null_dt <- sim_input[, .(
      age = age,
      score = (b0_anchor + slope_exp * age) + rnorm(.N, 0, sd_resid)
    ), by = id]
    null_dt[, bout_fun(age, score), by = id]
  }
  cl <- makeCluster(CONFIG$n_cores)
  clusterEvalQ(cl, suppressPackageStartupMessages(library(data.table)))
  clusterSetRNGStream(cl, 12345)
  clusterExport(cl, c("sim_input", "bout_fun", "find_longest_bout",
                      "loo_ts_lb", "ts_slope", "ts_intercept", "AWIN"),
                envir = environment())
  sim_results_list <- parLapply(cl, seq_len(n_sim), run_sim_iter)
  stopCluster(cl)

  ## ---- True-prevalence tables by W (pooled + by cohort) ----
  compute_trueprev <- function(cohort_name = "POOLED", def = c("all", "win")) {
    def <- match.arg(def)
    ids_coh <- if (cohort_name == "POOLED") ids_sim else
      intersect(ids_sim, unique(sim_input[cohort == cohort_name, id]))
    if (def == "all") {
      denom_ids <- ids_coh; len_col <- "b_len_all"; dur_col <- "b_dur_all"
      label <- "ANY_AGE"
    } else {
      denom_ids <- age_structure[id %in% ids_coh & age >= AWIN[1] & age <= AWIN[2],
                                 unique(id)]
      len_col <- "b_len_win"; dur_col <- "b_dur_win"; label <- "AGE_75_85"
    }
    if (!length(denom_ids)) return(NULL)
    obs_dt <- OBS_BOUTS[id %in% denom_ids]
    obs_dt[is.na(get(len_col)), (len_col) := 0L]
    rbindlist(lapply(W_THRESH, function(w) {
      obs_prev <- mean(obs_dt[[len_col]] >= w, na.rm = TRUE)
      mean_years <- mean(obs_dt[get(len_col) >= w, get(dur_col)], na.rm = TRUE)
      null_vals <- vapply(sim_results_list, function(sim_dt) {
        s <- as.data.table(sim_dt)[id %in% denom_ids]
        if (!nrow(s)) return(NA_real_)
        s[is.na(get(len_col)), (len_col) := 0L]
        mean(s[[len_col]] >= w, na.rm = TRUE)
      }, numeric(1))
      data.table(Cohort = cohort_name, Definition = label, Waves = w,
                 Denom_N = length(denom_ids), Obs = obs_prev,
                 Mean_Years = mean_years,
                 Null_Med = median(null_vals, na.rm = TRUE),
                 Null_Lo = quantile(null_vals, 0.05, na.rm = TRUE, type = 7),
                 Null_Hi = quantile(null_vals, 0.95, na.rm = TRUE, type = 7),
                 True_Med = calc_true(obs_prev, median(null_vals, na.rm = TRUE),
                                      CONFIG$assumed_se),
                 True_Lo = calc_true(obs_prev,
                                     quantile(null_vals, 0.95, na.rm = TRUE, type = 7),
                                     CONFIG$assumed_se),
                 True_Hi = calc_true(obs_prev,
                                     quantile(null_vals, 0.05, na.rm = TRUE, type = 7),
                                     CONFIG$assumed_se))
    }))
  }

  fwrite(compute_trueprev("POOLED", "all"),
         file.path(out_dir, "TruePrev_POOLED_ANYAGE_byWaves.csv"))
  fwrite(compute_trueprev("POOLED", "win"),
         file.path(out_dir, "TruePrev_POOLED_AGE75_85_byWaves.csv"))
  fwrite(rbindlist(lapply(cohorts, compute_trueprev, def = "all"), fill = TRUE),
         file.path(out_dir, "TruePrev_BYCOHORT_ANYAGE_byWaves.csv"))
  fwrite(rbindlist(lapply(cohorts, compute_trueprev, def = "win"), fill = TRUE),
         file.path(out_dir, "TruePrev_BYCOHORT_AGE75_85_byWaves.csv"))

  ## ---- HRS: maintenance as a time-limited state (pre/post slopes) ----
  DT_HRS <- ALL_DAT[cohort == "HRS" & id %in% ids_sim, .(id, age, score)]
  setorder(DT_HRS, id, age)
  HRS_PERIODS <- DT_HRS[, {
    n_total <- .N
    b <- find_longest_bout(age, score, min_W = 4L)
    if (b$len < 4L) {
      .(has_bout4 = FALSE, b_len = 0L, b_start = NA_real_, b_end = NA_real_,
        b_dur = NA_real_, pre_slope = NA_real_, post_slope = NA_real_)
    } else {
      pre_slope <- if (b$start_idx >= 3)
        ts_slope(age[1:(b$start_idx - 1)], score[1:(b$start_idx - 1)]) else NA_real_
      post_slope <- if (b$end_idx <= (n_total - 2))
        ts_slope(age[(b$end_idx + 1):n_total], score[(b$end_idx + 1):n_total]) else NA_real_
      .(has_bout4 = TRUE, b_len = b$len, b_start = b$start_age,
        b_end = b$end_age, b_dur = b$dur,
        pre_slope = pre_slope, post_slope = post_slope)
    }
  }, by = id]
  fwrite(HRS_PERIODS, file.path(out_dir, "HRS_TimeLimitedState_PerPerson.csv"))

  pre_def <- HRS_PERIODS[has_bout4 == TRUE & is.finite(pre_slope)]
  post_def <- HRS_PERIODS[has_bout4 == TRUE & is.finite(post_slope)]
  summary_lines <- c(
    "HRS: Maintenance as a time-limited state (Theil-Sen based)",
    sprintf("N participants (sim-aligned): %d", nrow(HRS_PERIODS)),
    sprintf("Prevalence with >=1 stable bout (>=4 waves): %.1f%%",
            100 * mean(HRS_PERIODS$has_bout4)),
    sprintf("Mean duration (years) of longest bout among those: %.2f",
            mean(HRS_PERIODS[has_bout4 == TRUE, b_dur], na.rm = TRUE)),
    sprintf("%% of bouts preceded by decline (pre TS slope < 0): %.1f%%",
            100 * mean(pre_def$pre_slope < 0)),
    sprintf("%% of bouts followed by decline (post TS slope < 0): %.1f%%",
            100 * mean(post_def$post_slope < 0)))
  writeLines(summary_lines,
             file.path(out_dir, "HRS_TimeLimitedState_Summary.txt"))
  cat(paste(summary_lines, collapse = "\n"), "\n")

  ## ---- HRS: bout timing (first W / last W / anywhere) ----
  qualifies <- function(x, y) {
    lb <- loo_ts_lb(x, y, 0.05); is.finite(lb) && lb >= 0
  }
  timing <- rbindlist(lapply(W_THRESH, function(W) {
    DT_HRS[, if (.N >= W) {
      first_ok <- qualifies(age[1:W], score[1:W])
      last_ok  <- qualifies(age[(.N - W + 1):.N], score[(.N - W + 1):.N])
      any_ok <- FALSE
      for (i in 1:(.N - W + 1)) {
        if (qualifies(age[i:(i + W - 1)], score[i:(i + W - 1)])) {
          any_ok <- TRUE; break
        }
      }
      .(W = W, first_ok = first_ok, last_ok = last_ok, any_ok = any_ok)
    }, by = id]
  }))
  SUMW <- timing[, .(N_eligible = .N, Prev_first = mean(first_ok),
                     Prev_last = mean(last_ok), Prev_any = mean(any_ok)),
                 by = W]
  fwrite(SUMW, file.path(out_dir, "HRS_WindowTiming.csv"))
  print(SUMW)

  invisible(list(OBS_BOUTS = OBS_BOUTS, sim_input = sim_input,
                 HRS_PERIODS = HRS_PERIODS))
}

if (isTRUE(getOption("punctuated.autorun"))) run_stable_bouts()
