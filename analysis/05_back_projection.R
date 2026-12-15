################################################################################
# 05_back_projection.R
#
# Back-projection and birth-cohort standardization (Methods section of the
# same name; Figure 6 panels C-E).
#
#   - Each participant's memory score is extrapolated linearly backwards to
#     age 55 using their estimated slope and (robust) intercept.
#   - Back-projected scores are z-standardized against the participant's own
#     5-year birth cohort, with cohort norms at age 55 derived from
#     participants observed at ages 50-60 (Theil-Sen estimated level at 55).
#   - SHARE: back-projection uses each participant's full-window Theil-Sen
#     line, evaluated among participants aged >= 75 (Fig. 6C).
#   - HRS: two projections for the same individuals, one anchored to the
#     slope estimated within an identified stable bout (overlapping ages
#     75-85), one using the slope fitted across the full observation window
#     (Fig. 6D-E).
#
# INPUT : DAT_SHARE.rds / DAT_HRS.rds (need birth_year) and the bout machinery
# OUTPUT: CONFIG$out_dir/back_projection/
#   <cohort>_BackProjection_PerPerson.csv
#   <cohort>_BackProjection_Cutoffs_Table.csv (fractions below the 25th/15th/
#   10th/5th birth-cohort percentile at 55, with risk ratios)
################################################################################

if (!exists("CONFIG")) stop("Source analysis/00_config_template.R first.")
suppressPackageStartupMessages({ library(data.table) })

.cuts <- data.table(cutoff = c("<25th", "<15th", "<10th", "<5th"),
                    z_thr = qnorm(c(0.25, 0.15, 0.10, 0.05)))

## Cohort norms at BACK_AGE from participants observed at ages 50-60:
## per-person TS-estimated level at 55 (>= 2 points in the window), then
## mean and SD per birth cohort (bins of CONFIG$cohort_bin years, n >= 30).
.cohort_norms <- function(DT, back_age, min_pts = 2,
                          min_n = if (!is.null(CONFIG$norm_min_n)) CONFIG$norm_min_n else 30) {
  norm_per_id <- DT[age >= 50 & age <= 60 & is.finite(birth_cohort_num),
                    if (.N >= min_pts) {
                      s <- ts_slope(age, score)
                      b0 <- ts_intercept(age, score, s)
                      .(y55_norm = b0 + s * back_age)
                    }, by = .(id, birth_cohort_num)]
  NORM <- norm_per_id[is.finite(y55_norm),
                      .(mu = mean(y55_norm), sd = sd(y55_norm), n = .N),
                      by = birth_cohort_num]
  NORM[is.finite(sd) & sd > 0 & n >= min_n]
}

.cutoff_table <- function(PER, zcol, flagcol) {
  rbindlist(lapply(seq_len(nrow(.cuts)), function(i) {
    thr <- .cuts$z_thr[i]
    A <- PER[get(flagcol) == TRUE,  mean(get(zcol) < thr, na.rm = TRUE)]
    nA <- PER[get(flagcol) == TRUE,  sum(is.finite(get(zcol)))]
    B <- PER[get(flagcol) == FALSE, mean(get(zcol) < thr, na.rm = TRUE)]
    nB <- PER[get(flagcol) == FALSE, sum(is.finite(get(zcol)))]
    data.table(cutoff = .cuts$cutoff[i], z_thr = thr,
               p_stable = A, n_stable = nA,
               p_nonstable = B, n_nonstable = nB,
               RR = A / B, RD = A - B)
  }))
}

run_back_projection <- function() {
  out_dir <- file.path(CONFIG$out_dir, "back_projection")
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  BACK_AGE <- CONFIG$back_age
  AWIN <- CONFIG$age_win

  for (coh in c("SHARE", "HRS")) {
    cat("\n============ Back-projection:", coh, "============\n")
    DAT <- readRDS(file.path(CONFIG$out_dir, paste0("DAT_", coh, ".rds")))
    RES <- readRDS(file.path(CONFIG$out_dir, coh, "per_id_slopes_and_flags.rds"))
    DT <- DAT[id %in% RES$id & is.finite(age) & is.finite(score)]
    if (!"birth_year" %in% names(DT) || all(is.na(DT$birth_year)))
      stop(coh, ": birth_year required for cohort standardization.")
    DT[, birth_cohort_num := floor(birth_year / CONFIG$cohort_bin) * CONFIG$cohort_bin]
    setorder(DT, id, age)

    NORM <- .cohort_norms(DT, BACK_AGE)
    bc_tab <- unique(DT[is.finite(birth_cohort_num), .(id, birth_cohort_num)])

    if (coh == "SHARE") {
      ## Full-window TS projection; stable = conservative rule; aged >= 75
      PER <- merge(RES, bc_tab, by = "id")
      PER <- merge(PER, NORM, by = "birth_cohort_num")
      PER <- PER[age_max >= CONFIG$older_thresh]
      PER[, y55 := b0_med + slope_ts * BACK_AGE]
      PER[, z55 := (y55 - mu) / sd]
      PER <- PER[is.finite(z55)]
      tab <- .cutoff_table(PER, "z55", "maint_conservative")
      fwrite(PER[, .(id, birth_cohort_num, age_max, slope_ts,
                     maint_conservative, y55, z55)],
             file.path(out_dir, "SHARE_BackProjection_PerPerson.csv"))
      fwrite(tab, file.path(out_dir, "SHARE_BackProjection_Cutoffs_Table.csv"))
      print(tab)
    } else {
      ## HRS: bout-anchored vs whole-window projections, bout overlapping 75-85
      PER0 <- DT[, {
        s_all <- ts_slope(age, score)
        b0_all <- ts_intercept(age, score, s_all)
        b <- find_longest_bout(age, score, min_W = 4L, require_overlap = TRUE,
                               amin = AWIN[1], amax = AWIN[2])
        .(n_waves = .N, age_max = max(age),
          slope_all = s_all, b0_all = b0_all,
          b_len = b$len, bout_slope = b$slope_bout, bout_b0 = b$b0_bout)
      }, by = id]
      PER0 <- merge(PER0, bc_tab, by = "id")
      PER0 <- PER0[age_max >= CONFIG$older_thresh]
      PER0[, maint_bout := b_len >= 4L]
      ## Main: stable use within-bout line; non-stable the whole-window line
      PER0[, y55_main := fifelse(maint_bout, bout_b0 + bout_slope * BACK_AGE,
                                 b0_all + slope_all * BACK_AGE)]
      ## Sensitivity: everyone the whole-window line
      PER0[, y55_sens := b0_all + slope_all * BACK_AGE]
      PER <- merge(PER0, NORM, by = "birth_cohort_num")
      PER[, z55_main := (y55_main - mu) / sd]
      PER[, z55_sens := (y55_sens - mu) / sd]
      PER <- PER[is.finite(z55_main) & is.finite(z55_sens) & !is.na(maint_bout)]
      tab_main <- .cutoff_table(PER, "z55_main", "maint_bout")[, analysis := "within_bout"]
      tab_sens <- .cutoff_table(PER, "z55_sens", "maint_bout")[, analysis := "whole_window"]
      tab <- rbindlist(list(tab_main, tab_sens), use.names = TRUE)
      fwrite(PER[, .(id, birth_cohort_num, age_max, maint_bout, b_len,
                     slope_all, bout_slope, y55_main, y55_sens,
                     z55_main, z55_sens)],
             file.path(out_dir, "HRS_BackProjection_PerPerson.csv"))
      fwrite(tab, file.path(out_dir, "HRS_BackProjection_Cutoffs_Table.csv"))
      print(tab)
    }
  }
  invisible(NULL)
}

if (isTRUE(getOption("punctuated.autorun"))) run_back_projection()
