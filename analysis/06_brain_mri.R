################################################################################
# 06_brain_mri.R
#
# MRI mega-analysis (Methods: "MRI mega-analysis"; Figure 7a/c/d).
#
# Pipeline, per region of interest (44 bilateral cortical + subcortical
# volumes from the longitudinal FreeSurfer 7.1.0 stream):
#   1. Site/scanner adjustment: subtract each site's deviation from the
#      global mean of the ROI volume.
#   2. Per subject: Theil-Sen slope of (adjusted) volume on age, robust
#      intercept, level at median age, and annual percent change
#      pct_per_yr = 100 * slope / level_at_median_age.
#   3. Outlier handling per ROI: hard trim at +/- 5%/year, then +/- 4 SD.
#   4. Bilateral averaging of left/right (cortical lh_/rh_, subcortical
#      Left-/Right-).
#   5. Logistic regression per ROI: stable-performer status (conservative
#      rule = 1, lenient non-stable = 0) on the standardized ROI measure,
#      adjusted for age at median brain measurement, sex, and standardized
#      estimated total intracranial volume, with each participant's
#      likelihood contribution weighted by their brain follow-up span
#      (span / median span). Benjamini-Hochberg FDR at 5% across regions.
#   6. Parallel models with the Theil-Sen volume LEVEL at median age as
#      predictor instead of change.
#
# INPUT :
#   CONFIG$file_mri_brain : long table with columns
#     subject_id, site, age, roi, value, EstimatedTotalIntraCranialVol,
#     sex_female (0/1). `roi` carries FreeSurfer names with hemisphere
#     prefixes (lh_*_volume / rh_*_volume, Left-* / Right-*).
#   Per-ID memory flags for the MRI subsample from script 02
#     (CONFIG$out_dir/MRI/per_id_slopes_and_flags.rds).
# OUTPUT: CONFIG$out_dir/brain/
#   brain_summary_per_subject.csv, roi_logistic_change.csv,
#   roi_logistic_level.csv
################################################################################

if (!exists("CONFIG")) stop("Source analysis/00_config_template.R first.")
suppressPackageStartupMessages({ library(data.table) })

## ---------------------------------------------------------------------------
## Build the per-subject brain summary from the long ROI table
## ---------------------------------------------------------------------------
build_brain_summary <- function(brain) {
  setDT(brain)
  stopifnot(all(c("subject_id", "site", "age", "roi", "value") %in% names(brain)))

  age_med_brain <- brain[, .(age_med_brain = median(age, na.rm = TRUE),
                             yrs_span_brain = max(age, na.rm = TRUE) -
                                              min(age, na.rm = TRUE)),
                         by = subject_id]

  res_list <- lapply(unique(brain$roi), function(v) {
    dt <- brain[roi == v & is.finite(value) & is.finite(age)]
    if (!nrow(dt)) return(NULL)
    ## 1) site adjustment: align site means to the global mean
    global_mean <- dt[, mean(value, na.rm = TRUE)]
    site_means <- dt[, .(dev = mean(value, na.rm = TRUE) - global_mean), by = site]
    dt <- site_means[dt, on = "site"]
    dt[, value_adj := value - dev]
    ## 2) per-subject TS slope, robust intercept, level, %/year
    per_sub <- dt[, {
      s <- ts_slope(age, value_adj)
      if (!is.finite(s) || .N < 2L) .(slope = NA_real_, b0 = NA_real_)
      else .(slope = s, b0 = median(value_adj - s * age, na.rm = TRUE))
    }, by = subject_id]
    per_sub <- age_med_brain[per_sub, on = "subject_id"]
    per_sub[, level_med := b0 + slope * age_med_brain]
    per_sub[, pct_per_yr := ifelse(is.finite(level_med) & level_med > 0,
                                   100 * slope / level_med, NA_real_)]
    per_sub[, roi := v]
    per_sub
  })
  brain_long <- rbindlist(res_list, use.names = TRUE, fill = TRUE)

  pct_wide <- dcast(brain_long, subject_id ~ roi, value.var = "pct_per_yr")
  setnames(pct_wide, setdiff(names(pct_wide), "subject_id"),
           paste0("pctyr_", setdiff(names(pct_wide), "subject_id")))
  lvl_wide <- dcast(brain_long, subject_id ~ roi, value.var = "level_med")
  setnames(lvl_wide, setdiff(names(lvl_wide), "subject_id"),
           paste0("level_", setdiff(names(lvl_wide), "subject_id")))
  summ <- merge(pct_wide, lvl_wide, by = "subject_id", all = TRUE)
  summ <- age_med_brain[summ, on = "subject_id"]

  ## TIV: per-subject median across scans; sex
  if ("EstimatedTotalIntraCranialVol" %in% names(brain)) {
    tiv <- brain[is.finite(EstimatedTotalIntraCranialVol),
                 .(EstimatedTotalIntraCranialVol =
                     median(EstimatedTotalIntraCranialVol, na.rm = TRUE)),
                 by = subject_id]
    summ <- tiv[summ, on = "subject_id"]
  }
  if ("sex_female" %in% names(brain)) {
    sx <- brain[!is.na(sex_female),
                .(sex_female = as.integer(first(sex_female))), by = subject_id]
    summ <- sx[summ, on = "subject_id"]
  }

  ## 3) outlier trimming on pctyr columns: +/- 5%/year, then +/- 4 SD
  pct_cols <- grep("^pctyr_", names(summ), value = TRUE)
  for (v in pct_cols) {
    x <- summ[[v]]
    x[is.finite(x) & abs(x) > 5] <- NA_real_
    m <- mean(x, na.rm = TRUE); s <- sd(x, na.rm = TRUE)
    if (is.finite(s) && s > 0) x[is.finite(x) & abs(x - m) > 4 * s] <- NA_real_
    set(summ, j = v, value = x)
  }

  ## 4) bilateral averaging for both measures
  for (prefix in c("pctyr_", "level_")) {
    cols <- grep(paste0("^", prefix), names(summ), value = TRUE)
    ## cortical lh_/rh_
    lh <- grep(paste0("^", prefix, "lh_"), cols, value = TRUE)
    for (b in sub(paste0("^", prefix, "lh_"), "", lh)) {
      cl <- paste0(prefix, "lh_", b); cr <- paste0(prefix, "rh_", b)
      if (all(c(cl, cr) %in% cols))
        summ[, (paste0(prefix, "bi_", b)) :=
               rowMeans(cbind(get(cl), get(cr)), na.rm = TRUE)]
    }
    ## subcortical Left-/Right-
    lf <- grep(paste0("^", prefix, "Left-"), cols, value = TRUE)
    for (b in sub(paste0("^", prefix, "Left-"), "", lf)) {
      cl <- paste0(prefix, "Left-", b); cr <- paste0(prefix, "Right-", b)
      if (all(c(cl, cr) %in% cols))
        summ[, (paste0(prefix, "bi_", b)) :=
               rowMeans(cbind(get(cl), get(cr)), na.rm = TRUE)]
    }
  }
  summ
}

## ---------------------------------------------------------------------------
## Interval-weighted logistic contrast across ROIs
## ---------------------------------------------------------------------------
run_roi_logistic <- function(analysis_dt, roi_cols, measure_label,
                             y_col = "y") {
  D <- copy(analysis_dt)
  ## standardize predictors and TIV
  for (v in c(roi_cols, "EstimatedTotalIntraCranialVol"))
    if (v %in% names(D) && is.numeric(D[[v]])) set(D, j = v, value = zscore(D[[v]]))
  span <- pmax(D$yrs_span_brain, 0.1)
  D[, w_int := span / median(span, na.rm = TRUE)]

  UR <- rbindlist(lapply(roi_cols, function(v) {
    x <- D[[v]]
    if (sum(is.finite(x)) < 20 || sd(x, na.rm = TRUE) == 0) return(NULL)
    f <- as.formula(paste0(y_col, " ~ age_med_brain + sex + EstimatedTotalIntraCranialVol + `", v, "`"))
    fit <- try(glm(f, data = D, family = binomial(), weights = D$w_int),
               silent = TRUE)
    if (inherits(fit, "try-error")) return(NULL)
    ct <- summary(fit)$coef
    hit <- grep(paste0("^`?", gsub("([][{}()^$.|*+?\\\\-])", "\\\\\\1", v), "`?$"),
                rownames(ct), value = TRUE)
    if (length(hit) != 1) return(NULL)
    data.table(roi = v, beta = unname(ct[hit, "Estimate"]),
               se = unname(ct[hit, "Std. Error"]),
               p = unname(ct[hit, "Pr(>|z|)"]),
               n = length(fit$y))
  }), use.names = TRUE, fill = TRUE)
  UR <- UR[is.finite(beta) & is.finite(se)]
  UR[, `:=`(or = exp(beta), lcl = exp(beta - 1.96 * se),
            ucl = exp(beta + 1.96 * se),
            q_bh = p.adjust(p, method = "BH"), measure = measure_label)]
  setorder(UR, p)
  UR
}

run_brain_mri <- function() {
  out_dir <- file.path(CONFIG$out_dir, "brain")
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

  brain <- as.data.table(readRDS(CONFIG$file_mri_brain))
  summ <- build_brain_summary(brain)
  fwrite(summ, file.path(out_dir, "brain_summary_per_subject.csv"))

  ## memory flags from the MRI-subsample pipeline (script 02)
  RES <- readRDS(file.path(CONFIG$out_dir, "MRI", "per_id_slopes_and_flags.rds"))
  analysis_dt <- merge(summ, RES[, .(subject_id = id, maint_conservative,
                                     maint_medium, maint_lenient)],
                       by = "subject_id")
  analysis_dt[, sex := factor(ifelse(sex_female == 1, "Female", "Male"))]

  ## primary contrast: conservative stable (1) vs lenient non-stable (0)
  D <- analysis_dt[maint_conservative == TRUE | maint_lenient == FALSE]
  D <- D[is.finite(age_med_brain) & !is.na(sex) &
           is.finite(EstimatedTotalIntraCranialVol) & is.finite(yrs_span_brain)]
  D[, y := as.integer(maint_conservative == TRUE)]
  cat(sprintf("Analysis sample: %d (stable %d, non-stable %d)\n",
              nrow(D), sum(D$y == 1), sum(D$y == 0)))

  pct_bi <- grep("^pctyr_bi_", names(D), value = TRUE)
  lvl_bi <- grep("^level_bi_", names(D), value = TRUE)

  UR_change <- run_roi_logistic(D, pct_bi, "annual_percent_change")
  fwrite(UR_change, file.path(out_dir, "roi_logistic_change.csv"))
  cat("\nTop regions (change), FDR < .05:\n")
  print(UR_change[q_bh < 0.05,
                  .(roi, OR = round(or, 2),
                    CI = sprintf("[%.2f, %.2f]", lcl, ucl),
                    p = signif(p, 2), q_BH = signif(q_bh, 2))])

  UR_level <- run_roi_logistic(D, lvl_bi, "level_at_median_age")
  fwrite(UR_level, file.path(out_dir, "roi_logistic_level.csv"))

  invisible(list(change = UR_change, level = UR_level))
}

if (isTRUE(getOption("punctuated.autorun"))) run_brain_mri()
