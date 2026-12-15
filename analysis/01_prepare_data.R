################################################################################
# 01_prepare_data.R
#
# Reads and harmonizes the cohort data, applies the practice-effect
# correction, and writes the standardized long-format analysis files that all
# downstream scripts consume.
#
# INPUT  (set paths in 00_config_template.R):
#   - easySHARE release 9.0.0 (.rda), waves 1-9
#   - RAND HRS Longitudinal File 1992-2022 (.dta)
#   - Betula long-format memory export (any of .rds/.rda/.csv)
#   - MRI-subsample memory long table (subject_id, age, score_raw)
#
# OUTPUT (in CONFIG$out_dir):
#   - DAT_<cohort>.rds : data.table(id, age, score_raw, score, prior_tests, cohort)
#     where `score` is the practice-corrected memory score.
#   - practice_coefficients.csv : the estimated retest coefficient per cohort.
#
# The practice correction follows Methods ("Practice-effect correction"):
# OLS of the raw composite recall score on a natural spline of age (df = 8)
# plus a monotonic retest term log(1 + prior tests), estimated separately per
# cohort; the retest component is subtracted from each observation.
################################################################################

if (!exists("CONFIG")) stop("Source analysis/00_config_template.R first.")
suppressPackageStartupMessages({
  library(data.table); library(haven); library(dplyr); library(tidyr)
})

prac_coefs <- list()

## ============================================================================
## 1) SHARE (easySHARE rel. 9.0.0): recall_1 + recall_2, age from int_year -
##    birth year; negative recall codes are missing.
## ============================================================================
process_share <- function(filepath) {
  cat("\nProcessing SHARE...\n")
  if (!file.exists(filepath)) stop("SHARE file not found: ", filepath)
  e <- new.env(); load(filepath, envir = e)
  obj <- ls(e)
  sizes <- sapply(obj, function(nm) if (is.data.frame(e[[nm]])) nrow(e[[nm]]) else 0L)
  DT <- as.data.table(e[[obj[which.max(sizes)]]]); rm(e)

  req <- c("mergeid", "int_year", "dn003_mod", "recall_1", "recall_2")
  stopifnot(all(req %in% names(DT)))
  DT <- DT[, ..req]
  DT[, mergeid := as.character(mergeid)]
  DT[, int_year := as.integer(int_year)]
  if (is.factor(DT$dn003_mod)) DT[, dn003_mod := as.character(dn003_mod)]
  DT[, birth_year := suppressWarnings(as.integer(dn003_mod))]
  DT[birth_year < 1900 | birth_year > 2015, birth_year := NA_integer_]
  DT[, age := int_year - birth_year]
  for (v in c("recall_1", "recall_2")) {
    x <- suppressWarnings(as.numeric(DT[[v]])); x[is.finite(x) & x < 0] <- NA_real_
    set(DT, j = v, value = x)
  }
  DT[, score_raw := recall_1 + recall_2]
  DT <- DT[is.finite(age) & is.finite(score_raw)]
  DT <- unique(DT, by = c("mergeid", "int_year"))
  out <- DT[, .(id = paste0("SHARE_", mergeid), age, score_raw,
                birth_year, cohort = "SHARE")]
  setorder(out, id, age)
  out
}

## ============================================================================
## 2) HRS (RAND file): immediate + delayed recall. Waves 3-13 use r{w}imrc /
##    r{w}dlrc; waves 14-15 use the imrcp/imrcw and dlrcp/dlrcw variables,
##    coalesced. Stata tagged missings are zapped; negatives are missing.
## ============================================================================
process_hrs <- function(filepath) {
  cat("\nProcessing HRS...\n")
  if (!file.exists(filepath)) stop("HRS file not found: ", filepath)
  to_num_na <- function(x) suppressWarnings(as.numeric(haven::zap_missing(x)))
  HRS_RAW <- read_dta(filepath)

  waves_early <- 3:13; waves_late <- 14:15
  df_early <- HRS_RAW %>%
    select(hhidpn, rabyear,
           all_of(paste0("r", waves_early, "dlrc")),
           all_of(paste0("r", waves_early, "imrc")),
           all_of(paste0("r", waves_early, "agey_e"))) %>%
    pivot_longer(cols = -c(hhidpn, rabyear),
                 names_to = c("wave", ".value"),
                 names_pattern = "r(\\d+)(dlrc|imrc|agey_e)") %>%
    mutate(wave = as.integer(wave), age = to_num_na(agey_e),
           mem_delayed = to_num_na(dlrc), mem_immed = to_num_na(imrc))
  df_late <- HRS_RAW %>%
    select(hhidpn, rabyear,
           all_of(paste0("r", waves_late, "dlrcp")),
           all_of(paste0("r", waves_late, "dlrcw")),
           all_of(paste0("r", waves_late, "imrcp")),
           all_of(paste0("r", waves_late, "imrcw")),
           all_of(paste0("r", waves_late, "agey_e"))) %>%
    pivot_longer(cols = -c(hhidpn, rabyear),
                 names_to = c("wave", ".value"),
                 names_pattern = "r(\\d+)(dlrcp|dlrcw|imrcp|imrcw|agey_e)") %>%
    mutate(wave = as.integer(wave), age = to_num_na(agey_e),
           mem_delayed = coalesce(to_num_na(dlrcp), to_num_na(dlrcw)),
           mem_immed   = coalesce(to_num_na(imrcp), to_num_na(imrcw)))

  DT <- bind_rows(df_early, df_late) %>%
    mutate(mem_delayed = ifelse(is.finite(mem_delayed) & mem_delayed < 0, NA_real_, mem_delayed),
           mem_immed   = ifelse(is.finite(mem_immed)   & mem_immed   < 0, NA_real_, mem_immed),
           score_raw = mem_immed + mem_delayed,
           birth_year = suppressWarnings(as.integer(haven::zap_missing(rabyear)))) %>%
    filter(is.finite(age), is.finite(score_raw)) %>%
    as.data.table()
  DT[birth_year < 1890 | birth_year > 2025, birth_year := NA_integer_]
  out <- DT[, .(id = paste0("HRS_", hhidpn), age, score_raw, birth_year,
                cohort = "HRS")]
  setorder(out, id, age)
  out
}

## ============================================================================
## 3) Betula: long-format export with user-specified column names.
##    (Composite memory score, range 0-76; see SI Section 1.)
## ============================================================================
process_betula <- function(filepath, vars) {
  cat("\nProcessing Betula...\n")
  if (!file.exists(filepath)) stop("Betula file not found: ", filepath)
  ext <- tolower(tools::file_ext(filepath))
  DT <- switch(ext,
    "rds" = as.data.table(readRDS(filepath)),
    "rda" = , "rdata" = {
      e <- new.env(); o <- load(filepath, envir = e)
      best <- o[which.max(vapply(o, function(nm) {
        x <- e[[nm]]; if (is.data.frame(x)) nrow(x) else 0L }, 1L))]
      as.data.table(e[[best]])
    },
    "csv" = fread(filepath),
    stop("Unsupported file type: ", ext))
  setnames(DT, old = unlist(vars[c("id", "age", "score")]),
           new = c("id_orig", "age", "score_raw"))
  out <- DT[is.finite(as.numeric(age)) & is.finite(as.numeric(score_raw)),
            .(id = paste0("BET_", as.character(id_orig)),
              age = as.numeric(age), score_raw = as.numeric(score_raw),
              birth_year = NA_integer_, cohort = "BETULA")]
  setorder(out, id, age)
  out
}

## ============================================================================
## 4) MRI subsample: memory composite already computed per study (first
##    principal component of all episodic tests, z-standardized within study;
##    see SI Sections 1 and 3). Expects subject_id, age, score_raw.
## ============================================================================
process_mri_memory <- function(filepath) {
  cat("\nProcessing MRI-subsample memory data...\n")
  if (!file.exists(filepath)) stop("MRI memory file not found: ", filepath)
  DT <- as.data.table(readRDS(filepath))
  stopifnot(all(c("subject_id", "age", "score_raw") %in% names(DT)))
  out <- DT[is.finite(age) & is.finite(score_raw),
            .(id = as.character(subject_id), age = as.numeric(age),
              score_raw = as.numeric(score_raw),
              birth_year = NA_integer_, cohort = "MRI")]
  setorder(out, id, age)
  out
}

## ============================================================================
## Run: load each cohort, apply the practice correction, save.
## ============================================================================
run_prepare <- function(cohorts = c("SHARE", "HRS", "BETULA", "MRI")) {
  for (coh in cohorts) {
    DT <- switch(coh,
      SHARE  = process_share(CONFIG$file_share),
      HRS    = process_hrs(CONFIG$file_hrs),
      BETULA = process_betula(CONFIG$file_betula, CONFIG$betula_vars),
      MRI    = process_mri_memory(CONFIG$file_mri_memory))
    b <- practice_correct(DT)   # adds prior_tests, pt_log, score
    prac_coefs[[coh]] <<- b
    cat(sprintf("  %s: retest coefficient = %.4f per log(1 + prior tests); %d rows, %d participants\n",
                coh, b, nrow(DT), uniqueN(DT$id)))
    saveRDS(DT, file.path(CONFIG$out_dir, paste0("DAT_", coh, ".rds")))
  }
  fwrite(data.table(cohort = names(prac_coefs),
                    retest_coef = unlist(prac_coefs)),
         file.path(CONFIG$out_dir, "practice_coefficients.csv"))
  invisible(NULL)
}

# To execute directly: options(punctuated.autorun = TRUE) before sourcing,
# or call run_prepare() yourself (possibly with a subset of cohorts).
if (isTRUE(getOption("punctuated.autorun"))) run_prepare()
