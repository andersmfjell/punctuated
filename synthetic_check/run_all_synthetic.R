################################################################################
# run_all_synthetic.R
#
# End-to-end check of the analysis chain on synthetic data (no cohort access
# required). Generates synthetic raw files in the formats the pipeline
# expects, then runs analysis scripts 01-09 with reduced simulation settings.
#
# Usage, from the repository root:
#   Rscript synthetic_check/run_all_synthetic.R
#
# Expected runtime: ~5-15 minutes on a normal laptop. The point is to verify
# that every script runs and produces its outputs, not to reproduce the
# manuscript's numbers (those require the real cohort data and the full
# n_sim = 200).
################################################################################

REPO <- normalizePath(".")
if (!file.exists(file.path(REPO, "R", "punctuated_core.R")))
  stop("Run this from the repository root: Rscript synthetic_check/run_all_synthetic.R")

SYNTH <- file.path(tempdir(), "punctuated_synth")
OUT   <- file.path(tempdir(), "punctuated_synth_out")
unlink(OUT, recursive = TRUE); dir.create(OUT, recursive = TRUE)

## 1) Synthetic raw data ------------------------------------------------------
source(file.path(REPO, "synthetic_check", "make_synthetic_data.R"))
# (make_synthetic_data.R wrote into tempdir()/punctuated_synth via its default)

## 2) Reduced-size CONFIG -----------------------------------------------------
CONFIG <- list(
  repo_dir = REPO,
  out_dir  = OUT,
  file_share  = file.path(SYNTH, "easySHARE_synth.rda"),
  file_hrs    = file.path(SYNTH, "randhrs_synth.dta"),
  file_betula = file.path(SYNTH, "betula_synth.rds"),
  betula_vars = list(id = "ID", age = "AGE", score = "MEMORY_SCORE", sex = "SEX"),
  file_mri_memory = file.path(SYNTH, "mri_memory_synth.rds"),
  file_mri_brain  = file.path(SYNTH, "mri_brain_synth.rds"),
  file_share_eol  = file.path(SYNTH, "df.eolbywave_synth.rds"),
  n_sim = 8L,                      # manuscript: 200
  assumed_se = 0.80,
  se_grid = c(0.80),
  tau = 0.01,
  min_vis = 4L,
  age_grid = seq(55, 90, by = 1),
  half_window = 1.5,
  min_win_n = 15L,                 # synthetic samples are small
  w_thresholds = 4:6,
  age_win = c(70, 85),             # widened for the small synthetic sample
  back_age = 55,
  older_thresh = 72,
  cohort_bin = 10,                 # wider bins for the small synthetic sample
  norm_min_n = 8,                  # manuscript: 30; lowered for the small sample
  slope_cuts = c(0.000, -0.100),
  lb_qs = c(95, 50),
  n_cores = 2L
)
dir.create(CONFIG$out_dir, recursive = TRUE, showWarnings = FALSE)
source(file.path(REPO, "R", "punctuated_core.R"))

step <- function(label, expr) {
  cat("\n########################################################\n##",
      label, "\n########################################################\n")
  t0 <- Sys.time()
  force(expr)
  cat(sprintf("## DONE (%.1f s)\n", as.numeric(difftime(Sys.time(), t0, "secs"))))
}

A <- function(f) file.path(REPO, "analysis", f)

step("01 prepare data", {
  source(A("01_prepare_data.R")); run_prepare()
})
step("02 stable performers (all cohorts)", {
  source(A("02_stable_performers.R"))
  for (coh in c("SHARE", "HRS", "BETULA", "MRI")) run_stable_performers(coh)
})
step("03 threshold grid (SHARE)", {
  source(A("03_threshold_grid.R")); run_threshold_grid("SHARE")
})
step("04 stable bouts (SHARE + HRS)", {
  source(A("04_stable_bouts.R")); run_stable_bouts()
})
step("05 back-projection", {
  source(A("05_back_projection.R")); run_back_projection()
})
step("06 brain MRI", {
  source(A("06_brain_mri.R")); run_brain_mri()
})
step("07 lifestyle / sociodemographic", {
  source(A("07_lifestyle_sociodemographic.R")); run_lifestyle()
})
step("08 mortality (SHARE)", {
  source(A("08_mortality_SHARE.R"))
})
step("09 trajectory simulation (Fig 6F)", {
  source(A("09_trajectory_simulation.R"))
})

cat("\n==========================================================\n")
cat("SYNTHETIC CHECK COMPLETE. Outputs in:", OUT, "\n")
cat("==========================================================\n")
print(list.files(OUT, recursive = TRUE))
