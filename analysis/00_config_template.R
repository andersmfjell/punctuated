################################################################################
# 00_config_template.R  —  EDIT THIS FILE, then source it before any script.
#
# Every analysis script reads its settings from the CONFIG list below.
# Cohort data files are NOT distributed with this repository (see Data
# Availability statement in the paper); set the paths to your local copies
# after obtaining access from the respective data owners.
################################################################################

CONFIG <- list(

  ## ---- Where this repository lives, and where outputs go --------------------
  repo_dir = ".",                       # repository root
  out_dir  = file.path(".", "output"),  # all results and figures land here

  ## ---- Cohort data files (restricted access; set your own paths) ------------
  file_share = "path/to/easySHARE_rel9_0_0.rda",     # easySHARE release 9.0.0
  file_hrs   = "path/to/randhrs1992_2022v1.dta",     # RAND HRS Longitudinal File
  file_betula = "path/to/betula_memory_long.rds",    # Betula long-format export

  ## Betula column mapping (the pipeline is cohort-agnostic after renaming)
  betula_vars = list(id = "ID", age = "AGE", score = "MEMORY_SCORE", sex = "SEX"),

  ## MRI subsample inputs (long tables; see analysis/06_brain_mri.R header)
  file_mri_memory = "path/to/mri_memory_long.rds",   # subject_id, age, score_raw
  file_mri_brain  = "path/to/mri_brain_long.rds",    # subject_id, site, age, roi, value, EstimatedTotalIntraCranialVol, sex_female

  ## ---- Analysis constants (manuscript values; change only for testing) ------
  n_sim        = 200L,        # null-simulation replicates (manuscript: 200)
  assumed_se   = 0.80,        # assumed sensitivity for the PPV-style correction
  se_grid      = c(0.70, 0.80, 0.90),
  tau          = 0.01,        # tolerance for the conservative rule (units/year)
  min_vis      = 4L,          # minimum number of memory assessments
  age_grid     = seq(55, 90, by = 0.5),
  half_window  = 1.5,
  min_win_n    = 30L,
  w_thresholds = 4:13,        # stable-bout length thresholds (waves)
  age_win      = c(75, 85),   # late-life window for bout overlap analyses
  back_age     = 55,          # age to back-project to
  older_thresh = 75,          # minimum max-observed age for back-projection
  cohort_bin   = 5,           # birth-cohort bin width (years) for norms
  norm_min_n   = 30,          # minimum n per birth cohort for age-55 norms

  ## Robustness grid for classification thresholds (SI Sections 2 and 7)
  slope_cuts = c(0.000, -0.025, -0.050, -0.075, -0.100),
  lb_qs      = c(95, 75, 50),  # jackknife lower-bound quantile (95th/75th/50th)

  ## ---- Parallelization -------------------------------------------------------
  n_cores = max(1L, parallel::detectCores(logical = FALSE) - 2L)
)

dir.create(CONFIG$out_dir, recursive = TRUE, showWarnings = FALSE)
source(file.path(CONFIG$repo_dir, "R", "punctuated_core.R"))
