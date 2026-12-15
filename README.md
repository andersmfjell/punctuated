# The punctuated dynamics and brain basis of memory stability in aging

Analysis code for:

> Fjell, A.M., Grødem, E.O.S., Vidal-Piñeiro, D., Rogeberg, O., Sørensen, Ø.,
> Garrido, P.F., Watne, L.O., Lundquist, A., Nyberg, L. & Walhovd, K.B.
> *The punctuated dynamics and brain basis of memory stability in aging.*
> Nature Communications (in press).

The repository contains (i) the analysis scripts used to produce the results
reported in the paper, (ii) a self-contained demonstration that runs the
complete analytical pipeline on synthetic data and requires no data access,
and (iii) an end-to-end synthetic check that executes every analysis script
on simulated raw files.

The cohort data themselves cannot be redistributed. Access procedures for
every dataset are given in the paper's Data Availability statement; once the
data are obtained, the scripts in `analysis/` reproduce the reported results.

Code for the hierarchical Bayesian generative models (Model 1-4 comparison,
Figures 2-3; Python/NumPyro) was written by E.O.S. Grødem and is available
separately (link in the paper's Code Availability statement).

## Repository layout

```
R/punctuated_core.R          Shared functions: Theil-Sen slope, LOO jackknife
                             bounds, practice correction, classification
                             rules, moving-window prevalence, null
                             simulations, PPV correction, bout detection.
demo/punctuated_memory_analysis.R
                             Self-contained demo of the full pipeline on
                             synthetic data (fixed seed, ~2 min, no inputs).
analysis/00_config_template.R   Paths and constants. EDIT THIS FIRST.
analysis/01_prepare_data.R      Cohort loaders (easySHARE 9.0.0, RAND HRS
                                1992-2022, Betula, MRI subsample) and
                                practice-effect correction.
analysis/02_stable_performers.R Classification (conservative/lenient),
                                windowed prevalence, 200 null simulations,
                                PPV-style true prevalence. (Figs 4a, 5; SI 2)
analysis/03_threshold_grid.R    Robustness grid over slope threshold x LOO
                                quantile. (Fig 4b; SI 2, 7)
analysis/04_stable_bouts.R      Stable-bout detection W=4-13, bout-corrected
                                true prevalence, time-limited-state and
                                bout-timing analyses. (Figs 4c, 6; SI 5)
analysis/05_back_projection.R   Back-projection to age 55 with birth-cohort
                                standardization; SHARE full-window and HRS
                                within-bout vs whole-window. (Fig 6C-E; SI 3)
analysis/06_brain_mri.R         MRI mega-analysis: ROI annual percent change
                                and level, interval-weighted logistic models,
                                BH-FDR. (Fig 7a/c/d; SI 3, 6)
analysis/07_lifestyle_sociodemographic.R
                                Univariate (class-weighted) and elastic-net
                                models of stable-performer status. (Fig 7b;
                                SI 4)
analysis/08_mortality_SHARE.R   Landmark Cox models with IPCW. (SI 4)
analysis/09_trajectory_simulation.R
                                Individual vs group trajectory simulation.
                                (Fig 6F; self-contained)
analysis/10_methods_figure_panels_HRS.R
                                Methods-figure panels for HRS (the same
                                panels for SHARE, Betula and the MRI
                                subsample use the identical logic on the
                                other cohort files).
synthetic_check/                Synthetic raw-data generator and runner that
                                execute scripts 01-09 end to end without any
                                cohort data.
```

## 1. System requirements

- R >= 4.3 (developed and tested on R 4.3.3 under Ubuntu 24.04; the scripts
  are platform-independent and run on Linux, macOS, and Windows).
- R packages (all on CRAN): `data.table` (>= 1.14), `mgcv` (>= 1.9),
  `splines` (base), `ggplot2` (>= 3.4), `haven`, `dplyr`, `tidyr`,
  `survival`, `patchwork`, `cowplot`, `scales`.
  Optional: `glmnet` and `pROC` (elastic net), `gratia` (GAM derivatives;
  a finite-difference fallback is built in), `ggrepel`, `survminer`.
- No non-standard hardware. Scripts 03 and 04 can use multiple CPU cores
  (set `n_cores` in the config); everything runs on a single core if needed.
  Peak RAM for the full SHARE/HRS analyses is ~8 GB; the demo and the
  synthetic check need < 1 GB.

## 2. Installation guide

Install R from <https://cran.r-project.org/>, then:

```r
install.packages(c("data.table", "ggplot2", "haven", "dplyr", "tidyr",
                   "survival", "patchwork", "cowplot", "scales",
                   "glmnet", "pROC", "gratia", "ggrepel"))
```

Typical install time on a normal desktop: < 10 minutes including R itself,
< 2 minutes if R is already present. No compilation beyond standard CRAN
binaries is required.

## 3. Demo

Two levels of demonstration are provided, neither requiring data access.

**(a) Single-script demo** (the quickest look at the core methods):

```bash
cd demo
Rscript punctuated_memory_analysis.R
```

Runs in ~2 minutes on a normal laptop, prints stable-performer counts,
null-calibrated true prevalence, bout prevalence, the back-projection
contrast, and a toy ROI analysis, and writes four figures to
`figures_demo/`. All data are generated internally with a fixed seed
(`set.seed(20260522)`), so the output is fully reproducible. Expected
qualitative output: observed > null prevalence under the conservative rule;
a substantial fraction of bout-stable participants projecting implausibly
low at age 55 under their within-bout slope but not under their
whole-window slope; largest ROI odds ratios for the regions simulated with
the largest true effects.

**(b) End-to-end synthetic check** (every analysis script, in order):

```bash
Rscript synthetic_check/run_all_synthetic.R
```

Generates synthetic raw files in the exact formats the pipeline expects
(easySHARE-like .rda, RAND-HRS-like .dta, Betula-like .rds, MRI memory and
ROI tables, end-of-life table), then runs analysis scripts 01-09 with
reduced simulation settings (8 null replicates instead of 200). Expected
runtime: ~5-10 minutes. It verifies that every script runs and produces its
output files; it does not reproduce the manuscript's numbers, which require
the real cohort data and the full settings.

## 4. Instructions for use (reproducing the reported results)

1. Obtain the cohort data (see the paper's Data Availability statement):
   easySHARE release 9.0.0 (DOI: 10.6103/SHARE.easy.900), the RAND HRS
   Longitudinal File 1992-2022, Betula, and the MRI-subsample cohorts.
2. Copy `analysis/00_config_template.R`, set the file paths (and the Betula
   column mapping), and source it.
3. Run the scripts in numerical order:

```r
source("analysis/00_config_template.R")   # your edited copy
options(punctuated.autorun = TRUE)
source("analysis/01_prepare_data.R")
source("analysis/02_stable_performers.R")
source("analysis/03_threshold_grid.R")
source("analysis/04_stable_bouts.R")
source("analysis/05_back_projection.R")
source("analysis/06_brain_mri.R")
source("analysis/07_lifestyle_sociodemographic.R")
source("analysis/08_mortality_SHARE.R")
source("analysis/09_trajectory_simulation.R")
```

All manuscript constants are set in the config (n_sim = 200, Se = 0.80 with
0.70/0.90 sensitivity bounds, tau = 0.01, >= 4 visits, ages 55-90 with
half-window 1.5 y and minimum window n = 30, W = 4-13, back-projection to
age 55 among those aged >= 75, 5-year birth cohorts). With the full data,
scripts 02-04 are the heavy steps (the 200-replicate null simulations over
~200,000 participants); expect several hours on a multi-core workstation.

Not included here, with reference implementations given in the paper:
longitudinal FreeSurfer 7.1.0 preprocessing of the T1-weighted MRI (Reuter
et al., NeuroImage 2012), the construction of the per-study memory
composites for the MRI subsample (SI Sections 1 and 3), and the
hierarchical Bayesian models (separate repository, see above).

## Data note

The original analyses used SHARE (easySHARE release 9.0.0;
<https://share-eric.eu>), HRS (RAND HRS Longitudinal File 1992-2022;
<https://hrs.isr.umich.edu>), Betula (Umeå University), and an MRI
subsample pooling 10 imaging cohorts: ADNI, AIBL, BLSA, COGNORM, HABS-HD,
LCBC, MCSA, OASIS3, PREVENT-AD, and WRAP (details in SI Sections 1 and 3).
None of the participant-level data can be shared in this repository; access
routes for each dataset are listed in the Data Availability statement.

## Citation

If you use or adapt this code, please cite the paper above. A versioned
archive of this repository is deposited on Zenodo (DOI in the paper's Code
Availability statement).

## Contact

Anders M. Fjell · andersmf@psykologi.uio.no
Center for Lifespan Changes in Brain and Cognition (LCBC), University of
Oslo · <https://lcbc.uio.no>

## License

MIT License (see LICENSE).
