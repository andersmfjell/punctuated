################################################################################
# make_synthetic_data.R
#
# Builds small synthetic raw-format datasets that mimic the structure of the
# real inputs (easySHARE .rda, RAND HRS .dta, Betula .rds, MRI tables), so
# that the complete analysis chain in analysis/ can be executed end-to-end
# without access to the restricted cohort data.
#
# The synthetic population mixes three latent trajectory classes
# (steady decliners, genuinely stable, bout-stable with burst declines),
# plus a practice effect and measurement noise, mirroring the demo script.
#
# Usage: Rscript synthetic_check/make_synthetic_data.R <target_dir>
################################################################################

suppressPackageStartupMessages({ library(data.table) })

args <- commandArgs(trailingOnly = TRUE)
TARGET <- if (length(args)) args[1] else file.path(tempdir(), "punctuated_synth")
dir.create(TARGET, recursive = TRUE, showWarnings = FALSE)
set.seed(20260522)

## ---------------------------------------------------------------------------
## Latent trajectory generator (score scale 0..smax)
## ---------------------------------------------------------------------------
sim_person <- function(pid, smax = 20, n_obs = sample(4:9, 1),
                       base_age = sample(52:76, 1), practice_amp = 1.0,
                       noise_sd = 1.5, probs = c(0.80, 0.07, 0.13)) {
  cls <- sample(c("steady", "stable", "bout"), 1, prob = probs)
  gaps <- pmax(1, round(rnorm(n_obs - 1, 2.1, 0.5), 1))
  ages <- base_age + c(0, cumsum(gaps))
  lev <- rnorm(1, 0.6 * smax, 0.1 * smax)
  if (cls == "steady") {
    sl <- rnorm(1, -0.015 * smax, 0.004 * smax)
    true <- lev + sl * (ages - base_age)
  } else if (cls == "stable") {
    sl <- rnorm(1, 0, 0.0015 * smax)
    true <- lev + sl * (ages - base_age)
  } else {
    nb <- sample(1:2, 1)
    b_ages <- sort(runif(nb, base_age + 2, max(ages) - 1))
    b_size <- runif(nb, 0.10 * smax, 0.25 * smax)
    plat <- rnorm(1, -0.001 * smax, 0.002 * smax)
    true <- numeric(length(ages)); cur <- lev; cur_age <- base_age; bi <- 1L
    for (k in seq_along(ages)) {
      while (bi <= nb && ages[k] >= b_ages[bi]) {
        cur <- cur + plat * (b_ages[bi] - cur_age) - b_size[bi]
        cur_age <- b_ages[bi]; bi <- bi + 1L
      }
      true[k] <- cur + plat * (ages[k] - cur_age)
    }
  }
  prior <- seq_along(ages) - 1L
  obs <- pmin(smax, pmax(0, true + practice_amp * log1p(prior) +
                              rnorm(length(ages), 0, noise_sd)))
  data.table(pid = pid, age = ages, score_raw = obs, class = cls,
             birth_year = 2008L - as.integer(round(max(ages))))
}

make_cohort <- function(n, smax, noise_sd, prefix,
                        probs = c(0.80, 0.07, 0.13)) {
  rbindlist(lapply(seq_len(n), function(i)
    sim_person(sprintf("%s%05d", prefix, i), smax = smax,
               noise_sd = noise_sd, practice_amp = 0.05 * smax,
               probs = probs)))
}

## ---------------------------------------------------------------------------
## 1) SHARE-like easySHARE .rda
## ---------------------------------------------------------------------------
sh <- make_cohort(400, 20, 1.5, "S")
sh[, int_year := as.integer(birth_year + round(age))]
sh[, recall_1 := round(score_raw / 2)]
sh[, recall_2 := round(score_raw) - recall_1]
per <- unique(sh[, .(pid, class)])
per[, female := rbinom(.N, 1, 0.55)]
per[, casp := round(rnorm(.N, 38 + 2 * (class != "steady"), 4))]
per[, sphus := sample(1:5, .N, replace = TRUE)]
per[, maxgrip := round(rnorm(.N, 33 + 2 * (class != "steady"), 8))]
per[, eurod := pmax(0, round(rnorm(.N, 2.2 - 0.5 * (class != "steady"), 1.5)))]
per[, smoking := sample(c(1, 5), .N, replace = TRUE, prob = c(0.25, 0.75))]
per[, partnerinhh := rbinom(.N, 1, 0.65)]
per[, isced1997_r := sample(1:6, .N, replace = TRUE)]
per[, thinc_m := round(rlnorm(.N, 10, 0.6))]
sh <- per[sh, on = "pid"]
easyshare_synth <- as.data.frame(sh[, .(
  mergeid = pid, int_year, dn003_mod = as.character(birth_year),
  recall_1, recall_2, female, casp, sphus, maxgrip, eurod, smoking,
  partnerinhh, isced1997_r, thinc_m)])
save(easyshare_synth, file = file.path(TARGET, "easySHARE_synth.rda"))

## end-of-life table for the mortality analysis
eol <- unique(sh[, .(mergeid = pid, class)])
eol[, country_chr := sample(c("SE", "DE", "IT", "FR"), .N, replace = TRUE)]
last_age <- sh[, .(age_last = max(age)), by = .(mergeid = pid)]
eol <- last_age[eol, on = "mergeid"]
eol[, dead := rbinom(.N, 1, plogis(-6 + 0.07 * age_last + 0.4 * (class == "steady")))]
eol[, age_at_death := ifelse(dead == 1, age_last + runif(.N, 0.2, 4), NA_real_)]
saveRDS(eol[, .(mergeid, age_at_death, country_chr)],
        file.path(TARGET, "df.eolbywave_synth.rds"))

## ---------------------------------------------------------------------------
## 2) HRS-like RAND .dta
## ---------------------------------------------------------------------------
if (requireNamespace("haven", quietly = TRUE)) {
  hr <- make_cohort(300, 20, 1.6, "H")
  per_h <- unique(hr[, .(pid, birth_year)])
  hr[, visit := seq_len(.N), by = pid]
  hr[, start_wave := 3L + (as.integer(factor(pid)) %% 5L)]
  hr[, wave := start_wave + visit - 1L]
  hr <- hr[wave <= 15]
  wide <- data.table(hhidpn = per_h$pid, rabyear = per_h$birth_year)
  for (w in 3:13) {
    sub <- hr[wave == w, .(pid, imrc = round(score_raw / 2),
                           dlrc = round(score_raw) - round(score_raw / 2), age)]
    wide <- merge(wide, setnames(sub, c("hhidpn", paste0("r", w, "imrc"),
                                        paste0("r", w, "dlrc"),
                                        paste0("r", w, "agey_e"))),
                  by = "hhidpn", all.x = TRUE)
  }
  for (w in 14:15) {
    sub <- hr[wave == w, .(pid, imrcp = round(score_raw / 2),
                           dlrcp = round(score_raw) - round(score_raw / 2), age)]
    sub[, imrcw := NA_real_]; sub[, dlrcw := NA_real_]
    wide <- merge(wide, setnames(sub[, .(pid, imrcp, dlrcp, age, imrcw, dlrcw)],
                                 c("hhidpn", paste0("r", w, "imrcp"),
                                   paste0("r", w, "dlrcp"),
                                   paste0("r", w, "agey_e"),
                                   paste0("r", w, "imrcw"),
                                   paste0("r", w, "dlrcw"))),
                  by = "hhidpn", all.x = TRUE)
  }
  wide[, hhidpn := as.numeric(factor(hhidpn)) * 10 + 1e6]
  haven::write_dta(as.data.frame(wide), file.path(TARGET, "randhrs_synth.dta"))
}

## ---------------------------------------------------------------------------
## 3) Betula-like .rds (composite scale 0-76)
## ---------------------------------------------------------------------------
be <- make_cohort(220, 76, 5.5, "B")
saveRDS(data.frame(ID = be$pid, AGE = be$age, MEMORY_SCORE = be$score_raw,
                   SEX = sample(c("Male", "Female"), nrow(be), TRUE)),
        file.path(TARGET, "betula_synth.rds"))

## ---------------------------------------------------------------------------
## 4) MRI subsample: memory (z-scale) + brain ROI long table
## ---------------------------------------------------------------------------
mr <- make_cohort(220, 6, 0.6, "M", probs = c(0.60, 0.25, 0.15))  # pseudo z-scale
mr[, score_raw := score_raw - 3]
saveRDS(data.frame(subject_id = mr$pid, age = mr$age, score_raw = mr$score_raw),
        file.path(TARGET, "mri_memory_synth.rds"))

per_m <- unique(mr[, .(subject_id = pid, class)])
per_m[, site := sample(paste0("site", 1:3), .N, replace = TRUE)]
per_m[, sex_female := rbinom(.N, 1, 0.5)]
per_m[, tiv := rnorm(.N, 1500, 140)]
rois <- data.table(
  roi = c("lh_entorhinal_volume", "rh_entorhinal_volume",
          "lh_precuneus_volume", "rh_precuneus_volume",
          "Left-Hippocampus", "Right-Hippocampus",
          "Left-Lateral-Ventricle", "Right-Lateral-Ventricle"),
  base = c(1900, 1900, 9800, 9800, 4200, 4200, 12000, 12000),
  slope_mean = c(-15, -15, -45, -45, -35, -35, 250, 250),
  protect = c(8, 8, 15, 15, 20, 20, -120, -120))
brain <- rbindlist(lapply(seq_len(nrow(per_m)), function(i) {
  p <- per_m[i]
  n_scan <- sample(2:4, 1)
  ages <- sort(runif(n_scan, 58, 85))
  rbindlist(lapply(seq_len(nrow(rois)), function(r) {
    rr <- rois[r]
    ## less atrophy for the genuinely stable (and mildly for bout-stable)
    prot_w <- if (p$class == "stable") 1.5 else if (p$class == "bout") 0.5 else 0
    sl <- rnorm(1, rr$slope_mean + prot_w * rr$protect,
                abs(rr$slope_mean) * 0.4 + 5)
    data.table(subject_id = p$subject_id, site = p$site, age = ages,
               roi = rr$roi,
               value = rr$base * rnorm(1, 1, 0.08) + sl * (ages - ages[1]) +
                       rnorm(n_scan, 0, rr$base * 0.01),
               EstimatedTotalIntraCranialVol = p$tiv,
               sex_female = p$sex_female)
  }))
}))
saveRDS(as.data.frame(brain), file.path(TARGET, "mri_brain_synth.rds"))

cat("Synthetic data written to:", TARGET, "\n")
cat(paste0("  ", list.files(TARGET), collapse = "\n"), "\n")
