# ============================================================================
# HRS panels for Methods Figure 1 (per-sample snapshot)
# Produces, in the same style as the Betula / MRI-subsample template:
#   F1_twopanel_practice_correction.{pdf,png}
#   F4_longitudinal_vs_crosssectional.{pdf,png}
#   F5_distribution_of_slopes.{pdf,png}
#
# Standalone: rebuilds the HRS data exactly as the joint HRS/SHARE pipeline
# does (same practice correction), then draws the three panels.
# Runtime: a few minutes (TS slopes over ~15k persons).
# ============================================================================
suppressPackageStartupMessages({
  library(data.table); library(dplyr); library(ggplot2)
  library(splines); library(mgcv); library(haven); library(patchwork)
})
`%||%` <- function(a, b) if (is.null(a)) b else a

ROOT     <- if (exists("CONFIG")) CONFIG$out_dir else "."   # EDIT: your working folder
FILE_HRS <- if (exists("CONFIG")) CONFIG$file_hrs else "path/to/randhrs1992_2022v1.dta"
OUTDIR   <- file.path(ROOT, "output", "methods_figure_HRS")
dir.create(OUTDIR, recursive = TRUE, showWarnings = FALSE)

save_both <- function(plot, filename, width = 7, height = 4.5, dpi = 600) {
  ggsave(file.path(OUTDIR, paste0(filename, ".png")), plot, width = width, height = height, dpi = dpi, bg = "white")
  ggsave(file.path(OUTDIR, paste0(filename, ".pdf")), plot, width = width, height = height,
         device = if (capabilities("cairo")) cairo_pdf else NULL, bg = "white")
}

theme_txtbook <- theme_minimal(base_size = 16) +
  theme(panel.grid = element_blank(),
        axis.title = element_text(face = "plain", colour = "black"),
        axis.text = element_text(size = 16, colour = "black"),
        plot.title = element_text(face = "plain", hjust = 0, colour = "black"),
        axis.line = element_line(linewidth = 0.6, colour = "black"),
        axis.ticks = element_line(linewidth = 0.6),
        axis.ticks.length = grid::unit(4, "pt"),
        legend.position = "right", legend.title = element_blank())

col_line_L <- "#1F9E89"; col_fill_L <- "#1F9E8926"
col_line_R <- "#3B528B"; col_fill_R <- "#3B528B22"

# ---------------------------------------------------------------------------
# 1) HRS data build (mirrors process_hrs() in the joint script, but keeps
#    recall_total and prior_tests, which the joint function discards)
# ---------------------------------------------------------------------------
to_num_na <- function(x) { x <- suppressWarnings(as.numeric(x)); ifelse(is.finite(x), x, NA_real_) }

cat("Reading RAND HRS (takes a while)...\n")
raw <- haven::read_dta(FILE_HRS)
nm  <- names(raw)

# Wave handling identical to the joint pipeline's process_hrs():
# waves 3-13 use r{w}imrc / r{w}dlrc; waves 14-15 use imrcp/imrcw coalesced.
waves_early <- 3:13; waves_late <- 14:15
grab <- function(v) if (v %in% nm) to_num_na(raw[[v]]) else rep(NA_real_, nrow(raw))
lst <- c(
  lapply(waves_early, function(w) data.table(
    hhidpn = raw$hhidpn, wave = w,
    age         = grab(sprintf("r%dagey_e", w)),
    mem_immed   = grab(sprintf("r%dimrc",  w)),
    mem_delayed = grab(sprintf("r%ddlrc",  w)))),
  lapply(waves_late, function(w) data.table(
    hhidpn = raw$hhidpn, wave = w,
    age         = grab(sprintf("r%dagey_e", w)),
    mem_immed   = fcoalesce(grab(sprintf("r%dimrcp", w)), grab(sprintf("r%dimrcw", w))),
    mem_delayed = fcoalesce(grab(sprintf("r%ddlrcp", w)), grab(sprintf("r%ddlrcw", w)))))
)
DT <- rbindlist(Filter(Negate(is.null), lst))
DT[, mem_immed   := ifelse(is.finite(mem_immed)   & mem_immed   < 0, NA_real_, mem_immed)]
DT[, mem_delayed := ifelse(is.finite(mem_delayed) & mem_delayed < 0, NA_real_, mem_delayed)]
DT[, recall_total := mem_immed + mem_delayed]
DT <- DT[is.finite(age) & is.finite(recall_total)]
setorder(DT, hhidpn, age)

# practice correction (identical to joint pipeline)
DT[, prior_tests := seq_len(.N) - 1L, by = hhidpn]
DT[, pt_log := log1p(pmax(prior_tests, 0L))]
fit  <- lm(recall_total ~ ns(age, df = 8) + pt_log,
           data = DT[is.finite(recall_total) & is.finite(age) & is.finite(pt_log)])
b_pt <- unname(coef(fit)[["pt_log"]])
stopifnot(is.finite(b_pt))
DT[, score := recall_total - b_pt * pt_log]
DT[, gain  := recall_total - score]
cat(sprintf("HRS: %d persons, %d observations, b_pt = %.4f\n",
            uniqueN(DT$hhidpn), nrow(DT), b_pt))

# ---------------------------------------------------------------------------
# 2) F1: corrected-score density + practice correction vs prior tests
# ---------------------------------------------------------------------------
gain_by_pt <- DT[is.finite(gain) & is.finite(prior_tests),
                 .(N = .N, mean_gain = mean(gain), sd_gain = sd(gain)),
                 by = prior_tests][order(prior_tests)]
gain_by_pt[, se := sd_gain / sqrt(pmax(N, 1L))]
gain_by_pt[, `:=`(ymin = mean_gain - 1.96 * se, ymax = mean_gain + 1.96 * se)]

p_left <- ggplot(DT[is.finite(score)], aes(x = score)) +
  geom_density(linewidth = 1.4, colour = col_line_L, fill = col_fill_L) +
  labs(x = "recall total (words)", y = "Density", title = "Practice-corrected score") +
  theme_txtbook

p_right <- ggplot(gain_by_pt, aes(prior_tests, mean_gain)) +
  geom_ribbon(aes(ymin = ymin, ymax = ymax), fill = col_fill_R) +
  geom_line(linewidth = 1.2, colour = col_line_R) +
  geom_point(size = 2.4, colour = col_line_R) +
  labs(x = "Number of prior tests", y = "Practice correction removed (points)",
       title = "Practice correction") +
  theme_txtbook

save_both(p_left + p_right, "F1_twopanel_practice_correction", width = 11, height = 4.5)

# ---------------------------------------------------------------------------
# 3) Per-ID Theil-Sen slopes (>=4 visits) -> F5 density
# ---------------------------------------------------------------------------
ts_slope <- function(x, y) {
  ok <- is.finite(x) & is.finite(y); x <- x[ok]; y <- y[ok]
  n <- length(x); if (n < 2) return(NA_real_)
  dx <- outer(x, x, "-"); dy <- outer(y, y, "-")
  keep <- upper.tri(dx) & is.finite(dx) & (dx != 0)
  median(dy[keep] / dx[keep], na.rm = TRUE)
}
ids4 <- DT[, .N, by = hhidpn][N >= 4, hhidpn]
RES <- DT[hhidpn %in% ids4,
          .(slope_ts = ts_slope(age, score), age_med = median(age), n_vis = .N),
          by = hhidpn]
RES <- RES[is.finite(slope_ts)]
cat(sprintf("TS slopes computed for %d persons (>=4 visits)\n", nrow(RES)))

med <- median(RES$slope_ts); q25 <- quantile(RES$slope_ts, .25); q75 <- quantile(RES$slope_ts, .75)
p_slopes <- ggplot(RES, aes(x = slope_ts)) +
  geom_density(linewidth = 1.4, colour = col_line_R, fill = col_fill_R) +
  geom_vline(xintercept = q25, colour = "#D55E00", linetype = "dotdash", linewidth = 0.9) +
  geom_vline(xintercept = q75, colour = "#D55E00", linetype = "dotdash", linewidth = 0.9) +
  geom_vline(xintercept = med, colour = "#D55E00", linetype = "solid",   linewidth = 1.0) +
  geom_vline(xintercept = 0,   colour = "#1B9E77", linetype = "dashed",  linewidth = 1.0) +
  coord_cartesian(xlim = c(-2, 2)) +
  labs(x = "Theil–Sen slope (words per year)", y = "Density", title = "") +
  theme_txtbook
save_both(p_slopes, "F5_distribution_of_slopes")

# ---------------------------------------------------------------------------
# 4) F4: longitudinal (per-ID slopes) vs cross-sectional derivative
# ---------------------------------------------------------------------------
m_long <- mgcv::gam(slope_ts ~ s(age_med, k = 15), data = RES, method = "REML")
m_xsec <- mgcv::gam(score ~ s(age, k = 10), data = DT, method = "REML")

age_grid <- data.frame(age = seq(55, 90, by = 0.25))
pred_long <- predict(m_long, newdata = data.frame(age_med = age_grid$age), se.fit = TRUE)
long_df <- data.frame(age = age_grid$age,
                      est = as.numeric(pred_long$fit),
                      lo  = as.numeric(pred_long$fit - 1.96 * pred_long$se.fit),
                      hi  = as.numeric(pred_long$fit + 1.96 * pred_long$se.fit),
                      curve = "Longitudinal (per-ID slopes)")

derive_curve <- function(mod, label, grid) {
  out <- tryCatch({
    d <- gratia::derivatives(mod, data = grid, select = "s(age)", order = 1, interval = "confidence")
    getc <- function(obj, picks) { hit <- picks[picks %in% names(obj)]; if (length(hit)) obj[[hit[1]]] else NULL }
    data.frame(age = as.numeric(getc(d, c("age","x",".x","eval","data")) %||% grid$age),
               est = as.numeric(getc(d, c("derivative","estimate",".derivative"))),
               lo  = as.numeric(getc(d, c("lower","conf.low","lwr",".lower"))),
               hi  = as.numeric(getc(d, c("upper","conf.high","upr",".upper"))),
               curve = label)
  }, error = function(e) {
    h <- 0.25
    p0 <- predict(mod, newdata = grid, se.fit = TRUE)
    pp <- predict(mod, newdata = data.frame(age = grid$age + h))
    pm <- predict(mod, newdata = data.frame(age = grid$age - h))
    est <- (pp - pm) / (2 * h); se <- p0$se.fit / h
    data.frame(age = grid$age, est = as.numeric(est),
               lo = as.numeric(est - 1.96 * se), hi = as.numeric(est + 1.96 * se),
               curve = label)
  })
  out
}
xsec_df <- derive_curve(m_xsec, "Cross-sectional derivative", age_grid)

df_combo  <- rbind(long_df, xsec_df)
cols_combo <- c("Longitudinal (per-ID slopes)" = "#0072B2", "Cross-sectional derivative" = "#D55E00")
lts_combo  <- c("Longitudinal (per-ID slopes)" = "solid",   "Cross-sectional derivative" = "dashed")

p_combo <- ggplot(df_combo, aes(age, est, colour = curve, fill = curve, linetype = curve)) +
  geom_ribbon(aes(ymin = lo, ymax = hi), alpha = 0.15, colour = NA) +
  geom_line(linewidth = 1.2) +
  scale_colour_manual(values = cols_combo, name = NULL) +
  scale_fill_manual(values = cols_combo, name = NULL) +
  scale_linetype_manual(values = lts_combo, name = NULL) +
  labs(x = "Age (years)", y = "Change (points/year)", title = "") +
  theme_txtbook
save_both(p_combo, "F4_longitudinal_vs_crosssectional", width = 8.5, height = 5)

cat("\nDone. Three panel pairs written to:\n", OUTDIR, "\n")
