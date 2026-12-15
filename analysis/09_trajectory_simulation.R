################################################################################
# 09_trajectory_simulation.R
#
# Individual versus group trajectory simulation (Methods: "Individual versus
# group trajectory simulation"; Figure 6F).
#
# Simulates 5,000 participants observed annually from ages 30 to 90 on a
# hypothetical memory test (range 0-20). Individuals experience one to three
# bursts of accelerated decline at random, age-hazard-governed ages, with
# re-stabilization after each burst; scores pass through a logistic mapping
# to respect the scale bounds, with added measurement noise. A GAM fitted to
# the pooled data gives the smooth group-level age curve shown in Fig. 6F.
#
# Self-contained (simulated data only; fixed seed).
################################################################################

OUTDIR <- if (exists("CONFIG")) file.path(CONFIG$out_dir, "trajectory_simulation") else
  file.path(".", "output_trajectory_simulation")
dir.create(OUTDIR, recursive = TRUE, showWarnings = FALSE)

# simulates many individual trajectories on a 0–20 memory scale,
# everyone has a near-flat baseline decline (≈ −0.05/yr),
# each person gets 1, 2, or 3 one-year “rapid decline” episodes (slope ≈ −1/yr, SD 0.5),
# fewer episodes → later first onset,
# returns to the baseline slope after each episode,
# adds modest measurement noise,
# clamps scores to [0, 20],
# then fits a GAM to the pooled data and visualizes the group curve vs. the raw trajectories.
# ============================================================
# Simulating memory trajectories with visible bend 
# ============================================================
# ============================================================
# Simulation with early bend (~55) and acceleration after ~72
# + plot 4 random individuals per burst category (1, 2, 3)
# ============================================================
# ---- SETUP ----
set.seed(123)
library(tidyverse)
library(mgcv)

# ---- PARAMETERS ----
N              <- 5000
age_min        <- 30
age_max        <- 90
by_years       <- 1

score_min      <- 0
score_max      <- 20

mu_start30     <- 16
sd_start30     <- 3

mu_baseline_s  <- -0.03
sd_baseline_s  <- 0.015

burst_mu_before70 <- -1.0
burst_mu_after70  <- -1.35
burst_sd          <- 0.40

meas_sd          <- 0.5

# ---- Age-dependent hazard ----
hazard <- function(age,
                   a0 = 55, steep0 = 0.45, max0 = 0.10,
                   a1 = 72, steep1 = 0.50, max1 = 0.12,
                   base = 0.003) {
  h <- base +
    max0 / (1 + exp(-(age - a0) * steep0)) +
    max1 / (1 + exp(-(age - a1) * steep1))
  pmin(h, 0.4)
}

# ---- SIMULATE ONE PERSON (bounded via logistic link) ----
sim_one <- function(id) {
  ages <- seq(age_min, age_max, by = by_years)
  nT   <- length(ages)
  
  start_level <- rnorm(1, mu_start30, sd_start30)
  base_slope  <- rnorm(1, mu_baseline_s, sd_baseline_s)
  
  in_burst <- rep(FALSE, nT - 1)
  burst_slope_vec <- rep(NA_real_, nT - 1)
  
  t <- which(ages >= 45)[1]
  
  while (t <= (nT - 1)) {
    if (!in_burst[t]) {
      if (runif(1) < hazard(ages[t])) {
        if (ages[t] < 70) {
          dur <- sample(2:3, 1)
          mu_burst_now <- burst_mu_before70
        } else {
          dur <- sample(3:4, 1)
          mu_burst_now <- burst_mu_after70
        }
        end_idx <- min(t + dur - 1, nT - 1)
        bsl <- rnorm(1, mu_burst_now, burst_sd)
        in_burst[t:end_idx] <- TRUE
        burst_slope_vec[t:end_idx] <- bsl
        t <- end_idx + 1
        next
      }
    }
    t <- t + 1
  }
  
  n_bursts <- sum(diff(c(FALSE, in_burst, FALSE)) == 1)
  
  slopes <- rep(base_slope, nT - 1)
  idx_b <- which(in_burst)
  if (length(idx_b)) slopes[idx_b] <- burst_slope_vec[idx_b]
  
  # ---- Logistic-bounded accumulation ----
  z <- numeric(nT)
  z[1] <- rnorm(1, 0, 0.2)
  for (k in 2:nT) {
    z[k] <- z[k - 1] + slopes[k - 1] * by_years * 0.25  # scale step modestly
  }
  level <- score_max * plogis(z)   # map latent z to 0–20 range
  
  obs <- pmin(score_max, pmax(score_min, level + rnorm(nT, 0, meas_sd)))
  
  tibble(id = id, age = ages, score = obs, true_level = level, n_bursts = n_bursts)
}

# ---- SIMULATE COHORT ----
dat <- purrr::map_dfr(1:N, sim_one)

# ---- FIT GAM ----
gam_fit <- mgcv::gam(score ~ s(age, k = 50, bs = "cr"), data = dat, method = "REML")

grid <- tibble(age = seq(age_min, age_max, by = 0.25))
pr   <- predict(gam_fit, newdata = grid, se.fit = TRUE)
grid <- grid |>
  mutate(fit = pr$fit,
         lwr = fit - 1.96 * pr$se.fit,
         upr = fit + 1.96 * pr$se.fit)

# ---- SAMPLE 3 INDIVIDUALS PER BURST CATEGORY (1–3) ----
set.seed(42)
sample_ids <- dat %>%
  distinct(id, n_bursts) %>%
  filter(n_bursts %in% c(1, 2, 3)) %>%
  group_by(n_bursts) %>%
  slice_sample(n = 3) %>%
  ungroup() %>%
  pull(id)

sample_df <- dat %>%
  filter(id %in% sample_ids, n_bursts %in% c(1, 2, 3)) %>%
  mutate(n_bursts = factor(n_bursts, levels = c(1, 2, 3)))
# --- PLOT ---


pastel_cols <- c(
  "1" = "#6BAED6",  # medium pastel blue
  "2" = "#FDAE6B",  # soft orange
  "3" = "#74C476"   # green with a touch more depth
)




p1 <- ggplot() +
  # light neutral ribbon
  geom_ribbon(
    data = grid, aes(age, ymin = lwr, ymax = upr),
    fill = "#E6E6E6", alpha = 0.5
  ) +
  # individual pastel trajectories
  geom_line(
    data = sample_df,
    aes(age, true_level, group = id, color = n_bursts),
    linewidth = 1.5, alpha = 0.9, lineend = "round"
  ) +
  # dark grey group line
  geom_line(
    data = grid,
    aes(age, fit),
    linewidth = 2.0, color = "#2F2F2F", lineend = "round"
  ) +
  scale_color_manual(
    values = c(
      "1" = "#6BAED6",  # blue
      "2" = "#FDAE6B",  # orange
      "3" = "#74C476"   # green
    ),
    name = "Number of\nbursts"
  ) +
  labs(
    title = "",
    subtitle = "",
    x = "Age (years)",
    y = "Memory score (0–20)"
  ) +
  theme_minimal(base_size = 40) +  # larger base font
  theme(
    legend.position = "bottom",
    legend.direction = "horizontal",
    legend.title = element_text(size = 15),
    legend.text = element_text(size = 14),
    legend.background = element_rect(fill = "transparent", color = NA),
    panel.grid = element_blank(),
    axis.line = element_line(color = "black", linewidth = 1.2),
    axis.ticks = element_line(color = "black", linewidth = 1.1)
  )

p1

ggsave("simulation_trajectories.png", p1, width = 11.4, height = 11.4, dpi = 600)


######

p1 <- ggplot() +
  # Light neutral ribbon for the group interval
  geom_ribbon(
    data = grid, aes(age, ymin = lwr, ymax = upr),
    fill = "#F2F2F2", alpha = 0.9
  ) +
  # Individual trajectories by number of bursts (slightly thinner, softer)
  geom_line(
    data = sample_df,
    aes(age, true_level, group = id, colour = n_bursts),
    linewidth = 1.2,
    alpha = 0.85,
    lineend = "round"
  ) +
  # Group-mean trajectory on top
  geom_line(
    data = grid,
    aes(age, fit),
    linewidth = 2.4,
    colour   = "black",
    lineend  = "round"
  ) +
  # Colourblind-friendly, “flashier” palette for bursts
  scale_colour_manual(
    values = c(
      "1" = "#0072B2",  # blue
      "2" = "#E69F00",  # orange
      "3" = "#009E73"   # green
    ),
    name = "Number of\nbursts"
  ) +
  labs(
    x = "Age (years)",
    y = "Memory score (0–20)"
  ) +
  theme_minimal(base_size = 32) +
  theme(
    # Black axis text (not grey)
    axis.text       = element_text(colour = "black", size = 28),
    axis.title      = element_text(colour = "black", face = "plain"),
    # Clean panel, but with clear axes
    panel.grid      = element_blank(),
    axis.line       = element_line(colour = "black", linewidth = 1.1),
    axis.ticks      = element_line(colour = "black", linewidth = 1.0),
    axis.ticks.length = grid::unit(5, "pt"),
    # Legend at bottom, compact and readable
    legend.position = "bottom",
    legend.direction = "horizontal",
    legend.title    = element_text(size = 20),
    legend.text     = element_text(size = 18),
    legend.key.width  = unit(24, "pt"),
    legend.key.height = unit(12, "pt"),
    legend.margin     = margin(t = 4, r = 2, b = 2, l = 2),
    legend.background = element_rect(fill = "transparent", colour = NA),
    # Slightly tighter margins
    plot.margin = margin(t = 12, r = 20, b = 10, l = 20)
  )

p1

ggsave(
  filename = file.path(OUTDIR, "simulation_trajectories.png"),
  plot     = p1,
  width    = 11.4,
  height   = 7.8,
  dpi      = 600
)
ggsave(
  filename = file.path(OUTDIR, "simulation_trajectories.pdf"),
  plot     = p1,
  width    = 11.4,
  height   = 7.8,
  dpi      = 600,
  device   = cairo_pdf
)
