
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(8)

plt.rcParams.update({
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.spines.bottom": False,
    "xtick.bottom": False,
    "ytick.left": False,
    "xtick.labelbottom": False,
    "ytick.labelleft": False,
    "font.size": 11,
})

def smooth_gp(x, scale=0.18, length=0.15):
    knots = np.linspace(x.min(), x.max(), 12)
    z = rng.normal(size=len(knots))
    y = np.interp(x, knots, z)
    sigma = max(1, int(length * len(x)))
    kx = np.arange(-4 * sigma, 4 * sigma + 1)
    kernel = np.exp(-0.5 * (kx / sigma) ** 2)
    kernel /= kernel.sum()
    y = np.convolve(y, kernel, mode="same")
    y -= y.mean()
    y /= max(y.std(), 1e-8)
    return scale * y

def logistic_step(x, center, magnitude, duration):
    return -magnitude / (1 + np.exp(-2 * np.log(9) * (x - center) / duration))

def decorate(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(-1.25, 0.65)

def draw_observations(ax, x, y, n=6, noise=0.035):
    idx = np.linspace(12, len(x) - 12, n).astype(int)
    yy = y[idx] + rng.normal(0, noise, len(idx))
    ax.plot(x[idx], yy, "o", ms=4, mfc="white", mew=1.1)

fig = plt.figure(figsize=(11, 6.5))

lefts = [0.07, 0.37, 0.67]
width, height = 0.25, 0.30
top_y, bottom_y = 0.60, 0.12

top_axes = [fig.add_axes([l, top_y, width, height]) for l in lefts]
bottom_axes = [fig.add_axes([l, bottom_y, width, height]) for l in lefts]

for ax in top_axes + bottom_axes:
    decorate(ax)

x = np.linspace(0, 1, 300)

# Top row: building blocks
for intercept, slope in [(0.38, -0.45), (0.15, -0.85), (-0.10, -0.45), (0.30, -1.15)]:
    top_axes[0].plot(x, intercept + slope * x, lw=1.8)
top_axes[0].set_title("LGCM", fontsize=16, pad=8)

for offset in [0.18, -0.02, -0.22]:
    top_axes[1].plot(x, offset + smooth_gp(x, scale=0.18, length=0.06), lw=1.8)
top_axes[1].set_title("GP", fontsize=16, pad=8)

for center, mag, duration, offset in [
    (0.45, 0.60, 0.11, 0.22),
    (0.60, 0.82, 0.08, 0.05),
    (0.73, 0.95, 0.07, -0.12),
]:
    top_axes[2].plot(x, offset + logistic_step(x, center, mag, duration), lw=1.8)
top_axes[2].set_title("Burst", fontsize=16, pad=8)

fig.text(0.345, top_y + height/2, "+", ha="center", va="center", fontsize=24)
fig.text(0.645, top_y + height/2, "+", ha="center", va="center", fontsize=24)

# Bottom row: complete models
base = 0.25 - 0.45*x - 0.30*x**2

for intercept, slope in [(0.18, -0.22), (-0.05, 0.08), (0.04, -0.55)]:
    y = base + intercept + slope*x
    bottom_axes[0].plot(x, y, lw=1.8)
    draw_observations(bottom_axes[0], x, y)
bottom_axes[0].set_title("Model 1", fontsize=16, pad=8)

for intercept, slope, gp_scale in [(0.17, -0.15, 0.16), (-0.05, 0.06, 0.13), (0.05, -0.48, 0.18)]:
    y = base + intercept + slope*x + smooth_gp(x, scale=gp_scale, length=0.055)
    bottom_axes[1].plot(x, y, lw=1.8)
    draw_observations(bottom_axes[1], x, y)
bottom_axes[1].set_title("Model 2", fontsize=16, pad=8)

specs = [
    (0.18, -0.12, 0.11, 0.34, 0.46, 0.10),
    (-0.05, 0.04, 0.10, 0.56, 0.68, 0.08),
    (0.02, -0.38, 0.10, 0.72, 0.45, 0.08),
]
for intercept, slope, gp_scale, center, mag, duration in specs:
    y = base + intercept + slope*x + smooth_gp(x, scale=gp_scale, length=0.055) + logistic_step(x, center, mag, duration)
    bottom_axes[2].plot(x, y, lw=1.8)
    draw_observations(bottom_axes[2], x, y)
bottom_axes[2].set_title("Model 3", fontsize=16, pad=8)

fig.text(0.50, 0.055, "Age", ha="center", fontsize=12)
fig.text(0.02, 0.275, "Memory performance", rotation=90, va="center", ha="center", fontsize=12)

png = "/mnt/data/model_illustration.png"
pdf = "/mnt/data/model_illustration.pdf"
fig.savefig(png, dpi=300, bbox_inches="tight")
fig.savefig(pdf, bbox_inches="tight")
plt.close(fig)
