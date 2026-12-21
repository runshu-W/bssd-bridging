"""Supplementary Figure S1: probability of success at the assumed local effect
against the local sample size, for the three endpoint types (settings of
Supplementary Table S1). All curves are analytic, so they are smooth.

Writes figures/simulation.png. Okabe-Ito color-blind-safe palette.

The case-study figures that an earlier version of this script also drew
(Casestudy.png, Casestudy_conditional.png) now come from run_case_figures.py.

Run from the repository root:  python run_figures.py
"""
import numpy as np
from scipy.stats import norm
import matplotlib
import os
os.makedirs("figures", exist_ok=True)
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bssd_bridging import MixPrior, rejection_boundary, freq_conditional_power

BLUE = "#0072B2"   # Bayesian
VERM = "#D55E00"   # Frequentist
GRAY = "#666666"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": "#DDDDDD", "grid.linewidth": 0.6, "figure.dpi": 300,
})

ETA = 0.95
ALPHA = 0.05
W = 0.5

# ---------------- success probability across endpoint types ----------------
def panel_config():
    cfgs = []
    # A. Continuous: sigma=1, delta1=0.5 (n1=500/arm), local truth 0.35
    sigma = 1.0; d1 = 0.5; n1 = 500
    se1sq = 2 * sigma**2 / n1
    tau = 0.25 * d1
    cfgs.append(dict(
        name="Continuous (mean difference)", xlab="Local sample size per arm, $n$",
        d1=d1, se1sq=se1sq, vg=se1sq + tau**2, truth=0.35, dstar=0.25,
        vf=10 * sigma**2, mf=0.0, s2=lambda n: 2 * sigma**2 / n,
        grid=np.arange(10, 301, 2)))
    # B. Binary: theta = -log OR; global OR 0.55, local truth OR 0.65, pC=0.30
    pC = 0.30; th1 = -np.log(0.55); th2 = -np.log(0.65); n1 = 500
    oddsC = pC / (1 - pC)
    pT1 = (oddsC * 0.55) / (1 + oddsC * 0.55)
    pT2 = (oddsC * 0.65) / (1 + oddsC * 0.65)
    se1sq = (1 / (pT1 * (1 - pT1)) + 1 / (pC * (1 - pC))) / n1
    unit = 1 / (pT2 * (1 - pT2)) + 1 / (pC * (1 - pC))
    tau = 0.25 * th1
    cfgs.append(dict(
        name="Binary (log odds ratio)", xlab="Local sample size per arm, $n$",
        d1=th1, se1sq=se1sq, vg=se1sq + tau**2, truth=th2, dstar=0.5 * th1,
        vf=10.0, mf=0.0, s2=lambda n: unit / n,
        grid=np.arange(20, 301, 2)))
    # C. Survival: theta = -log HR; global HR 0.55 (d1=300 events), truth HR 0.65
    th1 = -np.log(0.55); th2 = -np.log(0.65); d_events = 300
    se1sq = 4 / d_events
    tau = 0.25 * th1
    cfgs.append(dict(
        name="Survival (log hazard ratio)", xlab="Local number of events, $d$",
        d1=th1, se1sq=se1sq, vg=se1sq + tau**2, truth=th2, dstar=0.5 * th1,
        vf=10.0, mf=0.0, s2=lambda d: 4 / d,
        grid=np.arange(10, 161, 2)))
    return cfgs

fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.3), sharey=True)
for ax, cfg, letter in zip(axes, panel_config(), "ABC"):
    pr = MixPrior(W, cfg["mf"], cfg["vf"], cfg["d1"], cfg["vg"])
    sfun = cfg["s2"]
    bay, frq = [], []
    for n in cfg["grid"]:
        s2 = sfun(n)
        b = rejection_boundary(s2, pr, cfg["dstar"], ETA)
        bay.append(1.0 - norm.cdf((b - cfg["truth"]) / np.sqrt(s2)))
        frq.append(freq_conditional_power(n, sfun, cfg["dstar"], ALPHA,
                                          cfg["truth"]))
    ax.plot(cfg["grid"], bay, color=BLUE, lw=2,
            label="Bayesian mixture rule ($w=0.5$, $\\eta=0.95$)")
    ax.plot(cfg["grid"], frq, color=VERM, lw=2,
            label="Frequentist test ($\\alpha=0.05$)")
    ax.set_title(f"{letter}. {cfg['name']}", loc="left")
    ax.set_xlabel(cfg["xlab"])
    ax.set_ylim(0, 1.02)
    ax.set_yticks([0, .2, .4, .6, .8, 1.0])
axes[0].set_ylabel("Probability of success\nat the assumed local effect")
axes[0].legend(frameon=False, loc="lower right", fontsize=7.5)
fig.tight_layout()
fig.savefig("figures/simulation.png", bbox_inches="tight")
plt.close(fig)
print("Supplementary Figure S1 written: figures/simulation.png")

# Supplementary Section S3.1 says that the two rules converge only far beyond the
# plotted range (of order n = 1,500 in panel A). Print both curves there.
cfg = panel_config()[0]
pr = MixPrior(W, cfg["mf"], cfg["vf"], cfg["d1"], cfg["vg"])
print("panel A beyond the plotted range (mixture rule, frequentist benchmark):")
for n in (300, 1000, 1500, 2000):
    s2 = cfg["s2"](n)
    b = rejection_boundary(s2, pr, cfg["dstar"], ETA)
    print(f"  n = {n:4d}: {1.0 - norm.cdf((b - cfg['truth']) / np.sqrt(s2)):.3f}, "
          f"{freq_conditional_power(n, cfg['s2'], cfg['dstar'], ALPHA, cfg['truth']):.3f}")
