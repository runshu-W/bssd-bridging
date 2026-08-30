"""Main-text Figure 2: probability of declaring consistency vs local
sample size, for the established methods and the proposed Bayesian rule.

Panel A: truth = delta1 (consistent local effect)  -> want HIGH
Panel B: truth = delta* (effect exactly at margin) -> want LOW

Per the design of the comparison: frequentist criteria are evaluated by
simulation (200,000 replicates per point); the Bayesian rule is evaluated
analytically through its posterior-threshold rejection boundary."""
import numpy as np
from scipy.stats import norm
import matplotlib
import os
os.makedirs("figures", exist_ok=True)
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bssd_bridging import MixPrior, rejection_boundary

BLUE = "#0072B2"    # proposed (Bayesian mixture)
VERM = "#D55E00"    # MHLW Method I
GREEN = "#009E73"   # fixed-margin consistency test
PURPLE = "#AA4499"  # local significance test

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": "#DDDDDD", "grid.linewidth": 0.6, "figure.dpi": 300,
})

rng = np.random.default_rng(20260820)
NSIM = 200_000

sigma = 1.0; delta1 = 0.5; n1 = 200
se1sq = 2 * sigma**2 / n1
tau = 0.25
v_g = se1sq + tau**2
pi_frac = 0.5
dstar = pi_frac * delta1
prior = MixPrior(0.5, 0.0, 10.0, delta1, v_g)
ETA = 0.95
s2 = lambda n: 2 * sigma**2 / n

ns = np.arange(10, 301, 10)

def freq_sim(truth, threshold_fn):
    """Simulated probability that dhat exceeds the method's threshold."""
    out = []
    for n in ns:
        s = np.sqrt(s2(n))
        dhat = rng.normal(truth, s, NSIM)
        out.append(np.mean(dhat >= threshold_fn(n, s)))
    return np.array(out)

def bayes_analytic(truth):
    out = []
    for n in ns:
        b = rejection_boundary(s2(n), prior, dstar, ETA)
        out.append(1 - norm.cdf((b - truth) / np.sqrt(s2(n))))
    return np.array(out)

methods = [
    ("Proposed mixture rule ($w=0.5$, $\\eta=0.95$)", BLUE, "bayes", None, "-"),
    ("MHLW Method I", VERM, "freq", lambda n, s: dstar, "-"),
    ("Consistency test ($\\alpha=0.05$)", GREEN, "freq",
     lambda n, s: dstar + norm.ppf(0.95) * s, "-"),
    ("Local significance ($\\alpha=0.025$)", PURPLE, "freq",
     lambda n, s: norm.ppf(0.975) * s, "-"),
    ("Frequentist test at matched level ($\\alpha=0.077$)", "#555555", "freq",
     lambda n, s: dstar + norm.ppf(1 - 0.077) * s, "--"),
]

fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4), sharey=True)
for ax, truth, letter, title in [
    (axes[0], delta1, "A", "True local effect $\\delta_2=\\delta_1$ (consistent)"),
    (axes[1], dstar, "B", "True local effect $\\delta_2=\\delta^*$ (at margin)"),
]:
    for name, col, kind, thr, ls in methods:
        y = bayes_analytic(truth) if kind == "bayes" else freq_sim(truth, thr)
        ax.plot(ns, y, color=col, lw=1.6 if ls == "--" else 2, ls=ls, label=name)
    ax.set_title(f"{letter}. {title}", loc="left", fontsize=9.5)
    ax.set_xlabel("Local sample size per arm, $n$")
    ax.set_ylim(0, 1.02)
    ax.set_yticks([0, .2, .4, .6, .8, 1.0])
axes[0].set_ylabel("Probability of declaring consistency")
axes[1].axhline(0.5, color="#999999", lw=0.8, ls=":")
axes[0].legend(frameon=False, fontsize=6.8, loc="lower right")
fig.tight_layout()
fig.savefig("figures/pos_compare.png", bbox_inches="tight")
print("main-text Figure 2 (pos_compare.png) written")

# spot values for the text
for truth, label in [(delta1, "at delta1"), (dstar, "at margin")]:
    b = bayes_analytic(truth)
    print(f"proposed {label}: n=60 -> {b[ns == 60][0]:.3f}, n=170 -> {b[ns == 170][0]:.3f}, n=300 -> {b[-1]:.3f}")
m1_margin = freq_sim(dstar, lambda n, s: dstar)
ls_margin = freq_sim(dstar, lambda n, s: norm.ppf(0.975) * s)
print(f"Method I at margin: min={m1_margin.min():.3f}, max={m1_margin.max():.3f}")
print(f"Local sig at margin: n=10 -> {ls_margin[0]:.3f}, n=300 -> {ls_margin[-1]:.3f}")
m1_d1 = freq_sim(delta1, lambda n, s: dstar)
print(f"Method I at delta1: n=10 -> {m1_d1[0]:.3f}, n=50 -> {m1_d1[ns == 50][0]:.3f}")
