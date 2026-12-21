"""Main-text Figure 2: behavior of the robust mixture posterior when the prior and
the local data conflict. Settings of Supplementary Table S5 (design value 0.50,
eta = 0.95, w = 0.5, n = 63).

Writes figures/conflict.png.
Run from the repository root:  python run_figure3.py
(The file name is historical: this was Figure 3 of an earlier draft.)
"""
import numpy as np
from scipy.stats import norm
import matplotlib
import os
os.makedirs("figures", exist_ok=True)
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bssd_bridging import MixPrior

BLUE = "#0072B2"; VERM = "#D55E00"; GREEN = "#009E73"; GRAY = "#888888"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": "#DDDDDD", "grid.linewidth": 0.6, "figure.dpi": 300,
})

sigma = 1.0; delta1 = 0.5; n1 = 200
se1sq = 2 * sigma**2 / n1
tau = 0.25
v_g = se1sq + tau**2
m_f, v_f = 0.0, 10.0
n = 63
s2 = 2 * sigma**2 / n

dh = np.linspace(-0.6, 1.2, 601)

def wtilde(dhat, w):
    dg = norm.pdf(dhat, delta1, np.sqrt(v_g + s2))
    df = norm.pdf(dhat, m_f, np.sqrt(v_f + s2))
    return w * dg / (w * dg + (1 - w) * df)

def post_mean(dhat, w):
    wt = wtilde(dhat, w) if 0 < w < 1 else (np.full_like(dhat, w))
    Vf = 1 / (1 / s2 + 1 / v_f); mf = Vf * (dhat / s2 + m_f / v_f)
    Vg = 1 / (1 / s2 + 1 / v_g); mg = Vg * (dhat / s2 + delta1 / v_g)
    return (1 - wt) * mf + wt * mg

fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2))

ax = axes[0]
ax.plot(dh, wtilde(dh, 0.5), color=BLUE, lw=2)
ax.axvline(delta1, color=GRAY, lw=1, ls=":")
ax.text(delta1 + 0.02, 0.06, "$\\delta_1$", color=GRAY, fontsize=9)
ax.set_title("A. Updated weight $\\tilde{w}$ ($w=0.5$)", loc="left")
ax.set_xlabel("Observed local estimate $\\hat{\\delta}_2$")
ax.set_ylabel("$\\tilde{w}$")
ax.set_ylim(0, 1.02)

ax = axes[1]
ax.plot(dh, post_mean(dh, 0.0), color=GREEN, lw=2, label="no borrowing ($w=0$)")
ax.plot(dh, post_mean(dh, 0.5), color=BLUE, lw=2, label="mixture ($w=0.5$)")
ax.plot(dh, post_mean(dh, 1.0), color=VERM, lw=2, label="full borrowing ($w=1$)")
ax.plot(dh, dh, color=GRAY, lw=0.9, ls="--")
ax.text(1.02, 0.97, "identity", color=GRAY, fontsize=7.5, rotation=38)
ax.set_title("B. Posterior mean of $\\delta_2$", loc="left")
ax.set_xlabel("Observed local estimate $\\hat{\\delta}_2$")
ax.set_ylabel("$\\mathrm{E}[\\delta_2 \\mid \\hat{\\delta}_2]$")
ax.legend(frameon=False, fontsize=7.5, loc="upper left")

fig.tight_layout()
fig.savefig("figures/conflict.png", bbox_inches="tight")
print("main-text Figure 2 written: figures/conflict.png")
# spot values for the text
for x in [0.0, 0.25, 0.5]:
    print(f"dhat={x}: wtilde={wtilde(np.array([x]), 0.5)[0]:.3f}")
