"""Case-study figures: required sample size against the prior weight.

Writes
  figures/Casestudy.png              main-text Figure 3 (A sitagliptin, B lenvatinib)
  figures/Casestudy_conditional.png  Supplementary Figure S2 (conditional criterion,
                                     four retrospective examples)
  figures/Casestudy_olmesartan.png   Supplementary Figure S4 (olmesartan example)
  figures/Casestudy_sorafenib.png    Supplementary Figure S5 (sorafenib example)

In the power-calibrated figures the curve is n_pow(w) (80% power at
delta_a = 0.8 * delta_1, eta = 0.95) and the diamond is the budgeted design
(w*, n_pow(w*)) under the type I error cap alpha_max = 0.075. Inputs are those
of main-text Table 5 and Supplementary Tables S11 and S12; delta_1 = -log(HR)
is carried at full precision for the two time-to-event examples. The script
also prints every case-study number quoted in the text.

Run from the repository root:  python run_case_figures.py
"""
import os
import numpy as np
from scipy.special import ndtr, ndtri
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bssd_bridging import (MixPrior, rejection_boundary, find_n, find_n_power,
                           joint_budget, posterior_prob, posterior_summary)

os.makedirs("figures", exist_ok=True)
BLUE = "#0072B2"; VERM = "#D55E00"; GRAY = "#555555"; PURP = "#7B3294"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y",
    "grid.color": "#DDDDDD", "grid.linewidth": 0.6, "figure.dpi": 300,
})

ETA, POWER, ALPHA_MAX, PI, DESIGN_FRAC, TAU_FRAC = 0.95, 0.80, 0.075, 0.5, 0.8, 0.25
Z95, Z99 = 1.959964, 2.575829
LAB_CURVE = "power-calibrated $n_{\\mathrm{pow}}(w)$"
LAB_DESIGN = "budgeted design ($\\alpha_{\\max}=0.075$)"


def make_case(title, delta1, se1sq, vf, s2_of_n, ylabel, unit="n"):
    tau = TAU_FRAC * delta1
    return dict(title=title, delta1=delta1, se1sq=se1sq, tau=tau,
                vg=se1sq + tau**2, vf=vf,
                dstar=PI * delta1, da=DESIGN_FRAC * delta1, s2_of_n=s2_of_n,
                ylabel=ylabel, unit=unit)


SIG_SITA = 0.90
SIG_OLME = 15.0
D1_LENV = -np.log(0.21)                              # SELECT, PFS
SE1_LENV = np.log(0.31 / 0.14) / (2 * Z99)           # from the 99% CI
D1_SORA = -np.log(0.69)                              # SHARP, OS
SE1_SORA = np.log(0.87 / 0.55) / (2 * Z95)           # from the 95% CI

CASES = {
    "sitagliptin": make_case(
        "Sitagliptin (HbA1c, %)", 0.79, 2 * SIG_SITA**2 / 229,
        10 * SIG_SITA**2, lambda n: 2 * SIG_SITA**2 / n, "Required $n$ per arm"),
    "lenvatinib": make_case(
        "Lenvatinib (PFS, $-\\log$ HR)", D1_LENV, SE1_LENV**2, 10.0,
        lambda d: 4.5 / d, "Required events $d$", unit="d"),
    "olmesartan": make_case(
        "Olmesartan (SBP, mmHg)", 16.5, 2 * SIG_OLME**2 / 48,
        10 * SIG_OLME**2, lambda n: 2 * SIG_OLME**2 / n, "Required $n$ per arm"),
    "sorafenib": make_case(
        "Sorafenib (OS, $-\\log$ HR)", D1_SORA, SE1_SORA**2, 10.0,
        lambda d: 4.5 / d, "Required events $d$", unit="d"),
}


def prior(case, w):
    return MixPrior(w, 0.0, case["vf"], case["delta1"], case["vg"])


def rates(case, w, n):
    """Type I error rate at the margin, and power at delta_a and delta_1, of the rule at (w, n)."""
    s2 = case["s2_of_n"](n)
    b = rejection_boundary(s2, prior(case, w), case["dstar"], ETA)
    sd = np.sqrt(s2)
    return (1.0 - ndtr((b - case["dstar"]) / sd), 1.0 - ndtr((b - case["da"]) / sd),
            1.0 - ndtr((b - case["delta1"]) / sd))


def design(case, w):
    """Power-calibrated sample size at weight w, with the realized type I error rate."""
    n = find_n_power(case["da"], POWER, case["s2_of_n"], prior(case, w),
                     case["dstar"], ETA, 2, 200000)
    return n, rates(case, w, n)[0]


_BUDGET = {}


def budget(case):
    """Budgeted design (w*, sample size, number of feasibility switches); cached per case."""
    key = case["title"]
    if key not in _BUDGET:
        _BUDGET[key] = joint_budget(ALPHA_MAX, case["da"], POWER, case["s2_of_n"],
                                    lambda w: prior(case, w), case["dstar"], ETA)
    return _BUDGET[key]


def first_weight_reaching(case, size, step=0.01):
    """Smallest grid weight whose power-calibrated size is no larger than `size`."""
    for w in np.round(np.arange(0.0, 0.9951, step), 2):
        n, a = design(case, w)
        if n <= size:
            return w, n, a
    return None


def capped_weight(case, n):
    """Largest weight with type I error rate <= ALPHA_MAX at a fixed sample size n."""
    lo, hi = 0.0, 1.0
    if rates(case, 1.0, n)[0] <= ALPHA_MAX:
        return 1.0
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if rates(case, mid, n)[0] <= ALPHA_MAX:
            lo = mid
        else:
            hi = mid
    return lo


def base_axes(ax, case, letter):
    prefix = f"{letter}. " if letter else ""
    ax.set_title(prefix + case["title"], loc="left")
    ax.set_xlabel("Prior weight $w$")
    ax.set_ylabel(case["ylabel"])


def mark_design(ax, case, dx, dy, with_alpha=True):
    w_star, n_star, _ = budget(case)
    ax.plot([w_star], [n_star], color=VERM, marker="D", ms=8, ls="none",
            label=LAB_DESIGN)
    text = f"$w^*={w_star:.2f}$, ${case['unit']}={n_star}$"
    if with_alpha:
        text += f"\n$\\alpha={ALPHA_MAX}$"
    ax.annotate(text, (w_star, n_star), xytext=(w_star + dx, n_star + dy),
                color=VERM, fontsize=7.5, va="bottom")
    return w_star, n_star


def full_range_panel(ax, case, letter, actual, actual_label, note_xy, flat_xy=None):
    """Curve over w in [0, 0.99]; marks where it first reaches the actual size,
    or states that it never does."""
    ws = np.round(np.arange(0.0, 0.9901, 0.03), 2)
    res = [design(case, w) for w in ws]
    ns = [r[0] for r in res]
    ax.plot(ws, ns, color=BLUE, lw=2, marker="o", ms=3, label=LAB_CURVE)
    span = max(ns) - min(min(ns), actual)
    mark_design(ax, case, 0.05, 0.02 * span)
    ax.axhline(actual, color=GRAY, lw=1.1, ls="--")
    ax.text(0.02, actual + 0.015 * span, actual_label, color=GRAY, fontsize=7.5,
            va="bottom")
    # the fine search is skipped when the plotted curve never comes down to the
    # actual size (the curves are decreasing in w in every example)
    cross = first_weight_reaching(case, actual) if min(ns) <= actual else None
    if cross:
        w, n, a = cross
        ax.plot([w], [n], color=PURP, marker="o", ms=7, mfc="white", mew=1.6,
                ls="none")
        ax.annotate(f"reaches the actual size\nonly at $w={w:.2f}$ ($\\alpha={a:.2f}$)",
                    (w, n), xytext=(note_xy[0], n + note_xy[1] * span), color=PURP,
                    fontsize=7.5, arrowprops=dict(arrowstyle="-", color=PURP, lw=0.8))
    else:
        n_end, a_end = res[-1]
        ax.annotate(f"levels off near {n_end:,} events ($\\alpha={a_end:.3f}$):\n"
                    "never reaches the actual size", (ws[-1], n_end),
                    xytext=(flat_xy[0], actual + flat_xy[1] * span), color=PURP,
                    fontsize=7.5, arrowprops=dict(arrowstyle="-", color=PURP, lw=0.8))
    ax.set_xlim(-0.03, 1.03)
    base_axes(ax, case, letter)
    return cross, res[-1]


# ---- main-text Figure 3 ----------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.9))
sita, lenv = CASES["sitagliptin"], CASES["lenvatinib"]
sita_cross, sita_end = full_range_panel(
    axes[0], sita, "A", 76, "actual bridging study ($n$=76/arm)", note_xy=(0.47, 0.52))

ax = axes[1]
ws = np.round(np.arange(0.0, 0.6001, 0.05), 2)
ns = [design(lenv, w)[0] for w in ws]
ax.plot(ws, ns, color=BLUE, lw=2, marker="o", ms=3.5, label=LAB_CURVE)
mark_design(ax, lenv, 0.03, 4.0)
ax.axhline(104, color=GRAY, lw=1.1, ls="--")
ax.text(0.61, 104.8, "actual trial: 104 events planned", color=GRAY, fontsize=7.5,
        va="bottom", ha="right")
ax.axhline(76, color=GRAY, lw=1.1, ls=":")
ax.text(0.0, 76.8, "actual trial: $\\approx$76 events at early stop", color=GRAY,
        fontsize=7.5, va="bottom")
ax.set_ylim(46, 134)
base_axes(ax, lenv, "B")
ax.legend(frameon=False, fontsize=7.5, loc="lower left")
fig.tight_layout()
fig.savefig("figures/Casestudy.png", bbox_inches="tight")
plt.close(fig)

# ---- Supplementary Figure S2: conditional criterion -------------------------
fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.4))
wgrid = np.round(np.arange(0.0, 0.951, 0.05), 2)
lines = {"sitagliptin": (76, "actual bridging study ($n$=76/arm)"),
         "lenvatinib": (104, "actual trial: 104 events planned"),
         "sorafenib": (180, "events implied by the actual trial")}
cond = {}
for ax, key, letter in zip(axes.ravel(),
                           ("sitagliptin", "lenvatinib", "olmesartan", "sorafenib"),
                           "ABCD"):
    c = CASES[key]
    nb = [find_n(c["da"], c["s2_of_n"], prior(c, w), c["dstar"], ETA, n_max=200000)
          for w in wgrid]
    cond[key] = (nb[0], nb[list(wgrid).index(0.5)])
    ax.plot(wgrid, nb, color=BLUE, lw=2, marker="o", ms=3.5)
    if key in lines:
        y, lab = lines[key]
        ax.axhline(y, color=GRAY, lw=1.1, ls="--")
        ax.text(0.97, y, lab, va="bottom", ha="right", fontsize=7.5, color=GRAY)
    base_axes(ax, c, letter)
fig.tight_layout()
fig.savefig("figures/Casestudy_conditional.png", bbox_inches="tight")
plt.close(fig)

# ---- Supplementary Figure S4: olmesartan ------------------------------------
fig, ax = plt.subplots(1, 1, figsize=(4.0, 2.9))
olme = CASES["olmesartan"]
ws = np.round(np.arange(0.0, 0.6001, 0.05), 2)
ns = [design(olme, w)[0] for w in ws]
ax.plot(ws, ns, color=BLUE, lw=2, marker="o", ms=3.5, label=LAB_CURVE)
mark_design(ax, olme, 0.035, 0.06 * (max(ns) - min(ns)))
base_axes(ax, olme, "")
ax.legend(frameon=False, fontsize=7.5, loc="upper right")
fig.tight_layout()
fig.savefig("figures/Casestudy_olmesartan.png", bbox_inches="tight")
plt.close(fig)

# ---- Supplementary Figure S5: sorafenib -------------------------------------
fig, ax = plt.subplots(1, 1, figsize=(4.6, 3.0))
sora = CASES["sorafenib"]
sora_cross, sora_end = full_range_panel(
    ax, sora, "", 180, "events implied by the actual trial", note_xy=None,
    flat_xy=(0.30, 0.14))
ax.legend(frameon=False, fontsize=7.5, loc="center left", bbox_to_anchor=(0.02, 0.50))
fig.tight_layout()
fig.savefig("figures/Casestudy_sorafenib.png", bbox_inches="tight")
plt.close(fig)

# ---- numbers quoted in the text --------------------------------------------
print("== inputs (main-text Table 5; Supplementary Tables S11 and S12) ==")
for key, c in CASES.items():
    hr = (f"  [HR scale: margin {np.exp(-c['dstar']):.2f}, design value "
          f"{np.exp(-c['da']):.2f}]" if c["unit"] == "d" else "")
    print(f"{key:12s} delta_1 = {c['delta1']:.4g}  se_1^2 = {c['se1sq']:.4g}  "
          f"tau = {c['tau']:.4g}  v_g = {c['vg']:.4g}  v_f = {c['vf']:.4g}  "
          f"margin = {c['dstar']:.4g}  design value = {c['da']:.4g}{hr}")

print("== designs ==")
for key, c in CASES.items():
    n0, a0 = design(c, 0.0)
    n5, a5 = design(c, 0.5)
    w_star, n_star, switches = budget(c)
    a_star = rates(c, w_star, n_star)[0]
    k = c["s2_of_n"](1)
    nf = k * (ndtri(1 - ALPHA_MAX) + ndtri(POWER))**2 / (c["da"] - c["dstar"])**2
    print(f"{key:12s} v_g = {c['vg']:.4g}  margin = {c['dstar']:.4g}  "
          f"design value = {c['da']:.4g}  ESS = {k / c['vg']:.1f}")
    print(f"{'':12s} w = 0: {n0} (alpha {a0:.3f});  w = 0.5: {n5} (alpha {a5:.3f});  "
          f"budgeted: w* = {w_star:.3f}, sample size {n_star} (alpha {a_star:.3f}; "
          f"switches = {switches}); saving {100 * (1 - n_star / n0):.1f}%; "
          f"level-{ALPHA_MAX} frequentist sample size {nf:.1f}")
    print(f"{'':12s} conditional criterion: {cond[key][0]} at w = 0, "
          f"{cond[key][1]} at w = 0.5")

print("== actual sizes ==")
w, n, a = sita_cross
print(f"sitagliptin: size first <= 76/arm at w = {w:.2f} (n = {n}, alpha {a:.3f}); "
      f"w = 0.99: n = {sita_end[0]}, alpha {sita_end[1]:.3f}")
for size in (104, 76):
    w, n, a = first_weight_reaching(lenv, size)
    wc = capped_weight(lenv, size)
    al, pa, p1 = rates(lenv, wc, size)
    a0, pa0, p10 = rates(lenv, 0.0, size)
    print(f"lenvatinib:  size first <= {size} events at w = {w:.2f} (alpha {a:.3f}); "
          f"at {size} events the cap allows w = {wc:.3f}: alpha {al:.3f}, power "
          f"{pa:.3f} at delta_a, {p1:.3f} at delta_1 (w = 0: {a0:.3f}, {pa0:.3f}, "
          f"{p10:.3f})")
print(f"sorafenib:   w = 0.99: d = {sora_end[0]}, alpha {sora_end[1]:.3f}; "
      f"never reaches 180 events: {sora_cross is None}")

print("== retrospective posteriors ==")
sita = CASES["sitagliptin"]
w_si = budget(sita)[0]
dh = 1.05; s2h = ((1.27 - 0.84) / (2 * Z95))**2      # Nonaka et al.: 1.05 (0.84, 1.27)
print(f"sitagliptin observed: delta_hat = {dh:.2f}, SE = {np.sqrt(s2h):.3f}")
for w in (0.0, w_si, 0.5):
    print(f"  w = {w:.3f}: Pr(consistency) = "
          f"{float(posterior_prob(dh, s2h, prior(sita, w), sita['dstar'])):.6f}")
w_l = budget(lenv)[0]
dh = -np.log(0.16); s2h = (np.log(0.26 / 0.10) / (2 * Z95))**2
print(f"lenvatinib observed: delta_hat = {dh:.3f}, SE = {np.sqrt(s2h):.3f} "
      f"(events implied under 2:1: {4.5 / s2h:.1f})")
for w in (0.0, w_l, 0.5):
    ps = posterior_summary(dh, s2h, prior(lenv, w))
    print(f"  w = {w:.3f}: Pr(consistency) = "
          f"{float(posterior_prob(dh, s2h, prior(lenv, w), lenv['dstar'])):.6f}, "
          f"w_tilde = {ps['w_tilde']:.3f}, posterior HR = {np.exp(-ps['mean']):.3f} "
          f"({np.exp(-ps['upper']):.3f}, {np.exp(-ps['lower']):.3f})")
w_s = budget(sora)[0]
dh = -np.log(0.68); s2h = (np.log(0.93 / 0.50) / (2 * Z95))**2
print(f"sorafenib observed: delta_hat = {dh:.3f}, SE = {np.sqrt(s2h):.3f} "
      f"(events implied under 2:1: {4.5 / s2h:.1f})")
wc = capped_weight(sora, 180)
for w in (0.0, w_s, wc, 0.5):
    print(f"  w = {w:.3f}: Pr(consistency) = "
          f"{float(posterior_prob(dh, s2h, prior(sora, w), sora['dstar'])):.3f}")
al, pa, p1 = rates(sora, w_s, 180)
print(f"  at 180 events and w*: alpha {al:.3f}, power at the observed effect "
      f"{1 - ndtr((rejection_boundary(4.5 / 180, prior(sora, w_s), sora['dstar'], ETA) - dh) / np.sqrt(4.5 / 180)):.3f}")
print("== why the sorafenib design is large (Supplementary Section S5) ==")
gap = DESIGN_FRAC - PI                         # design value - margin, in units of delta_1
k_events = 4.5 * (ndtri(0.95) + ndtri(POWER))**2 / gap**2
print(f"no borrowing, 2:1 allocation: about {k_events:.0f} / delta_1^2 events "
      f"(design value and margin are {gap:.1f} delta_1 apart)")
for key in ("sorafenib", "lenvatinib"):
    d1 = CASES[key]["delta1"]
    print(f"  {key:10s} (HR {np.exp(-d1):.2f}): about {k_events / d1**2:.0f} events; "
          f"a superiority test at delta_1 with the same error rates needs "
          f"{1 / gap**2:.1f} times fewer, about {k_events * gap**2 / d1**2:.0f}")

print("figures written: Casestudy.png, Casestudy_conditional.png, "
      "Casestudy_olmesartan.png, Casestudy_sorafenib.png")
