"""Regenerate Figure 1 (PPoS vs sample size, three endpoints, analytic -> smooth)
and Figure 2 (case studies: n vs w). Okabe-Ito CVD-safe pair."""
import numpy as np
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from bssd_bridging import MixPrior, find_n, rejection_boundary, ppos, freq_conditional_power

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

# ---------------- Figure 1: PPoS across endpoints ----------------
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
print("figure 1 written")

# ---------------- Figure 2: case studies, n vs w ----------------
cases = []
# Case 1: Olmesartan. Placebo-adjusted 24-h SBP reduction (Neutel 2002).
sigma = 15.0; d1 = 16.5; n1 = 48
se1sq = 2 * sigma**2 / n1; tau = 0.25 * d1
cases.append(dict(
    name="Olmesartan (SBP, mmHg)", d1=d1, se1sq=se1sq, vg=se1sq + tau**2,
    mf=0.0, vf=10 * sigma**2, dstar=0.5 * d1, dv=0.8 * d1,
    s2=lambda n, s=sigma: 2 * s**2 / n, actual=119))
# Case 2: Sitagliptin. HbA1c reduction vs placebo (%).
sigma = 0.90; d1 = 0.79; n1 = 229
se1sq = 2 * sigma**2 / n1; tau = 0.25 * d1
cases.append(dict(
    name="Sitagliptin (HbA1c, %)", d1=d1, se1sq=se1sq, vg=se1sq + tau**2,
    mf=0.0, vf=10 * sigma**2, dstar=0.5 * d1, dv=0.8 * d1,
    s2=lambda n, s=sigma: 2 * s**2 / n, actual=76))

wgrid = np.round(np.arange(0.0, 0.951, 0.05), 3)
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3))
for ax, cfg, letter in zip(axes, cases, "AB"):
    ns = []
    for w in wgrid:
        pr = MixPrior(w, cfg["mf"], cfg["vf"], cfg["d1"], cfg["vg"])
        ns.append(find_n(cfg["dv"], cfg["s2"], pr, cfg["dstar"], ETA))
    ax.plot(wgrid, ns, color=BLUE, lw=2, marker="o", ms=3.5)
    ax.axhline(cfg["actual"], color=GRAY, lw=1.2, ls="--")
    ax.text(0.02, cfg["actual"], f"actual bridging study ($n$={cfg['actual']}/arm)",
            va="bottom", ha="left", fontsize=7.5, color=GRAY)
    ax.set_title(f"{letter}. {cfg['name']}", loc="left")
    ax.set_xlabel("Prior weight $w$")
    ax.set_ylabel("Required $n$ per arm")
    print(f"{cfg['name']}: n(w=0)={ns[0]}, n(w=0.5)={ns[list(wgrid).index(0.5)]}, "
          f"n(w=0.95)={ns[-1]}")
fig.tight_layout()
fig.savefig("figures/Casestudy.png", bbox_inches="tight")
plt.close(fig)
print("figure 2 written")

# numbers for the text
for cfg in cases:
    for w in [0.0, 0.25, 0.5, 0.75]:
        pr = MixPrior(w, cfg["mf"], cfg["vf"], cfg["d1"], cfg["vg"])
        n = find_n(cfg["dv"], cfg["s2"], pr, cfg["dstar"], ETA)
        print(f"{cfg['name']} w={w}: n={n}")

# ---------------- Panel C: sorafenib survival case (added in round 4) ----------------
th1 = -np.log(0.69)
se1 = (np.log(0.87) - np.log(0.55)) / (2 * 1.96)
tau_s = 0.25 * th1
cfg_s = dict(name="Sorafenib (OS, $-\\log$ HR)", d1=th1, vg=se1**2 + tau_s**2,
             mf=0.0, vf=10.0, dstar=0.5 * th1, dv=0.8 * th1,
             s2=lambda d: 4.0 / d, implied_events=160)
fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.3))
allcases = cases + [cfg_s]
for ax, cfg, letter in zip(axes, allcases, "ABC"):
    ns = []
    for w in wgrid:
        pr = MixPrior(w, cfg["mf"], cfg["vf"], cfg["d1"], cfg["vg"])
        ns.append(find_n(cfg["dv"], cfg["s2"], pr, cfg["dstar"], ETA,
                         n_max=200000))
    ax.plot(wgrid, ns, color=BLUE, lw=2, marker="o", ms=3.5)
    if "actual" in cfg:
        ax.axhline(cfg["actual"], color=GRAY, lw=1.2, ls="--")
        ax.text(0.02, cfg["actual"], f"actual bridging study ($n$={cfg['actual']}/arm)",
                va="bottom", ha="left", fontsize=7.5, color=GRAY)
        ax.set_ylabel("Required $n$ per arm")
    else:
        ax.axhline(cfg["implied_events"], color=GRAY, lw=1.2, ls="--")
        ax.text(0.02, cfg["implied_events"], "events implied by the actual trial",
                va="bottom", ha="left", fontsize=7.5, color=GRAY)
        ax.set_ylabel("Required events $d$")
    ax.set_title(f"{letter}. {cfg['name']}", loc="left")
    ax.set_xlabel("Prior weight $w$")
    print(f"{cfg['name']}: n(0)={ns[0]}, n(0.5)={ns[list(wgrid).index(0.5)]}")
fig.tight_layout()
fig.savefig("figures/Casestudy_conditional.png", bbox_inches="tight")
print("3-panel conditional-criterion figure written (Supplement Fig S2)")


# ============ NEW main Figure 4: power-calibrated designs under the alpha-budget ============
from bssd_bridging import find_n_power

def npow_fast(da, pw, s2f, pr, ds, eta=0.95, nmin=5, nmax=500000):
    """Bisection + local downward check (used for plotting speed; the exact
    find_n_power in bssd_bridging is used to verify reported points)."""
    def powr(n):
        s2 = s2f(n); b = rejection_boundary(s2, pr, ds, eta)
        return 1 - norm.cdf((b - da) / np.sqrt(s2))
    lo, hi = nmin, nmax
    while hi - lo > 1:
        m = (lo + hi) // 2
        if powr(m) >= pw: hi = m
        else: lo = m
    while hi - 1 >= nmin and powr(hi - 1) >= pw: hi -= 1
    return hi

def alpha_at(pr, n, s2f, ds, eta=0.95):
    s2 = s2f(n); b = rejection_boundary(s2, pr, ds, eta)
    return 1 - norm.cdf((b - ds) / np.sqrt(s2))

def budget_point(amax, da, s2f, mk, ds, eta=0.95):
    def a_at(w):
        n = npow_fast(da, 0.8, s2f, mk(w), ds, eta)
        return alpha_at(mk(w), n, s2f, ds, eta), n
    if a_at(1.0)[0] <= amax: return 1.0, a_at(1.0)[1]
    lo, hi = 0.0, 1.0
    for _ in range(22):
        m = (lo + hi) / 2
        if a_at(m)[0] <= amax: lo = m
        else: hi = m
    return lo, a_at(lo)[1]

panels = []
for cfg in cases:  # olmesartan, sitagliptin (power-calibrated at 80% power at dv)
    mkc = (lambda c: (lambda w: MixPrior(w, c["mf"], c["vf"], c["d1"], c["vg"])))(cfg)
    panels.append(dict(name=cfg["name"], mk=mkc, s2=cfg["s2"], ds=cfg["dstar"],
                       da=cfg["dv"], actual=cfg["actual"], ylab="Required $n$ per arm",
                       aline=f"actual bridging study ($n$={cfg['actual']}/arm)"))
mks_ = lambda w: MixPrior(w, cfg_s["mf"], cfg_s["vf"], cfg_s["d1"], cfg_s["vg"])
panels.append(dict(name=cfg_s["name"], mk=mks_, s2=cfg_s["s2"], ds=cfg_s["dstar"],
                   da=cfg_s["dv"], actual=cfg_s["implied_events"],
                   ylab="Required events $d$",
                   aline="events implied by the actual trial"))

wgrid_pc = np.round(np.arange(0.0, 0.601, 0.05), 3)
fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.4))
for ax, P, letter in zip(axes, panels, "ABC"):
    ns = [npow_fast(P["da"], 0.8, P["s2"], P["mk"](w), P["ds"]) for w in wgrid_pc]
    ax.plot(wgrid_pc, ns, color=BLUE, lw=2, marker="o", ms=3.5,
            label="power-calibrated $n_{\\mathrm{pow}}(w)$")
    ws, nb = budget_point(0.075, P["da"], P["s2"], P["mk"], P["ds"])
    ax.plot([ws], [nb], marker="D", ms=8, color=VERM, zorder=5,
            label="$\\alpha$-budget design ($\\alpha_{\\max}=0.075$)")
    ax.annotate(f"$w^*={ws:.2f}$\n$n={nb}$", (ws, nb), textcoords="offset points",
                xytext=(10, 8), fontsize=7.5, color=VERM)
    ax.axhline(P["actual"], color=GRAY, lw=1.2, ls="--")
    ax.text(0.02, P["actual"], P["aline"], va="bottom", ha="left",
            fontsize=7.5, color=GRAY)
    ax.set_title(f"{letter}. {P['name']}", loc="left")
    ax.set_xlabel("Prior weight $w$")
    ax.set_ylabel(P["ylab"])
    print(f"{P['name']}: budget point w*={ws:.3f}, n={nb}")
axes[0].legend(frameon=False, fontsize=7, loc="lower left")
fig.tight_layout()
fig.savefig("figures/Casestudy.png", bbox_inches="tight")
print("NEW power-calibrated case-study figure written")
