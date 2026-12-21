"""Verification of the analytic normal-approximation operating characteristics
against simulated individual-level trials (Supplementary Section S3.7,
Table S6).

Every scenario is simulated at TWO true local effects -- the margin
delta_2 = delta* (type I error) and the power alternative delta_2 = delta_a
(power) -- and the mixture rule is applied to each simulated trial's estimate
with its ESTIMATED standard error (not the design plug-in), so the decision
depends on (delta_hat, s_hat) exactly as it would at the analysis stage.
Empirical rates are reported with 95% Wilson Monte Carlo intervals; the
analytic value is the fixed-variance normal-working-model rate at the same
truth.

Scenarios
  Continuous (pooled sample variance):
    main-text joint-budget design (w* = 0.39, n = 167) and the two
    continuous case-study designs (olmesartan w* = 0.16, n = 96;
    sitagliptin w* = 0.10, n = 151).
  Binary (log odds ratio, Wald variance, 0.5 correction for zero cells):
    p_C = 0.30 with n = 50 and 100 per arm (the original design points);
    sparse-cell settings p_C = 0.10 with n = 50, 150 and 300, and
    p_C = 0.05 with n = 600 (expected treated-arm events 3, 9, 17, 17).
  Survival (Cox partial likelihood, model-based SE, event-driven analysis
    at exactly d events, administrative censoring at the stopping time):
    d = 38 and 75 at 1:1 with 30% censored (the original design points);
    d = 75 at 2:1 with 10%, 30% and 50% censored; the sorafenib
    budget-honouring design (w* = 0.14, d = 1,890, 2:1, 30% censored) and
    the lenvatinib one (w* = 0.17, d = 107, 2:1, 30% censored), whose strong
    effect (hazard ratios 0.46 at the margin and 0.29 at the alternative)
    tests the 4.5/d design variance furthest from the null.

Progress and timing lines go to stderr, so the saved standard output is the
same on every run with the same seed.
"""
import sys
import time
import numpy as np
from scipy.stats import norm
from bssd_bridging import (MixPrior, posterior_prob, rejection_boundary,
                           joint_budget, find_n_power, snap_zero)

rng = np.random.default_rng(20260908)
ETA = 0.95
rows = []


def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return centre - half, centre + half


def record(endpoint, design, w, truth_label, analytic, hits, nsim,
           hits_plugin=None, var_ratio=None, est_bias=None):
    """hits: decisions with the ESTIMATED variance; hits_plugin: decisions
    with the design plug-in variance applied to the same simulated estimates
    (isolates the effect of estimating the SE); var_ratio: mean of the
    estimated variance over the design variance; est_bias: mean of the
    estimate minus the truth."""
    emp = hits / nsim
    lo, hi = wilson(hits, nsim)
    plug = None if hits_plugin is None else hits_plugin / nsim
    rows.append((endpoint, design, w, truth_label, analytic, emp, lo, hi, nsim,
                 plug, var_ratio, est_bias))
    extra = ""
    if plug is not None:
        extra = (f" plug-in={plug:.4f} E[s2hat]/s2={var_ratio:.3f} "
                 f"bias={snap_zero(est_bias):+.4f}")
    print(f"{endpoint:10s} {design:34s} w={w:.2f} {truth_label:8s} "
          f"analytic={analytic:.4f} empirical={emp:.4f} "
          f"[{lo:.4f}, {hi:.4f}] diff={snap_zero(emp - analytic):+.4f} (N={nsim})" + extra)


def analytic_rate(s2, prior, dstar, truth):
    b = rejection_boundary(s2, prior, dstar, ETA)
    return 1 - norm.cdf((b - truth) / np.sqrt(s2))


t0 = time.time()

# =====================================================================
# Continuous endpoint: estimated (pooled) variance
# =====================================================================
NSIM_C = 100_000


def sim_continuous(label, sigma, delta1, n1, n, w, dstar, delta_a, nsim=NSIM_C):
    se1sq = 2 * sigma**2 / n1
    prior = MixPrior(w, 0.0, 10 * sigma**2, delta1, se1sq + (0.25 * delta1)**2)
    s2_design = 2 * sigma**2 / n
    for truth, tl in ((dstar, "delta*"), (delta_a, "delta_a")):
        analytic = analytic_rate(s2_design, prior, dstar, truth)
        xT = rng.normal(truth, sigma, (nsim, n))
        xC = rng.normal(0.0, sigma, (nsim, n))
        dhat = xT.mean(1) - xC.mean(1)
        pooled = 0.5 * (xT.var(1, ddof=1) + xC.var(1, ddof=1))
        s2hat = 2 * pooled / n
        post = posterior_prob(dhat, s2hat, prior, dstar)
        post_plug = posterior_prob(dhat, s2_design, prior, dstar)
        record("continuous", label, w, tl, analytic, int(np.sum(post >= ETA)),
               nsim, int(np.sum(post_plug >= ETA)),
               float(np.mean(s2hat) / s2_design), float(np.mean(dhat) - truth))


# main scenario: joint-budget design
sigma, delta1, n1 = 1.0, 0.5, 200
mk = lambda w: MixPrior(w, 0.0, 10.0, delta1, 2 / n1 + 0.25**2)
w_main, n_main, _ = joint_budget(0.075, delta1, 0.8, lambda n: 2 / n, mk, 0.25,
                                 ETA, grid=201)
# NOTE: the main scenario uses tau = 0.25 = 0.5 delta1 (Section 3.1), not
# 0.25 delta1, so build its prior explicitly
prior_main = mk(w_main)
s2m = 2 / n_main
for truth, tl in ((0.25, "delta*"), (0.5, "delta_a")):
    analytic = analytic_rate(s2m, prior_main, 0.25, truth)
    xT = rng.normal(truth, 1.0, (NSIM_C, n_main))
    xC = rng.normal(0.0, 1.0, (NSIM_C, n_main))
    dhat = xT.mean(1) - xC.mean(1)
    s2hat = (xT.var(1, ddof=1) + xC.var(1, ddof=1)) / n_main
    post = posterior_prob(dhat, s2hat, prior_main, 0.25)
    post_plug = posterior_prob(dhat, s2m, prior_main, 0.25)
    record("continuous", f"main joint design n={n_main}", w_main, tl, analytic,
           int(np.sum(post >= ETA)), NSIM_C, int(np.sum(post_plug >= ETA)),
           float(np.mean(s2hat) / s2m), float(np.mean(dhat) - truth))

# olmesartan and sitagliptin budget designs (delta_a = 0.8 delta1)
for label, sigma, delta1, n1 in [("olmesartan", 15.0, 16.5, 48),
                                 ("sitagliptin", 0.90, 0.79, 229)]:
    se1sq = 2 * sigma**2 / n1
    vg = se1sq + (0.25 * delta1)**2
    mkc = lambda w, v=vg, d=delta1, s=sigma: MixPrior(w, 0.0, 10 * s**2, d, v)
    s2f = lambda n, s=sigma: 2 * s**2 / n
    ws, nb, _ = joint_budget(0.075, 0.8 * delta1, 0.8, s2f, mkc, 0.5 * delta1,
                             ETA, n_max=500000, grid=101)
    sim_continuous(f"{label} joint design n={nb}", sigma, delta1, n1, nb, ws,
                   0.5 * delta1, 0.8 * delta1)
print(f"[continuous done, {time.time() - t0:.0f}s]", file=sys.stderr)

# =====================================================================
# Binary endpoint: log odds ratio with estimated Wald variance
# =====================================================================
NSIM_B = 100_000
th1 = -np.log(0.55)              # foreign effect on the -log OR scale
tau_b = 0.25 * th1
dstar_b = 0.5 * th1
n1_b = 500


def p_treat(pC, OR):
    odds = pC / (1 - pC) * OR
    return odds / (1 + odds)


for pC, n in [(0.30, 50), (0.30, 100), (0.10, 50), (0.10, 150),
              (0.10, 300), (0.05, 600)]:
    pT1 = p_treat(pC, 0.55)
    se1sq = (1 / (pT1 * (1 - pT1)) + 1 / (pC * (1 - pC))) / n1_b
    prior = MixPrior(0.5, 0.0, 10.0, th1, se1sq + tau_b**2)
    for truth, tl in ((dstar_b, "delta*"), (th1, "delta_a")):
        pT = p_treat(pC, np.exp(-truth))
        s2_design = (1 / (pT * (1 - pT)) + 1 / (pC * (1 - pC))) / n
        analytic = analytic_rate(s2_design, prior, dstar_b, truth)
        xT = rng.binomial(n, pT, NSIM_B).astype(float)
        xC = rng.binomial(n, pC, NSIM_B).astype(float)
        corr = (xT == 0) | (xT == n) | (xC == 0) | (xC == n)
        xT = np.where(corr, xT + 0.5, xT)
        xC = np.where(corr, xC + 0.5, xC)
        nn = np.where(corr, n + 1.0, float(n))
        theta = -(np.log(xT / (nn - xT)) - np.log(xC / (nn - xC)))
        s2hat = 1 / xT + 1 / (nn - xT) + 1 / xC + 1 / (nn - xC)
        post = posterior_prob(theta, s2hat, prior, dstar_b)
        post_plug = posterior_prob(theta, s2_design, prior, dstar_b)
        record("binary", f"p_C={pC:.2f}, n={n}/arm", 0.5, tl, analytic,
               int(np.sum(post >= ETA)), NSIM_B, int(np.sum(post_plug >= ETA)),
               float(np.mean(s2hat) / s2_design), float(np.mean(theta) - truth))
print(f"[binary done, {time.time() - t0:.0f}s]", file=sys.stderr)

# =====================================================================
# Survival endpoint: Cox partial likelihood, event-driven analysis
# =====================================================================


def cox_two_group(time_, event, group):
    """Breslow partial likelihood for one binary covariate: (beta_hat, SE)."""
    # sort by time; among ties (administrative censoring at the stopping
    # time) events come first so that censored subjects remain in the risk
    # set of the event that occurred at that time
    o = np.lexsort((~event, time_))
    t, e, g = time_[o], event[o], group[o].astype(float)
    ntot = len(t)
    r1 = np.cumsum(g[::-1])[::-1]
    r0 = np.arange(ntot, 0, -1) - r1
    ev = e.astype(bool)
    x_ev, r1e, r0e = g[ev], r1[ev], r0[ev]
    beta = 0.0
    for _ in range(12):
        w1 = r1e * np.exp(beta)
        mu = w1 / (w1 + r0e)
        score = np.sum(x_ev - mu)
        info = np.sum(mu * (1 - mu))
        step = score / info
        beta += step
        if abs(step) < 1e-9:
            break
    w1 = r1e * np.exp(beta)
    mu = w1 / (w1 + r0e)
    return beta, np.sqrt(1 / np.sum(mu * (1 - mu)))


def sim_survival(label, d, alloc, cens_frac, prior, dstar, truths, s2unit,
                 nsim):
    """Event-driven trial: n_total = d/(1 - cens_frac) patients enrolled at
    time 0, exponential event times, analysis at the d-th event with
    administrative censoring of the rest (so exactly cens_frac are censored)."""
    n_total = int(round(d / (1 - cens_frac)))
    nT = int(round(n_total * alloc / (1 + alloc)))
    nC = n_total - nT
    group = np.concatenate([np.ones(nT), np.zeros(nC)])
    for truth, tl in truths:
        s2_design = s2unit / d
        analytic = analytic_rate(s2_design, prior, dstar, truth)
        hr = np.exp(-truth)
        hits = hits_plug = 0
        s2sum = thsum = 0.0
        for _ in range(nsim):
            tT = rng.exponential(1 / hr, nT)          # control rate 1
            tC = rng.exponential(1.0, nC)
            tt = np.concatenate([tT, tC])
            stop = np.partition(tt, d - 1)[d - 1]     # time of the d-th event
            event = tt <= stop
            obs = np.minimum(tt, stop)
            beta, se = cox_two_group(obs, event, group)
            s2sum += se**2
            thsum += -beta
            if posterior_prob(-beta, se**2, prior, dstar) >= ETA:
                hits += 1
            if posterior_prob(-beta, s2_design, prior, dstar) >= ETA:
                hits_plug += 1
        record("survival", label, prior.w, tl, analytic, hits, nsim, hits_plug,
               s2sum / nsim / s2_design, thsum / nsim - truth)


NSIM_S = 20_000
d1_events = 300
se1sq_s = 4 / d1_events
prior_s = MixPrior(0.5, 0.0, 10.0, th1, se1sq_s + tau_b**2)
truths_s = ((dstar_b, "delta*"), (th1, "delta_a"))
sim_survival("d=38, 1:1, 30% censored", 38, 1.0, 0.30, prior_s, dstar_b,
             truths_s, 4.0, NSIM_S)
sim_survival("d=75, 1:1, 30% censored", 75, 1.0, 0.30, prior_s, dstar_b,
             truths_s, 4.0, NSIM_S)
for cf in (0.10, 0.30, 0.50):
    sim_survival(f"d=75, 2:1, {int(cf * 100)}% censored", 75, 2.0, cf, prior_s,
                 dstar_b, truths_s, 4.5, NSIM_S)
print(f"[generic survival done, {time.time() - t0:.0f}s]", file=sys.stderr)

# sorafenib budget-honouring design: 2:1, d = 1,890, w* from the budget rule
th1_s = -np.log(0.69)
se1_s = (np.log(0.87) - np.log(0.55)) / (2 * 1.96)
vg_s = se1_s**2 + (0.25 * th1_s)**2
mks = lambda w: MixPrior(w, 0.0, 10.0, th1_s, vg_s)
ws_s, d_s, _ = joint_budget(0.075, 0.8 * th1_s, 0.8, lambda d: 4.5 / d, mks,
                            0.5 * th1_s, ETA, n_max=500000, grid=101)
sim_survival(f"sorafenib joint design d={d_s}, 2:1, 30% censored", d_s, 2.0,
             0.30, mks(ws_s), 0.5 * th1_s,
             ((0.5 * th1_s, "delta*"), (0.8 * th1_s, "delta_a")), 4.5, NSIM_S)
print(f"[sorafenib done, {time.time() - t0:.0f}s]", file=sys.stderr)

# lenvatinib budget-honouring design (main-text Section 4): 2:1, d = 107
th1_l = -np.log(0.21)
se1_l = (np.log(0.31) - np.log(0.14)) / (2 * 2.575829)   # 99% CI
vg_l = se1_l**2 + (0.25 * th1_l)**2
mkl = lambda w: MixPrior(w, 0.0, 10.0, th1_l, vg_l)
ws_l, d_l, _ = joint_budget(0.075, 0.8 * th1_l, 0.8, lambda d: 4.5 / d, mkl,
                            0.5 * th1_l, ETA, n_max=500000, grid=101)
sim_survival(f"lenvatinib joint design d={d_l}, 2:1, 30% censored", d_l, 2.0,
             0.30, mkl(ws_l), 0.5 * th1_l,
             ((0.5 * th1_l, "delta*"), (0.8 * th1_l, "delta_a")), 4.5, NSIM_S)
print(f"[all done, {time.time() - t0:.0f}s]", file=sys.stderr)

# =====================================================================
# LaTeX rows for Supplementary Table S6
# =====================================================================
print("\n% ---- LaTeX rows (Supplementary Table S6) ----")
last_key = None
for endpoint, design, w, tl, an, emp, lo, hi, nsim, plug, vr, eb in rows:
    key = (endpoint, design)
    design_tex = design.replace("%", "\\%").replace("_", "\\_")
    lead = (endpoint + " & " + design_tex + " & " + f"{w:.2f}"
            if key != last_key else " & & ")
    last_key = key
    tls = "$\\dstar$" if tl == "delta*" else "$\\delta_a$"
    print(lead + " & " + tls + f" & {an:.3f} & {emp:.3f} & ({lo:.3f}, {hi:.3f}) & "
          + f"{plug:.3f} & {vr:.2f} & {nsim // 1000}k" + " \\\\")
