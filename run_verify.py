"""Verify the analytic normal-approximation operating characteristics against
simulation of complete individual-level trial data.

Binary  : two scenarios (n = 50 and 100 per arm), Bernoulli outcomes, log odds
          ratio with estimated per-trial variance (0.5 correction for zero cells).
Survival: two scenarios (~40 and ~80 expected events), exponential event times
          with independent exponential censoring (~30%), log hazard ratio
          estimated by Cox partial likelihood (Newton iterations, model-based
          standard error from the observed information).
"""
import numpy as np
from scipy.stats import norm
from bssd_bridging import MixPrior, posterior_prob, rejection_boundary

rng = np.random.default_rng(20260830)
ETA = 0.95

# common bridging configuration (as in main-text Figure 1)
pC = 0.30
OR_true, HR_true = 0.65, 0.65
th1 = -np.log(0.55)
tau = 0.25 * th1

# ---------------- Binary endpoint ----------------
oddsC = pC / (1 - pC)
pT = (oddsC * OR_true) / (1 + oddsC * OR_true)
pT1 = (oddsC * 0.55) / (1 + oddsC * 0.55)
n1 = 500
se1sq_b = (1 / (pT1 * (1 - pT1)) + 1 / (pC * (1 - pC))) / n1
prior_b = MixPrior(0.5, 0.0, 10.0, th1, se1sq_b + tau**2)
dstar = 0.5 * th1

NSIM_B = 100_000
for n in (50, 100):
    unit = 1 / (pT * (1 - pT)) + 1 / (pC * (1 - pC))
    s2a = unit / n
    b = rejection_boundary(s2a, prior_b, dstar, ETA)
    analytic = 1 - norm.cdf((b - (-np.log(OR_true))) / np.sqrt(s2a))
    xT = rng.binomial(n, pT, NSIM_B).astype(float)
    xC = rng.binomial(n, pC, NSIM_B).astype(float)
    corr = (xT == 0) | (xT == n) | (xC == 0) | (xC == n)
    xT = np.where(corr, xT + 0.5, xT); xC = np.where(corr, xC + 0.5, xC)
    nn = np.where(corr, n + 1.0, float(n))
    theta = -(np.log(xT / (nn - xT)) - np.log(xC / (nn - xC)))
    s2hat = 1 / xT + 1 / (nn - xT) + 1 / xC + 1 / (nn - xC)
    post = posterior_prob(theta, s2hat, prior_b, dstar)  # vector-safe in theta?
    # posterior_prob vectorises in delta_hat only for common s2; loop needed:
    post = np.array([posterior_prob(t, s, prior_b, dstar)
                     for t, s in zip(theta, s2hat)])
    emp = float(np.mean(post >= ETA))
    print(f"binary   n={n:3d}/arm : analytic={analytic:.4f} "
          f"empirical={emp:.4f} diff={emp - analytic:+.4f}")

# ---------------- Survival endpoint: Cox partial likelihood ----------------
d1_events = 300
se1sq_s = 4 / d1_events
prior_s = MixPrior(0.5, 0.0, 10.0, th1, se1sq_s + tau**2)

def cox_two_group(time, event, group):
    """Breslow partial likelihood for one binary covariate; returns
    (beta_hat, model SE) via Newton iterations."""
    o = np.argsort(time)
    t, e, g = time[o], event[o], group[o].astype(float)
    ntot = len(t)
    # at-risk counts (from the end): risk set at index i is subjects i..ntot-1
    g_rev = g[::-1]
    r1 = np.cumsum(g_rev)[::-1]           # group-1 subjects at risk
    r0 = np.arange(ntot, 0, -1) - r1      # group-0 subjects at risk
    ev = e.astype(bool)
    x_ev, r1e, r0e = g[ev], r1[ev], r0[ev]
    beta = 0.0
    for _ in range(8):
        w1 = r1e * np.exp(beta)
        mu = w1 / (w1 + r0e)
        score = np.sum(x_ev - mu)
        info = np.sum(mu * (1 - mu))
        if info <= 0:
            break
        step = score / info
        beta += step
        if abs(step) < 1e-8:
            break
    w1 = r1e * np.exp(beta)
    mu = w1 / (w1 + r0e)
    info = np.sum(mu * (1 - mu))
    return beta, np.sqrt(1 / info)

NSIM_S = 20_000
lamC = 1.0
lamT = lamC * HR_true
cens_rate = 0.35
for npa in (27, 54):   # ~40 and ~80 expected events with ~30% censoring
    # analytic reference at the expected number of events
    tT = rng.exponential(1 / lamT, (NSIM_S, npa))
    tC = rng.exponential(1 / lamC, (NSIM_S, npa))
    cT = rng.exponential(1 / cens_rate, (NSIM_S, npa))
    cC = rng.exponential(1 / cens_rate, (NSIM_S, npa))
    obsT, evT = np.minimum(tT, cT), (tT <= cT)
    obsC, evC = np.minimum(tC, cC), (tC <= cC)
    d_exp = int(round(float(np.mean(evT.sum(1) + evC.sum(1)))))
    s2a = 4 / d_exp
    b = rejection_boundary(s2a, prior_s, dstar, ETA)
    analytic = 1 - norm.cdf((b - (-np.log(HR_true))) / np.sqrt(s2a))
    hits = 0
    for i in range(NSIM_S):
        time = np.concatenate([obsT[i], obsC[i]])
        event = np.concatenate([evT[i], evC[i]])
        group = np.concatenate([np.ones(npa), np.zeros(npa)])
        beta, se = cox_two_group(time, event, group)
        theta_hat = -beta          # oriented so larger = better
        if posterior_prob(theta_hat, se**2, prior_s, dstar) >= ETA:
            hits += 1
    emp = hits / NSIM_S
    print(f"survival d~{d_exp:3d} (n={npa}/arm, ~30% censored, Cox PL): "
          f"analytic={analytic:.4f} empirical={emp:.4f} diff={emp - analytic:+.4f}")
