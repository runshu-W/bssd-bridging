"""Verify the analytic normal-approximation operating characteristics against
simulation of complete individual-level trial data (binary and survival)."""
import numpy as np
from scipy.stats import norm
from bssd_bridging import MixPrior, posterior_prob, rejection_boundary

rng = np.random.default_rng(20260819)
NSIM = 100_000
ETA = 0.95

# ---------------- Binary endpoint ----------------
# theta = -log OR, local truth OR = 0.65, pC = 0.30, n = 100 per arm
pC = 0.30
OR_true = 0.65
oddsC = pC / (1 - pC)
pT = (oddsC * OR_true) / (1 + oddsC * OR_true)
th1 = -np.log(0.55)          # foreign effect
n1 = 500
pT1 = (oddsC * 0.55) / (1 + oddsC * 0.55)
se1sq = (1 / (pT1 * (1 - pT1)) + 1 / (pC * (1 - pC))) / n1
tau = 0.25 * th1
vg = se1sq + tau**2
dstar = 0.5 * th1
prior = MixPrior(0.5, 0.0, 10.0, th1, vg)

n = 100
# analytic (uses plug-in variance at the true rates)
unit = 1 / (pT * (1 - pT)) + 1 / (pC * (1 - pC))
s2_analytic = unit / n
b = rejection_boundary(s2_analytic, prior, dstar, ETA)
analytic = 1 - norm.cdf((b - (-np.log(OR_true))) / np.sqrt(s2_analytic))

# simulation: full Bernoulli data, estimated log OR and estimated SE per trial
xT = rng.binomial(n, pT, NSIM).astype(float)
xC = rng.binomial(n, pC, NSIM).astype(float)
# 0.5 continuity correction where any cell is 0
corr = (xT == 0) | (xT == n) | (xC == 0) | (xC == n)
xT = np.where(corr, xT + 0.5, xT); xC = np.where(corr, xC + 0.5, xC)
nT = np.where(corr, n + 1.0, float(n)); nC = nT
theta_hat = -(np.log(xT / (nT - xT)) - np.log(xC / (nC - xC)))
s2_hat = 1 / xT + 1 / (nT - xT) + 1 / xC + 1 / (nC - xC)
# apply the mixture rule with per-trial estimated variance
post = np.array([posterior_prob(t, s, prior, dstar)
                 for t, s in zip(theta_hat, s2_hat)])
empirical = float(np.mean(post >= ETA))
print(f"binary  : analytic={analytic:.4f} empirical={empirical:.4f} "
      f"diff={empirical - analytic:+.4f}")

# ---------------- Survival endpoint ----------------
# theta = -log HR, truth HR = 0.65, d = 80 total events, complete follow-up
HR_true = 0.65
d_target = 80
d1_events = 300
se1sq = 4 / d1_events
vg = se1sq + tau**2
prior_s = MixPrior(0.5, 0.0, 10.0, th1, vg)
s2_analytic = 4 / d_target
b = rejection_boundary(s2_analytic, prior_s, dstar, ETA)
analytic_s = 1 - norm.cdf((b - (-np.log(HR_true))) / np.sqrt(s2_analytic))

# simulate exponential event times, complete follow-up, n = d/2 per arm
npa = d_target // 2
lamC = 1.0
lamT = lamC * HR_true
tT = rng.exponential(1 / lamT, (NSIM, npa))
tC = rng.exponential(1 / lamC, (NSIM, npa))
# with complete follow-up, D = n per arm; MLE log HR = log((DT/ST)/(DC/SC))
ST = tT.sum(axis=1); SC = tC.sum(axis=1)
theta_hat = -(np.log(npa / ST) - np.log(npa / SC))
s2_hat = np.full(NSIM, 1 / npa + 1 / npa)
post = np.array([posterior_prob(t, s, prior_s, dstar)
                 for t, s in zip(theta_hat, s2_hat)])
empirical_s = float(np.mean(post >= ETA))
print(f"survival: analytic={analytic_s:.4f} empirical={empirical_s:.4f} "
      f"diff={empirical_s - analytic_s:+.4f}")
