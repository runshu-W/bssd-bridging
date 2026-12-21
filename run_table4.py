"""Main-text Table 4: comparison with established bridging approaches.

Scenario: delta1 = 0.5, sigma = 1, n1 = 200 per arm, pi = 0.5 (margin 0.25).
Every design has 80% power at delta2 = delta1. For each design the script
prints the per-arm sample size, the probability of declaring consistency at
the margin, and the root mean squared error (RMSE) of the estimate of delta2
when the regions agree (delta2 = delta1) and when they conflict (delta2 = 0).

Every rule declares consistency when the local estimate exceeds a threshold c:
  retention rule            c = rho * delta1         (rho = retention fraction)
  local significance test   c = z_{1-alpha_L} * s2(n)
  frequentist benchmark     c = margin + z_{1-alpha} * s2(n)
  budgeted design           c = b(n), the boundary of the mixture rule
with s2(n) = sqrt(2 sigma^2 / n). The probability of declaring consistency at
a true effect d is 1 - Phi((c - d) / s2(n)).

Rows, ordered by the probability of declaring consistency at the margin:
  * the retention rule (rho = pi = 0.5) and the local significance test
    (alpha_L = 0.025);
  * for each error budget, the budgeted design and the frequentist
    benchmark at the matched level;
  * the frequentist benchmark at the 0.05 level.
The frequentist benchmark is the one-sided level-alpha test of the margin
(main-text Section 2.1).
Budgets: 0.10 under the sharper foreign prior of Table 3 (tau = 0.10) and
0.075 under the main-scenario prior (tau = 0.25). Under tau = 0.25 the budget
0.10 does not bind (w* = 1, n = 161, Table 2).

RMSE. The local estimate is N(delta2, s2(n)^2). Without borrowing the reported
estimate is the local estimate itself, which is unbiased, so its RMSE is
s2(n) at every delta2. For the budgeted design the reported estimate is the
posterior mean (1 - w~) m_f + w~ m_g, a nonlinear function of the local
estimate; fixed_design_oc integrates its squared error over the sampling
distribution by Gauss-Hermite quadrature (120 nodes).

Run from the repository root:  python run_table4.py
Add --check to confirm the four RMSE values of the budgeted designs by
simulating the local estimate (4 million draws each, fixed seed).
"""
import sys

import numpy as np
from scipy.stats import norm
from bssd_bridging import (MixPrior, rejection_boundary, fixed_design_oc, joint_budget,
                           posterior_summary, snap_zero)

SIGMA, DELTA1, N1 = 1.0, 0.5, 200
SE1SQ = 2 * SIGMA**2 / N1
VF, PI, ETA, POWER = 10.0, 0.5, 0.95, 0.8
DSTAR = PI * DELTA1
s2_of_n = lambda n: 2 * SIGMA**2 / n
se = lambda n: np.sqrt(s2_of_n(n))


def n_freq(alpha, margin=DSTAR):
    """Per-arm sample size of a one-sided level-alpha test with the target power at delta1."""
    return 2 * (norm.ppf(1 - alpha) + norm.ppf(POWER))**2 * SIGMA**2 / (DELTA1 - margin)**2


def prob(c, n, d):
    """Probability that the local estimate exceeds the threshold c when the true effect is d."""
    return 1 - norm.cdf((c - d) / se(n))


def simulated_rmse(n, pr, truth, rng, draws=4_000_000):
    """RMSE of the posterior mean by simulation: draw the local estimate from
    N(truth, s2(n)^2), compute the posterior mean of each draw (Eqs 6-8), and
    take the root of the mean squared distance from the truth."""
    s2 = s2_of_n(n)
    x = rng.normal(truth, np.sqrt(s2), draws)
    V_f, V_g = 1 / (1 / s2 + 1 / pr.v_f), 1 / (1 / s2 + 1 / pr.v_g)
    m_f, m_g = V_f * (x / s2 + pr.m_f / pr.v_f), V_g * (x / s2 + pr.m_g / pr.v_g)
    l_g = norm.pdf(x, pr.m_g, np.sqrt(pr.v_g + s2))
    l_f = norm.pdf(x, pr.m_f, np.sqrt(pr.v_f + s2))
    w_t = pr.w * l_g / (pr.w * l_g + (1 - pr.w) * l_f)
    mean = (1 - w_t) * m_f + w_t * m_g
    assert abs(posterior_summary(float(x[0]), s2, pr)["mean"] - mean[0]) < 1e-10
    return float(np.sqrt(np.mean((mean - truth)**2)))


CHECK = "--check" in sys.argv
rng = np.random.default_rng(20261209)
rows = []   # (block, label, n, probability at the margin, RMSE agree, RMSE conflict)

# --- established rules as used -------------------------------------------------
n_ret = int(np.ceil(2 * (norm.ppf(POWER) * SIGMA / (DELTA1 - DSTAR))**2))
rows.append((0, "retention rule (adapted from MHLW Method 1)", n_ret,
             prob(PI * DELTA1, n_ret, DSTAR), se(n_ret), se(n_ret)))
n_ls = int(np.ceil(n_freq(0.025, margin=0.0)))
rows.append((0, "local significance test, alpha = 0.025", n_ls,
             prob(norm.ppf(0.975) * se(n_ls), n_ls, DSTAR), se(n_ls), se(n_ls)))

# --- one block per error budget -------------------------------------------------
for blk, (tau, amax) in enumerate(((0.10, 0.10), (0.25, 0.075)), start=1):
    vg = SE1SQ + tau**2
    mk = lambda w, vg=vg: MixPrior(w, 0.0, VF, DELTA1, vg)
    w_star, n_star, switches = joint_budget(amax, DELTA1, POWER, s2_of_n, mk, DSTAR, ETA)
    pr, s2 = mk(w_star), s2_of_n(n_star)
    b = rejection_boundary(s2, pr, DSTAR, ETA)
    agree = fixed_design_oc(n_star, s2, s2, pr, DSTAR, ETA, DELTA1)
    conflict = fixed_design_oc(n_star, s2, s2, pr, DSTAR, ETA, 0.0)
    rows.append((blk, f"BUDGETED, alpha_max = {amax} (tau = {tau}, w* = {w_star:.3f})",
                 n_star, prob(b, n_star, DSTAR), agree["rmse"], conflict["rmse"]))
    print(f"budgeted, tau = {tau}, alpha_max = {amax}: w* = {w_star:.4f}, n = {n_star}, "
          f"boundary = {b:.4f}, power = {prob(b, n_star, DELTA1):.4f}, switches = {switches}")
    for name, oc in (("agree", agree), ("conflict", conflict)):
        sd = np.sqrt(oc["rmse"]**2 - oc["bias"]**2)
        line = (f"  {name:8s}: bias {snap_zero(oc['bias']):+.4f}, SD {sd:.4f}, RMSE {oc['rmse']:.4f}, "
                f"coverage {oc['coverage']:.3f}")
        if CHECK:
            sim = simulated_rmse(n_star, pr, DELTA1 if name == "agree" else 0.0, rng)
            line += f"; simulated RMSE {sim:.4f}"
            assert abs(sim - oc["rmse"]) < 5e-4
        print(line)

    # frequentist benchmark at the matched level: same n and same threshold
    n_m = int(np.ceil(n_freq(amax)))
    c = DSTAR + norm.ppf(1 - amax) * se(n_m)
    assert prob(c, n_m, DELTA1) >= POWER > prob(DSTAR + norm.ppf(1 - amax) * se(n_m - 1), n_m - 1, DELTA1)
    rows.append((blk, f"frequentist benchmark, matched level alpha = {amax}", n_m,
                 prob(c, n_m, DSTAR), se(n_m), se(n_m)))
    print(f"  matched frequentist benchmark: n = {n_freq(amax):.1f} -> {n_m}, threshold c = {c:.4f}, "
          f"power = {prob(c, n_m, DELTA1):.4f}")

# --- frequentist benchmark at the 0.05 level -------------------------------------
n_fm = int(np.ceil(n_freq(0.05)))
rows.append((3, "frequentist benchmark, alpha = 0.05", n_fm,
             prob(DSTAR + norm.ppf(0.95) * se(n_fm), n_fm, DSTAR), se(n_fm), se(n_fm)))

print("\nTable 4")
print(f"{'design':66s} {'n/arm':>5s} {'at d*':>6s} {'RMSE agree':>10s} {'RMSE conflict':>13s}")
for blk, name, n, a, r1, r0 in rows:
    print(f"{name:66s} {n:5d} {a:6.3f} {r1:10.3f} {r0:13.3f}")
