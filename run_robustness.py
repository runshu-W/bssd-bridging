"""Design-stage robustness of a FIXED design, effective sample sizes, and two
structural checks (added in the revision; Supplementary Section S3.8).

Outputs
  - Supp. Table S7 : operating characteristics of the fixed joint-budget
                     design (w* = 0.39, n = 167, boundary computed under the
                     protocol variance) when the true data-generating process
                     departs from the design assumptions: true sigma in
                     {0.8, 1, 1.25} x true delta2 in {delta*, 0.8 delta1, delta1};
                     rejection probability, posterior-mean bias, RMSE and 95%
                     credible-interval coverage; the no-borrowing design
                     (w = 0, n = 199) alongside. PPoS of the fixed design under
                     design priors with tau in {0.10, 0.25, 0.50}.
  - Supp. Table S8 : prior effective sample sizes (variance-ratio ESS) of the
                     informative component for the main scenario and the four
                     retrospective examples, and the information carried by the mixture
                     posterior beyond the local data at selected estimates,
                     next to the updated weight w_tilde.
  - Check 1        : the joint-budget sample size equals the frequentist size
                     at level alpha_max whenever the budget binds (Remark 2).
  - Check 2        : alpha(w, n) is increasing in w for n >= 10 in the main
                     scenario but NOT at very small n (reversal for n <= 8).
"""
import numpy as np
from scipy.stats import norm
from bssd_bridging import (MixPrior, find_n_power, rejection_boundary, ppos,
                           fixed_design_oc, posterior_summary, prior_ess,
                           posterior_ess_beyond_data, joint_budget, snap_zero)

# ---------------- main scenario (main-text Section 3.1) ----------------
sigma, delta1, n1 = 1.0, 0.5, 200
se1sq = 2 * sigma**2 / n1
tau = 0.25
v_g = se1sq + tau**2
delta_star = 0.5 * delta1
m_f, v_f = 0.0, 10.0 * sigma**2
ETA, POWER, AMAX = 0.95, 0.8, 0.075
s2_of_n = lambda n: 2 * sigma**2 / n
mk = lambda w: MixPrior(w, m_f, v_f, delta1, v_g)

w_star, n_star, _ = joint_budget(AMAX, delta1, POWER, s2_of_n, mk, delta_star,
                                 ETA, grid=201)
print(f"joint-budget design: w* = {w_star:.3f}, n = {n_star}")


def alpha_of(pr, n):
    s2 = s2_of_n(n)
    b = rejection_boundary(s2, pr, delta_star, ETA)
    return 1 - norm.cdf((b - delta_star) / np.sqrt(s2))


# ---------------- Table S7: fixed design, misspecified truth ----------------
print("\n=== Supp. Table S7: fixed design (w*, n*), boundary under sigma = 1 ===")
print("design            true sigma  true delta2  P(reject)   bias    RMSE   coverage")
for label, w, n in [(f"joint w*={w_star:.2f}, n={n_star}", w_star, n_star),
                    ("no borrowing w=0, n=199", 0.0, 199)]:
    pr = mk(w)
    for sig in (0.8, 1.0, 1.25):
        for d2 in (delta_star, 0.8 * delta1, delta1):
            oc = fixed_design_oc(n, s2_of_n(n), 2 * sig**2 / n, pr, delta_star,
                                 ETA, d2)
            print(f"{label:22s} {sig:6.2f} {d2:12.2f} {oc['reject']:10.3f} "
                  f"{snap_zero(oc['bias']):+8.3f} {oc['rmse']:7.3f} {oc['coverage']:9.3f}")
print("\nPPoS of the fixed joint design under design priors N(delta1, s1^2 + tau^2):")
for t in (0.10, 0.25, 0.50):
    pp = ppos(n_star, s2_of_n, mk(w_star), delta_star, ETA, delta1, se1sq + t**2)
    print(f"  design-prior tau = {t:.2f}: PPoS = {pp:.3f}")

# ---------------- Table S8: effective sample sizes ----------------
print("\n=== Supp. Table S8: prior ESS of the informative component ===")
cases = [
    ("main scenario (per arm)", v_g, 2 * sigma**2),
    ("olmesartan (per arm)", 2 * 15.0**2 / 48 + (0.25 * 16.5)**2, 2 * 15.0**2),
    ("sitagliptin (per arm)", 2 * 0.90**2 / 229 + (0.25 * 0.79)**2, 2 * 0.90**2),
    ("sorafenib (events, 2:1)",
     ((np.log(0.87) - np.log(0.55)) / (2 * 1.96))**2 + (0.25 * np.log(0.69))**2,
     4.5),
    ("lenvatinib (events, 2:1)",
     ((np.log(0.31) - np.log(0.14)) / (2 * 2.575829))**2 + (0.25 * np.log(0.21))**2,
     4.5),
]
for name, vg_c, unit in cases:
    print(f"  {name:26s} v_g = {vg_c:8.4f}  ESS = {prior_ess(vg_c, unit):6.1f}")

print("\nmixture posterior at the fixed joint design: w_tilde vs information beyond n")
pr = mk(w_star)
for dh in (0.5, 0.35, 0.25, 0.0):
    ps = posterior_summary(dh, s2_of_n(n_star), pr)
    ess = posterior_ess_beyond_data(dh, s2_of_n(n_star), pr, 2 * sigma**2, n_star)
    print(f"  delta_hat = {dh:5.2f}: w_tilde = {ps['w_tilde']:.3f}, "
          f"posterior mean = {ps['mean']:.3f}, 95% CrI = ({ps['lower']:.3f}, "
          f"{ps['upper']:.3f}), ESS beyond n = {snap_zero(ess):+6.1f} per arm "
          f"(informative component: {prior_ess(v_g, 2 * sigma**2):.1f})")

# ---------------- Check 1: Remark 2 (budget binding => frequentist size) ----------------
print("\n=== Check 1: joint size vs frequentist size at level alpha_max ===")


def n_freq(alpha, da, ds, sig):
    return 2 * (norm.ppf(1 - alpha) + norm.ppf(POWER))**2 * sig**2 / (da - ds)**2


print(f"  main scenario: n_freq(0.075) = {n_freq(AMAX, delta1, delta_star, sigma):.1f}"
      f" -> ceil {int(np.ceil(n_freq(AMAX, delta1, delta_star, sigma)))}; joint n = {n_star}")
for t in (0.10, 0.15, 0.25, 0.35, 0.50):
    vgt = se1sq + t**2
    mkt = lambda w, v=vgt: MixPrior(w, m_f, v_f, delta1, v)
    ws, nw, _ = joint_budget(AMAX, delta1, POWER, s2_of_n, mkt, delta_star, ETA,
                             grid=201)
    a = alpha_of(mkt(ws), nw)
    print(f"  tau = {t:.2f}: w* = {ws:.3f}, n = {nw}, alpha = {a:.4f} "
          f"({'budget binds' if abs(a - AMAX) < 5e-4 else 'budget slack: n set by power at w = 1'})")
for name, d1, sig, n1c, s2unit, da in [
        ("olmesartan", 16.5, 15.0, 48, None, 0.8 * 16.5),
        ("sitagliptin", 0.79, 0.90, 229, None, 0.8 * 0.79)]:
    print(f"  {name}: n_freq(0.075) at delta_a = 0.8 delta1 = "
          f"{n_freq(AMAX, da, 0.5 * d1, sig):.1f}")
th1 = -np.log(0.69)
print(f"  sorafenib (2:1, s2 = 4.5/d): d_freq(0.075) = "
      f"{4.5 * (norm.ppf(1 - AMAX) + norm.ppf(POWER))**2 / (0.8 * th1 - 0.5 * th1)**2:.1f}")
th1 = -np.log(0.21)
print(f"  lenvatinib (2:1, s2 = 4.5/d): d_freq(0.075) = "
      f"{4.5 * (norm.ppf(1 - AMAX) + norm.ppf(POWER))**2 / (0.8 * th1 - 0.5 * th1)**2:.1f}")

# ---------------- Check 2: monotonicity of alpha(w, n) in w ----------------
print("\n=== Check 2: is alpha(w, n) increasing in w at fixed n? (main scenario) ===")
ws = np.linspace(0, 1, 101)
for n in (2, 4, 6, 8, 9, 10, 12, 20, 50, 165, 199, 1000):
    a = np.array([alpha_of(mk(w), n) for w in ws])
    viol = int(np.sum(np.diff(a) < -1e-10))
    print(f"  n = {n:5d}: alpha(0) = {a[0]:.4f}, alpha(1) = {a[-1]:.4f}, "
          f"max = {a.max():.4f} at w = {ws[a.argmax()]:.2f}, "
          f"decreasing steps = {viol:3d}")
