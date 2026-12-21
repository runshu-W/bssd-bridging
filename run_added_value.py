"""Main-text Table 3: what the budgeted mixture adds at a common sample size.

For the main scenario (tau = 0.25) and a sharper foreign prior (tau = 0.10),
compares four analyses at the common per-arm size n = 167 of the joint
alpha-budget design: no borrowing (w = 0), the budgeted mixture (w* at
alpha_max = 0.075), an unbudgeted mixture (w = 0.5) and full borrowing
(w = 1). Reports, for each analysis, the margin error and power of the
decision rule, and the bias, RMSE and 95% credible-interval coverage of the
posterior mean under conflict (delta2 = 0) and consistency (delta2 = delta1),
together with the information the posterior carries beyond the local data
(posterior_ess_beyond_data, averaged over the sampling distribution of the
local estimate). All quantities are analytic (Gauss--Hermite quadrature).

Run from the repository root:  python run_added_value.py
"""
import numpy as np
from scipy.special import ndtr
from bssd_bridging import (MixPrior, rejection_boundary, fixed_design_oc,
                           posterior_summary, posterior_ess_beyond_data,
                           joint_budget, snap_zero)

SIGMA, DELTA1, N1 = 1.0, 0.5, 200
SE1SQ = 2 * SIGMA**2 / N1
VF, PI, ETA, ALPHA_MAX, POWER = 10.0, 0.5, 0.95, 0.075, 0.8
DSTAR = PI * DELTA1
N = 167
S2 = 2 * SIGMA**2 / N
UNIT = 2 * SIGMA**2

x, wts = np.polynomial.hermite_e.hermegauss(120)
wts = wts / np.sqrt(2.0 * np.pi)


def expected(fn, delta_true):
    dh = delta_true + np.sqrt(S2) * x
    return float(np.sum(wts * np.array([fn(d) for d in dh])))


print(f"common n = {N} per arm, s2 = {S2:.5f}, eta = {ETA}\n")
for tau in (0.25, 0.10):
    vg = SE1SQ + tau**2
    make_prior = lambda w, vg=vg: MixPrior(w, 0.0, VF, DELTA1, vg)
    w_star, n_star, _ = joint_budget(ALPHA_MAX, DELTA1, POWER,
                                     lambda n: 2 * SIGMA**2 / n, make_prior,
                                     DSTAR, ETA)
    print(f"tau = {tau}: v_g = {vg:.4f}, informative ESS = {UNIT / vg:.1f} "
          f"per arm, joint budget w* = {w_star:.3f} (n = {n_star})")
    header = ("analysis", "alpha", "power", "bias|0", "RMSE|0", "cov|0",
              "RMSE|d1", "cov|d1", "ESS>n|d1")
    print("  " + "  ".join(f"{h:>9s}" for h in header))
    for label, w in (("w=0", 0.0), (f"w*={w_star:.3f}", w_star),
                     ("w=0.5", 0.5), ("w=1", 1.0)):
        pr = make_prior(w)
        b = rejection_boundary(S2, pr, DSTAR, ETA)
        alpha = 1 - ndtr((b - DSTAR) / np.sqrt(S2))
        power = 1 - ndtr((b - DELTA1) / np.sqrt(S2))
        oc0 = fixed_design_oc(N, S2, S2, pr, DSTAR, ETA, 0.0)
        oc1 = fixed_design_oc(N, S2, S2, pr, DSTAR, ETA, DELTA1)
        ess1 = expected(lambda d: posterior_ess_beyond_data(d, S2, pr, UNIT, N),
                        DELTA1)
        row = (label, f"{alpha:.3f}", f"{power:.2f}", f"{snap_zero(oc0['bias']):+.3f}",
               f"{oc0['rmse']:.3f}", f"{oc0['coverage']:.2f}",
               f"{oc1['rmse']:.3f}", f"{oc1['coverage']:.2f}", f"{snap_zero(ess1):+.0f}")
        print("  " + "  ".join(f"{c:>9s}" for c in row))
    print()
