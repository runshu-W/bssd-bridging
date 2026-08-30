"""Reproduce the main-text tables and the supplementary numerical tables.

Outputs:
  - main-text Table 2 : power-calibrated designs (recommended) + joint
                        alpha-budget solutions  w* = sup{w: alpha(w, n_pow(w)) <= a_max}
  - Supp.  Table S2   : conditional-criterion (exploratory) grid
  - Supp.  Table S3   : full power/PPoS grid for the conditional criterion
  - Supp.  Table S4   : tau sensitivity (conditional and power-calibrated/joint)
  - Supp.  Table S5   : conditional-criterion detail at dv=0.50, eta=0.95
Also verifies monotonicity of the posterior probability in delta_hat across
all weights used and a range of sample sizes.
"""
import numpy as np
from scipy.stats import norm
from bssd_bridging import (MixPrior, find_n, find_n_power, type1_power, ppos,
                           rejection_boundary, check_monotone,
                           joint_budget as jb_core)

# ---------------- design settings (main-text Section 3.1) ----------------
sigma = 1.0
delta1 = 0.5
n1 = 200
se1sq = 2 * sigma**2 / n1          # 0.01
tau = 0.25
v_g = se1sq + tau**2               # 0.0725
pi_frac = 0.5
delta_star = pi_frac * delta1      # 0.25
m_f, v_f = 0.0, 10.0 * sigma**2
s2_of_n = lambda n: 2 * sigma**2 / n
ETA_GRID = [0.85, 0.90, 0.95]
DV_GRID = [0.35, 0.50, 0.65]
W_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]
mk = lambda w: MixPrior(w, m_f, v_f, delta1, v_g)

# ---------------- monotonicity verification (posterior prob in delta_hat) ---
for w in W_GRID:
    for n in (5, 20, 50, 200, 1000):
        assert check_monotone(mk(w), s2_of_n(n), delta_star), (w, n)
print("monotonicity in delta_hat verified for all weights x n in {5,20,50,200,1000}")

def alpha_of(pr, n, s2f=s2_of_n, ds=delta_star, eta=0.95):
    s2 = s2f(n)
    b = rejection_boundary(s2, pr, ds, eta)
    return 1 - norm.cdf((b - ds) / np.sqrt(s2))

def joint_budget(amax, da=delta1, s2f=s2_of_n, mkp=mk, ds=delta_star,
                 eta=0.95, pw=0.8, grid=201, verbose=False):
    """Thin wrapper around the core-module joint_budget (single production
    implementation shared by tables, figures, and tests)."""
    ws, nw, trans = jb_core(amax, da, pw, s2f, mkp, ds, eta, grid=grid)
    if trans > 1:
        print(f"  [joint_budget] WARNING: {trans} feasibility transitions "
              f"over the w-grid (composite map non-monotone here)")
    elif verbose:
        print(f"  [joint_budget] feasibility transitions on grid: {trans}")
    return ws, nw

# ---------------- main-text Table 2 ----------------
print("\n=== main-text Table 2: power-calibrated designs (80% power at delta1) ===")
for w in W_GRID:
    n = find_n_power(delta1, 0.8, s2_of_n, mk(w), delta_star, 0.95)
    a = alpha_of(mk(w), n)
    pp = ppos(n, s2_of_n, mk(w), delta_star, 0.95, delta1, v_g)
    print(f"w={w:4}: n_pow={n:4d}  alpha={a:.3f}  PPoS={pp:.3f}")
for amax in (0.075, 0.10):
    ws, nw = joint_budget(amax, verbose=True)
    print(f"joint budget alpha_max={amax}: w*={ws:.3f}  n={nw}  "
          f"alpha={alpha_of(mk(ws), nw):.3f}")

# grid-stability check for the dense-grid approximation (main scenario):
# the located w* must agree across grid resolutions
print("\ngrid stability of w* (alpha_max=0.075):")
for g in (101, 201, 401):
    ws, nw = joint_budget(0.075, grid=g)
    print(f"  grid={g:4d}: w*={ws:.4f}  n={nw}")

# ---------------- Supp. Table S2 (conditional, exploratory) ----------------
print("\n=== Supp. Table S2: conditional criterion (exploratory) ===")
for dv in DV_GRID:
    for eta in ETA_GRID:
        row_n, row_a = [], []
        for w in (0.0, 0.5, 1.0):
            n = find_n(dv, s2_of_n, mk(w), delta_star, eta)
            row_n.append(n)
            row_a.append(round(float(alpha_of(mk(w), n, eta=eta)), 3))
        print(f"dv={dv:.2f} eta={eta:.2f} | n: {row_n} | alpha: {row_a}")

# ---------------- Supp. Table S3 (full grid) ----------------
print("\n=== Supp. Table S3: power at delta1 and PPoS (conditional grid) ===")
for dv in DV_GRID:
    for eta in ETA_GRID:
        pws, pps = [], []
        for w in (0.0, 0.5, 1.0):
            n = find_n(dv, s2_of_n, mk(w), delta_star, eta)
            oc = type1_power(n, s2_of_n, mk(w), delta_star, eta,
                             {"pow_d1": delta1})
            pws.append(round(float(oc["pow_d1"]), 2))
            pps.append(round(ppos(n, s2_of_n, mk(w), delta_star, eta,
                                  delta1, v_g), 2))
        print(f"dv={dv:.2f} eta={eta:.2f} | power@d1: {pws} | PPoS: {pps}")

# ---------------- Supp. Table S5 (conditional detail) ----------------
print("\n=== Supp. Table S5: conditional detail (dv=0.50, eta=0.95) ===")
for w in W_GRID:
    n = find_n(0.50, s2_of_n, mk(w), delta_star, 0.95)
    oc = type1_power(n, s2_of_n, mk(w), delta_star, 0.95,
                     {"alpha": delta_star, "pow_d1": delta1})
    pp = ppos(n, s2_of_n, mk(w), delta_star, 0.95, delta1, v_g)
    print(f"w={w:4}: n={n:3d}  boundary={oc['boundary']:.4f}  "
          f"alpha={oc['alpha']:.3f}  pow@d1={oc['pow_d1']:.3f}  PPoS={pp:.3f}")

# ---------------- Supp. Table S4 (tau sensitivity) ----------------
print("\n=== Supp. Table S4: tau sensitivity ===")
print("tau   | conditional (dv=.5,eta=.95,w=.5): n, alpha | "
      "power-calibrated w=.5: n, alpha | joint (amax=.075): w*, n")
for t in (0.10, 0.15, 0.25, 0.35, 0.50):
    vgt = se1sq + t**2
    mkt = lambda w, v=vgt: MixPrior(w, m_f, v_f, delta1, v)
    nc = find_n(0.5, s2_of_n, mkt(0.5), delta_star, 0.95)
    ac = alpha_of(mkt(0.5), nc)
    npw = find_n_power(delta1, 0.8, s2_of_n, mkt(0.5), delta_star, 0.95)
    apw = alpha_of(mkt(0.5), npw)
    ws, nw = joint_budget(0.075, mkp=mkt)
    print(f"{t:.2f} | {nc:3d}, {ac:.3f} | {npw:4d}, {apw:.3f} | "
          f"{ws:.3f}, {nw}")

# ---------------- Supp. Sec. S3: sensitivity to the foreign estimate ----------
print("\n=== sensitivity to the foreign estimate (95% CI lower bound) ===")
for d1x, tag in [(delta1, "point estimate"),
                 (delta1 - 1.96 * np.sqrt(se1sq), "95% CI lower bound")]:
    dsx = pi_frac * d1x
    mkx = lambda w, c=d1x: MixPrior(w, m_f, v_f, c, se1sq + tau**2)
    npw = find_n_power(d1x, 0.8, s2_of_n, mkx(0.5), dsx, 0.95)
    ws, nw, _ = jb_core(0.075, d1x, 0.8, s2_of_n, mkx, dsx, 0.95, grid=101)
    print(f"delta1={d1x:.3f} ({tag}): margin={dsx:.3f}  "
          f"n_pow(w=0.5)={npw}  joint w*={ws:.3f}, n={nw}")
