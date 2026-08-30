"""Regenerate Table 1 & 2: sample sizes and operating characteristics,
continuous endpoint. All settings reported explicitly.

Informative component variance = SE^2(foreign) + tau^2, where tau is the
anticipated between-region SD (robust-MAP-style heterogeneity discount).
"""
import numpy as np
from scipy.stats import norm as _n
from bssd_bridging import MixPrior, find_n, type1_power, ppos, check_monotone, posterior_prob

# ---------------- design settings (reported in the paper) ----------------
sigma = 1.0
delta1 = 0.5            # foreign (NTE) effect estimate
n1 = 200                # foreign per-arm sample size
se1sq = 2 * sigma**2 / n1     # 0.01
tau = 0.25              # between-region heterogeneity SD
v_g = se1sq + tau**2    # informative component variance
pi_frac = 0.5
delta_star = pi_frac * delta1   # consistency margin = 0.25
m_f = 0.0               # weakly-informative centre (no local advantage)
v_f = 10.0 * sigma**2
s2_of_n = lambda n: 2 * sigma**2 / n

design_values = [0.35, 0.50, 0.65]
etas = [0.85, 0.90, 0.95]
ws = [0.0, 0.5, 1.0]

for w in ws:
    pr = MixPrior(w, m_f, v_f, delta1, v_g)
    assert check_monotone(pr, s2_of_n(50), delta_star), f"non-monotone w={w}"

print(f"settings: sigma={sigma} delta1={delta1} n1={n1} se1sq={se1sq:.4f} "
      f"tau={tau} v_g={v_g:.4f} pi={pi_frac} delta*={delta_star} m_f={m_f} v_f={v_f}")
# prior prob of exceeding margin, per component / mixture
pg = 1 - _n.cdf((delta_star - delta1) / np.sqrt(v_g))
pf = 1 - _n.cdf((delta_star - m_f) / np.sqrt(v_f))
print(f"prior P(delta2>delta*): informative={pg:.3f} vague={pf:.3f} "
      f"mix(w=.5)={0.5*pg+0.5*pf:.3f}")
print()

print("=== Table 1: n and alpha by w ===")
print("dv    eta  | n(0)  n(.5)  n(1) | a(0)   a(.5)  a(1)  | pow@d1: 0 .5 1 | PPoS: 0 .5 1")
for dv in design_values:
    for eta in etas:
        ns, als, pws, pps = [], [], [], []
        for w in ws:
            pr = MixPrior(w, m_f, v_f, delta1, v_g)
            n = find_n(dv, s2_of_n, pr, delta_star, eta)
            oc = type1_power(n, s2_of_n, pr, delta_star, eta,
                             {"alpha": delta_star, "pow_d1": delta1})
            pp = ppos(n, s2_of_n, pr, delta_star, eta, delta1, v_g)  # heterogeneity-aware design prior
            ns.append(n); als.append(oc["alpha"]); pws.append(oc["pow_d1"]); pps.append(pp)
        print(f"{dv:.2f} {eta:.2f} | {ns[0]:5d} {ns[1]:5d} {ns[2]:5d} | "
              f"{als[0]:.3f} {als[1]:.3f} {als[2]:.3f} | "
              f"{pws[0]:.2f} {pws[1]:.2f} {pws[2]:.2f} | "
              f"{pps[0]:.2f} {pps[1]:.2f} {pps[2]:.2f}")

print()
print("=== Table 2 detail: dv=0.50, eta=0.95, w grid ===")
print("w     n   boundary  alpha  pow@d1  PPoS")
for w in [0.0, 0.25, 0.5, 0.75, 1.0]:
    pr = MixPrior(w, m_f, v_f, delta1, v_g)
    n = find_n(0.50, s2_of_n, pr, delta_star, 0.95)
    oc = type1_power(n, s2_of_n, pr, delta_star, 0.95,
                     {"alpha": delta_star, "pow_d1": delta1})
    pp = ppos(n, s2_of_n, pr, delta_star, 0.95, delta1, v_g)
    print(f"{w:.2f} {n:5d}  {oc['boundary']:.4f}  {oc['alpha']:.3f}  "
          f"{oc['pow_d1']:.3f}  {pp:.3f}")

print()
print("=== w chosen from an alpha-inflation budget (dv=0.50, eta=0.95) ===")
print("for fixed n of the w=0 design, largest w with alpha <= alpha_max")
pr0 = MixPrior(0.0, m_f, v_f, delta1, v_g)
n0 = find_n(0.50, s2_of_n, pr0, delta_star, 0.95)
for amax in [0.075, 0.10, 0.15]:
    wlo, whi = 0.0, 1.0
    for _ in range(60):
        wm = 0.5 * (wlo + whi)
        pr = MixPrior(wm, m_f, v_f, delta1, v_g)
        oc = type1_power(n0, s2_of_n, pr, delta_star, 0.95, {"alpha": delta_star})
        if oc["alpha"] <= amax:
            wlo = wm
        else:
            whi = wm
    pr = MixPrior(wlo, m_f, v_f, delta1, v_g)
    nw = find_n(0.50, s2_of_n, pr, delta_star, 0.95)
    print(f"alpha_max={amax}: w*={wlo:.2f} -> n={nw} (vs n0={n0})")
