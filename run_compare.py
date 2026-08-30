"""New Table 4: comparison with established bridging SSD approaches.
Same scenario as Table 2/3 of the main text: sigma=1, delta1=0.5 (n1=200/arm),
tau=0.25, pi=0.5 -> delta*=0.25, weakly informative (0, 10).
For every method we report per-arm n, P(success | delta2 = delta1)  (power under
consistency) and P(success | delta2 = pi*delta1)  (error at the margin)."""
import numpy as np
from scipy.stats import norm
from bssd_bridging import MixPrior, find_n, rejection_boundary, type1_power

sigma = 1.0; delta1 = 0.5; n1 = 200
se1sq = 2 * sigma**2 / n1
tau = 0.25
v_g = se1sq + tau**2
pi_frac = 0.5
dstar = pi_frac * delta1
m_f, v_f = 0.0, 10.0
s2 = lambda n: 2 * sigma**2 / n
ETA = 0.95

def probs(n, boundary):
    s = np.sqrt(s2(n))
    at_d1 = 1 - norm.cdf((boundary - delta1) / s)
    at_margin = 1 - norm.cdf((boundary - dstar) / s)
    return at_d1, at_margin

rows = []

# 1. Local significance: one-sided alpha=0.025 test of delta2 <= 0, 80% power at delta1
a, pw = 0.025, 0.8
n_ls = int(np.ceil(2 * (norm.ppf(1 - a) + norm.ppf(pw))**2 * sigma**2 / delta1**2))
b_ls = norm.ppf(1 - a) * np.sqrt(s2(n_ls))
rows.append(("Local significance (alpha=0.025, 80% power at delta1)", n_ls, *probs(n_ls, b_ls)))

# 2. Fixed-margin consistency test: one-sided alpha=0.05 of delta2 <= pi*delta1, 80% power at delta1
a = 0.05
n_ct = int(np.ceil(2 * (norm.ppf(1 - a) + norm.ppf(pw))**2 * sigma**2 / (delta1 - dstar)**2))
b_ct = dstar + norm.ppf(1 - a) * np.sqrt(s2(n_ct))
rows.append(("Consistency test (alpha=0.05, 80% power at delta1)", n_ct, *probs(n_ct, b_ct)))

# 3. MHLW Method I: require P(observed delta2hat >= pi*delta1 | delta2=delta1) >= 0.8
n_m1 = int(np.ceil(2 * sigma**2 * norm.ppf(pw)**2 / (delta1 - dstar)**2))
b_m1 = dstar
rows.append(("MHLW Method I (P(dhat >= pi*delta1) >= 0.8 at delta1)", n_m1, *probs(n_m1, b_m1)))

# 4-5. Proposed, design-value criterion (dv = delta1), w = 0 and w = 0.5
for w in (0.0, 0.5):
    pr = MixPrior(w, m_f, v_f, delta1, v_g)
    n = find_n(delta1, s2, pr, dstar, ETA)
    b = rejection_boundary(s2(n), pr, dstar, ETA)
    rows.append((f"Proposed, design-value criterion (w={w:g}, eta=0.95, dv=delta1)", n, *probs(n, b)))

# 6. Proposed, power-calibrated: smallest n with P(success | delta2=delta1) >= 0.8, w=0.5
pr = MixPrior(0.5, m_f, v_f, delta1, v_g)
def power_at_d1(n):
    b = rejection_boundary(s2(n), pr, dstar, ETA)
    return 1 - norm.cdf((b - delta1) / np.sqrt(s2(n)))
lo, hi = 2, 100000
while hi - lo > 1:
    mid = (lo + hi) // 2
    if power_at_d1(mid) >= pw: hi = mid
    else: lo = mid
n_pc = hi
b_pc = rejection_boundary(s2(n_pc), pr, dstar, ETA)
rows.append(("Proposed, power-calibrated (w=0.5, eta=0.95, 80% power at delta1)", n_pc, *probs(n_pc, b_pc)))

# also power-calibrated w=0 (sanity: should equal consistency test)
pr0 = MixPrior(0.0, m_f, v_f, delta1, v_g)
def power0(n):
    b = rejection_boundary(s2(n), pr0, dstar, ETA)
    return 1 - norm.cdf((b - delta1) / np.sqrt(s2(n)))
lo, hi = 2, 100000
while hi - lo > 1:
    mid = (lo + hi) // 2
    if power0(mid) >= pw: hi = mid
    else: lo = mid
print(f"[check] power-calibrated w=0: n={hi} (consistency test gives {n_ct})")

print(f"{'method':64s} {'n':>5s} {'P@d1':>6s} {'P@margin':>8s}")
for name, n, p1, pm in rows:
    print(f"{name:64s} {n:5d} {p1:6.3f} {pm:8.3f}")

# --- alpha-matched frequentist benchmark (Issue: gains = error reallocation) ---
pr05 = MixPrior(0.5, m_f, v_f, delta1, v_g)
from bssd_bridging import find_n_power
n_pc = find_n_power(delta1, 0.8, s2, pr05, dstar, ETA)
b_pc = rejection_boundary(s2(n_pc), pr05, dstar, ETA)
a_pc = 1 - norm.cdf((b_pc - dstar) / np.sqrt(s2(n_pc)))
n_match = int(np.ceil(2 * (norm.ppf(1 - a_pc) + norm.ppf(0.8))**2 * sigma**2
                      / (delta1 - dstar)**2))
print(f"\nalpha-matched frequentist benchmark: mixture power-calibrated "
      f"n={n_pc} (alpha={a_pc:.3f}); frequentist test at that alpha: n={n_match}")

print("\npower-calibrated grid (80% power at delta1, eta=0.95):")
for w in [0, 0.25, 0.5, 0.75, 1]:
    prw = MixPrior(w, m_f, v_f, delta1, v_g)
    nw = find_n_power(delta1, 0.8, s2, prw, dstar, ETA)
    bw = rejection_boundary(s2(nw), prw, dstar, ETA)
    aw = 1 - norm.cdf((bw - dstar) / np.sqrt(s2(nw)))
    print(f"  w={w}: n={nw}, alpha={aw:.3f}")

# --- retrospective posterior checks (Sec 4); sitagliptin SE from Nonaka CI ---
from bssd_bridging import posterior_prob as _pp
sg, d1c, n1c = 0.90, 0.79, 229
vgc = 2 * sg**2 / n1c + (0.25 * d1c)**2
se_obs = (1.27 - 0.84) / (2 * 1.96)
for w in [0.5, 0.0]:
    prc = MixPrior(w, 0.0, 10 * sg**2, d1c, vgc)
    val = _pp(1.05, se_obs**2, prc, 0.5 * d1c)
    print(f"retrospective sitagliptin (w={w}): {float(val):.6f}")

# sorafenib retrospective (Sec 4.3): observed Asia-Pacific HR 0.68 (0.50-0.93).
# The paper's HEADLINE analysis uses the budget-honouring weight w* = 0.136
# (posterior 0.942 < eta: evidence strengthened, decision unchanged);
# w = 0.5 EXCEEDS this case's alpha-budget and is shown for reference only.
th1 = -np.log(0.69)
se1s = (np.log(0.87) - np.log(0.55)) / (2 * 1.96)
vgs = se1s**2 + (0.25 * th1)**2
th2_obs = -np.log(0.68)
se2_obs = (np.log(0.93) - np.log(0.50)) / (2 * 1.96)
for w, tag in [(0.0, "standalone"), (0.136, "budget weight w*"),
               (0.079, "budget re-imposed at the actual 180-event level"),
               (0.5, "unconstrained, exceeds budget -- reference only")]:
    prs = MixPrior(w, 0.0, 10.0, th1, vgs)
    val = _pp(th2_obs, se2_obs**2, prs, 0.5 * th1)
    print(f"retrospective sorafenib (w={w}, {tag}): {float(val):.6f}")
