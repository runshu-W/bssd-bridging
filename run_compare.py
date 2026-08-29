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

# --- retrospective posterior check for the case studies (quoted in Sec 4) ---
from bssd_bridging import posterior_prob as _pp
for nm, sg, d1c, n1c, mfc, nact, dobs in [
        ("olmesartan", 15.0, 16.9, 150, 6.0, 119, 17.6),
        ("sitagliptin", 0.90, 0.79, 229, 0.0, 76, 1.05)]:
    vgc = 2 * sg**2 / n1c + (0.25 * d1c)**2
    prc = MixPrior(0.5, mfc, 10 * sg**2, d1c, vgc)
    val = _pp(dobs, 2 * sg**2 / nact, prc, 0.5 * d1c)
    print(f"retrospective {nm}: Pr(delta2>delta*|observed) = {float(val):.6f}")
