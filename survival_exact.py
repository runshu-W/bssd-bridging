"""Exact conjugate gamma-mixture model for single-arm survival bridging
(Supplementary Section S2 of the paper) -- reference implementation.

Model:
    Foreign-region CONTROL survival S_0(t) (Weibull, treated as fixed at the
    design stage).  Treated patients satisfy S_trt(t) = S_0(t)^lambda, so
    lambda multiplies the control hazard and SMALLER lambda means benefit.
    With u_j = -log S_0(t_j), the u_j are Exponential(lambda) and the
    likelihood is  L(lambda) = lambda^D exp(-lambda U)  with D events and
    total transformed exposure U.

Prior:  p(lambda) = w Ga(a_g, b_g) + (1-w) Ga(a_f, b_f), fitted by matching
    log-scale moments:  E[log lambda] = psi(a) - log b,
                        Var[log lambda] = psi'(a)  (trigamma), so
        a = trigamma^{-1}(target log-variance),  b = exp(psi(a)) / centre.
    Informative component: centre = foreign hazard ratio lambda_1, log-scale
    variance = s1^2 + tau^2 (heterogeneity discount, as in the main text).
    Weakly informative component: centre = 1 (no improvement over the foreign
    control), large log-scale variance v_f.

Decision:  success iff  P(lambda < lambda_star | D, U) >= eta, with margin
    lambda_star = lambda_1^pi in (lambda_1, 1).

Design:  the anticipated exposure under a design value lambda_tilde is
    U(D) = D / lambda_tilde  (the exposure at which the MLE D/U equals the
    design value -- the exact analogue of setting delta_hat equal to the
    design value in the normal working model).  The search returns the
    smallest D meeting the criterion (bisection bound + full scan below +
    exhaustive fallback, exactly as in bssd_bridging).
"""

import numpy as np
from scipy.special import polygamma, digamma, gammaln
from scipy.stats import gamma as gamma_dist
from dataclasses import dataclass


def trigamma_inv(v, tol=1e-12, iters=200):
    """Solve psi'(a) = v for a > 0 (psi' is positive and strictly decreasing)."""
    if v <= 0:
        raise ValueError("target variance must be positive")
    lo, hi = 1e-8, 1.0
    while polygamma(1, hi) > v:
        hi *= 2.0
    while polygamma(1, lo) < v:
        lo /= 2.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if polygamma(1, mid) > v:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol * max(1.0, lo):
            break
    return 0.5 * (lo + hi)


def fit_gamma_log(centre, log_var):
    """Gamma(a, b) with E[log lambda] = log(centre), Var[log lambda] = log_var."""
    a = trigamma_inv(log_var)
    b = np.exp(digamma(a)) / centre
    return a, b


@dataclass
class GammaMixPrior:
    w: float     # initial weight on the informative component
    a_g: float   # informative shape
    b_g: float   # informative rate
    a_f: float   # weakly informative shape
    b_f: float   # weakly informative rate


def make_prior(w, lambda1, s1sq, tausq, v_f=10.0):
    """Build the mixture gamma prior of Section S2 from foreign-trial summaries."""
    a_g, b_g = fit_gamma_log(lambda1, s1sq + tausq)
    a_f, b_f = fit_gamma_log(1.0, v_f)
    return GammaMixPrior(w, a_g, b_g, a_f, b_f)


def _log_marglik(a, b, D, U):
    """log of the gamma-exponential marginal likelihood ell_c(x) in Eq. (S11)."""
    return a * np.log(b) + gammaln(a + D) - gammaln(a) - (a + D) * np.log(b + U)


def posterior_prob_surv(D, U, prior: GammaMixPrior, lambda_star):
    """P(lambda < lambda_star | D, U) under the mixture gamma posterior."""
    if prior.w >= 1.0:
        wt = 1.0
    elif prior.w <= 0.0:
        wt = 0.0
    else:
        la = np.log(prior.w) + _log_marglik(prior.a_g, prior.b_g, D, U)
        lb = np.log1p(-prior.w) + _log_marglik(prior.a_f, prior.b_f, D, U)
        m = max(la, lb)
        ea, eb = np.exp(la - m), np.exp(lb - m)
        wt = ea / (ea + eb)
    pg = gamma_dist.cdf(lambda_star, prior.a_g + D, scale=1.0 / (prior.b_g + U))
    pf = gamma_dist.cdf(lambda_star, prior.a_f + D, scale=1.0 / (prior.b_f + U))
    return wt * pg + (1.0 - wt) * pf


def find_D(design_lambda, prior: GammaMixPrior, lambda_star, eta,
           D_min=1, D_max=100000):
    """Smallest event count D with P(lambda < lambda_star | D, U(D)) >= eta,
    where U(D) = D / design_lambda. Exact minimum: bisection bound + full scan
    below it + exhaustive fallback (no monotonicity in D assumed)."""
    crit = lambda D: posterior_prob_surv(D, D / design_lambda, prior,
                                         lambda_star)
    lo, hi = D_min, D_max
    if crit(lo) >= eta:
        return lo
    if crit(hi) < eta:
        for D in range(D_min, D_max + 1):
            if crit(D) >= eta:
                return D
        return None
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if crit(mid) >= eta:
            hi = mid
        else:
            lo = mid
    for D in range(D_min, hi):
        if crit(D) >= eta:
            return D
    return hi


def _u_boundary(D, prior: GammaMixPrior, lambda_star, eta, tol=1e-10):
    """Smallest exposure u with P(lambda < lambda_star | D, u) >= eta.
    The posterior probability is increasing in u (more exposure per event
    means a smaller estimated hazard), so the boundary is well defined."""
    lo, hi = 1e-12, max(1.0, 10.0 * D / lambda_star)
    for _ in range(200):
        if posterior_prob_surv(D, hi, prior, lambda_star) >= eta:
            break
        hi *= 2.0
    else:
        raise ValueError("success region not reached over the searched range")
    while hi - lo > tol * max(1.0, hi):
        mid = 0.5 * (lo + hi)
        if posterior_prob_surv(D, mid, prior, lambda_star) >= eta:
            hi = mid
        else:
            lo = mid
    return hi


def power_exact(D, prior: GammaMixPrior, lambda_star, eta, lambda_truth):
    """Exact rejection probability at true hazard ratio lambda_truth for a
    single-arm design that follows all D patients to the event (complete
    follow-up), so that U | lambda ~ Gamma(D, rate lambda). Success is
    monotone in U, hence power = P(U > u*(D))."""
    u_star = _u_boundary(D, prior, lambda_star, eta)
    return float(gamma_dist.sf(u_star, D, scale=1.0 / lambda_truth))


def find_D_power(lambda_a, power_target, prior: GammaMixPrior, lambda_star,
                 eta, D_min=1, D_max=100000):
    """EXACT power-calibrated event count (the survival analogue of Eq. 11
    of the main text): smallest D such that the exact rejection probability
    at the assumed true hazard ratio lambda_a reaches power_target. Same
    exact-minimum search pattern as everywhere else (bisection bound + full
    scan below + exhaustive fallback; no monotonicity in D assumed)."""
    pw = lambda D: power_exact(D, prior, lambda_star, eta, lambda_a)
    lo, hi = D_min, D_max
    if pw(lo) >= power_target:
        return lo
    if pw(hi) < power_target:
        for D in range(D_min, D_max + 1):
            if pw(D) >= power_target:
                return D
        return None
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if pw(mid) >= power_target:
            hi = mid
        else:
            lo = mid
    for D in range(D_min, hi):
        if pw(D) >= power_target:
            return D
    return hi


def find_D_normal_approx(design_lambda, lambda1, s1sq, tausq, w, lambda_star,
                         eta, v_f=10.0):
    """One-sample normal-approximation counterpart on the theta = -log(lambda)
    scale with s^2(D) = 1/D, for comparison with the exact model."""
    from bssd_bridging import MixPrior, find_n
    th1 = -np.log(lambda1)
    prior = MixPrior(w, 0.0, v_f, th1, s1sq + tausq)
    return find_n(-np.log(design_lambda), lambda D: 1.0 / D, prior,
                  -np.log(lambda_star), eta, n_min=1)


if __name__ == "__main__":
    # Worked example (Supplementary Section S2): sorafenib-like inputs.
    lambda1 = 0.69                                   # foreign hazard ratio
    s1 = (np.log(0.87) - np.log(0.55)) / (2 * 1.96)  # SE of log HR from the CI
    tau = 0.25 * abs(np.log(lambda1))                # heterogeneity, log scale
    pi_frac = 0.5
    lambda_star = lambda1 ** pi_frac                 # margin, retains 50% of log-hazard reduction
    design_lambda = lambda1 ** 0.8                   # design value: 20% discount
    eta, w, v_f = 0.95, 0.5, 10.0

    prior = make_prior(w, lambda1, s1 ** 2, tau ** 2, v_f)
    print(f"informative  Ga(a_g={prior.a_g:.3f}, b_g={prior.b_g:.3f})  "
          f"[centre {lambda1}, log-var {s1**2 + tau**2:.5f}]")
    print(f"weakly-inf.  Ga(a_f={prior.a_f:.4f}, b_f={prior.b_f:.4f})  "
          f"[centre 1, log-var {v_f}]")
    print(f"margin lambda* = {lambda_star:.4f}, design value = {design_lambda:.4f}")

    for wv in (0.0, 0.5, 1.0):
        pr = make_prior(wv, lambda1, s1 ** 2, tau ** 2, v_f)
        D_exact = find_D(design_lambda, pr, lambda_star, eta)
        D_norm = find_D_normal_approx(design_lambda, lambda1, s1 ** 2,
                                      tau ** 2, wv, lambda_star, eta, v_f)
        print(f"w={wv:3}: exact D = {D_exact:4d}   "
              f"normal-approx (1/D scale) D = {D_norm:4d}")

    # EXACT power-calibrated counterpart (Eq. 11 analogue): smallest D with
    # 80% exact power at the assumed truth lambda_a = design value, under
    # complete follow-up (U | lambda ~ Gamma(D, lambda)); realized type I
    # error at the margin = P(U > u* | lambda = lambda*)
    print("\nexact power-calibrated designs (80% power at the design value):")
    for wv in (0.0, 0.5, 1.0):
        pr = make_prior(wv, lambda1, s1 ** 2, tau ** 2, v_f)
        D_pow = find_D_power(design_lambda, 0.8, pr, lambda_star, eta)
        u_star = _u_boundary(D_pow, pr, lambda_star, eta)
        alpha = float(gamma_dist.sf(u_star, D_pow, scale=1.0 / lambda_star))
        print(f"w={wv:3}: exact D_pow = {D_pow:4d}   realized alpha at margin"
              f" = {alpha:.3f}")

    # small-event regime: a weaker retention fraction (pi = 0.25) moves the
    # margin towards 1 and shrinks the required event count into the range
    # where the normal approximation to the gamma posterior is least reliable
    lam_star2 = lambda1 ** 0.25
    for wv in (0.0, 0.5):
        pr = make_prior(wv, lambda1, s1 ** 2, tau ** 2, v_f)
        D_exact = find_D(design_lambda, pr, lam_star2, eta)
        D_norm = find_D_normal_approx(design_lambda, lambda1, s1 ** 2,
                                      tau ** 2, wv, lam_star2, eta, v_f)
        print(f"small-event check (margin lambda*={lam_star2:.4f}) w={wv}: "
              f"exact D = {D_exact}, normal-approx D = {D_norm}")
