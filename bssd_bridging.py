"""
Bayesian sample size determination for bridging studies with a robust
two-component mixture prior -- reference implementation.

Model (common normal-approximation scale):
    effect estimate:  delta2_hat | delta2 ~ N(delta2, s2)   [s2 = squared SE]
    prior:            pi(delta2) = (1-w) N(m_f, v_f) + w N(m_g, v_g)
                      m_f = weakly-informative centre (standard of care),
                      v_f large;  m_g = delta1 (foreign estimate),
                      v_g = squared SE of foreign estimate.
    posterior:        two-component normal mixture, weights updated by the
                      prior-predictive (marginal) density of delta2_hat.

Decision rule:  success iff  P(delta2 > delta_star | data) >= eta.
Design rule  :  smallest n with  P(delta2 > delta_star | delta2_hat =
                design_value, n) >= eta   (Whitehead-type criterion).

All sample sizes are per arm (1:1 randomisation); for the survival endpoint
the argument is the total number of events d with s2(d) = 4/d.
"""

import numpy as np
from scipy.special import ndtr, ndtri
from dataclasses import dataclass

_SQRT2PI = np.sqrt(2.0 * np.pi)


def _phi(x, m, sd):
    """Normal density (fast replacement for scipy.stats.norm.pdf)."""
    z = (np.asarray(x, dtype=float) - m) / sd
    return np.exp(-0.5 * z * z) / (sd * _SQRT2PI)


def _Phi(z):
    """Standard normal CDF (scipy.special.ndtr, the backend of norm.cdf)."""
    return ndtr(z)


@dataclass
class MixPrior:
    w: float      # initial weight on informative component
    m_f: float    # weakly-informative centre
    v_f: float    # weakly-informative variance (large)
    m_g: float    # informative centre (= delta1)
    v_g: float    # informative variance (= SE^2 of foreign estimate)


def posterior_prob(delta_hat, s2, prior: MixPrior, delta_star):
    """P(delta2 > delta_star | delta2_hat), analytic. Vectorised in delta_hat."""
    delta_hat = np.asarray(delta_hat, dtype=float)
    # updated weights via prior-predictive (marginal) densities, computed in
    # log space (logsumexp normalisation) so that simultaneous underflow of
    # both densities cannot occur and no fallback is needed
    if prior.w >= 1.0:
        wt = np.ones_like(delta_hat)
    elif prior.w <= 0.0:
        wt = np.zeros_like(delta_hat)
    else:
        sg = np.sqrt(prior.v_g + s2)
        sf = np.sqrt(prior.v_f + s2)
        la = np.log(prior.w) - 0.5 * ((delta_hat - prior.m_g) / sg) ** 2 \
            - np.log(sg)
        lb = np.log1p(-prior.w) - 0.5 * ((delta_hat - prior.m_f) / sf) ** 2 \
            - np.log(sf)
        m = np.maximum(la, lb)
        ea, eb = np.exp(la - m), np.exp(lb - m)
        wt = ea / (ea + eb)
    # component posteriors
    def comp(m, v):
        prec = 1.0 / s2 + 1.0 / v
        mean = (delta_hat / s2 + m / v) / prec
        var = 1.0 / prec
        return 1.0 - _Phi((delta_star - mean) / np.sqrt(var))
    pf = comp(prior.m_f, prior.v_f)
    pg = comp(prior.m_g, prior.v_g)
    return (1.0 - wt) * pf + wt * pg


def find_n(design_value, s2_of_n, prior: MixPrior, delta_star, eta,
           n_min=2, n_max=100000):
    """Smallest integer n with posterior_prob at delta_hat = design_value >= eta."""
    lo, hi = n_min, n_max
    if posterior_prob(design_value, s2_of_n(lo), prior, delta_star) >= eta:
        return lo
    if posterior_prob(design_value, s2_of_n(hi), prior, delta_star) < eta:
        # upper bound fails: criterion may be non-monotone in n, so fall back
        # to an exhaustive scan of the whole range before concluding failure
        for n in range(n_min, n_max + 1):
            if posterior_prob(design_value, s2_of_n(n), prior, delta_star) >= eta:
                return n
        return None
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if posterior_prob(design_value, s2_of_n(mid), prior, delta_star) >= eta:
            hi = mid
        else:
            lo = mid
    # exact minimality: the criterion is not guaranteed to be monotone in n,
    # so scan every n below the bisection bound (cheap: closed-form criterion)
    for n in range(n_min, hi):
        if posterior_prob(design_value, s2_of_n(n), prior, delta_star) >= eta:
            return n
    return hi


def find_n_power(delta_a, power_target, s2_of_n, prior: MixPrior, delta_star,
                 eta, n_min=2, n_max=100000):
    """Power-calibrated sample size (recommended for confirmatory sizing):
    smallest n such that the Bayesian rule 'declare consistency iff
    P(delta2 > delta_star | data) >= eta' has rejection probability
    >= power_target when the true effect is delta_a. Exact minimum via
    bisection bound followed by a full scan below it."""
    def power(n):
        s2 = s2_of_n(n)
        b = rejection_boundary(s2, prior, delta_star, eta)
        return 1.0 - _Phi((b - delta_a) / np.sqrt(s2))
    lo, hi = n_min, n_max
    if power(lo) >= power_target:
        return lo
    if power(hi) < power_target:
        for n in range(n_min, n_max + 1):
            if power(n) >= power_target:
                return n
        return None
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if power(mid) >= power_target:
            hi = mid
        else:
            lo = mid
    for n in range(n_min, hi):
        if power(n) >= power_target:
            return n
    return hi


def rejection_boundary(s2, prior: MixPrior, delta_star, eta, tol=1e-10):
    """Smallest delta_hat with posterior_prob >= eta (posterior prob is
    monotone increasing in delta_hat for these priors; verified on a grid).
    The initial bracket is scaled to the problem and expanded geometrically
    until it straddles eta, so the routine is not tied to any fixed range."""
    span = 50.0 * max(1.0, np.sqrt(s2), np.sqrt(prior.v_g), abs(prior.m_g),
                      abs(prior.m_f), abs(delta_star))
    lo, hi = delta_star - span, delta_star + span
    for _ in range(60):
        if posterior_prob(lo, s2, prior, delta_star) < eta:
            break
        span *= 2.0
        lo = delta_star - span
    else:
        raise ValueError("posterior probability stays >= eta over the whole "
                         "searched range: the criterion is degenerate (the "
                         "prior alone satisfies it)")
    for _ in range(60):
        if posterior_prob(hi, s2, prior, delta_star) >= eta:
            break
        span *= 2.0
        hi = delta_star + span
    else:
        raise ValueError("posterior probability stays < eta over the whole "
                         "searched range: no rejection boundary exists")
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if posterior_prob(mid, s2, prior, delta_star) >= eta:
            hi = mid
        else:
            lo = mid
    return hi


def type1_power(n, s2_of_n, prior: MixPrior, delta_star, eta, delta_truths):
    """Frequentist operating characteristics of the Bayesian decision rule."""
    s2 = s2_of_n(n)
    b = rejection_boundary(s2, prior, delta_star, eta)
    s = np.sqrt(s2)
    out = {"boundary": b}
    for name, d in delta_truths.items():
        out[name] = 1.0 - _Phi((b - d) / s)
    return out


def ppos(n, s2_of_n, prior: MixPrior, delta_star, eta, design_mean, design_var,
         nq=4001):
    """Predictive probability of success: integrate the rejection probability
    over a design prior N(design_mean, design_var) (posterior from the
    foreign trial). Analytic 1-D quadrature -> smooth curves."""
    s2 = s2_of_n(n)
    b = rejection_boundary(s2, prior, delta_star, eta)
    sd = np.sqrt(design_var)
    z = np.linspace(-6, 6, nq)
    delta = design_mean + sd * z
    weights = _phi(z, 0.0, 1.0)
    weights /= weights.sum()
    rej = 1.0 - _Phi((b - delta) / np.sqrt(s2))
    return float(np.sum(weights * rej))


def freq_conditional_power(n, s2_of_n, delta_star, alpha, delta_truth):
    """Conditional power of the one-sided frequentist consistency test."""
    s = np.sqrt(s2_of_n(n))
    b = delta_star + ndtri(1 - alpha) * s
    return 1.0 - _Phi((b - delta_truth) / s)


def check_monotone(prior, s2, delta_star):
    g = np.linspace(-10, 10, 20001)
    p = posterior_prob(g, s2, prior, delta_star)
    return np.all(np.diff(p) > -1e-9)
