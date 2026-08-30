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
from scipy.stats import norm
from dataclasses import dataclass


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
    # updated weights via prior-predictive densities
    dens_g = norm.pdf(delta_hat, prior.m_g, np.sqrt(prior.v_g + s2))
    dens_f = norm.pdf(delta_hat, prior.m_f, np.sqrt(prior.v_f + s2))
    wg = prior.w * dens_g
    wf = (1.0 - prior.w) * dens_f
    tot = wg + wf
    # guard: if both densities underflow, fall back to prior weights
    wt = np.where(tot > 0, wg / np.where(tot > 0, tot, 1.0), prior.w)
    # component posteriors
    def comp(m, v):
        prec = 1.0 / s2 + 1.0 / v
        mean = (delta_hat / s2 + m / v) / prec
        var = 1.0 / prec
        return 1.0 - norm.cdf((delta_star - mean) / np.sqrt(var))
    pf = comp(prior.m_f, prior.v_f)
    pg = comp(prior.m_g, prior.v_g)
    return (1.0 - wt) * pf + wt * pg


def find_n(design_value, s2_of_n, prior: MixPrior, delta_star, eta,
           n_min=2, n_max=100000):
    """Smallest integer n with posterior_prob at delta_hat = design_value >= eta."""
    lo, hi = n_min, n_max
    if posterior_prob(design_value, s2_of_n(hi), prior, delta_star) < eta:
        return None
    if posterior_prob(design_value, s2_of_n(lo), prior, delta_star) >= eta:
        return lo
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
        return 1.0 - norm.cdf((b - delta_a) / np.sqrt(s2))
    lo, hi = n_min, n_max
    if power(hi) < power_target:
        return None
    if power(lo) >= power_target:
        return lo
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


def rejection_boundary(s2, prior: MixPrior, delta_star, eta,
                       lo=-50.0, hi=50.0, tol=1e-10):
    """Smallest delta_hat with posterior_prob >= eta (posterior prob is
    monotone increasing in delta_hat for these priors; verified on a grid)."""
    flo = posterior_prob(lo, s2, prior, delta_star)
    fhi = posterior_prob(hi, s2, prior, delta_star)
    assert flo < eta < fhi, "boundary outside bracket"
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
        out[name] = 1.0 - norm.cdf((b - d) / s)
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
    weights = norm.pdf(z)
    weights /= weights.sum()
    rej = 1.0 - norm.cdf((b - delta) / np.sqrt(s2))
    return float(np.sum(weights * rej))


def freq_conditional_power(n, s2_of_n, delta_star, alpha, delta_truth):
    """Conditional power of the one-sided frequentist consistency test."""
    s = np.sqrt(s2_of_n(n))
    b = delta_star + norm.ppf(1 - alpha) * s
    return 1.0 - norm.cdf((b - delta_truth) / s)


def check_monotone(prior, s2, delta_star):
    g = np.linspace(-10, 10, 20001)
    p = posterior_prob(g, s2, prior, delta_star)
    return np.all(np.diff(p) > -1e-9)
