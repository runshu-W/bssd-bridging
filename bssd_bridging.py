"""
Bayesian sample size determination for bridging studies with a robust
two-component mixture prior -- reference implementation.

Model (common normal-approximation scale):
    effect estimate:  delta2_hat | delta2 ~ N(delta2, s2)   [s2 = squared SE]
    prior:            pi(delta2) = (1-w) N(m_f, v_f) + w N(m_g, v_g)
                      m_f = weakly-informative centre (standard of care),
                      v_f large;  m_g = delta1 (foreign estimate),
                      v_g = s1^2 + tau^2: squared SE of the foreign estimate
                      plus the between-region drift variance, i.e. the
                      predictive variance of the regional effect under
                      delta2 | delta1 ~ N(delta1, tau^2) (paper, Sec. 2.2).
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
    """Smallest delta_hat with posterior_prob >= eta.

    The posterior probability is strictly increasing in delta_hat for EVERY
    prior (mixture or not): the known-variance normal likelihood has a
    monotone likelihood ratio in delta_hat, so the posterior at a larger
    delta_hat dominates the posterior at a smaller one in the likelihood-ratio
    order and hence stochastically (Supplementary Section S1 of the paper).
    The boundary is therefore well defined and found by bisection. The
    initial bracket is scaled to the problem and expanded geometrically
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


def joint_budget(alpha_max, delta_a, power_target, s2_of_n, make_prior,
                 delta_star, eta, n_min=2, n_max=100000, grid=201, refine=40):
    """Joint alpha-budget weight of the paper (Section 2.3):

        w* = sup{ w : alpha(w, n_pow(w)) <= alpha_max },

    solved by a DENSE GRID APPROXIMATION WITH LOCAL REFINEMENT rather than
    bisection: n_pow(w) is an integer step function, so the composite map
    w -> alpha(w, n_pow(w)) is not assumed monotone. The scan locates the
    largest feasible grid point and bisection then refines the boundary
    inside the adjacent grid interval. This is a numerical approximation:
    a disconnected feasible interval narrower than the grid spacing lying
    above the located boundary would be missed, so callers should check
    stability under different `grid` values (the released scripts verify
    grid = 101 / 201 / 401 agree for every reported scenario).

    make_prior: callable w -> MixPrior.
    Returns (w_star, n_at_w_star, transitions), where `transitions` counts
    feasible/infeasible switches along the grid -- a value above 1 flags a
    non-monotone composite map. Returns (None, None, transitions) if no
    weight is feasible.
    """
    def alpha_at(prior, n):
        s2 = s2_of_n(n)
        b = rejection_boundary(s2, prior, delta_star, eta)
        return 1.0 - _Phi((b - delta_star) / np.sqrt(s2))

    def feasible(w):
        pr = make_prior(w)
        n = find_n_power(delta_a, power_target, s2_of_n, pr, delta_star, eta,
                         n_min, n_max)
        if n is None:
            return False, None
        return alpha_at(pr, n) <= alpha_max, n

    ws = np.linspace(0.0, 1.0, grid)
    fs = [feasible(w)[0] for w in ws]
    transitions = sum(1 for a, b in zip(fs[:-1], fs[1:]) if a != b)
    if not any(fs):
        return None, None, transitions
    i = max(j for j, f in enumerate(fs) if f)
    if i == grid - 1:
        return 1.0, feasible(1.0)[1], transitions
    lo, hi = ws[i], ws[i + 1]
    for _ in range(refine):
        m = 0.5 * (lo + hi)
        if feasible(m)[0]:
            lo = m
        else:
            hi = m
    return lo, feasible(lo)[1], transitions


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
    """Numerical confirmation of the monotone-likelihood-ratio argument
    (kept as a regression check; the property itself is proved, not assumed)."""
    g = np.linspace(-10, 10, 20001)
    p = posterior_prob(g, s2, prior, delta_star)
    return np.all(np.diff(p) > -1e-9)


# ---------------------------------------------------------------------------
# Analysis-stage summaries and design-stage robustness (added for the
# revision: posterior decomposition, effective sample size, and operating
# characteristics of a FIXED design under a misspecified data-generating
# process)
# ---------------------------------------------------------------------------

def posterior_summary(delta_hat, s2, prior: MixPrior, level=0.95, tol=1e-10):
    """Mixture posterior of delta2 given a single estimate: returns a dict with
    the updated weight, component means/variances, the mixture mean and
    variance, and an equal-tailed credible interval of the given level
    (found by bisection on the mixture CDF)."""
    delta_hat = float(delta_hat)
    if prior.w >= 1.0:
        wt = 1.0
    elif prior.w <= 0.0:
        wt = 0.0
    else:
        sg = np.sqrt(prior.v_g + s2)
        sf = np.sqrt(prior.v_f + s2)
        la = np.log(prior.w) - 0.5 * ((delta_hat - prior.m_g) / sg) ** 2 \
            - np.log(sg)
        lb = np.log1p(-prior.w) - 0.5 * ((delta_hat - prior.m_f) / sf) ** 2 \
            - np.log(sf)
        m = max(la, lb)
        ea, eb = np.exp(la - m), np.exp(lb - m)
        wt = float(ea / (ea + eb))
    Vf = 1.0 / (1.0 / s2 + 1.0 / prior.v_f)
    Vg = 1.0 / (1.0 / s2 + 1.0 / prior.v_g)
    mf = Vf * (delta_hat / s2 + prior.m_f / prior.v_f)
    mg = Vg * (delta_hat / s2 + prior.m_g / prior.v_g)
    mean = (1 - wt) * mf + wt * mg
    var = (1 - wt) * (Vf + mf ** 2) + wt * (Vg + mg ** 2) - mean ** 2

    def cdf(x):
        return (1 - wt) * _Phi((x - mf) / np.sqrt(Vf)) \
            + wt * _Phi((x - mg) / np.sqrt(Vg))

    def quantile(p):
        lo = min(mf, mg) - 10 * np.sqrt(max(Vf, Vg))
        hi = max(mf, mg) + 10 * np.sqrt(max(Vf, Vg))
        while hi - lo > tol:
            mid = 0.5 * (lo + hi)
            if cdf(mid) < p:
                lo = mid
            else:
                hi = mid
        return hi

    return dict(w_tilde=wt, m_f=mf, V_f=Vf, m_g=mg, V_g=Vg, mean=mean,
                var=var, lower=quantile((1 - level) / 2),
                upper=quantile((1 + level) / 2))


def snap_zero(x, tol=1e-12):
    """Return 0.0 when |x| < tol, and x otherwise. For printing only.

    A quantity that is exactly zero in theory (for example the bias of the
    posterior mean at w = 0 and delta2 = 0, a quadrature sum of terms that
    cancel) comes out of floating-point arithmetic as a value of order 1e-18
    whose sign depends on the platform, and a signed format then prints it as
    "+0.000" on one machine and "-0.000" on another. Passing the value
    through snap_zero before formatting makes the printed output the same
    everywhere. Values that are small but real (|x| >= tol) are left alone,
    so a bias of -0.0003 still prints as "-0.000"."""
    return 0.0 if abs(x) < tol else x


def prior_ess(v, unit):
    """Effective sample size of a normal prior with variance v, in the units
    of the local design: `unit` is the sampling variance contributed by one
    design unit (2 sigma^2 for one patient per arm in the continuous case,
    4 or 4.5 for one event in the two-arm survival case), so ESS = unit / v.
    This is the variance-ratio ESS recommended for reporting alongside the
    design (FDA draft guidance, Section V.E)."""
    return unit / v


def posterior_ess_beyond_data(delta_hat, s2, prior: MixPrior, unit, n):
    """Information carried by the mixture POSTERIOR beyond the local data,
    expressed in design units: unit / Var(delta2 | delta_hat) - n. Equals the
    informative-component ESS under full agreement and can be negative under
    prior-data conflict, when the bimodal mixture posterior is wider than
    the likelihood alone -- which is why the updated weight w_tilde is not a
    measure of how much information was borrowed."""
    return unit / posterior_summary(delta_hat, s2, prior)["var"] - n


def fixed_design_oc(n, s2_design, s2_true, prior: MixPrior, delta_star, eta,
                    delta_true, level=0.95, nq=120):
    """Operating characteristics of a FIXED design under a possibly
    misspecified data-generating process.

    The rejection boundary b(n) is computed under the design sampling
    variance s2_design (the value written into the protocol); the local
    estimate is then generated from N(delta_true, s2_true). Returns the
    rejection probability, and the bias, root-mean-squared error and
    credible-interval coverage of the posterior mean / interval as
    estimators of delta_true. Bias and RMSE use Gauss--Hermite quadrature;
    coverage is exact, using the fact that the posterior quantiles are
    increasing in delta_hat (monotone likelihood ratio), so the interval
    covers delta_true exactly when delta_hat lies in an interval whose
    end-points are found by bisection."""
    b = rejection_boundary(s2_design, prior, delta_star, eta)
    s_true = np.sqrt(s2_true)
    rej = 1.0 - _Phi((b - delta_true) / s_true)
    x, wts = np.polynomial.hermite_e.hermegauss(nq)
    wts = wts / np.sqrt(2.0 * np.pi)
    dh = delta_true + s_true * x
    err = np.array([posterior_summary(d, s2_design, prior)["mean"] - delta_true
                    for d in dh])
    bias = float(np.sum(wts * err))
    rmse = float(np.sqrt(np.sum(wts * err ** 2)))

    # coverage: posterior CDF at delta_true, as a function of delta_hat, is
    # decreasing; the interval covers delta_true iff that CDF lies in
    # [(1-level)/2, (1+level)/2]
    def cdf_at_truth(d):
        ps = posterior_summary(d, s2_design, prior)
        return (1 - ps["w_tilde"]) * _Phi((delta_true - ps["m_f"]) / np.sqrt(ps["V_f"])) \
            + ps["w_tilde"] * _Phi((delta_true - ps["m_g"]) / np.sqrt(ps["V_g"]))

    def solve(target):
        lo, hi = delta_true - 50 * s_true - 50, delta_true + 50 * s_true + 50
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if cdf_at_truth(mid) > target:
                lo = mid
            else:
                hi = mid
        return hi

    d_hi = solve((1 - level) / 2)   # largest delta_hat still covering
    d_lo = solve((1 + level) / 2)   # smallest delta_hat covering
    cov = float(_Phi((d_hi - delta_true) / s_true) - _Phi((d_lo - delta_true) / s_true))
    return dict(boundary=b, reject=float(rej), bias=bias, rmse=rmse,
                coverage=cov)
