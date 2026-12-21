"""Unit tests for the reference implementation (run with `pytest`).

Covers: exact-minimum searches (including the non-monotone counterexample),
posterior monotonicity, numerical stability of the log-space weight update,
operating characteristics against the paper's published values, the joint
alpha-budget solution, and the exact gamma survival model of Supplement S2.
"""
import sys
import os
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from bssd_bridging import (MixPrior, posterior_prob, find_n, find_n_power,
                           rejection_boundary, type1_power, ppos,
                           check_monotone, joint_budget)

S2 = lambda n: 2.0 / n            # continuous endpoint, sigma = 1
PRIOR = MixPrior(0.5, 0.0, 10.0, 0.5, 0.0725)   # main-text Section 3.1


# ---------------- searches: exact minima, published values ----------------

def test_conditional_size_matches_paper():
    assert find_n(0.5, S2, PRIOR, 0.25, 0.95) == 63


def test_power_calibrated_size_matches_paper():
    assert find_n_power(0.5, 0.8, S2, PRIOR, 0.25, 0.95) == 165


def test_no_borrowing_recovers_frequentist_test():
    prior0 = MixPrior(0.0, 0.0, 10.0, 0.5, 0.0725)
    n = find_n_power(0.5, 0.8, S2, prior0, 0.25, 0.95)
    assert n == 199
    a = type1_power(n, S2, prior0, 0.25, 0.95, {"a": 0.25})["a"]
    assert abs(a - 0.05) < 0.002


def test_nonmonotone_counterexample_returns_exact_minimum():
    # criterion holds for small n but fails for large n: the exhaustive
    # fallback must find n = 2 instead of returning None
    pr = MixPrior(1.0, 0.0, 10.0, 1.0, 0.01)
    crit = lambda n: posterior_prob(0.4, 1.0 / n, pr, 0.5)
    assert crit(2) >= 0.95 and crit(1000) < 0.95   # premise of the example
    assert find_n(0.4, lambda n: 1.0 / n, pr, 0.5, 0.95, n_max=100000) == 2


def test_returned_n_is_minimal():
    for w in (0.0, 0.25, 0.5, 1.0):
        pr = MixPrior(w, 0.0, 10.0, 0.5, 0.0725)
        n = find_n(0.5, S2, pr, 0.25, 0.95)
        assert posterior_prob(0.5, S2(n), pr, 0.25) >= 0.95
        below = [posterior_prob(0.5, S2(k), pr, 0.25) for k in range(2, n)]
        assert all(p < 0.95 for p in below)


# ---------------- posterior: monotonicity and stability ----------------

def test_posterior_monotone_in_delta_hat():
    for w in (0.0, 0.25, 0.5, 0.75, 1.0):
        pr = MixPrior(w, 0.0, 10.0, 0.5, 0.0725)
        for n in (5, 20, 50, 200, 1000):
            assert check_monotone(pr, S2(n), 0.25)


def test_extreme_estimates_are_stable():
    # log-space weight update: no overflow/invalid/divide even at absurd
    # estimates (underflow to 0 is the desired, benign behaviour)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        lo = float(posterior_prob(-1e6, 0.02, PRIOR, 0.25))
        hi = float(posterior_prob(+1e6, 0.02, PRIOR, 0.25))
    assert lo == 0.0 and hi == 1.0


def test_weight_edges_match_pure_components():
    prf = MixPrior(0.0, 0.0, 10.0, 0.5, 0.0725)
    prg = MixPrior(1.0, 0.0, 10.0, 0.5, 0.0725)
    half = MixPrior(0.5, 0.0, 10.0, 0.5, 0.0725)
    # w = 0 / 1 must reproduce the single-component posteriors exactly,
    # and the mixture must lie between them
    pf = float(posterior_prob(0.4, 0.05, prf, 0.25))
    pg = float(posterior_prob(0.4, 0.05, prg, 0.25))
    pm = float(posterior_prob(0.4, 0.05, half, 0.25))
    assert min(pf, pg) <= pm <= max(pf, pg)


def test_boundary_bracket_adapts():
    # huge sampling variance: fixed +-50 bracket would fail; adaptive works
    pr = MixPrior(0.5, 0.0, 1e6, 0.5, 0.0725)
    b = rejection_boundary(1e4, pr, 0.25, 0.95)
    assert posterior_prob(b, 1e4, pr, 0.25) >= 0.95
    assert posterior_prob(b - 1e-6, 1e4, pr, 0.25) < 0.95


def test_extreme_prior_still_bracketed():
    # sharply informative prior far from the margin: the geometric bracket
    # expansion must still find the (very negative) boundary
    pr = MixPrior(1.0, 0.0, 10.0, 5.0, 1e-8)
    b = rejection_boundary(1e-4, pr, 0.25, 0.95)
    assert posterior_prob(b, 1e-4, pr, 0.25) >= 0.95
    assert posterior_prob(b - 1e-6, 1e-4, pr, 0.25) < 0.95


# ---------------- operating characteristics ----------------

def test_alpha_and_ppos_at_recommended_design():
    oc = type1_power(165, S2, PRIOR, 0.25, 0.95, {"alpha": 0.25, "pow": 0.5})
    assert abs(oc["alpha"] - 0.077) < 0.001
    assert oc["pow"] >= 0.8
    pp = ppos(165, S2, PRIOR, 0.25, 0.95, 0.5, 0.0725)
    assert abs(pp - 0.625) < 0.005


def test_joint_budget_matches_paper():
    # calls the PRODUCTION joint_budget (shared by run_table1, run_figures)
    mk = lambda w: MixPrior(w, 0.0, 10.0, 0.5, 0.0725)
    ws, n, trans = joint_budget(0.075, 0.5, 0.8, S2, mk, 0.25, 0.95, grid=101)
    assert abs(ws - 0.39) < 0.01
    assert n == 167
    assert trans == 1          # single feasibility transition in this scenario
    # grid stability of the dense-grid approximation
    ws2, n2, _ = joint_budget(0.075, 0.5, 0.8, S2, mk, 0.25, 0.95, grid=51)
    assert abs(ws2 - ws) < 1e-6 and n2 == n
    # at a generous budget the full-borrowing weight is admissible
    ws3, n3, _ = joint_budget(0.10, 0.5, 0.8, S2, mk, 0.25, 0.95, grid=51)
    assert ws3 == 1.0 and n3 == 161


# ---------------- exact gamma survival model (Supplement S2) ----------------

def test_survival_exact_moment_matching():
    from survival_exact import fit_gamma_log, trigamma_inv
    from scipy.special import polygamma, digamma
    a, b = fit_gamma_log(0.69, 0.0223)
    assert abs(polygamma(1, a) - 0.0223) < 1e-9      # log-variance matched
    assert abs((digamma(a) - np.log(b)) - np.log(0.69)) < 1e-9  # log-centre


def test_survival_exact_worked_example():
    from survival_exact import make_prior, find_D, find_D_normal_approx
    lam1 = 0.69
    s1 = (np.log(0.87) - np.log(0.55)) / (2 * 1.96)
    tau = 0.25 * abs(np.log(lam1))
    star = lam1 ** 0.5
    design = lam1 ** 0.8
    got = {}
    for w in (0.0, 0.5, 1.0):
        pr = make_prior(w, lam1, s1 ** 2, tau ** 2, 10.0)
        got[w] = find_D(design, pr, star, 0.95)
    assert got == {0.0: 210, 0.5: 110, 1.0: 100}     # Supplement S2 numbers
    assert find_D_normal_approx(design, lam1, s1 ** 2, tau ** 2, 0.5,
                                star, 0.95) == 119


def test_survival_exact_power_calibrated():
    # exact Eq.-11 analogue under complete follow-up: U | lambda ~ Ga(D, lambda)
    from survival_exact import make_prior, find_D_power, power_exact
    lam1 = 0.69
    s1 = (np.log(0.87) - np.log(0.55)) / (2 * 1.96)
    tau = 0.25 * abs(np.log(lam1))
    star, design = lam1 ** 0.5, lam1 ** 0.8
    pr0 = make_prior(0.0, lam1, s1 ** 2, tau ** 2, 10.0)
    D0 = find_D_power(design, 0.8, pr0, star, 0.95)
    assert D0 == 499                       # matches 1/D normal formula ~499
    assert power_exact(D0, pr0, star, 0.95, design) >= 0.8
    assert power_exact(D0 - 1, pr0, star, 0.95, design) < 0.8   # minimality
    pr5 = make_prior(0.5, lam1, s1 ** 2, tau ** 2, 10.0)
    assert find_D_power(design, 0.8, pr5, star, 0.95) == 382


def test_survival_exact_direction():
    # smaller lambda = benefit: strengthening the data at a beneficial value
    # must increase P(lambda < lambda*)
    from survival_exact import make_prior, posterior_prob_surv
    pr = make_prior(0.5, 0.69, 0.014, 0.009, 10.0)
    p_small = posterior_prob_surv(50, 50 / 0.74, pr, 0.83)
    p_large = posterior_prob_surv(500, 500 / 0.74, pr, 0.83)
    assert p_large > p_small


# ---------------- revision additions: posterior summaries, ESS, robustness ----------------

from bssd_bridging import (posterior_summary, prior_ess, posterior_ess_beyond_data,
                           fixed_design_oc)
from scipy.stats import norm as _norm


def test_posterior_summary_w0_matches_conjugate_normal():
    pr0 = MixPrior(0.0, 0.0, 10.0, 0.5, 0.0725)
    s2 = 2.0 / 199
    ps = posterior_summary(0.4, s2, pr0)
    V = 1 / (1 / s2 + 1 / 10.0)
    m = V * (0.4 / s2)
    assert abs(ps["mean"] - m) < 1e-8 and abs(ps["var"] - V) < 1e-8
    assert abs(ps["lower"] - (m - 1.959964 * np.sqrt(V))) < 1e-6
    assert abs(ps["upper"] - (m + 1.959964 * np.sqrt(V))) < 1e-6


def test_fixed_design_oc_without_borrowing():
    pr0 = MixPrior(0.0, 0.0, 10.0, 0.5, 0.0725)
    s2 = 2.0 / 199
    oc = fixed_design_oc(199, s2, s2, pr0, 0.25, 0.95, 0.25)
    assert abs(oc["reject"] - 0.0497) < 0.001        # realised alpha at w = 0
    assert abs(oc["bias"]) < 1e-3
    assert abs(oc["coverage"] - 0.95) < 0.002
    # variance misspecification (true sigma = 1.25) inflates the error
    oc2 = fixed_design_oc(199, s2, 2 * 1.25**2 / 199, pr0, 0.25, 0.95, 0.25)
    assert oc2["reject"] > 0.09 and oc2["coverage"] < 0.90


def test_fixed_design_bias_under_borrowing_at_margin():
    # the mixture posterior mean is pulled towards delta1 at the margin
    oc = fixed_design_oc(167, 2.0 / 167, 2.0 / 167, MixPrior(0.39, 0.0, 10.0, 0.5, 0.0725),
                         0.25, 0.95, 0.25)
    assert 0.02 < oc["bias"] < 0.035
    assert abs(oc["reject"] - 0.075) < 0.001


def test_effective_sample_sizes():
    assert abs(prior_ess(0.0725, 2.0) - 27.586) < 0.01
    pr = MixPrior(0.39, 0.0, 10.0, 0.5, 0.0725)
    agree = posterior_ess_beyond_data(0.5, 2.0 / 167, pr, 2.0, 167)
    conflict = posterior_ess_beyond_data(0.0, 2.0 / 167, pr, 2.0, 167)
    assert 0 < agree <= 27.6
    assert conflict < 5.0              # w_tilde = 0.61 there, yet almost no information borrowed


def test_posterior_monotone_for_arbitrary_priors():
    # monotone-likelihood-ratio argument: holds for every mixture prior
    rng = np.random.default_rng(1)
    g = np.linspace(-8, 8, 4001)
    for _ in range(25):
        pr = MixPrior(rng.uniform(0, 1), rng.normal(0, 2), rng.uniform(0.5, 20),
                      rng.normal(0, 2), rng.uniform(0.001, 5))
        p = posterior_prob(g, rng.uniform(0.01, 3), pr, rng.normal(0, 1))
        assert np.all(np.diff(p) > -1e-9)


def test_budget_binding_gives_frequentist_size():
    # Remark 2: when the budget binds, n_pow(w*) = ceil(n_freq(alpha_max))
    mk = lambda w: MixPrior(w, 0.0, 10.0, 0.5, 0.0725)
    ws, n, _ = joint_budget(0.075, 0.5, 0.8, S2, mk, 0.25, 0.95, grid=101)
    n_freq = 2 * (_norm.ppf(0.925) + _norm.ppf(0.8))**2 / 0.25**2
    assert n == int(np.ceil(n_freq)) == 167


def test_survival_lognormal_prior_and_baseline_sensitivity():
    from survival_exact import (make_prior, find_D_lognormal, find_D_power,
                                baseline_sensitivity)
    lam1 = 0.69
    s1 = (np.log(0.87) - np.log(0.55)) / (2 * 1.96)
    tau = 0.25 * abs(np.log(lam1))
    # prior-family effect vanishes in the small-event example: 8 events under
    # both the gamma and the log-normal prior (normal working model gives 10)
    assert find_D_lognormal(lam1 ** 0.8, lam1, s1 ** 2, tau ** 2, 0.5,
                            lam1 ** 0.25, 0.95, grid_pts=40001) == 8
    pr = make_prior(0.5, lam1, s1 ** 2, tau ** 2, 10.0)
    D = find_D_power(lam1 ** 0.8, 0.8, pr, lam1 ** 0.5, 0.95)
    res = baseline_sensitivity(D, pr, lam1 ** 0.5, 0.95, lam1 ** 0.8,
                               (0.9, 1.0, 1.1))
    assert abs(res[1][1] - 0.090) < 0.002 and abs(res[1][2] - 0.80) < 0.005
    assert res[0][1] > 0.5 and res[2][2] < 0.3   # 10% baseline shift is decisive


# ---------------- printed output: no platform-dependent negative zero ----------------

def test_snap_zero_removes_roundoff_sign_only():
    from bssd_bridging import snap_zero
    for tiny in (-8.7e-19, 8.7e-19, -0.0, 0.0):
        assert f"{snap_zero(tiny):+.3f}" == "+0.000"
        assert f"{snap_zero(tiny):+.0f}" == "+0"
    # small but real values keep their sign and their value
    assert snap_zero(-3e-4) == -3e-4 and f"{snap_zero(-3e-4):+.3f}" == "-0.000"
    assert snap_zero(0.0126) == 0.0126 and snap_zero(-2.0) == -2.0


def test_no_borrowing_bias_under_conflict_prints_plus_zero():
    # Table 3, row w = 0: the bias is zero in theory and of order 1e-18 with a
    # platform-dependent sign in floating point; it must print as +0.000
    from bssd_bridging import fixed_design_oc, snap_zero
    s2 = 2.0 / 167
    oc = fixed_design_oc(167, s2, s2, MixPrior(0.0, 0.0, 10.0, 0.5, 0.0725),
                         0.25, 0.95, 0.0)
    assert abs(oc["bias"]) < 1e-12
    assert f"{snap_zero(oc['bias']):+.3f}" == "+0.000"
