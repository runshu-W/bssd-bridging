# Main scenario of the paper (Section 3.1): delta1 = 0.5, sigma = 1, 200 per arm,
# tau = 0.25, weakly informative N(0, 10), margin 0.25, eta = 0.95
S2 <- s2_continuous(1)
PRIOR <- mix_prior(0.5, delta1 = 0.5, v_g = 0.0725, delta_v = 0, v_f = 10)
pw <- function(w) mix_prior(w, delta1 = 0.5, v_g = 0.0725, delta_v = 0, v_f = 10)

test_that("published sample sizes are reproduced", {
  expect_equal(ssd_conditional(0.5, S2, PRIOR, 0.25, 0.95), 63)
  expect_equal(ssd_power(0.5, 0.8, S2, PRIOR, 0.25, 0.95), 165)
})

test_that("Table 2: power-calibrated designs at fixed weights", {
  n_exp <- c(199, 171, 165, 162, 161)
  a_exp <- c(0.050, 0.071, 0.077, 0.080, 0.081)
  p_exp <- c(0.62, 0.62, 0.63, 0.63, 0.63)
  ws <- c(0, 0.25, 0.5, 0.75, 1)
  for (i in seq_along(ws)) {
    pr <- pw(ws[i])
    n <- ssd_power(0.5, 0.8, S2, pr, 0.25, 0.95)
    expect_equal(n, n_exp[i])
    expect_equal(round(design_oc(n, S2, pr, 0.25, 0.95)$type1, 3), a_exp[i])
    expect_equal(round(ppos(n, S2, pr, 0.25, 0.95, 0.5, 0.0725), 2), p_exp[i])
  }
})

test_that("no borrowing recovers the frequentist test", {
  n <- ssd_power(0.5, 0.8, S2, pw(0), 0.25, 0.95)
  expect_equal(n, 199)
  expect_lt(abs(design_oc(n, S2, pw(0), 0.25, 0.95)$type1 - 0.05), 0.002)
  expect_equal(ceiling(freq_n(0.05, 0.8, 0.5, 0.25, S2)), 198)
})

test_that("the exact minimum is returned when the criterion is non-monotone in n", {
  pr <- mix_prior(1, delta1 = 1, v_g = 0.01, delta_v = 0, v_f = 10)
  s2 <- function(n) 1 / n
  expect_gte(posterior_prob(0.4, s2(2), pr, 0.5), 0.95)
  expect_lt(posterior_prob(0.4, s2(1000), pr, 0.5), 0.95)
  expect_equal(ssd_conditional(0.4, s2, pr, 0.5, 0.95, n_max = 1e5), 2)
})

test_that("the returned sample size is minimal", {
  for (w in c(0, 0.25, 0.5, 1)) {
    pr <- pw(w)
    n <- ssd_conditional(0.5, S2, pr, 0.25, 0.95)
    expect_gte(posterior_prob(0.5, S2(n), pr, 0.25), 0.95)
    expect_true(all(posterior_prob(0.5, S2(2:(n - 1)), pr, 0.25) < 0.95))
  }
})

test_that("the posterior probability is increasing in the estimate", {
  g <- seq(-10, 10, length.out = 20001)
  for (w in c(0, 0.25, 0.5, 0.75, 1)) for (n in c(5, 20, 50, 200, 1000)) {
    expect_true(all(diff(posterior_prob(g, S2(n), pw(w), 0.25)) > -1e-9))
  }
  set.seed(1)
  g <- seq(-8, 8, length.out = 4001)
  for (i in 1:25) {
    pr <- mix_prior(runif(1), delta1 = rnorm(1, 0, 2), v_g = runif(1, 0.001, 5),
                    delta_v = rnorm(1, 0, 2), v_f = runif(1, 0.5, 20))
    expect_true(all(diff(posterior_prob(g, runif(1, 0.01, 3), pr, rnorm(1))) > -1e-9))
  }
})

test_that("extreme estimates are numerically stable", {
  expect_equal(posterior_prob(-1e6, 0.02, PRIOR, 0.25), 0)
  expect_equal(posterior_prob(1e6, 0.02, PRIOR, 0.25), 1)
})

test_that("the mixture lies between its components", {
  pf <- posterior_prob(0.4, 0.05, pw(0), 0.25)
  pg <- posterior_prob(0.4, 0.05, pw(1), 0.25)
  pm <- posterior_prob(0.4, 0.05, pw(0.5), 0.25)
  expect_true(min(pf, pg) <= pm && pm <= max(pf, pg))
  expect_equal(updated_weight(0.4, 0.05, pw(0)), 0)
  expect_equal(updated_weight(0.4, 0.05, pw(1)), 1)
})

test_that("the boundary search adapts its bracket", {
  pr <- mix_prior(0.5, delta1 = 0.5, v_g = 0.0725, delta_v = 0, v_f = 1e6)
  b <- rejection_boundary(1e4, pr, 0.25, 0.95)
  expect_gte(posterior_prob(b, 1e4, pr, 0.25), 0.95)
  expect_lt(posterior_prob(b - 1e-6, 1e4, pr, 0.25), 0.95)
  pr <- mix_prior(1, delta1 = 5, v_g = 1e-8, delta_v = 0, v_f = 10)
  b <- rejection_boundary(1e-4, pr, 0.25, 0.95)
  expect_gte(posterior_prob(b, 1e-4, pr, 0.25), 0.95)
  expect_lt(posterior_prob(b - 1e-6, 1e-4, pr, 0.25), 0.95)
})

test_that("the boundary is vectorized over s2", {
  s2 <- S2(c(50, 165, 400))
  b <- rejection_boundary(s2, PRIOR, 0.25, 0.95)
  for (i in 1:3) expect_equal(b[i], rejection_boundary(s2[i], PRIOR, 0.25, 0.95), tolerance = 1e-8)
})

test_that("operating characteristics at the recommended design", {
  oc <- design_oc(165, S2, PRIOR, 0.25, 0.95, delta_true = 0.5)
  expect_lt(abs(oc$type1 - 0.077), 0.001)
  expect_gte(oc$power, 0.8)
  expect_lt(abs(ppos(165, S2, PRIOR, 0.25, 0.95, 0.5, 0.0725) - 0.625), 0.005)
  # a frequentist test at the matched level needs the same sample size (Remark 1)
  expect_equal(ceiling(freq_n(oc$type1, 0.8, 0.5, 0.25, S2)), 165)
})

test_that("budgeted design of the main scenario (Table 2, Remark 2)", {
  b <- ssd_budget(0.075, 0.5, 0.8, S2, PRIOR, 0.25, 0.95, grid = 101)
  expect_lt(abs(b$w - 0.3896), 0.001)
  expect_equal(b$n, 167)
  expect_equal(b$switches, 1)
  expect_true(b$binding)
  expect_lte(b$alpha, 0.075)
  expect_equal(b$n, ceiling(freq_n(0.075, 0.8, 0.5, 0.25, S2)))
  b2 <- ssd_budget(0.075, 0.5, 0.8, S2, PRIOR, 0.25, 0.95, grid = 51)
  expect_lt(abs(b2$w - b$w), 1e-6)
  expect_equal(b2$n, b$n)
  b3 <- ssd_budget(0.10, 0.5, 0.8, S2, PRIOR, 0.25, 0.95, grid = 51)
  expect_equal(b3$w, 1)
  expect_equal(b3$n, 161)
  expect_false(b3$binding)
  # an upper limit on the weight costs no sample size (Supplementary Section S1)
  b4 <- ssd_budget(0.10, 0.5, 0.8, S2, PRIOR, 0.25, 0.95, grid = 51, w_max = 0.9)
  expect_equal(b4$w, 0.9)
  expect_equal(b4$n, 161)
  expect_equal(round(b4$alpha, 3), 0.081)
  # a budget below the no-borrowing level is infeasible
  b5 <- ssd_budget(0.04, 0.5, 0.8, S2, PRIOR, 0.25, 0.95, grid = 21)
  expect_true(is.na(b5$w))
})

test_that("bridge_design() wraps the three steps", {
  des <- bridge_design(0.5, sqrt(2 / 200), S2, tau = 0.25, alpha_max = 0.075, grid = 101)
  expect_s3_class(des, "bridge_design")
  expect_equal(des$n, 167)
  expect_equal(round(des$w, 2), 0.39)
  expect_equal(round(des$alpha, 3), 0.075)
  expect_equal(round(des$ess, 1), 27.6)
  expect_equal(des$n_nob, 199)
  expect_output(print(des), "budgeted")
  fix <- bridge_design(0.5, sqrt(2 / 200), S2, tau = 0.25, w = 0.5)
  expect_equal(fix$n, 165)
  expect_error(bridge_design(0.5, sqrt(2 / 200), S2, tau = 0.25, alpha_max = 0.03, grid = 11), "error budget")
  an <- analyze_bridge(0.5, sqrt(2 / 167), des)
  expect_true(an$consistent)
  expect_equal(round(an$w_tilde, 3), 0.876)
})

test_that("endpoint variance functions", {
  expect_equal(s2_tte(1)(100), 4 / 100)
  expect_equal(s2_tte(2)(100), 4.5 / 100)
  expect_equal(s2_continuous(2)(50), 2 * 4 / 50)
  expect_equal(s2_binary(0.3, 0.5)(100), (1 / (0.3 * 0.7) + 1 / (0.5 * 0.5)) / 100)
})
