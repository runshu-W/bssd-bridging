S2 <- s2_continuous(1)
pv <- function(w, tau) mix_prior(w, delta1 = 0.5, v_g = 0.01 + tau^2, delta_v = 0, v_f = 10)

test_that("Table 3: what the budgeted design adds at n = 167", {
  skip_on_cran()
  s2 <- 2 / 167
  row <- function(w, tau) {
    pr <- pv(w, tau)
    b <- rejection_boundary(s2, pr, 0.25, 0.95)
    c0 <- fixed_design_oc(s2, s2, pr, 0.25, 0.95, 0)
    c1 <- fixed_design_oc(s2, s2, pr, 0.25, 0.95, 0.5, unit = 2, n = 167)
    c(alpha = pnorm((b - 0.25) / sqrt(s2), lower.tail = FALSE), power = pnorm((b - 0.5) / sqrt(s2), lower.tail = FALSE),
      bias0 = c0$bias, rmse0 = c0$rmse, cov0 = c0$coverage, rmse1 = c1$rmse, cov1 = c1$coverage, ess = c1$ess_beyond)
  }
  w25 <- ssd_budget(0.075, 0.5, 0.8, S2, pv(0, 0.25), 0.25, 0.95)$w
  w10 <- ssd_budget(0.075, 0.5, 0.8, S2, pv(0, 0.10), 0.25, 0.95)$w
  expect_equal(round(w25, 2), 0.39)
  expect_equal(round(w10, 3), 0.043)
  chk <- function(r, alpha, power, bias0, rmse0, cov0, rmse1, cov1, ess) {
    expect_equal(unname(round(r["alpha"], 3)), alpha)
    expect_equal(unname(round(r["power"], 2)), power)
    expect_equal(unname(round(r["bias0"], 3)), bias0)
    expect_equal(unname(round(r["rmse0"], 3)), rmse0)
    expect_equal(unname(round(r["cov0"], 2)), cov0)
    expect_equal(unname(round(r["rmse1"], 3)), rmse1)
    expect_equal(unname(round(r["cov1"], 2)), cov1)
    expect_equal(unname(round(r["ess"])), ess)
  }
  chk(row(0, 0.25),   0.050, 0.74, 0.000, 0.109, 0.95, 0.109, 0.95, 0)
  chk(row(w25, 0.25), 0.075, 0.80, 0.040, 0.118, 0.93, 0.096, 0.96, 23)
  chk(row(0.5, 0.25), 0.077, 0.80, 0.046, 0.119, 0.93, 0.095, 0.96, 24)
  chk(row(1, 0.25),   0.081, 0.81, 0.071, 0.118, 0.91, 0.094, 0.97, 28)
  chk(row(w10, 0.10), 0.075, 0.80, 0.005, 0.114, 0.95, 0.096, 0.97, 24)
  chk(row(0.5, 0.10), 0.192, 0.92, 0.049, 0.148, 0.89, 0.072, 0.98, 86)
  chk(row(1, 0.10),   0.238, 0.94, 0.187, 0.199, 0.40, 0.068, 0.99, 100)
})

test_that("Table 4: comparison with established approaches", {
  rmse_obs <- function(n) round(sqrt(S2(n)), 3)
  # retention rule adapted from MHLW Method 1: 2 (z_0.8 sigma / (delta1 - delta*))^2
  n_ret <- ceiling(2 * (qnorm(0.8) / 0.25)^2)
  expect_equal(n_ret, 23)
  expect_equal(rmse_obs(n_ret), 0.295)
  # local significance test (alpha = 0.025, 80% power at delta1)
  n_ls <- ceiling(freq_n(0.025, 0.8, 0.5, 0, S2))
  expect_equal(n_ls, 63)
  expect_equal(round(freq_power(n_ls, 0.025, 0.25, 0, S2), 3), 0.289)
  expect_equal(rmse_obs(n_ls), 0.178)
  # frequentist benchmark at 0.05 and at the two matched levels
  n_fm <- vapply(c(0.05, 0.075, 0.10), function(a) ceiling(freq_n(a, 0.8, 0.5, 0.25, S2)), numeric(1))
  expect_equal(n_fm, c(198, 167, 145))
  expect_equal(rmse_obs(n_fm), c(0.101, 0.109, 0.117))
  # budgeted designs: alpha_max = 0.075 (tau = 0.25) and alpha_max = 0.10 (tau = 0.10)
  chk <- function(tau, amax, w, n, r_agree, r_conflict) {
    b <- ssd_budget(amax, 0.5, 0.8, S2, pv(0, tau), 0.25, 0.95)
    expect_equal(round(b$w, 3), w)
    expect_equal(b$n, n)
    expect_equal(round(b$alpha, 3), amax)
    expect_true(b$alpha <= amax)
    expect_true(b$power >= 0.8)
    s2 <- S2(b$n)
    expect_equal(round(fixed_design_oc(s2, s2, b$prior, 0.25, 0.95, 0.5)$rmse, 3), r_agree)
    expect_equal(round(fixed_design_oc(s2, s2, b$prior, 0.25, 0.95, 0)$rmse, 3), r_conflict)
    b
  }
  b075 <- chk(0.25, 0.075, 0.390, 167, 0.096, 0.118)
  b10 <- chk(0.10, 0.10, 0.093, 145, 0.094, 0.129)
  # when the budget binds, the budgeted boundary is the threshold of the matched frequentist benchmark (Remark 2)
  thr <- function(a, n) 0.25 + qnorm(1 - a) * sqrt(S2(n))
  expect_equal(b10$boundary, thr(0.10, 145), tolerance = 1e-4)
  expect_equal(b075$boundary, thr(0.075, 167), tolerance = 1e-4)
  # under the main-scenario prior the budget 0.10 does not bind
  b <- ssd_budget(0.10, 0.5, 0.8, S2, pv(0, 0.25), 0.25, 0.95)
  expect_false(b$binding)
  expect_equal(c(b$w, b$n, round(b$alpha, 3)), c(1, 161, 0.081))
  # designs of the earlier Table 4 (now in Table 2 and Supplementary Tables S2 and S5)
  expect_equal(ssd_conditional(0.5, S2, pv(0, 0.25), 0.25, 0.95), 88)
  expect_equal(ceiling(freq_n(0.077, 0.8, 0.5, 0.25, S2)), 165)
})

test_that("Supplementary Table S2: conditional-criterion grid", {
  exp <- list("0.35" = list("0.85" = c(217, 109, 90), "0.9" = c(330, 226, 211), "0.95" = c(543, 440, 427)),
              "0.5" = list("0.85" = c(35, 13, 7), "0.9" = c(54, 30, 25), "0.95" = c(88, 63, 59)),
              "0.65" = list("0.85" = c(14, 6, 4), "0.9" = c(21, 13, 11), "0.95" = c(35, 27, 25)))
  for (dv in c(0.35, 0.5, 0.65)) for (eta in c(0.85, 0.9, 0.95)) {
    got <- vapply(c(0, 0.5, 1), function(w) ssd_conditional(dv, S2, pv(w, 0.25), 0.25, eta), numeric(1))
    expect_equal(got, exp[[as.character(dv)]][[as.character(eta)]])
  }
  a <- vapply(c(0, 0.5, 1), function(w) design_oc(c(88, 63, 59)[match(w, c(0, 0.5, 1))], S2, pv(w, 0.25), 0.25, 0.95)$type1, numeric(1))
  expect_equal(round(a, 3), c(0.049, 0.081, 0.087))
})

test_that("Supplementary Table S4: sensitivity to the heterogeneity", {
  skip_on_cran()
  taus <- c(0, 0.10, 0.15, 0.25, 0.35, 0.50)
  nB5 <- c(8, 17, 36, 63, 74, 81)
  nB1 <- c(2, 2, 26, 59, 72, 79)
  npw <- c(35, 80, 123, 165, 181, 190)
  wst <- c(0.029, 0.043, 0.071, 0.390, 1, 1)
  nst <- c(167, 167, 167, 167, 178, 188)
  for (i in seq_along(taus)) {
    expect_equal(ssd_conditional(0.5, S2, pv(0.5, taus[i]), 0.25, 0.95), nB5[i])
    expect_equal(ssd_conditional(0.5, S2, pv(1, taus[i]), 0.25, 0.95), nB1[i])
    expect_equal(ssd_power(0.5, 0.8, S2, pv(0.5, taus[i]), 0.25, 0.95), npw[i])
    b <- ssd_budget(0.075, 0.5, 0.8, S2, pv(0, taus[i]), 0.25, 0.95)
    expect_equal(round(b$w, 3), wst[i])
    expect_equal(b$n, nst[i])
  }
  expect_equal(round(design_oc(2, S2, pv(1, 0.10), 0.25, 0.95)$type1, 3), 0.774)
})

test_that("Supplementary Table S7: fixed designs under misspecification", {
  pr <- pv(0.3896, 0.25)
  oc <- fixed_design_oc(2 / 167, 2 / 167, pr, 0.25, 0.95, 0.25)
  expect_equal(round(oc$reject, 3), 0.075)
  expect_equal(round(oc$bias, 3), 0.028)
  expect_equal(round(oc$rmse, 3), 0.103)
  expect_equal(round(oc$coverage, 3), 0.952)
  oc <- fixed_design_oc(2 / 167, 2 * 1.25^2 / 167, pr, 0.25, 0.95, 0.25)
  expect_equal(round(oc$reject, 3), 0.125)
  expect_equal(round(oc$coverage, 3), 0.891)
  p0 <- pv(0, 0.25)
  oc <- fixed_design_oc(2 / 199, 2 / 199, p0, 0.25, 0.95, 0.25)
  expect_lt(abs(oc$reject - 0.0497), 0.001)
  expect_lt(abs(oc$bias), 1e-3)
  expect_lt(abs(oc$coverage - 0.95), 0.002)
  oc <- fixed_design_oc(2 / 199, 2 * 1.25^2 / 199, p0, 0.25, 0.95, 0.25)
  expect_equal(round(oc$reject, 3), 0.094)
  expect_equal(round(oc$coverage, 3), 0.883)
})

test_that("Supplementary Table S8: effective sample sizes", {
  expect_equal(round(prior_ess(0.0725, S2), 1), 27.6)
  pr <- pv(0.3896, 0.25)
  dh <- c(0.50, 0.35, 0.25, 0.00)
  wt <- vapply(dh, function(d) posterior_summary(d, 2 / 167, pr)$w_tilde, numeric(1))
  expect_equal(round(wt, 3), c(0.876, 0.860, 0.828, 0.613))
  ess <- vapply(dh, function(d) posterior_ess_beyond(d, 2 / 167, pr, unit = 2, n = 167), numeric(1))
  expect_equal(round(ess, 1), c(23.7, 22.2, 19.1, -2.0))
  ps <- posterior_summary(0.4, 2 / 199, pv(0, 0.25))
  V <- 1 / (199 / 2 + 1 / 10)
  expect_equal(ps$mean, V * 0.4 * 199 / 2, tolerance = 1e-8)
  expect_equal(ps$var, V, tolerance = 1e-8)
  expect_equal(ps$lower, ps$mean - qnorm(0.975) * sqrt(V), tolerance = 1e-6)
})

test_that("Figure 2 and Section 3.3: dynamic borrowing at n = 63", {
  pr <- pv(0.5, 0.25)
  expect_equal(round(updated_weight(c(0.5, 0, -0.2), 2 / 63, pr), 2), c(0.91, 0.75, 0.48))
  expect_equal(round(posterior_prob(0, 2 / 63, pr, 0.25), 2), 0.21)
})

test_that("the type I error rate can decrease in the weight at very small n", {
  expect_equal(round(design_oc(2, S2, pv(0, 0.25), 0.25, 0.95)$type1, 3), 0.040)
  expect_equal(round(design_oc(2, S2, pv(1, 0.25), 0.25, 0.95)$type1, 3), 0.002)
})
