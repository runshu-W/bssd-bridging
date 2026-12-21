lam1 <- 0.69
s1 <- (log(0.87) - log(0.55)) / (2 * 1.96)
tau <- 0.25 * abs(log(lam1))
star <- lam1^0.5
design <- lam1^0.8
gp <- function(w) gamma_mix_prior(w, lam1, s1^2, tau^2, 10)

test_that("moment matching on the log scale", {
  g <- fit_gamma_log(0.69, 0.0223)
  expect_equal(trigamma(g[["shape"]]), 0.0223, tolerance = 1e-9)
  expect_equal(digamma(g[["shape"]]) - log(g[["rate"]]), log(0.69), tolerance = 1e-9)
  pr <- gp(0.5)
  expect_equal(round(c(pr$a_g, pr$b_g), 2), c(45.36, 65.02))
  expect_equal(round(c(pr$a_f, pr$b_f), 3), c(0.335, 0.044))
})

test_that("worked example of Supplementary Section S2", {
  expect_equal(vapply(c(0, 0.5, 1), function(w) surv_ssd_conditional(design, gp(w), star, 0.95), numeric(1)), c(210, 110, 100))
  expect_equal(vapply(c(0, 0.5, 1), function(w) surv_ssd_normal(design, lam1, s1^2, tau^2, w, star, 0.95), numeric(1)), c(219, 119, 108))
  expect_equal(surv_ssd_conditional(design, gp(0.5), lam1^0.25, 0.95), 8)
  expect_equal(surv_ssd_normal(design, lam1, s1^2, tau^2, 0.5, lam1^0.25, 0.95), 10)
})

test_that("exact power-calibrated numbers of events", {
  skip_on_cran()
  D <- vapply(c(0, 0.5, 1), function(w) surv_ssd_power(design, 0.8, gp(w), star, 0.95), numeric(1))
  expect_equal(D, c(499, 382, 372))
  a <- vapply(1:3, function(i) surv_alpha_exact(D[i], gp(c(0, 0.5, 1)[i]), star, 0.95), numeric(1))
  expect_equal(round(a, 3), c(0.049, 0.090, 0.095))
  expect_gte(surv_power_exact(499, gp(0), star, 0.95, design), 0.8)
  expect_lt(surv_power_exact(498, gp(0), star, 0.95, design), 0.8)
})

test_that("smaller lambda is benefit", {
  pr <- gamma_mix_prior(0.5, 0.69, 0.014, 0.009, 10)
  expect_gt(surv_posterior_prob(500, 500 / 0.74, pr, 0.83), surv_posterior_prob(50, 50 / 0.74, pr, 0.83))
})

test_that("log-normal prior and baseline sensitivity", {
  skip_on_cran()
  expect_equal(surv_ssd_lognormal(design, lam1, s1^2, tau^2, 0.5, lam1^0.25, 0.95, grid_pts = 40001), 8)
  res <- surv_baseline_sensitivity(382, gp(0.5), star, 0.95, design, c(0.9, 1, 1.1))
  expect_lt(abs(res$alpha[2] - 0.090), 0.002)
  expect_lt(abs(res$power[2] - 0.80), 0.005)
  expect_gt(res$alpha[1], 0.5)
  expect_lt(res$power[3], 0.3)
  # baseline variance propagated on the normal working scale (Table S10)
  expect_true(is.na(surv_ssd_normal(design, lam1, s1^2, tau^2, 0, star, 0.95, d_C = 178, D_max = 20000)))
  expect_equal(surv_ssd_normal(design, lam1, s1^2, tau^2, 0, star, 0.95, d_C = 500), 389)
  expect_equal(surv_ssd_normal(design, lam1, s1^2, tau^2, 0.5, star, 0.95, d_C = 178), 354)
})
