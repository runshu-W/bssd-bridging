test_that("continuous simulation agrees with the analytic rates", {
  skip_on_cran()
  pr <- mix_prior(0.3896, delta1 = 0.5, v_g = 0.0725, delta_v = 0, v_f = 10)
  set.seed(20260908)
  r0 <- simulate_oc("continuous", 167, pr, 0.25, 0.95, delta_true = 0.25, nsim = 50000, sigma = 1)
  r1 <- simulate_oc("continuous", 167, pr, 0.25, 0.95, delta_true = 0.5, nsim = 50000, sigma = 1)
  expect_lt(abs(r0$analytic - 0.075), 0.001)
  expect_lt(abs(r0$empirical - r0$analytic), 0.005)
  expect_lt(abs(r1$empirical - r1$analytic), 0.008)
  expect_lt(abs(r0$var_ratio - 1), 0.01)
})

test_that("binary simulation: adequate with moderate counts, conservative with sparse cells", {
  skip_on_cran()
  th1 <- -log(0.55)
  pT1 <- function(pC) { o <- pC / (1 - pC) * 0.55; o / (1 + o) }
  mk <- function(pC) mix_prior(0.5, delta1 = th1, v_g = (1 / (pT1(pC) * (1 - pT1(pC))) + 1 / (pC * (1 - pC))) / 500 + (0.25 * th1)^2,
                               delta_v = 0, v_f = 10)
  set.seed(2)
  r <- simulate_oc("binary", 100, mk(0.30), 0.5 * th1, 0.95, delta_true = 0.5 * th1, nsim = 50000, p_c = 0.30)
  expect_lt(abs(r$analytic - 0.143), 0.002)
  expect_lt(abs(r$empirical - r$analytic), 0.01)
  r <- simulate_oc("binary", 50, mk(0.10), 0.5 * th1, 0.95, delta_true = 0.5 * th1, nsim = 50000, p_c = 0.10)
  expect_lt(abs(r$analytic - 0.040), 0.002)
  expect_lt(r$empirical, 0.02)
})

test_that("time-to-event simulation runs and is close to the analytic rate", {
  skip_on_cran()
  th1 <- -log(0.55)
  pr <- mix_prior(0.5, delta1 = th1, v_g = 4 / 300 + (0.25 * th1)^2, delta_v = 0, v_f = 10)
  set.seed(3)
  r <- simulate_oc("tte", 75, pr, 0.5 * th1, 0.95, delta_true = th1, nsim = 3000, allocation = 1, censored = 0.3)
  expect_lt(abs(r$analytic - 0.655), 0.002)
  expect_lt(abs(r$empirical - r$analytic), 0.04)
  expect_lt(abs(r$var_ratio - 1), 0.1)
})
