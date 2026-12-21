test_that("retrospective examples reproduce the paper", {
  skip_on_cran()
  exp <- list(
    sitagliptin = list(n0 = 180, a0 = 0.049, n5 = 101, a5 = 0.152, w = 0.102, n = 151, ess = 35.2, nf = 150.1),
    lenvatinib  = list(n0 = 129, a0 = 0.048, n5 = 80,  a5 = 0.129, w = 0.169, n = 107, ess = 25.6, nf = 106.8),
    olmesartan  = list(n0 = 115, a0 = 0.049, n5 = 77,  a5 = 0.114, w = 0.158, n = 96,  ess = 17.1, nf = 95.6),
    sorafenib   = list(n0 = 2247, a0 = 0.050, n5 = 1731, a5 = 0.090, w = 0.136, n = 1890, ess = 201.9, nf = 1889.7))
  for (nm in names(exp)) {
    e <- exp[[nm]]
    d0 <- case_design(nm, w = 0)
    d5 <- case_design(nm, w = 0.5)
    db <- case_design(nm)
    expect_equal(d0$n, e$n0, info = nm)
    expect_equal(round(d0$alpha, 3), e$a0, info = nm)
    expect_equal(d5$n, e$n5, info = nm)
    expect_equal(round(d5$alpha, 3), e$a5, info = nm)
    expect_equal(round(db$w, 3), e$w, info = nm)
    expect_equal(db$n, e$n, info = nm)
    expect_equal(db$switches, 1, info = nm)
    expect_equal(round(db$ess, 1), e$ess, info = nm)
    expect_equal(round(freq_n(0.075, 0.8, db$delta_a, db$delta_star, db$s2_fun), 1), e$nf, info = nm)
  }
})

test_that("lenvatinib: retrospective posterior and power at the early stop", {
  cs <- bridge_cases()$lenvatinib
  pr <- bridge_prior(0.169, cs$delta1, cs$se1, 0.25 * cs$delta1, v_f = 10)
  an <- analyze_bridge(-log(0.16), log(0.26 / 0.10) / (2 * qnorm(0.975)), pr, delta_star = 0.5 * cs$delta1, eta = 0.95)
  expect_gt(an$prob, 0.999)
  expect_equal(round(an$w_tilde, 2), 0.57)
  pr15 <- bridge_prior(0.146, cs$delta1, cs$se1, 0.25 * cs$delta1, v_f = 10)
  oc <- design_oc(76, cs$s2_fun, pr15, 0.5 * cs$delta1, 0.95, delta_true = c(0.8, 1) * cs$delta1)
  expect_equal(round(oc$power, 2), c(0.69, 0.96))
  expect_equal(round(oc$type1, 3), 0.075)
})

test_that("sorafenib: posterior probability at the observed local estimate", {
  cs <- bridge_cases()$sorafenib
  dh <- -log(0.68)
  se <- log(0.93 / 0.50) / (2 * qnorm(0.975))
  p <- function(w) posterior_prob(dh, se^2, bridge_prior(w, cs$delta1, cs$se1, 0.25 * cs$delta1, v_f = 10), 0.5 * cs$delta1)
  expect_equal(round(p(0), 3), 0.896)
  expect_equal(round(p(0.5), 3), 0.958)
})
