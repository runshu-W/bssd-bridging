#' Exact gamma-mixture model for single-arm survival bridging
#'
#' Functions for the exact conjugate model of Supplementary Section S2 of the
#' paper. The foreign control survival function \eqn{S_0} is treated as fixed.
#' Treated patients satisfy \eqn{S_{trt}(t) = S_0(t)^{\lambda}}, so smaller
#' \eqn{\lambda} means benefit. With \eqn{u_j = -\log S_0(t_j)}, the data
#' reduce to the number of events `D` and the total transformed exposure `U`,
#' and the likelihood is \eqn{\lambda^D e^{-\lambda U}}.
#'
#' * `fit_gamma_log()` returns the gamma distribution whose log has a given
#'   center and variance (moment matching on the log scale).
#' * `gamma_mix_prior()` builds the mixture prior
#'   \eqn{w\, Ga(a_g, b_g) + (1 - w)\, Ga(a_f, b_f)}. The informative
#'   component is centered at the foreign hazard ratio with log-scale variance
#'   \eqn{s_1^2 + \tau^2}. The weakly informative component is centered at 1.
#' * `surv_posterior_prob()` gives \eqn{\Pr(\lambda < \lambda^* \mid D, U)}.
#' * `surv_ssd_conditional()` gives the smallest number of events at which the
#'   design value would be decisive, with the plug-in exposure
#'   \eqn{U(D) = D/\tilde\lambda}.
#' * `surv_power_exact()` and `surv_ssd_power()` give the exact power and the
#'   exact power-calibrated number of events under complete follow-up, when
#'   \eqn{U \mid \lambda \sim Ga(D, \lambda)}.
#' * `surv_alpha_exact()` gives the type I error rate at the margin.
#'
#' The error control of this model is conditional on the foreign baseline.
#' See [surv_baseline_sensitivity()] before using it.
#'
#' @param center Center on the original scale (the log has mean `log(center)`).
#' @param log_var Variance on the log scale.
#' @param w Prior weight of the informative component.
#' @param lambda1 Foreign hazard ratio estimate.
#' @param s1sq Squared standard error of `log(lambda1)`.
#' @param tausq Squared between-region heterogeneity on the log scale.
#' @param v_f Log-scale variance of the weakly informative component.
#' @param D Number of events (vector for `surv_posterior_prob()`).
#' @param U Total transformed exposure.
#' @param prior A `gamma_mix_prior` object.
#' @param lambda_star Margin on the hazard ratio scale,
#'   \eqn{\lambda^* = \lambda_1^{\pi}}.
#' @param eta Threshold for the posterior probability.
#' @param design_lambda Design value of the hazard ratio.
#' @param lambda_a Assumed true hazard ratio for the power calculation.
#' @param lambda_true True hazard ratio.
#' @param power Target power.
#' @param D_min,D_max Search range for the number of events.
#' @return `fit_gamma_log()` returns a vector with elements `shape` and
#'   `rate`. `gamma_mix_prior()` returns an object of class `gamma_mix_prior`.
#'   The other functions return a probability or a number of events.
#' @examples
#' lam1 <- 0.69
#' s1 <- log(0.87 / 0.55) / (2 * 1.96)
#' tau <- 0.25 * abs(log(lam1))
#' prior <- gamma_mix_prior(0.5, lam1, s1^2, tau^2)
#' surv_ssd_conditional(lam1^0.8, prior, lambda_star = lam1^0.5, eta = 0.95)   # 110
#' \donttest{
#' surv_ssd_power(lam1^0.8, 0.8, prior, lambda_star = lam1^0.5, eta = 0.95)    # 382
#' }
#' @name survival_exact
NULL

.trigamma_inv <- function(v, tol = 1e-12, iters = 200) {
  if (v <= 0) stop("target variance must be positive", call. = FALSE)
  lo <- 1e-8
  hi <- 1
  while (trigamma(hi) > v) hi <- hi * 2
  while (trigamma(lo) < v) lo <- lo / 2
  for (i in seq_len(iters)) {
    mid <- 0.5 * (lo + hi)
    if (trigamma(mid) > v) lo <- mid else hi <- mid
    if (hi - lo < tol * max(1, lo)) break
  }
  0.5 * (lo + hi)
}

#' @rdname survival_exact
#' @export
fit_gamma_log <- function(center, log_var) {
  a <- .trigamma_inv(log_var)
  c(shape = a, rate = exp(digamma(a)) / center)
}

#' @rdname survival_exact
#' @export
gamma_mix_prior <- function(w, lambda1, s1sq, tausq, v_f = 10) {
  stopifnot(w >= 0, w <= 1, lambda1 > 0)
  g <- fit_gamma_log(lambda1, s1sq + tausq)
  f <- fit_gamma_log(1, v_f)
  structure(list(w = w, a_g = g[["shape"]], b_g = g[["rate"]], a_f = f[["shape"]], b_f = f[["rate"]]),
            class = "gamma_mix_prior")
}

#' @export
print.gamma_mix_prior <- function(x, digits = 4, ...) {
  cat(sprintf("Gamma mixture prior: %s Ga(%s, %s) + %s Ga(%s, %s)\n", format(x$w, digits = digits),
              format(x$a_g, digits = digits), format(x$b_g, digits = digits), format(1 - x$w, digits = digits),
              format(x$a_f, digits = digits), format(x$b_f, digits = digits)))
  invisible(x)
}

.log_marglik <- function(a, b, D, U) a * log(b) + lgamma(a + D) - lgamma(a) - (a + D) * log(b + U)

#' @rdname survival_exact
#' @export
surv_posterior_prob <- function(D, U, prior, lambda_star) {
  if (!inherits(prior, "gamma_mix_prior")) stop("`prior` must be created by gamma_mix_prior()", call. = FALSE)
  if (prior$w >= 1) {
    wt <- 1
  } else if (prior$w <= 0) {
    wt <- 0
  } else {
    la <- log(prior$w) + .log_marglik(prior$a_g, prior$b_g, D, U)
    lb <- log1p(-prior$w) + .log_marglik(prior$a_f, prior$b_f, D, U)
    m <- pmax(la, lb)
    ea <- exp(la - m)
    eb <- exp(lb - m)
    wt <- ea / (ea + eb)
  }
  pg <- stats::pgamma(lambda_star, shape = prior$a_g + D, rate = prior$b_g + U)
  pf <- stats::pgamma(lambda_star, shape = prior$a_f + D, rate = prior$b_f + U)
  wt * pg + (1 - wt) * pf
}

#' @rdname survival_exact
#' @export
surv_ssd_conditional <- function(design_lambda, prior, lambda_star, eta, D_min = 1, D_max = 1e5) {
  crit <- function(D) surv_posterior_prob(D, D / design_lambda, prior, lambda_star)
  .find_min_n(crit, eta, D_min, D_max)
}

# smallest exposure u with Pr(lambda < lambda_star | D, u) >= eta; vectorized over D
.u_boundary <- function(D, prior, lambda_star, eta, tol = 1e-10) {
  lo <- rep(1e-12, length(D))
  hi <- pmax(1, 10 * D / lambda_star)
  bad <- surv_posterior_prob(D, hi, prior, lambda_star) < eta
  it <- 0
  while (any(bad)) {
    it <- it + 1
    if (it > 200) stop("the region of consistency is not reached over the searched range", call. = FALSE)
    hi[bad] <- 2 * hi[bad]
    bad[bad] <- surv_posterior_prob(D[bad], hi[bad], prior, lambda_star) < eta
  }
  it <- 0
  while (any(hi - lo > tol * pmax(1, hi)) && it < 300) {
    it <- it + 1
    mid <- 0.5 * (lo + hi)
    up <- surv_posterior_prob(D, mid, prior, lambda_star) >= eta
    hi[up] <- mid[up]
    lo[!up] <- mid[!up]
  }
  hi
}

#' @rdname survival_exact
#' @export
surv_power_exact <- function(D, prior, lambda_star, eta, lambda_true) {
  u <- .u_boundary(D, prior, lambda_star, eta)
  stats::pgamma(u, shape = D, rate = lambda_true, lower.tail = FALSE)
}

#' @rdname survival_exact
#' @export
surv_alpha_exact <- function(D, prior, lambda_star, eta) {
  surv_power_exact(D, prior, lambda_star, eta, lambda_true = lambda_star)
}

#' @rdname survival_exact
#' @export
surv_ssd_power <- function(lambda_a, power, prior, lambda_star, eta, D_min = 1, D_max = 1e5) {
  crit <- function(D) surv_power_exact(D, prior, lambda_star, eta, lambda_a)
  .find_min_n(crit, power, D_min, D_max, chunk = 2000L)
}

#' Comparisons and sensitivity analyses for the exact survival model
#'
#' * `surv_ssd_normal()` gives the conditional number of events under the
#'   one-sample normal working model on the \eqn{-\log\lambda} scale, with
#'   \eqn{s^2(D) = 1/D + 1/d_C}. With `d_C = Inf` the baseline is treated as
#'   fixed. A finite `d_C` propagates the sampling variance of a baseline
#'   estimated from `d_C` control events.
#' * `surv_ssd_lognormal()` combines the exact exponential likelihood with a
#'   log-normal mixture prior that has the same log-scale centers and
#'   variances. Together with [surv_ssd_conditional()] and `surv_ssd_normal()`
#'   it separates the effect of the prior family from the effect of the
#'   likelihood approximation.
#' * `surv_baseline_sensitivity()` gives the realized type I error rate and
#'   power of a fixed exact design when the true local control hazard is `c`
#'   times the foreign baseline.
#'
#' @inheritParams survival_exact
#' @param d_C Number of foreign control events behind the baseline (`Inf` for
#'   a fixed baseline).
#' @param grid_pts Number of grid points for the numerical integration.
#' @param D_max Upper end of the search range for the number of events.
#' @param scale_factors Vector of factors `c` by which the true local control
#'   hazard differs from the foreign baseline.
#' @return `surv_ssd_normal()` and `surv_ssd_lognormal()` return a number of
#'   events (`NA` if the criterion cannot be met). `surv_baseline_sensitivity()`
#'   returns a data frame with columns `c`, `alpha`, and `power`.
#' @examples
#' lam1 <- 0.69
#' s1 <- log(0.87 / 0.55) / (2 * 1.96)
#' tau <- 0.25 * abs(log(lam1))
#' surv_ssd_normal(lam1^0.8, lam1, s1^2, tau^2, w = 0.5, lambda_star = lam1^0.5, eta = 0.95)   # 119
#' \donttest{
#' prior <- gamma_mix_prior(0.5, lam1, s1^2, tau^2)
#' surv_baseline_sensitivity(382, prior, lam1^0.5, 0.95, lam1^0.8, c(0.9, 1, 1.1))
#' }
#' @name survival_sensitivity
NULL

#' @rdname survival_sensitivity
#' @export
surv_ssd_normal <- function(design_lambda, lambda1, s1sq, tausq, w, lambda_star, eta,
                            v_f = 10, d_C = Inf, D_max = 1e5) {
  prior <- mix_prior(w, delta1 = -log(lambda1), v_g = s1sq + tausq, delta_v = 0, v_f = v_f)
  ssd_conditional(-log(design_lambda), function(D) 1 / D + 1 / d_C, prior, -log(lambda_star), eta,
                  n_min = 1, n_max = D_max)
}

#' @rdname survival_sensitivity
#' @export
surv_ssd_lognormal <- function(design_lambda, lambda1, s1sq, tausq, w, lambda_star, eta,
                               v_f = 10, D_max = 2000, grid_pts = 200001) {
  lse <- function(x) {
    m <- max(x)
    m + log(sum(exp(x - m)))
  }
  g <- seq(-25, 8, length.out = grid_pts)
  ldx <- log(g[2] - g[1])
  lam <- exp(g)
  lp_g <- -0.5 * (g - log(lambda1))^2 / (s1sq + tausq)
  lp_f <- -0.5 * g^2 / v_f
  lp_g <- lp_g - (lse(lp_g) + ldx)
  lp_f <- lp_f - (lse(lp_f) + ldx)
  below <- g < log(lambda_star)
  crit <- function(D) {
    U <- D / design_lambda
    ll <- D * g - lam * U
    lml_g <- lse(ll + lp_g) + ldx
    lml_f <- lse(ll + lp_f) + ldx
    wt <- if (w >= 1) 1 else if (w <= 0) 0 else 1 / (1 + exp(log1p(-w) + lml_f - log(w) - lml_g))
    tail_g <- exp(lse((ll + lp_g)[below]) + ldx - lml_g)
    tail_f <- exp(lse((ll + lp_f)[below]) + ldx - lml_f)
    wt * tail_g + (1 - wt) * tail_f
  }
  for (D in seq_len(D_max)) if (crit(D) >= eta) return(D)
  NA_integer_
}

#' @rdname survival_sensitivity
#' @export
surv_baseline_sensitivity <- function(D, prior, lambda_star, eta, lambda_a, scale_factors) {
  u <- .u_boundary(D, prior, lambda_star, eta)
  data.frame(
    c = scale_factors,
    alpha = stats::pgamma(u, shape = D, rate = scale_factors * lambda_star, lower.tail = FALSE),
    power = stats::pgamma(u, shape = D, rate = scale_factors * lambda_a, lower.tail = FALSE))
}
