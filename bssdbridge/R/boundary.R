#' Rejection boundary of the decision rule
#'
#' The rule "declare consistency if
#' \eqn{\Pr(\delta_2 > \delta^* \mid \hat\delta_2) \ge \eta}" declares
#' consistency exactly when the local estimate exceeds a boundary \eqn{b(n)}.
#' The posterior probability is strictly increasing in the estimate for every
#' prior, because the known-variance normal likelihood has a monotone
#' likelihood ratio (Supplementary Section S1 of the paper). The boundary is
#' therefore well defined and is found by bisection. The function is
#' vectorized over `s2`.
#'
#' @param s2 Squared standard error of the local estimate (vector).
#' @param prior A [mix_prior()] object.
#' @param delta_star Consistency margin.
#' @param eta Threshold for the posterior probability of consistency.
#' @param tol Absolute tolerance of the bisection.
#' @return The smallest estimate at which the rule declares consistency, one
#'   value per element of `s2`.
#' @examples
#' prior <- bridge_prior(0.5, delta1 = 0.5, se1 = 0.1, tau = 0.25, v_f = 10)
#' rejection_boundary(2 / 165, prior, delta_star = 0.25, eta = 0.95)
#' @export
rejection_boundary <- function(s2, prior, delta_star, eta, tol = 1e-10) {
  .check_prior(prior)
  s2 <- as.numeric(s2)
  span <- 50 * pmax(1, sqrt(s2), sqrt(prior$v_g), abs(prior$delta1), abs(prior$delta_v), abs(delta_star))
  lo <- delta_star - span
  hi <- delta_star + span
  bad <- posterior_prob(lo, s2, prior, delta_star) >= eta
  it <- 0
  while (any(bad)) {
    it <- it + 1
    if (it > 60) stop("posterior probability stays >= eta over the whole searched range: ",
                      "the criterion is degenerate (the prior alone satisfies it)", call. = FALSE)
    span[bad] <- 2 * span[bad]
    lo[bad] <- delta_star - span[bad]
    bad[bad] <- posterior_prob(lo[bad], s2[bad], prior, delta_star) >= eta
  }
  bad <- posterior_prob(hi, s2, prior, delta_star) < eta
  it <- 0
  while (any(bad)) {
    it <- it + 1
    if (it > 60) stop("posterior probability stays < eta over the whole searched range: ",
                      "no rejection boundary exists", call. = FALSE)
    span[bad] <- 2 * span[bad]
    hi[bad] <- delta_star + span[bad]
    bad[bad] <- posterior_prob(hi[bad], s2[bad], prior, delta_star) < eta
  }
  it <- 0
  while (max(hi - lo) > tol && it < 200) {
    it <- it + 1
    mid <- 0.5 * (lo + hi)
    up <- posterior_prob(mid, s2, prior, delta_star) >= eta
    hi[up] <- mid[up]
    lo[!up] <- mid[!up]
  }
  hi
}

#' Frequentist operating characteristics of a design
#'
#' Returns the rejection boundary, the type I error rate at the margin (the
#' probability of declaring consistency when the local effect equals the
#' margin), and the probability of declaring consistency at other true local
#' effects. All values are exact under the normal working model.
#'
#' @param n Design quantity: patients per arm, or total events for a
#'   time-to-event endpoint.
#' @param s2_fun Function giving the squared standard error for a design
#'   quantity, for example [s2_continuous()].
#' @inheritParams rejection_boundary
#' @param delta_true Optional vector of true local effects at which the
#'   probability of declaring consistency (power) is returned.
#' @return A list with elements `boundary`, `type1`, and `power` (one value per
#'   element of `delta_true`).
#' @examples
#' prior <- bridge_prior(0.5, delta1 = 0.5, se1 = 0.1, tau = 0.25, v_f = 10)
#' design_oc(165, s2_continuous(1), prior, delta_star = 0.25, eta = 0.95, delta_true = 0.5)
#' @export
design_oc <- function(n, s2_fun, prior, delta_star, eta, delta_true = NULL) {
  stopifnot(length(n) == 1)
  s2 <- s2_fun(n)
  b <- rejection_boundary(s2, prior, delta_star, eta)
  s <- sqrt(s2)
  out <- list(boundary = b,
              type1 = stats::pnorm((b - delta_star) / s, lower.tail = FALSE))
  if (!is.null(delta_true)) {
    out$power <- stats::pnorm((b - delta_true) / s, lower.tail = FALSE)
    if (!is.null(names(delta_true))) names(out$power) <- names(delta_true)
  }
  out
}

#' Predictive probability of success (assurance)
#'
#' The probability of declaring consistency, averaged over a normal design
#' prior for the true local effect. The paper uses the heterogeneity-aware
#' design prior \eqn{N(\delta_1, s_1^2 + \tau^2)}. A design prior that omits
#' the heterogeneity overstates the result.
#'
#' @inheritParams design_oc
#' @param design_mean,design_var Mean and variance of the normal design prior.
#' @param nq Number of quadrature points.
#' @return The predictive probability of success.
#' @examples
#' prior <- bridge_prior(0.5, delta1 = 0.5, se1 = 0.1, tau = 0.25, v_f = 10)
#' ppos(165, s2_continuous(1), prior, 0.25, 0.95, design_mean = 0.5, design_var = 0.0725)
#' @export
ppos <- function(n, s2_fun, prior, delta_star, eta, design_mean, design_var, nq = 4001) {
  s2 <- s2_fun(n)
  b <- rejection_boundary(s2, prior, delta_star, eta)
  z <- seq(-6, 6, length.out = nq)
  delta <- design_mean + sqrt(design_var) * z
  wts <- stats::dnorm(z)
  wts <- wts / sum(wts)
  sum(wts * stats::pnorm((b - delta) / sqrt(s2), lower.tail = FALSE))
}

#' Frequentist benchmark for the consistency test
#'
#' `freq_n()` gives the design quantity (not rounded) of a one-sided
#' level-`alpha` test of \eqn{H_0: \delta_2 \le \delta^*} with the target
#' power at the assumed local effect (Equation 3 of the paper). `freq_power()`
#' gives the probability that this test rejects at a true local effect.
#'
#' @param alpha One-sided significance level.
#' @param power Target power.
#' @param delta_a Assumed local effect.
#' @param delta_star Consistency margin.
#' @param s2_fun Variance function such as [s2_continuous()], or a single
#'   number giving the sampling variance contributed by one design unit.
#' @param n Design quantity.
#' @param delta_true True local effect.
#' @return A number.
#' @examples
#' freq_n(0.05, 0.8, delta_a = 0.5, delta_star = 0.25, s2_continuous(1))    # 197.8
#' freq_n(0.075, 0.8, delta_a = 0.5, delta_star = 0.25, s2_continuous(1))   # 166.5
#' @export
freq_n <- function(alpha, power, delta_a, delta_star, s2_fun) {
  unit <- if (is.function(s2_fun)) attr(s2_fun, "unit") else s2_fun
  if (is.null(unit)) unit <- s2_fun(1)
  unit * (stats::qnorm(1 - alpha) + stats::qnorm(power))^2 / (delta_a - delta_star)^2
}

#' @rdname freq_n
#' @export
freq_power <- function(n, alpha, delta_true, delta_star, s2_fun) {
  s <- sqrt(s2_fun(n))
  b <- delta_star + stats::qnorm(1 - alpha) * s
  stats::pnorm((b - delta_true) / s, lower.tail = FALSE)
}
