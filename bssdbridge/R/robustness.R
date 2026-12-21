# internal: nodes and weights of the Gauss-Hermite rule for the standard normal
# weight function (Golub-Welsch); weights sum to one
.gauss_hermite <- function(nq) {
  i <- seq_len(nq - 1)
  J <- matrix(0, nq, nq)
  J[cbind(i, i + 1)] <- sqrt(i)
  J[cbind(i + 1, i)] <- sqrt(i)
  e <- eigen(J, symmetric = TRUE)
  o <- order(e$values)
  list(x = e$values[o], w = e$vectors[1, o]^2)
}

#' Operating characteristics of a fixed design under misspecification
#'
#' The rejection boundary is computed under the design sampling variance
#' `s2_design`, the value written into the protocol. The local estimate is
#' then generated from \eqn{N(\delta_{true}, s2_{true})}. The function returns
#' the probability of declaring consistency, and the bias, root mean squared
#' error, and credible-interval coverage of the posterior mean and interval as
#' estimators of the true local effect.
#'
#' Bias and root mean squared error use Gauss-Hermite quadrature. Coverage is
#' exact: the posterior quantiles are increasing in the estimate, so the
#' interval covers the truth exactly when the estimate lies in an interval
#' whose end points are found by bisection.
#'
#' @param s2_design Squared standard error assumed at the design stage.
#' @param s2_true True squared standard error of the local estimate.
#' @param prior A [mix_prior()] object.
#' @param delta_star Consistency margin.
#' @param eta Threshold for the posterior probability of consistency.
#' @param delta_true True local effect.
#' @param level Level of the credible interval.
#' @param nq Number of quadrature points.
#' @param unit,n Optional. The sampling variance contributed by one design
#'   unit (or a variance function such as [s2_continuous()]) and the design
#'   quantity. When both are given, the result also contains `ess_beyond`, the
#'   expected information that the posterior carries beyond the local data
#'   (see [posterior_ess_beyond()]), averaged over the sampling distribution of
#'   the estimate.
#' @return A list with elements `boundary`, `reject`, `bias`, `rmse`, and
#'   `coverage` (and `ess_beyond` when `unit` and `n` are given).
#' @examples
#' prior <- bridge_prior(0.39, delta1 = 0.5, se1 = 0.1, tau = 0.25, v_f = 10)
#' # true sigma = 1.25 instead of 1, truth at the margin
#' fixed_design_oc(2 / 167, 2 * 1.25^2 / 167, prior, 0.25, 0.95, delta_true = 0.25)
#' @export
fixed_design_oc <- function(s2_design, s2_true, prior, delta_star, eta, delta_true,
                            level = 0.95, nq = 120, unit = NULL, n = NULL) {
  .check_prior(prior)
  b <- rejection_boundary(s2_design, prior, delta_star, eta)
  s_true <- sqrt(s2_true)
  rej <- stats::pnorm((b - delta_true) / s_true, lower.tail = FALSE)
  gh <- .gauss_hermite(nq)
  dh <- delta_true + s_true * gh$x
  wt <- updated_weight(dh, s2_design, prior)
  Vf <- 1 / (1 / s2_design + 1 / prior$v_f)
  Vg <- 1 / (1 / s2_design + 1 / prior$v_g)
  mf <- Vf * (dh / s2_design + prior$delta_v / prior$v_f)
  mg <- Vg * (dh / s2_design + prior$delta1 / prior$v_g)
  pm <- (1 - wt) * mf + wt * mg
  err <- pm - delta_true
  bias <- sum(gh$w * err)
  rmse <- sqrt(sum(gh$w * err^2))
  cdf_at_truth <- function(d) {
    w1 <- updated_weight(d, s2_design, prior)
    m1 <- Vf * (d / s2_design + prior$delta_v / prior$v_f)
    m2 <- Vg * (d / s2_design + prior$delta1 / prior$v_g)
    (1 - w1) * stats::pnorm((delta_true - m1) / sqrt(Vf)) + w1 * stats::pnorm((delta_true - m2) / sqrt(Vg))
  }
  solve <- function(target) {
    lo <- delta_true - 50 * s_true - 50
    hi <- delta_true + 50 * s_true + 50
    for (i in 1:200) {
      mid <- 0.5 * (lo + hi)
      if (cdf_at_truth(mid) > target) lo <- mid else hi <- mid
    }
    hi
  }
  d_hi <- solve((1 - level) / 2)
  d_lo <- solve((1 + level) / 2)
  cov <- stats::pnorm((d_hi - delta_true) / s_true) - stats::pnorm((d_lo - delta_true) / s_true)
  out <- list(boundary = b, reject = rej, bias = bias, rmse = rmse, coverage = cov)
  if (!is.null(unit) && !is.null(n)) {
    pv <- (1 - wt) * (Vf + mf^2) + wt * (Vg + mg^2) - pm^2
    out$ess_beyond <- sum(gh$w * (.unit(unit) / pv - n))
  }
  out
}
