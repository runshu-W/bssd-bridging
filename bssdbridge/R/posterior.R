#' Updated weight of the informative component
#'
#' The posterior probability of the informative component given the local
#' estimate (Equation 8 of the paper). It depends on how well each component
#' predicts the observed estimate, as measured by its prior-predictive
#' density. The weights are computed on the log scale, so extreme estimates
#' cannot cause underflow of both densities.
#'
#' The updated weight is a posterior model probability. It is not a measure of
#' how much information was borrowed; see [posterior_ess_beyond()].
#'
#' @param delta_hat Local estimate (vector).
#' @param s2 Squared standard error of the local estimate (scalar, or a vector
#'   of the same length as `delta_hat`).
#' @param prior A [mix_prior()] object.
#' @return A numeric vector of updated weights.
#' @examples
#' prior <- bridge_prior(0.5, delta1 = 0.5, se1 = 0.1, tau = 0.25, v_f = 10)
#' updated_weight(c(0.5, 0, -0.2), s2 = 2 / 63, prior)   # 0.91, 0.75, 0.48
#' @export
updated_weight <- function(delta_hat, s2, prior) {
  .check_prior(prior)
  k <- max(length(delta_hat), length(s2))
  if (prior$w >= 1) return(rep(1, k))
  if (prior$w <= 0) return(rep(0, k))
  sg <- sqrt(prior$v_g + s2)
  sf <- sqrt(prior$v_f + s2)
  la <- log(prior$w) - 0.5 * ((delta_hat - prior$delta1) / sg)^2 - log(sg)
  lb <- log1p(-prior$w) - 0.5 * ((delta_hat - prior$delta_v) / sf)^2 - log(sf)
  m <- pmax(la, lb)
  ea <- exp(la - m)
  eb <- exp(lb - m)
  ea / (ea + eb)
}

#' Posterior probability of consistency
#'
#' Computes \eqn{\Pr(\delta_2 > \delta^* \mid \hat\delta_2)} under the robust
#' mixture prior and the normal working model (Equation 9 of the paper). The
#' bridging study declares consistency when this probability reaches the
#' threshold `eta`.
#'
#' @inheritParams updated_weight
#' @param delta_star Consistency margin, \eqn{\delta^* = \pi \delta_1}.
#' @return A numeric vector of posterior probabilities.
#' @examples
#' prior <- bridge_prior(0.5, delta1 = 0.5, se1 = 0.1, tau = 0.25, v_f = 10)
#' posterior_prob(c(0.5, 0), s2 = 2 / 63, prior, delta_star = 0.25)   # 0.951, 0.211
#' @export
posterior_prob <- function(delta_hat, s2, prior, delta_star) {
  wt <- updated_weight(delta_hat, s2, prior)
  comp <- function(m, v) {
    prec <- 1 / s2 + 1 / v
    mu <- (delta_hat / s2 + m / v) / prec
    stats::pnorm((delta_star - mu) * sqrt(prec), lower.tail = FALSE)
  }
  (1 - wt) * comp(prior$delta_v, prior$v_f) + wt * comp(prior$delta1, prior$v_g)
}

#' Summary of the mixture posterior
#'
#' Returns the updated weight, the component means and variances, the mean and
#' variance of the mixture posterior, and an equal-tailed credible interval
#' (Equations 6 to 8 of the paper).
#'
#' @param delta_hat Local estimate (a single number).
#' @param s2 Squared standard error of the local estimate.
#' @param prior A [mix_prior()] object.
#' @param level Level of the credible interval.
#' @param tol Tolerance of the quantile search.
#' @return A list with elements `w_tilde`, `m_f`, `V_f`, `m_g`, `V_g`, `mean`,
#'   `var`, `lower`, and `upper`.
#' @examples
#' prior <- bridge_prior(0.39, delta1 = 0.5, se1 = 0.1, tau = 0.25, v_f = 10)
#' str(posterior_summary(0.35, s2 = 2 / 167, prior))
#' @export
posterior_summary <- function(delta_hat, s2, prior, level = 0.95, tol = 1e-10) {
  .check_prior(prior)
  stopifnot(length(delta_hat) == 1, length(s2) == 1)
  wt <- updated_weight(delta_hat, s2, prior)
  Vf <- 1 / (1 / s2 + 1 / prior$v_f)
  Vg <- 1 / (1 / s2 + 1 / prior$v_g)
  mf <- Vf * (delta_hat / s2 + prior$delta_v / prior$v_f)
  mg <- Vg * (delta_hat / s2 + prior$delta1 / prior$v_g)
  mu <- (1 - wt) * mf + wt * mg
  v <- (1 - wt) * (Vf + mf^2) + wt * (Vg + mg^2) - mu^2
  cdf <- function(x) (1 - wt) * stats::pnorm((x - mf) / sqrt(Vf)) + wt * stats::pnorm((x - mg) / sqrt(Vg))
  quant <- function(p) {
    lo <- min(mf, mg) - 10 * sqrt(max(Vf, Vg))
    hi <- max(mf, mg) + 10 * sqrt(max(Vf, Vg))
    while (hi - lo > tol) {
      mid <- 0.5 * (lo + hi)
      if (cdf(mid) < p) lo <- mid else hi <- mid
    }
    hi
  }
  list(w_tilde = wt, m_f = mf, V_f = Vf, m_g = mg, V_g = Vg, mean = mu, var = v,
       lower = quant((1 - level) / 2), upper = quant((1 + level) / 2))
}
