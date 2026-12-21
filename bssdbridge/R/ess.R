#' Effective sample sizes
#'
#' `prior_ess()` gives the variance-ratio effective sample size (ESS) of a
#' normal prior component, in the units of the local design: the prior
#' information expressed as a number of local patients per arm, or of events.
#' `posterior_ess_beyond()` gives the information that the mixture posterior
#' carries beyond the local data, `unit / Var(delta2 | delta_hat) - n`.
#'
#' The posterior quantity equals the ESS of the informative component under
#' full agreement. It can be negative under prior-data conflict, when the
#' bimodal mixture posterior is wider than the likelihood alone. This is why
#' the updated weight is not a measure of how much was borrowed.
#'
#' @param v Variance of the prior component, for example `prior$v_g`.
#' @param unit Sampling variance contributed by one design unit: `2 * sigma^2`
#'   for one patient per arm with a continuous endpoint, 4 for one event at 1:1
#'   allocation, 4.5 at 2:1. A variance function such as [s2_continuous()] can
#'   be passed instead.
#' @param delta_hat Local estimate.
#' @param s2 Squared standard error of the local estimate.
#' @param prior A [mix_prior()] object.
#' @param n Design quantity of the local study.
#' @return A number.
#' @examples
#' prior_ess(0.0725, s2_continuous(1))                 # 27.6 patients per arm
#' prior <- bridge_prior(0.39, delta1 = 0.5, se1 = 0.1, tau = 0.25, v_f = 10)
#' posterior_ess_beyond(0.5, 2 / 167, prior, unit = 2, n = 167)   # +23.7
#' posterior_ess_beyond(0.0, 2 / 167, prior, unit = 2, n = 167)   # -2.0
#' @export
prior_ess <- function(v, unit) {
  .unit(unit) / v
}

#' @rdname prior_ess
#' @export
posterior_ess_beyond <- function(delta_hat, s2, prior, unit, n) {
  .unit(unit) / posterior_summary(delta_hat, s2, prior)$var - n
}

.unit <- function(unit) {
  if (is.function(unit)) {
    u <- attr(unit, "unit")
    if (is.null(u)) u <- unit(1)
    return(u)
  }
  unit
}
