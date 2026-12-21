#' Robust two-component mixture prior for the local treatment effect
#'
#' Builds the prior
#' \deqn{\pi(\delta_2) = (1 - w)\, N(\delta_v, v_f) + w\, N(\delta_1, v_g).}
#' The *informative* component \eqn{N(\delta_1, v_g)} carries the foreign
#' evidence. The *weakly informative* component \eqn{N(\delta_v, v_f)} is
#' centered at a neutral value and has a large variance. The prior weight
#' `w` can be read as the prior probability that the foreign evidence applies
#' locally.
#'
#' `bridge_prior()` builds the informative variance from the foreign standard
#' error and the between-region heterogeneity,
#' \eqn{v_g = s_1^2 + \tau^2} (Section 2.2 of the paper).
#'
#' @param w Prior weight of the informative component, in `[0, 1]`.
#' @param delta1 Foreign point estimate (center of the informative component).
#'   Effects are oriented so that larger values indicate benefit, for example
#'   `-log(HR)`.
#' @param v_g Variance of the informative component.
#' @param delta_v Center of the weakly informative component (default 0).
#' @param v_f Variance of the weakly informative component (large).
#' @param se1 Standard error of the foreign estimate.
#' @param tau Between-region heterogeneity: the anticipated standard deviation
#'   of the drift between the local and the foreign effect. A value of
#'   `0.25 * delta1` makes a drift of about 50 percent of the foreign effect the
#'   approximate 95 percent range.
#' @return An object of class `mix_prior`.
#' @examples
#' # Main scenario of the paper: delta1 = 0.5, sigma = 1, 200 per arm, tau = 0.25
#' prior <- bridge_prior(w = 0.5, delta1 = 0.5, se1 = sqrt(2 / 200), tau = 0.25, v_f = 10)
#' prior
#' @export
mix_prior <- function(w, delta1, v_g, delta_v = 0, v_f) {
  stopifnot(is.numeric(w), length(w) == 1, w >= 0, w <= 1,
            is.numeric(delta1), length(delta1) == 1,
            is.numeric(v_g), length(v_g) == 1, v_g > 0,
            is.numeric(delta_v), length(delta_v) == 1,
            is.numeric(v_f), length(v_f) == 1, v_f > 0)
  structure(list(w = w, delta_v = delta_v, v_f = v_f, delta1 = delta1, v_g = v_g),
            class = "mix_prior")
}

#' @rdname mix_prior
#' @export
bridge_prior <- function(w, delta1, se1, tau, delta_v = 0, v_f) {
  stopifnot(is.numeric(se1), se1 > 0, is.numeric(tau), tau >= 0)
  mix_prior(w = w, delta1 = delta1, v_g = se1^2 + tau^2, delta_v = delta_v, v_f = v_f)
}

#' @export
print.mix_prior <- function(x, digits = 4, ...) {
  cat("Robust mixture prior for the local effect\n")
  cat(sprintf("  informative component:        N(%s, %s)  weight w = %s\n",
              format(x$delta1, digits = digits), format(x$v_g, digits = digits),
              format(x$w, digits = digits)))
  cat(sprintf("  weakly informative component: N(%s, %s)  weight 1 - w = %s\n",
              format(x$delta_v, digits = digits), format(x$v_f, digits = digits),
              format(1 - x$w, digits = digits)))
  invisible(x)
}

# internal: copy of a prior with another weight
.set_weight <- function(prior, w) {
  prior$w <- w
  prior
}

.check_prior <- function(prior) {
  if (!inherits(prior, "mix_prior")) stop("`prior` must be created by mix_prior() or bridge_prior()", call. = FALSE)
  invisible(TRUE)
}
