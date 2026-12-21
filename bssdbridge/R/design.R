#' Design a bridging study in one call
#'
#' Builds the robust mixture prior from the foreign trial, finds the sample
#' size, and reports the operating characteristics. With `w = NULL` (the
#' default) the function returns the budgeted design: the largest prior weight
#' whose power-calibrated design keeps the type I error rate within the error
#' budget `alpha_max`, with its sample size. With a fixed `w` it returns the
#' power-calibrated design at that weight.
#'
#' @param delta1 Foreign point estimate, oriented so that larger values
#'   indicate benefit (for a hazard ratio use `-log(HR)`).
#' @param se1 Standard error of the foreign estimate.
#' @param s2_fun Sampling variance of the local estimate as a function of the
#'   design quantity: [s2_continuous()], [s2_binary()], or [s2_tte()].
#' @param tau Between-region heterogeneity. The default `0.25 * abs(delta1)`
#'   makes a drift of about 50 percent of the foreign effect the approximate
#'   95 percent range.
#' @param frac Consistency fraction \eqn{\pi}: the margin is `frac * delta1`.
#' @param eta Threshold for the posterior probability of consistency.
#' @param delta_a Assumed local effect for the power calculation.
#' @param power Target power.
#' @param alpha_max Error budget: the prespecified upper bound on the type I
#'   error rate at the margin. Used when `w = NULL`.
#' @param w Fixed prior weight, or `NULL` for the budgeted design.
#' @param delta_v,v_f Center and variance of the weakly informative component.
#'   `v_f` defaults to the value attached to `s2_fun` (ten times the outcome
#'   variance for a continuous endpoint, 10 otherwise).
#' @param w_max Upper limit on the prior weight in the budgeted design.
#' @param n_max Upper end of the search range.
#' @param grid Number of grid points for the weight.
#' @return An object of class `bridge_design`: a list with the inputs, the
#'   prior, the prior weight `w`, the sample size `n`, the rejection
#'   `boundary`, the realized type I error rate `alpha`, the `power` at
#'   `delta_a`, the predictive probability of success `ppos`, the effective
#'   sample size of the informative component `ess`, the frequentist
#'   benchmarks `n_freq_alpha` (at the realized type I error rate) and
#'   `n_nob` (power-calibrated sample size without borrowing), and the number
#'   of feasibility `switches`.
#' @seealso [ssd_budget()], [ssd_power()], [analyze_bridge()]
#' @examples
#' \donttest{
#' # Main scenario of the paper (Table 2)
#' des <- bridge_design(delta1 = 0.5, se1 = sqrt(2 / 200), s2_fun = s2_continuous(1),
#'                      tau = 0.25, alpha_max = 0.075)
#' des
#' # Lenvatinib example: PFS hazard ratio 0.21 (99% CI 0.14 to 0.31), 2:1 allocation
#' d1 <- -log(0.21)
#' se1 <- log(0.31 / 0.14) / (2 * qnorm(0.995))
#' bridge_design(d1, se1, s2_tte(allocation = 2), delta_a = 0.8 * d1)
#' }
#' @export
bridge_design <- function(delta1, se1, s2_fun, tau = 0.25 * abs(delta1), frac = 0.5, eta = 0.95,
                          delta_a = delta1, power = 0.8, alpha_max = 0.075, w = NULL,
                          delta_v = 0, v_f = attr(s2_fun, "v_f"), w_max = 1, n_max = 1e6, grid = 201) {
  if (is.null(v_f)) stop("`v_f` must be given when `s2_fun` carries no default", call. = FALSE)
  stopifnot(frac > 0, frac < 1, eta > 0, eta < 1, power > 0, power < 1)
  delta_star <- frac * delta1
  if (delta_a <= delta_star) stop("the assumed local effect must exceed the consistency margin", call. = FALSE)
  prior0 <- bridge_prior(0, delta1, se1, tau, delta_v = delta_v, v_f = v_f)
  n_nob <- ssd_power(delta_a, power, s2_fun, prior0, delta_star, eta, n_max = n_max)
  alpha_nob <- if (is.na(n_nob)) NA_real_ else design_oc(n_nob, s2_fun, prior0, delta_star, eta)$type1
  switches <- NA_integer_
  binding <- NA
  if (is.null(w)) {
    bud <- ssd_budget(alpha_max, delta_a, power, s2_fun, prior0, delta_star, eta,
                      n_max = n_max, grid = grid, w_max = w_max)
    if (is.na(bud$w)) stop("no prior weight meets the error budget: alpha_max is below the type I error rate without borrowing (",
                           format(round(alpha_nob, 4)), ")", call. = FALSE)
    w_used <- bud$w
    n <- bud$n
    switches <- bud$switches
    binding <- bud$binding
    type <- "budgeted"
  } else {
    w_used <- w
    n <- ssd_power(delta_a, power, s2_fun, .set_weight(prior0, w), delta_star, eta, n_max = n_max)
    if (is.na(n)) stop("target power not reached within n_max", call. = FALSE)
    type <- "fixed weight"
  }
  prior <- .set_weight(prior0, w_used)
  oc <- design_oc(n, s2_fun, prior, delta_star, eta, delta_true = c(delta_a, delta1))
  structure(list(
    type = type, delta1 = delta1, se1 = se1, tau = tau, frac = frac, delta_star = delta_star,
    eta = eta, delta_a = delta_a, power_target = power, alpha_max = if (is.null(w)) alpha_max else NA_real_,
    s2_fun = s2_fun, prior = prior, w = w_used, n = n, boundary = oc$boundary, alpha = oc$type1,
    power = oc$power[1], power_delta1 = oc$power[2],
    ppos = ppos(n, s2_fun, prior, delta_star, eta, delta1, se1^2 + tau^2),
    ess = prior_ess(prior$v_g, s2_fun),
    n_freq_alpha = freq_n(oc$type1, power, delta_a, delta_star, s2_fun),
    n_nob = n_nob, alpha_nob = alpha_nob, switches = switches, binding = binding),
    class = "bridge_design")
}

#' @export
print.bridge_design <- function(x, digits = 3, ...) {
  lab <- attr(x$s2_fun, "label")
  if (is.null(lab)) lab <- "design units"
  r <- function(v) format(round(v, digits), nsmall = digits)
  cat(sprintf("Bridging design (%s)\n", x$type))
  cat(sprintf("  foreign estimate delta1 = %s (SE %s), heterogeneity tau = %s\n",
              format(signif(x$delta1, 4)), format(signif(x$se1, 3)), format(signif(x$tau, 3))))
  cat(sprintf("  consistency margin delta* = %s (fraction %s), threshold eta = %s\n",
              format(signif(x$delta_star, 4)), format(x$frac), format(x$eta)))
  cat(sprintf("  assumed local effect delta_a = %s, target power = %s\n",
              format(signif(x$delta_a, 4)), format(x$power_target)))
  if (x$type == "budgeted") {
    cat(sprintf("  error budget alpha_max = %s%s\n", format(x$alpha_max),
                if (isTRUE(x$binding)) "" else "  (not binding)"))
  }
  cat(sprintf("Result\n  prior weight w = %s\n  sample size    = %d %s\n", r(x$w), as.integer(x$n), lab))
  cat(sprintf("  rejection boundary = %s\n", format(signif(x$boundary, 4))))
  cat(sprintf("  type I error rate at the margin = %s\n", r(x$alpha)))
  cat(sprintf("  power at delta_a = %s (at delta1: %s), PPoS = %s\n", r(x$power), r(x$power_delta1), r(x$ppos)))
  cat(sprintf("  ESS of the informative component = %s %s\n", format(round(x$ess, 1), nsmall = 1), lab))
  cat(sprintf("Benchmarks\n  without borrowing: %d %s (type I error rate %s)\n",
              as.integer(x$n_nob), lab, r(x$alpha_nob)))
  cat(sprintf("  frequentist test at level %s: %s %s\n", r(x$alpha),
              format(round(x$n_freq_alpha, 1), nsmall = 1), lab))
  if (!is.na(x$switches) && x$switches > 1)
    cat("  note: more than one feasibility switch along the weight grid; check other grid sizes\n")
  invisible(x)
}

#' Analyze a completed bridging study
#'
#' Applies the decision rule to the observed local estimate: the posterior
#' probability of consistency, the decision, the updated weight, and the
#' posterior mean with a credible interval.
#'
#' @param delta_hat Observed local estimate, oriented so that larger values
#'   indicate benefit.
#' @param se Standard error of the local estimate.
#' @param prior A [mix_prior()] object, or a [bridge_design()] object (its
#'   prior, margin, and threshold are then used).
#' @param delta_star Consistency margin (taken from the design if omitted).
#' @param eta Threshold (taken from the design if omitted).
#' @param level Level of the credible interval.
#' @return An object of class `bridge_analysis`.
#' @examples
#' # Lenvatinib: Chinese trial HR 0.16 (95% CI 0.10 to 0.26)
#' d1 <- -log(0.21)
#' se1 <- log(0.31 / 0.14) / (2 * qnorm(0.995))
#' prior <- bridge_prior(0.169, d1, se1, tau = 0.25 * d1, v_f = 10)
#' analyze_bridge(-log(0.16), se = log(0.26 / 0.10) / (2 * qnorm(0.975)), prior,
#'                delta_star = 0.5 * d1, eta = 0.95)
#' @export
analyze_bridge <- function(delta_hat, se, prior, delta_star = NULL, eta = NULL, level = 0.95) {
  if (inherits(prior, "bridge_design")) {
    if (is.null(delta_star)) delta_star <- prior$delta_star
    if (is.null(eta)) eta <- prior$eta
    prior <- prior$prior
  }
  .check_prior(prior)
  if (is.null(delta_star) || is.null(eta)) stop("`delta_star` and `eta` are required", call. = FALSE)
  ps <- posterior_summary(delta_hat, se^2, prior, level = level)
  pp <- posterior_prob(delta_hat, se^2, prior, delta_star)
  structure(list(delta_hat = delta_hat, se = se, delta_star = delta_star, eta = eta, level = level,
                 prob = pp, consistent = pp >= eta, w_prior = prior$w, w_tilde = ps$w_tilde,
                 mean = ps$mean, sd = sqrt(ps$var), lower = ps$lower, upper = ps$upper),
            class = "bridge_analysis")
}

#' @export
print.bridge_analysis <- function(x, digits = 3, ...) {
  cat(sprintf("Bridging analysis: local estimate %s (SE %s)\n", format(signif(x$delta_hat, 4)), format(signif(x$se, 3))))
  cat(sprintf("  posterior probability of consistency Pr(delta2 > %s | data) = %s\n",
              format(signif(x$delta_star, 4)), format(round(x$prob, 4), nsmall = 4)))
  cat(sprintf("  decision at eta = %s: %s\n", format(x$eta), if (x$consistent) "declare consistency" else "do not declare consistency"))
  cat(sprintf("  prior weight %s -> updated weight %s\n", format(round(x$w_prior, digits)), format(round(x$w_tilde, digits))))
  cat(sprintf("  posterior mean %s, %s%% credible interval (%s, %s)\n", format(round(x$mean, digits)),
              format(100 * x$level), format(round(x$lower, digits)), format(round(x$upper, digits))))
  invisible(x)
}
