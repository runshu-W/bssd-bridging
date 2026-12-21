# internal: smallest integer n in [n_min, n_max] with crit(n) >= target.
# `crit` must be vectorized over n. No monotonicity in n is assumed: bisection
# only gives an upper bound, and every candidate below it is then scanned.
.find_min_n <- function(crit, target, n_min, n_max, chunk = 20000L) {
  scan <- function(from, to) {
    while (from <= to) {
      ns <- from:min(to, from + chunk - 1L)
      hit <- which(crit(ns) >= target)
      if (length(hit)) return(ns[hit[1]])
      from <- from + chunk
    }
    NA_integer_
  }
  n_min <- as.integer(n_min)
  n_max <- as.integer(n_max)
  if (crit(n_min) >= target) return(n_min)
  if (crit(n_max) < target) return(scan(n_min, n_max))
  lo <- n_min
  hi <- n_max
  while (hi - lo > 1L) {
    mid <- (lo + hi) %/% 2L
    if (crit(mid) >= target) hi <- mid else lo <- mid
  }
  first <- if (hi > n_min) scan(n_min, hi - 1L) else NA_integer_
  if (is.na(first)) hi else first
}

.power_fun <- function(delta_true, s2_fun, prior, delta_star, eta) {
  function(n) {
    s2 <- s2_fun(n)
    b <- rejection_boundary(s2, prior, delta_star, eta)
    stats::pnorm((b - delta_true) / sqrt(s2), lower.tail = FALSE)
  }
}

#' Power-calibrated sample size
#'
#' The smallest design quantity at which the decision rule reaches the target
#' power at the assumed local effect (Equation 11 of the paper). This is the
#' criterion recommended for confirmatory bridging studies. Report it with the
#' realized type I error rate from [design_oc()].
#'
#' The search returns the exact minimum. Bisection gives an upper bound, and
#' every candidate below the bound is then checked, so no monotonicity in `n`
#' is assumed.
#'
#' @param delta_a Assumed local effect.
#' @param power Target power.
#' @param s2_fun Function giving the squared standard error for a design
#'   quantity, for example [s2_continuous()] or [s2_tte()].
#' @param prior A [mix_prior()] object.
#' @param delta_star Consistency margin.
#' @param eta Threshold for the posterior probability of consistency.
#' @param n_min,n_max Search range.
#' @return The sample size (patients per arm, or events), or `NA` if the
#'   target is not reached within the range.
#' @examples
#' prior <- bridge_prior(0.5, delta1 = 0.5, se1 = 0.1, tau = 0.25, v_f = 10)
#' ssd_power(0.5, 0.8, s2_continuous(1), prior, delta_star = 0.25, eta = 0.95)   # 165
#' @export
ssd_power <- function(delta_a, power, s2_fun, prior, delta_star, eta, n_min = 2, n_max = 1e5) {
  .check_prior(prior)
  .find_min_n(.power_fun(delta_a, s2_fun, prior, delta_star, eta), power, n_min, n_max)
}

#' Conditional sample size
#'
#' The smallest design quantity at which observing the design value would be
#' decisive (Equation 12 of the paper; the criterion of Whitehead et al.,
#' 2008, adapted to the consistency hypotheses). The criterion suits
#' exploratory planning. It does not guarantee power: at the resulting sample
#' size the design value sits on the rejection boundary, so a true effect
#' equal to the design value is detected only about half the time.
#'
#' @param design_value Anticipated local estimate.
#' @inheritParams ssd_power
#' @return The sample size, or `NA` if the criterion is not met within the
#'   range.
#' @examples
#' prior <- bridge_prior(0.5, delta1 = 0.5, se1 = 0.1, tau = 0.25, v_f = 10)
#' ssd_conditional(0.5, s2_continuous(1), prior, delta_star = 0.25, eta = 0.95)   # 63
#' @export
ssd_conditional <- function(design_value, s2_fun, prior, delta_star, eta, n_min = 2, n_max = 1e5) {
  .check_prior(prior)
  crit <- function(n) posterior_prob(design_value, s2_fun(n), prior, delta_star)
  .find_min_n(crit, eta, n_min, n_max)
}

#' Budgeted design: joint choice of the prior weight and the sample size
#'
#' Finds the largest prior weight whose power-calibrated design keeps the type
#' I error rate at the margin within the error budget `alpha_max`,
#' \deqn{w^* = \sup\{w : \alpha(w, n_{pow}(w)) \le \alpha_{max}\},}
#' and returns it with the sample size \eqn{n_{pow}(w^*)} (Algorithm 2 of the
#' paper).
#'
#' The power-calibrated sample size is an integer step function of the weight,
#' so the type I error rate need not be monotone in the weight. The search
#' therefore scans a grid of weights and then bisects in the interval next to
#' the largest feasible grid point. The number of feasibility switches along
#' the grid is returned as a check. More than one switch flags a non-monotone
#' map, and the solution should then be checked with other values of `grid`.
#'
#' When the budget does not bind, the rule returns `w_max`. With `w_max = 1`
#' the analysis prior then loses the weakly informative component. An upper
#' limit below one keeps it at no cost in sample size.
#'
#' @param alpha_max Error budget: the prespecified upper bound on the type I
#'   error rate at the margin.
#' @inheritParams ssd_power
#' @param prior A [mix_prior()] object. Its weight is ignored.
#' @param grid Number of grid points for the weight.
#' @param refine Number of bisection steps.
#' @param w_max Upper limit on the prior weight.
#' @return A list of class `bssd_budget` with elements `w` (the weight
#'   \eqn{w^*}), `n`, `alpha` (realized type I error rate), `power`,
#'   `boundary`, `switches`, `binding` (whether the budget binds), and
#'   `prior` (the prior at \eqn{w^*}). If no weight is feasible, `w` and `n`
#'   are `NA`.
#' @examples
#' prior <- bridge_prior(0, delta1 = 0.5, se1 = 0.1, tau = 0.25, v_f = 10)
#' \donttest{
#' ssd_budget(0.075, delta_a = 0.5, power = 0.8, s2_continuous(1), prior,
#'            delta_star = 0.25, eta = 0.95)   # w* = 0.39, n = 167
#' }
#' @export
ssd_budget <- function(alpha_max, delta_a, power, s2_fun, prior, delta_star, eta,
                       n_min = 2, n_max = 1e5, grid = 201, refine = 40, w_max = 1) {
  .check_prior(prior)
  stopifnot(w_max > 0, w_max <= 1, grid >= 2)
  eval_w <- function(w) {
    pr <- .set_weight(prior, w)
    n <- ssd_power(delta_a, power, s2_fun, pr, delta_star, eta, n_min, n_max)
    if (is.na(n)) return(list(ok = FALSE, n = NA_integer_, alpha = NA_real_))
    oc <- design_oc(n, s2_fun, pr, delta_star, eta, delta_true = delta_a)
    list(ok = oc$type1 <= alpha_max, n = n, alpha = oc$type1, power = oc$power, boundary = oc$boundary)
  }
  ws <- seq(0, w_max, length.out = grid)
  res <- lapply(ws, eval_w)
  fs <- vapply(res, function(r) r$ok, logical(1))
  switches <- sum(fs[-1] != fs[-grid])
  finish <- function(w, r, binding) {
    structure(list(w = w, n = r$n, alpha = r$alpha, power = r$power, boundary = r$boundary,
                   switches = switches, binding = binding, alpha_max = alpha_max,
                   prior = .set_weight(prior, w)), class = "bssd_budget")
  }
  if (!any(fs)) {
    return(structure(list(w = NA_real_, n = NA_integer_, alpha = NA_real_, power = NA_real_,
                          boundary = NA_real_, switches = switches, binding = NA,
                          alpha_max = alpha_max, prior = NULL), class = "bssd_budget"))
  }
  i <- max(which(fs))
  if (i == grid) return(finish(w_max, res[[grid]], binding = FALSE))
  lo <- ws[i]
  hi <- ws[i + 1]
  for (k in seq_len(refine)) {
    m <- 0.5 * (lo + hi)
    if (eval_w(m)$ok) lo <- m else hi <- m
  }
  finish(lo, eval_w(lo), binding = TRUE)
}

#' @export
print.bssd_budget <- function(x, digits = 3, ...) {
  if (is.na(x$w)) {
    cat("Budgeted design: infeasible (the error budget is below the no-borrowing level)\n")
    return(invisible(x))
  }
  cat(sprintf("Budgeted design at error budget alpha_max = %s\n", format(x$alpha_max)))
  cat(sprintf("  prior weight w* = %s%s\n", format(round(x$w, digits)),
              if (isTRUE(x$binding)) "" else "  (budget not binding)"))
  cat(sprintf("  sample size     = %d\n", as.integer(x$n)))
  cat(sprintf("  type I error rate at the margin = %s,  power = %s\n",
              format(round(x$alpha, digits)), format(round(x$power, digits))))
  cat(sprintf("  feasibility switches along the weight grid: %d\n", x$switches))
  invisible(x)
}
