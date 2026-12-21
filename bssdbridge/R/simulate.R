# internal: Breslow partial likelihood for one binary covariate (Newton steps);
# returns c(beta, variance). Among ties at the stopping time, events come
# first, so censored subjects stay in the risk set of that event.
.cox_two_group <- function(time, event, group) {
  o <- order(time, !event)
  e <- event[o]
  g <- group[o]
  ntot <- length(g)
  r1 <- rev(cumsum(rev(g)))
  r0 <- (ntot:1) - r1
  x_ev <- g[e]
  r1e <- r1[e]
  r0e <- r0[e]
  beta <- 0
  for (i in 1:12) {
    w1 <- r1e * exp(beta)
    mu <- w1 / (w1 + r0e)
    step <- sum(x_ev - mu) / sum(mu * (1 - mu))
    beta <- beta + step
    if (abs(step) < 1e-9) break
  }
  w1 <- r1e * exp(beta)
  mu <- w1 / (w1 + r0e)
  c(beta, 1 / sum(mu * (1 - mu)))
}

.wilson <- function(k, n, z = 1.96) {
  p <- k / n
  den <- 1 + z^2 / n
  center <- (p + z^2 / (2 * n)) / den
  half <- z * sqrt(p * (1 - p) / n + z^2 / (4 * n^2)) / den
  c(center - half, center + half)
}

#' Check a design against simulated individual-level trials
#'
#' The operating characteristics of the package are exact under the normal
#' working model with the design variance plugged in. At the analysis stage,
#' the decision depends on the estimate and on its estimated standard error.
#' This function simulates trials at a true local effect, applies the
#' decision rule with the estimated variance, and compares the empirical rate
#' of declaring consistency with the analytic value (Supplementary Section
#' S3.7 of the paper).
#'
#' * Continuous endpoint: normal outcomes with the pooled sample variance. The
#'   arm means and sample variances are drawn from their exact sampling
#'   distributions, which is equivalent to simulating the individual outcomes.
#' * Binary endpoint: binomial counts, the sample log odds ratio, and its Wald
#'   variance, with a 0.5 correction when a cell is empty. The effect is
#'   `-log(OR)` when `event_is_bad = TRUE` and `log(OR)` otherwise.
#' * Time-to-event endpoint: exponential event times, an event-driven analysis
#'   at exactly `n` events, administrative censoring of the remaining
#'   patients, and a two-group Cox partial likelihood with the model-based
#'   standard error. The effect is `-log(HR)`.
#'
#' With fewer than about ten expected events in a cell, the normal working
#' model overstates the type I error rate and power, and the sample size
#' should be determined by simulation.
#'
#' @param endpoint `"continuous"`, `"binary"`, or `"tte"`.
#' @param n Patients per arm, or the number of events for `"tte"`.
#' @param prior A [mix_prior()] object.
#' @param delta_star Consistency margin.
#' @param eta Threshold for the posterior probability of consistency.
#' @param delta_true True local effect (a single value). Use the margin for
#'   the type I error rate and the assumed local effect for power.
#' @param nsim Number of simulated trials.
#' @param sigma Standard deviation (continuous endpoint).
#' @param p_c Control event rate (binary endpoint).
#' @param event_is_bad Whether the binary event is unfavorable.
#' @param allocation Allocation ratio `k` (treatment : control = `k`:1) for
#'   the time-to-event endpoint.
#' @param censored Proportion of patients censored at the analysis
#'   (time-to-event endpoint).
#' @return A data frame with one row: the analytic rate, the empirical rate
#'   with its 95 percent Wilson interval, the rate obtained when the design
#'   variance is applied to the same simulated estimates (`plug_in`), the
#'   ratio of the mean estimated variance to the design variance, and the mean
#'   estimation error.
#' @examples
#' prior <- bridge_prior(0.39, delta1 = 0.5, se1 = 0.1, tau = 0.25, v_f = 10)
#' set.seed(1)
#' simulate_oc("continuous", n = 167, prior, delta_star = 0.25, eta = 0.95,
#'             delta_true = 0.25, nsim = 20000, sigma = 1)
#' @export
simulate_oc <- function(endpoint = c("continuous", "binary", "tte"), n, prior, delta_star, eta,
                        delta_true, nsim = 10000, sigma = 1, p_c = NULL, event_is_bad = TRUE,
                        allocation = 1, censored = 0.3) {
  endpoint <- match.arg(endpoint)
  .check_prior(prior)
  stopifnot(length(delta_true) == 1, nsim >= 1)
  if (endpoint == "continuous") {
    s2_design <- 2 * sigma^2 / n
    est <- stats::rnorm(nsim, delta_true, sqrt(s2_design))
    pooled <- sigma^2 * stats::rchisq(nsim, 2 * (n - 1)) / (2 * (n - 1))
    s2hat <- 2 * pooled / n
  } else if (endpoint == "binary") {
    if (is.null(p_c)) stop("`p_c` is required for a binary endpoint", call. = FALSE)
    or <- if (event_is_bad) exp(-delta_true) else exp(delta_true)
    odds <- p_c / (1 - p_c) * or
    p_t <- odds / (1 + odds)
    s2_design <- (1 / (p_t * (1 - p_t)) + 1 / (p_c * (1 - p_c))) / n
    xt <- stats::rbinom(nsim, n, p_t)
    xc <- stats::rbinom(nsim, n, p_c)
    corr <- xt == 0 | xt == n | xc == 0 | xc == n
    xt <- xt + 0.5 * corr
    xc <- xc + 0.5 * corr
    nn <- n + corr
    lor <- log(xt / (nn - xt)) - log(xc / (nn - xc))
    est <- if (event_is_bad) -lor else lor
    s2hat <- 1 / xt + 1 / (nn - xt) + 1 / xc + 1 / (nn - xc)
  } else {
    d <- as.integer(n)
    s2_design <- (allocation + 1)^2 / allocation / d
    n_total <- as.integer(round(d / (1 - censored)))
    n_t <- as.integer(round(n_total * allocation / (1 + allocation)))
    n_c <- n_total - n_t
    group <- c(rep(1, n_t), rep(0, n_c))
    hr <- exp(-delta_true)
    est <- numeric(nsim)
    s2hat <- numeric(nsim)
    for (i in seq_len(nsim)) {
      tt <- c(stats::rexp(n_t, hr), stats::rexp(n_c, 1))
      stop_time <- sort(tt, partial = d)[d]
      fit <- .cox_two_group(pmin(tt, stop_time), tt <= stop_time, group)
      est[i] <- -fit[1]
      s2hat[i] <- fit[2]
    }
  }
  b <- rejection_boundary(s2_design, prior, delta_star, eta)
  analytic <- stats::pnorm((b - delta_true) / sqrt(s2_design), lower.tail = FALSE)
  hits <- sum(posterior_prob(est, s2hat, prior, delta_star) >= eta)
  plug <- sum(posterior_prob(est, s2_design, prior, delta_star) >= eta)
  ci <- .wilson(hits, nsim)
  data.frame(endpoint = endpoint, n = n, delta_true = delta_true, analytic = analytic,
             empirical = hits / nsim, lower = ci[1], upper = ci[2], plug_in = plug / nsim,
             var_ratio = mean(s2hat) / s2_design, bias = mean(est) - delta_true, nsim = nsim)
}
