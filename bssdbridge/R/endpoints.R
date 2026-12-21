#' Sampling variance of the local estimate for the three endpoint types
#'
#' Each function returns a function of the design quantity (patients per arm
#' `n`, or total events `d`) that gives the squared standard error of the
#' local estimate on the common normal-approximation scale (Table 1 of the
#' paper).
#'
#' * `s2_continuous()`: difference in means, \eqn{2\sigma^2/n}.
#' * `s2_binary()`: log odds ratio,
#'   \eqn{\{n p_T (1 - p_T)\}^{-1} + \{n p_C (1 - p_C)\}^{-1}}, with plug-in
#'   design values for the event rates.
#' * `s2_tte()`: log hazard ratio with `d` total events and `k:1` allocation,
#'   \eqn{(k + 1)^2/(k d)}. This is \eqn{4/d} at 1:1 and \eqn{4.5/d} at 2:1.
#'
#' The returned function carries three attributes: `unit`, the sampling
#' variance contributed by one design unit (used for effective sample sizes);
#' `label`, the name of the design unit; and `v_f`, the default variance of
#' the weakly informative component used in the paper.
#'
#' @param sigma Common standard deviation of the continuous outcome.
#' @param p_t,p_c Design values of the event rates in the treatment and
#'   control arms.
#' @param allocation Allocation ratio `k` (treatment : control = `k`:1).
#' @return A function of class `s2_fun`.
#' @examples
#' s2 <- s2_continuous(sigma = 1)
#' s2(c(100, 200))
#' s2_tte(allocation = 2)(107)   # 4.5 / 107
#' @name endpoint_variance
NULL

.s2_fun <- function(f, unit, label, v_f) {
  structure(f, unit = unit, label = label, v_f = v_f, class = c("s2_fun", "function"))
}

#' @rdname endpoint_variance
#' @export
s2_continuous <- function(sigma) {
  stopifnot(is.numeric(sigma), length(sigma) == 1, sigma > 0)
  unit <- 2 * sigma^2
  .s2_fun(function(n) unit / n, unit = unit, label = "patients per arm", v_f = 10 * sigma^2)
}

#' @rdname endpoint_variance
#' @export
s2_binary <- function(p_t, p_c) {
  stopifnot(p_t > 0, p_t < 1, p_c > 0, p_c < 1)
  unit <- 1 / (p_t * (1 - p_t)) + 1 / (p_c * (1 - p_c))
  .s2_fun(function(n) unit / n, unit = unit, label = "patients per arm", v_f = 10)
}

#' @rdname endpoint_variance
#' @export
s2_tte <- function(allocation = 1) {
  stopifnot(is.numeric(allocation), length(allocation) == 1, allocation > 0)
  unit <- (allocation + 1)^2 / allocation
  .s2_fun(function(d) unit / d, unit = unit, label = "events", v_f = 10)
}

#' @export
print.s2_fun <- function(x, ...) {
  cat(sprintf("Sampling variance function: %s / (number of %s)\n",
              format(attr(x, "unit"), digits = 5), attr(x, "label")))
  invisible(x)
}
