#' Retrospective examples of the paper
#'
#' `bridge_cases()` returns the inputs of the four retrospective examples
#' (Table 5 and Supplementary Tables S11 and S12 of the paper).
#' `case_design()` runs [bridge_design()] for one of them with the common
#' design parameters of the paper: consistency fraction 0.5, threshold 0.95,
#' assumed local effect \eqn{0.8\,\delta_1}, heterogeneity
#' \eqn{0.25\,\delta_1}, and 80 percent power.
#'
#' * `sitagliptin`: HbA1c change (percent) at week 24, 100 mg against placebo
#'   (Aschner et al., 2006); \eqn{\sigma = 0.90} is an assumption of the paper.
#' * `lenvatinib`: progression-free survival in SELECT (Schlumberger et al.,
#'   2015), hazard ratio 0.21 with a 99 percent confidence interval of 0.14 to
#'   0.31; 2:1 allocation.
#' * `olmesartan`: 24-hour ambulatory systolic blood pressure (mmHg), 20 mg
#'   against placebo (Neutel et al., 2002); 48 patients per arm and
#'   \eqn{\sigma = 15} are assumptions of the paper.
#' * `sorafenib`: overall survival in SHARP (Llovet et al., 2008), hazard
#'   ratio 0.69 with a 95 percent confidence interval of 0.55 to 0.87; 2:1
#'   allocation.
#'
#' @param name One of `"sitagliptin"`, `"lenvatinib"`, `"olmesartan"`,
#'   `"sorafenib"`.
#' @param alpha_max Error budget.
#' @param w Fixed prior weight, or `NULL` for the budgeted design.
#' @param ... Further arguments passed to [bridge_design()].
#' @return `bridge_cases()` returns a named list. Each element has `label`,
#'   `delta1`, `se1`, and `s2_fun`. `case_design()` returns a `bridge_design`
#'   object.
#' @examples
#' names(bridge_cases())
#' \donttest{
#' case_design("sitagliptin")   # w* = 0.10, n = 151 per arm
#' }
#' @export
bridge_cases <- function() {
  z95 <- stats::qnorm(0.975)
  z99 <- stats::qnorm(0.995)
  list(
    sitagliptin = list(label = "Sitagliptin (HbA1c, %)", delta1 = 0.79,
                       se1 = sqrt(2 * 0.90^2 / 229), s2_fun = s2_continuous(0.90)),
    lenvatinib = list(label = "Lenvatinib (PFS, -log HR)", delta1 = -log(0.21),
                      se1 = log(0.31 / 0.14) / (2 * z99), s2_fun = s2_tte(2)),
    olmesartan = list(label = "Olmesartan (SBP, mmHg)", delta1 = 16.5,
                      se1 = sqrt(2 * 15^2 / 48), s2_fun = s2_continuous(15)),
    sorafenib = list(label = "Sorafenib (OS, -log HR)", delta1 = -log(0.69),
                     se1 = log(0.87 / 0.55) / (2 * z95), s2_fun = s2_tte(2))
  )
}

#' @rdname bridge_cases
#' @export
case_design <- function(name = c("sitagliptin", "lenvatinib", "olmesartan", "sorafenib"),
                        alpha_max = 0.075, w = NULL, ...) {
  name <- match.arg(name)
  cs <- bridge_cases()[[name]]
  bridge_design(delta1 = cs$delta1, se1 = cs$se1, s2_fun = cs$s2_fun, tau = 0.25 * cs$delta1,
                frac = 0.5, eta = 0.95, delta_a = 0.8 * cs$delta1, power = 0.8,
                alpha_max = alpha_max, w = w, ...)
}
