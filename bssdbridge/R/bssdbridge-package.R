#' bssdbridge: Bayesian sample size determination for bridging studies
#'
#' The package designs two-arm bridging studies that borrow from a completed
#' foreign trial through a robust two-component mixture prior.
#'
#' The procedure has three steps.
#' 1. The local treatment effect receives a robust mixture prior
#'    ([bridge_prior()]).
#' 2. The study declares consistency when the posterior probability of
#'    consistency reaches a threshold ([posterior_prob()],
#'    [rejection_boundary()]).
#' 3. The prior weight and the sample size are determined jointly. The weight
#'    is the largest value that keeps the type I error rate within the error
#'    budget, and the sample size reaches the target power ([ssd_budget()]).
#'
#' [bridge_design()] runs all three steps in one call, and [analyze_bridge()]
#' applies the decision rule to the observed data.
#'
#' All operating characteristics are exact under the normal working model
#' \eqn{\hat\delta_2 \mid \delta_2 \sim N(\delta_2, s_2^2(n))}. Use
#' [simulate_oc()] to check a design against simulated individual-level data.
#'
#' @references
#' Wang R, Li B, Wu H. Bayesian sample size determination for bridging studies
#' using robust mixture priors.
#'
#' Schmidli H, Gsteiger S, Roychoudhury S, O'Hagan A, Spiegelhalter D,
#' Neuenschwander B (2014). Robust meta-analytic-predictive priors in clinical
#' trials with historical control information. Biometrics 70, 1023-1032.
#'
#' Whitehead J, Valdes-Marquez E, Johnson P, Graham G (2008). Bayesian sample
#' size for exploratory clinical trials incorporating historical data.
#' Statistics in Medicine 27, 2307-2327.
#' @keywords internal
"_PACKAGE"
