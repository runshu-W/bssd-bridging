# bssdbridge

R implementation of **"Bayesian Sample Size Determination for Bridging Studies
Using Robust Mixture Priors"** (Wang, Li, and Wu).

A bridging study tests whether a treatment effect shown in a completed foreign
trial holds in a new region. The package finds its sample size when the
analysis borrows from the foreign trial through a robust mixture prior, and it
reports what the borrowing costs in type I error rate.

## Installation

From GitHub:

```r
# install.packages("remotes")
remotes::install_github("runshu-W/bssd-bridging", subdir = "bssdbridge")
```

From the source file in the repository root:

```r
install.packages("bssdbridge_0.1.0.tar.gz", repos = NULL, type = "source")
```

Or from the package folder of a clone:

```r
remotes::install_local("bssdbridge")
```

The package needs only base R. `testthat`, `knitr`, and `rmarkdown` are used
for the tests and the vignette.

## Quick start

```r
library(bssdbridge)

# Foreign trial: effect 0.5 (sigma = 1, 200 per arm). Margin: half the foreign
# effect. Error budget: type I error rate of at most 0.075.
des <- bridge_design(delta1 = 0.5, se1 = sqrt(2 / 200), s2_fun = s2_continuous(1),
                     tau = 0.25, frac = 0.5, eta = 0.95, delta_a = 0.5, power = 0.8,
                     alpha_max = 0.075)
des
#> prior weight w = 0.390, sample size = 167 patients per arm,
#> type I error rate at the margin = 0.075, power = 0.801

# After the study: apply the decision rule to the observed estimate
analyze_bridge(delta_hat = 0.42, se = sqrt(2 / 167), des)

# Time-to-event endpoint, 2:1 allocation (lenvatinib example of the paper)
d1 <- -log(0.21)
se1 <- log(0.31 / 0.14) / (2 * qnorm(0.995))
bridge_design(d1, se1, s2_tte(allocation = 2), delta_a = 0.8 * d1)
#> prior weight w = 0.169, 107 events
```

See `vignette("bssdbridge")` for a walk through every step.

## Functions

| Task | Function | Paper |
|---|---|---|
| Design in one call | `bridge_design()`, `case_design()` | Sections 2 and 4 |
| Robust mixture prior | `bridge_prior()`, `mix_prior()` | Eq. 4 and 5 |
| Endpoint scale | `s2_continuous()`, `s2_binary()`, `s2_tte()` | Table 1 |
| Posterior | `posterior_prob()`, `updated_weight()`, `posterior_summary()` | Eq. 6 to 9 |
| Decision rule | `rejection_boundary()`, `design_oc()` | Eq. 10 |
| Power-calibrated sample size | `ssd_power()` | Eq. 11, Algorithm 1 |
| Conditional sample size | `ssd_conditional()` | Eq. 12, Algorithm 1 |
| Budgeted design | `ssd_budget()` | Section 2.4, Algorithm 2 |
| Predictive probability of success | `ppos()` | Section 2.3 |
| Frequentist benchmark | `freq_n()`, `freq_power()` | Eq. 3 |
| Effective sample sizes | `prior_ess()`, `posterior_ess_beyond()` | Supplementary Table S8 |
| Fixed design under misspecification | `fixed_design_oc()` | Table 3, Supplementary Table S7 |
| Simulation check | `simulate_oc()` | Supplementary Section S3.7 |
| Analysis of the observed data | `analyze_bridge()` | Section 4 |
| Exact single-arm survival model | `gamma_mix_prior()`, `surv_ssd_conditional()`, `surv_ssd_power()`, `surv_baseline_sensitivity()`, ... | Supplementary Section S2 |

## Correspondence with the Python reference implementation

| Python (`bssd_bridging.py`, `survival_exact.py`) | R |
|---|---|
| `MixPrior(w, m_f, v_f, m_g, v_g)` | `mix_prior(w, delta1 = m_g, v_g, delta_v = m_f, v_f)` |
| `posterior_prob`, `posterior_summary` | `posterior_prob()`, `posterior_summary()` |
| `rejection_boundary`, `type1_power` | `rejection_boundary()`, `design_oc()` |
| `find_n`, `find_n_power` | `ssd_conditional()`, `ssd_power()` |
| `joint_budget` | `ssd_budget()` |
| `ppos`, `freq_conditional_power` | `ppos()`, `freq_power()` |
| `prior_ess`, `posterior_ess_beyond_data` | `prior_ess()`, `posterior_ess_beyond()` |
| `fixed_design_oc` | `fixed_design_oc()` |
| `make_prior`, `find_D`, `find_D_power`, `power_exact` | `gamma_mix_prior()`, `surv_ssd_conditional()`, `surv_ssd_power()`, `surv_power_exact()` |
| `find_D_normal_approx`, `find_D_with_baseline_uncertainty` | `surv_ssd_normal()` (argument `d_C`) |
| `find_D_lognormal`, `baseline_sensitivity` | `surv_ssd_lognormal()`, `surv_baseline_sensitivity()` |
| `run_verify.py` | `simulate_oc()` |

## Tests

The test suite reproduces the published numbers: Tables 2 to 4, Supplementary
Tables S2, S4, S7, and S8, the four retrospective examples, and the exact
survival model. Run it with

```r
Sys.setenv(NOT_CRAN = "true")
testthat::test_local("path/to/bssdbridge")
```

## Scope

All operating characteristics are exact under the normal working model. With
fewer than about ten expected events in a cell, the model overstates the type
I error rate and power, and the sample size should be determined by
simulation. All results are conditional on the foreign estimate. The
heterogeneity and the error budget are design choices, not estimates.

## License

MIT
