# bssd-bridging

Manuscript, code, and R package for **"Bayesian Sample Size Determination for
Bridging Studies Using Robust Mixture Priors"** (Runshu Wang, Ben Li, Hao Wu).

A bridging study tests whether a treatment effect shown in a completed foreign
trial holds in a new region. The paper sizes such a study when the analysis
borrows from the foreign trial through a robust two-component mixture prior.
It reports what the borrowing costs in type I error rate, and it chooses the
prior weight so that this cost stays within a prespecified error budget.

This repository contains everything needed to read, check, and rerun the work:

- the manuscript and its supplement, as LaTeX sources and as PDFs
  ([`manuscript/main.pdf`](manuscript/main.pdf),
  [`manuscript/supplement.pdf`](manuscript/supplement.pdf));
- the Python reference implementation and one script for every table and figure;
- the reference output of every script, so that a rerun can be compared line by line;
- `bssdbridge`, an R package with the same methods.

One command regenerates all tables and figures:
[`bash reproduce.sh`](reproduce.sh) (about 15 minutes; see
[Reproducing the paper](#reproducing-the-paper)).

## Repository layout

```
bssd_bridging.py        core module: mixture prior, posterior, decision rule, sample size searches,
                        budgeted design, operating characteristics, PPoS, effective sample sizes
survival_exact.py       exact gamma-mixture model for single-arm survival bridging (Supplement S2)
run_*.py                one script per table or figure (see the table below)
reproduce.sh            runs every script and writes results/ and figures/
tests/                  unit tests of the Python code (pytest)
results/                reference text output of every script
figures/                figures of the paper (PNG), and Figure 1 as TikZ source and PDF
manuscript/             main.tex, supplement.tex, references.bib, the two PDFs
bssdbridge/             R package (source); bssdbridge_0.1.0.tar.gz is the built package
requirements.txt        Python dependencies (minimum versions)
requirements-lock.txt   exact versions used for the committed results
```

## Installation

Python 3.10 or later:

```bash
git clone https://github.com/runshu-W/bssd-bridging.git
cd bssd-bridging
python -m venv .venv && source .venv/bin/activate      # optional
pip install -r requirements.txt                        # numpy, scipy, matplotlib
```

There is nothing to build. The model code is the single module `bssd_bridging.py`,
and every script is run from the repository root.

R (optional), base R only:

```r
# install.packages("remotes")
remotes::install_github("runshu-W/bssd-bridging", subdir = "bssdbridge")
# or, from a clone:  install.packages("bssdbridge_0.1.0.tar.gz", repos = NULL, type = "source")
```

## Quick start

Python:

```python
from bssd_bridging import MixPrior, find_n_power, joint_budget, type1_power

# Foreign trial: effect 0.5 (sigma = 1, 200 patients per arm), heterogeneity tau = 0.25.
# Consistency margin: half the foreign effect, 0.25. Decision threshold eta = 0.95.
s2 = lambda n: 2 / n                                   # variance of the local estimate
prior = lambda w: MixPrior(w=w, m_f=0.0, v_f=10.0, m_g=0.5, v_g=2 / 200 + 0.25**2)

# Power-calibrated sample size at a fixed weight: 80% power at a local effect of 0.5.
n = find_n_power(0.5, 0.8, s2, prior(0.5), delta_star=0.25, eta=0.95)          # 165 per arm
oc = type1_power(n, s2, prior(0.5), 0.25, 0.95, {"alpha": 0.25, "power": 0.5})  # alpha = 0.077

# Budgeted design: the largest weight whose type I error rate stays within 0.075.
w_star, n_star, _ = joint_budget(0.075, 0.5, 0.8, s2, prior, 0.25, 0.95)        # 0.39, 167 per arm
```

R:

```r
library(bssdbridge)
des <- bridge_design(delta1 = 0.5, se1 = sqrt(2 / 200), s2_fun = s2_continuous(1),
                     tau = 0.25, frac = 0.5, eta = 0.95, delta_a = 0.5, power = 0.8,
                     alpha_max = 0.075)
des   # prior weight w = 0.390, 167 patients per arm, type I error rate 0.075, power 0.801
analyze_bridge(delta_hat = 0.42, se = sqrt(2 / 167), des)
```

See [`bssdbridge/README.md`](bssdbridge/README.md) and the package vignette for more.

## Reproducing the paper

```bash
bash reproduce.sh            # everything, about 15 minutes on a laptop
bash reproduce.sh --quick    # skips the Monte Carlo check behind Supplementary Table S6 (3 minutes)
```

The script runs every `run_*.py` and `survival_exact.py`, saves what each prints
to `results/<script>_output.txt`, and writes the figures to `figures/`. If LaTeX
is installed, it also rebuilds Figure 1 and the two PDFs. On Windows, run the
same `python <script>.py` commands by hand, in any order.

### Which script produces what

Table, figure, and section numbers are those of `manuscript/main.pdf` and
`manuscript/supplement.pdf`. Script names are historical and do not follow the
numbering, because the supplement cites several scripts by name.

| Item in the paper | Script | Reference output | Time |
|---|---|---|---|
| Table 1 (endpoint variances) | definitions only | | |
| Table 2 (power-calibrated and budgeted designs); Algorithms 1 and 2 | `run_table1.py` | `results/run_table1_output.txt` | 5 min |
| Table 3 (what the budgeted design adds at a common sample size) | `run_added_value.py` | `results/run_added_value_output.txt` | 30 s |
| Table 4 (comparison with established approaches, with RMSE) | `run_table4.py --check` | `results/run_table4_output.txt` | 30 s |
| Table 5, Figure 3, and every number of Section 4 (sitagliptin, lenvatinib) | `run_case_figures.py` | `results/run_case_figures_output.txt`, `figures/Casestudy.png` | 4 min |
| Figure 1 (workflow) | `figures/workflow.tex` (TikZ) | `figures/workflow.pdf` | |
| Figure 2 (posterior under conflict) | `run_figure3.py` | `figures/conflict.png` | 5 s |
| Supplement S1 (PPoS under other design priors), S1.1 (design-stage notes) | `run_table1.py` | `results/run_table1_output.txt` | |
| Supplement S2, Tables S9 and S10 (exact survival model) | `survival_exact.py` | `results/survival_exact_output.txt` | 20 s |
| Table S1, Figure S1 (success probability by endpoint type) | `run_figures.py` | `figures/simulation.png` | 5 s |
| Tables S2, S3, S5 (conditional criterion), Table S4 (sensitivity to tau), Section S3.5 | `run_table1.py` | `results/run_table1_output.txt` | |
| Figure S2 (conditional-criterion curves, four examples) | `run_case_figures.py` | `figures/Casestudy_conditional.png` | |
| Figure S3 (probability of declaring consistency, all rules) | `run_figure4.py` | `figures/pos_compare.png` | 5 s |
| Section S3.6, calculations behind Table 4 | `run_table4.py --check` | `results/run_table4_output.txt` | |
| Table S6 (check against simulated individual-level trials) | `run_verify.py` | `results/run_verify_output.txt` | 3 min |
| Tables S7 and S8, checks of Section S3.8 | `run_robustness.py` | `results/run_robustness_output.txt` | 90 s |
| Sections S4 and S5, Tables S11 and S12, Figures S4 and S5 (olmesartan, sorafenib) | `run_case_figures.py` | `figures/Casestudy_olmesartan.png`, `figures/Casestudy_sorafenib.png` | |

Inputs taken from publications (trial sizes, reported effects, confidence
intervals) are written in the scripts next to their sources and are listed in
Table 5 and Supplementary Tables S11 and S12.

Two older names still appear in function names and in printed output. "Joint
budget" and "joint design" mean the budgeted design of the paper, and
"consistency test" means its frequentist benchmark.

### How exact the reproduction is

All results except Supplementary Table S6 are analytic: sample size searches,
normal tail probabilities, and Gauss-Hermite quadrature. They do not depend on
random numbers, and they should agree with `results/` to every printed digit.
Table S6 is a Monte Carlo simulation with a fixed seed. With the package
versions below it reproduces `results/run_verify_output.txt` exactly. With
other versions of NumPy, the simulated rates may differ within their Monte
Carlo intervals.

After a run, `git status --short results figures` lists any file that differs
from the committed reference. The text files in `results/` should not differ.
GitHub Actions enforces this: at every pull request and every push to `main`
it runs the full `reproduce.sh` with the package versions below and fails if
any file in `results/` differs from the committed one. Quantities that are
zero in theory but come out of floating-point arithmetic as round-off of
either sign (for example the bias at `w = 0` in Table 3) are set to zero
before printing, so they read `+0.000` on every platform.

The PNG files will be listed as changed. The committed files carry a
content-credentials (C2PA) metadata block that was added when they were
delivered, and regenerated files do not have it. With the package versions
below, the image data are identical or nearly so: in a rerun on macOS (Apple
silicon), three figures were identical pixel for pixel, and the four
`Casestudy*.png` figures differed in fewer than 500 pixels each, by at most
2 of 255 levels (anti-aliasing). With another Matplotlib version or other
fonts, the tick marks that Matplotlib chooses and the rendering of the text
can differ, while the curves and labels stay the same. The three PDFs carry
their build date, so they also differ after a rebuild.

### Environment used for the committed results

| | Version |
|---|---|
| Python | 3.12 |
| NumPy, SciPy, Matplotlib | 2.5.5, 1.18.1, 3.11.2 (`requirements-lock.txt`) |
| R (package tests only) | 4.5.3, testthat 3 |
| LaTeX (PDFs only) | TeX Live with `latexmk` |

To use exactly these Python packages: `pip install -r requirements-lock.txt`.

## Tests

```bash
pip install pytest
pytest tests/ -q          # 25 tests, under a minute
```

The tests check the sample size searches (including a case that is not
monotone in `n`), the monotonicity of the posterior probability in the local
estimate, the numerical stability of the weight update at extreme estimates,
the published values (n = 63 / 165 / 199, alpha = 0.077, PPoS = 0.63, budgeted
design w* = 0.39 with n = 167), the identity of Remark 2, the fixed-design
operating characteristics, the effective sample sizes, the exact survival
model of Supplement S2, and the printing of zero without a platform-dependent
sign.

The R package has its own tests, which repeat the published tables and examples:

```bash
R CMD INSTALL bssdbridge
Rscript -e 'testthat::test_local("bssdbridge")'
```

GitHub Actions (`.github/workflows/ci.yml`) runs three jobs at every pull
request and every push to `main`: the Python tests, once on Python 3.10 with
`requirements.txt` and once on Python 3.12 with `requirements-lock.txt`; the
full `reproduce.sh` with `requirements-lock.txt`, followed by the comparison
with `results/` described above; and the R package tests.

## Building the manuscript

```bash
cd manuscript
latexmk -pdf main.tex supplement.tex
```

Both files read their figures from `../figures/`. `main.tex` uses the Elsevier
class `elsarticle`; `elsarticle.cls` and `elsarticle-num.bst` are included
unchanged for convenience (LaTeX Project Public License 1.3). The other
packages are standard: `amsmath`, `algorithm`, `algpseudocode`, `booktabs`,
`multirow`, `xurl`, `lineno`, `natbib`, `hyperref`, `geometry`, and `tikz`
with `standalone` for Figure 1.

## Model in brief

- Sampling model: the local effect estimate is `N(delta2, s2^2(n))` on the
  endpoint's scale (mean difference, log odds ratio, or log hazard ratio).
- Prior: `(1 - w) N(delta_v, v_f) + w N(delta1, se1^2 + tau^2)`. The first
  component is weakly informative. The second is the foreign estimate,
  discounted for between-region heterogeneity `tau`.
- Decision rule: declare consistency if `Pr(delta2 > pi * delta1 | data) >= eta`.
- Power-calibrated sample size (`find_n_power`): the smallest `n` with the
  target power at an assumed local effect, reported with the type I error
  rate at the margin.
- Budgeted design (`joint_budget`): the largest weight `w*` whose type I error
  rate at its own power-calibrated sample size stays within `alpha_max`, with
  that sample size.
- Conditional criterion (`find_n`): the smallest `n` at which observing the
  design value would be decisive. Exploratory only: its power is about 50%
  when the design value is the truth.

Two implementation points matter for anyone who reuses the code. The sample
size searches assume no monotonicity in `n`: bisection gives an upper bound,
and every candidate below it is then scanned, so the result is the exact
minimum. The weight `w*` comes from a dense grid over `[0, 1]` with local
refinement. It is a grid approximation: the scan reports how many times
feasibility switches along the grid, and `run_table1.py` checks that grids of
101, 201, and 401 points give the same `w*`.

## Citation

Wang R, Li B, Wu H. Bayesian Sample Size Determination for Bridging Studies
Using Robust Mixture Priors. Manuscript, 2026.

## License

The code is released under the MIT license (see `LICENSE`).
`manuscript/elsarticle.cls` and `manuscript/elsarticle-num.bst` are distributed
by Elsevier under the LaTeX Project Public License.
