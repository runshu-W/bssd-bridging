#!/usr/bin/env bash
# Regenerate every table and figure of the paper from a clean clone.
#
#   bash reproduce.sh              run everything (about 15 minutes on a laptop)
#   bash reproduce.sh --quick      skip run_verify.py, the Monte Carlo check behind
#                                  Supplementary Table S6 (about 3 minutes of the total)
#   PYTHON=python3.12 bash reproduce.sh     choose the interpreter
#
# Text output goes to results/<script>_output.txt and figures go to figures/.
# The files committed in results/ and figures/ were produced by this script, so
# `git status --short results` after a run shows whether your machine reproduces
# the text output exactly (see README.md for what to expect of the figures).
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
QUICK=0
[ "${1:-}" = "--quick" ] && QUICK=1
export MPLBACKEND=Agg
mkdir -p results figures

run() {   # run <script.py> [args...]: print to the screen and save to results/
  local name="${1%.py}"
  echo
  echo "==> $PY $*"
  local t0=$SECONDS
  "$PY" -u "$@" | tee "results/${name}_output.txt"
  echo "    (${name}: $((SECONDS - t0)) s)"
}

echo "Python: $("$PY" --version 2>&1)"
"$PY" - <<'EOF'
import numpy, scipy, matplotlib
print("numpy", numpy.__version__, "| scipy", scipy.__version__, "| matplotlib", matplotlib.__version__)
EOF

# ---- main text -----------------------------------------------------------
run run_table1.py          # Table 2; Supplementary Tables S2-S5; Sections S1, S1.1, S3.5
run run_added_value.py     # Table 3
run run_table4.py --check  # Table 4 and the simulation check of its RMSE column
run run_figure3.py         # Figure 2   -> figures/conflict.png
run run_case_figures.py    # Figure 3, Table 5 and Section 4; Supplementary Figures S2, S4, S5,
                           # Tables S11-S12 and Sections S4-S5 -> figures/Casestudy*.png

# ---- supplement ----------------------------------------------------------
run run_figures.py         # Supplementary Figure S1 -> figures/simulation.png
run run_figure4.py         # Supplementary Figure S3 -> figures/pos_compare.png
run run_robustness.py      # Supplementary Tables S7-S8 and the checks of Section S3.8
run survival_exact.py      # Supplementary Section S2 and Tables S9-S10
if [ "$QUICK" -eq 0 ]; then
  run run_verify.py        # Supplementary Table S6 (Monte Carlo, fixed seed)
else
  echo; echo "==> skipped run_verify.py (--quick)"
fi

# ---- Figure 1 (TikZ) and the two PDFs, if LaTeX is installed --------------
if command -v pdflatex >/dev/null 2>&1; then
  echo; echo "==> Figure 1: figures/workflow.pdf"
  (cd figures && pdflatex -interaction=nonstopmode -halt-on-error workflow.tex >/dev/null \
     && rm -f workflow.aux workflow.log)
  if command -v latexmk >/dev/null 2>&1; then
    echo "==> manuscript/main.pdf and manuscript/supplement.pdf"
    (cd manuscript && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex supplement.tex >/dev/null \
       && latexmk -c main.tex supplement.tex >/dev/null 2>&1 && rm -f main.bbl main.spl)
  else
    echo "    latexmk not found: skipped the manuscript PDFs"
  fi
else
  echo; echo "==> LaTeX not found: skipped Figure 1 and the manuscript PDFs"
fi

echo
echo "Done. Compare with the committed reference files:  git status --short results"
