#!/usr/bin/env bash
# The figures and tables of the paper, from the aggregate outputs of scripts 01-11.
#
# Produces: $CT_PFLOW_RESULTS/paper: the figures (PDF) and the generated LaTeX
#   tables; $CT_PFLOW_RESULTS/paper_data: the values each of them shows (CSV); and the
#   values of the hand-typed tables (adherence, fidelity, privacy) as CSV.
# Cost: a few minutes of CPU.
# Needs: scripts/04_prognosis.sh to scripts/11_guidance1.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh

py evaluation_notebooks/paper_figures.py --final-dir "$RESULTS" \
  --out-dir "$RESULTS/paper" --data-dir "$RESULTS/paper_data"
# The values of the hand-typed tables and of the counts in the text
# (docs/paper_tables.md).
py evaluation_notebooks/paper_values.py --final-dir "$RESULTS" \
  --out-dir "$RESULTS/paper_values"
