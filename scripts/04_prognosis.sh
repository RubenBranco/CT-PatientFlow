#!/usr/bin/env bash
# Trains the prognostic models of the paper's main comparison and their statistics.
#
# Produces: $CT_PFLOW_RESULTS/runs: one run per arm, task (C1-C5), size and dataset
#   (20 datasets of each of the 8 sizes for the three synthetic arms; seeds 42 and 1-9
#   for the real arm), each with its run.json, predictions and classifier, all at the
#   real arm's step budget and with the paper's switches;
#   runs/summary_original_thr0.5.csv;
#   $CT_PFLOW_RESULTS/stats: the bootstrap contrasts of each synthetic arm with real
#   and of the synthetic arms with each other (Holm over the 40 task x size cells),
#   calibration and reliability curves;
#   the budget check: runs_real_epochs, the real arm trained for 1,024 epochs of its
#   labeled snapshots instead of the step budget (with links to the synthetic arms of
#   runs/), and stats_epochs, the same statistics against that real arm.
# Cost: about 110 hours on one GPU, 5 runs at a time (each real arm 1 h; each synthetic
#   arm 34-39 h); the statistics 5 minutes each. A run whose run.json exists is
#   skipped, so an interrupted call can be repeated.
# Needs: scripts/03_generate.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh
need_build

RUNS=$RESULTS/runs

# Workers of a run_prognosis.py call (one per task): each holds a whole generated
# file in memory, so fewer at the large sizes (this fits 64 GB of RAM).
n_jobs() {  # SIZE ARM
  if [[ $1 -lt 50000 ]]; then
    echo 5
  elif [[ $2 == unconditioned ]]; then
    if [[ $1 -ge 100000 ]]; then echo 2; else echo 3; fi
  else
    if [[ $1 -ge 100000 ]]; then echo 4; else echo 5; fi
  fi
}

py evaluation_notebooks/run_prognosis.py --arm real --tasks "${TASKS[@]}" \
  --seeds "${REAL_SEEDS[@]}" --data-dir "$BUILD" --out-dir "$RUNS" --n-jobs 5 \
  "${SWITCHES[@]}"
for size in "${SIZES[@]}"; do
  for arm in conditioned_stratified conditioned_random unconditioned; do
    if [[ $arm == unconditioned ]]; then gens=$GENS/uncond_g1; else gens=$GENS/g4; fi
    py evaluation_notebooks/run_prognosis.py --arm "$arm" --tasks "${TASKS[@]}" \
      --sizes "$size" --datasets "${DATASETS[@]}" --seeds 42 --data-dir "$BUILD" \
      --gens-dir "$gens" --out-dir "$RUNS" --n-jobs "$(n_jobs "$size" "$arm")" \
      "${SWITCHES[@]}"
  done
done

py evaluation_notebooks/summarize_prognosis.py --out-dir "$RUNS" --view original \
  --threshold 0.5
FAMILIES=(conditioned_stratified:real unconditioned:real conditioned_random:real
  conditioned_random:unconditioned conditioned_stratified:unconditioned
  conditioned_stratified:conditioned_random)
py evaluation_notebooks/compare_prognosis.py --out-dir "$RUNS" \
  --stats-dir "$RESULTS/stats" "${STATS[@]}" --families "${FAMILIES[@]}" \
  --family-sizes "${SIZES[@]}"

# Budget check: the real arm at 1,024 epochs of its labeled snapshots, and the
# synthetic arms against it.
EPOCHS_RUNS=$RESULTS/runs_real_epochs
py evaluation_notebooks/run_prognosis.py --arm real --tasks "${TASKS[@]}" \
  --seeds "${REAL_SEEDS[@]}" --real-epochs 1024 --data-dir "$BUILD" \
  --out-dir "$EPOCHS_RUNS" --n-jobs 5 "${SWITCHES[@]}"
for arm in unconditioned conditioned_random conditioned_stratified; do
  link "../runs/$arm" "$EPOCHS_RUNS/$arm"
done
py evaluation_notebooks/summarize_prognosis.py --out-dir "$EPOCHS_RUNS" \
  --view original --threshold 0.5
py evaluation_notebooks/compare_prognosis.py --out-dir "$EPOCHS_RUNS" \
  --stats-dir "$RESULTS/stats_epochs" "${STATS[@]}" --families "${FAMILIES[@]}" \
  --family-sizes "${SIZES[@]}"
