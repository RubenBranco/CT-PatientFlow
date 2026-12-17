#!/usr/bin/env bash
# Augmentation baselines and real plus synthetic training.
#
# Produces, in $CT_PFLOW_RESULTS/augment:
#   - runs: links to the four arms of runs/, and the prognosis runs of
#     real_plus_<arm> (the real training snapshots plus synthetic dataset j of each
#     synthetic arm, 1K and 10K, datasets 0-4), bootstrap (cohorts of N training
#     patients drawn with replacement, 1K, 10K and 100K, datasets 0-4), jitter (the
#     bootstrap cohorts with label-preserving input noise) and oversample (the real
#     training snapshots with the positives drawn until they equal the negatives,
#     seeds 42 and 1-9; read its AUROC, AUPRC and balanced accuracy, not its
#     calibration);
#   - stats/real_plus and stats/baselines: their contrasts, each design its own Holm
#     family.
# Cost: about 10 GPU hours of prognosis, 5 runs at a time; 15 minutes of statistics.
# Needs: scripts/04_prognosis.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh
need_build

AUG=$RESULTS/augment
RUNS=$AUG/runs
SYNTHETIC=(unconditioned conditioned_random conditioned_stratified)

for arm in real "${SYNTHETIC[@]}"; do
  link "../../runs/$arm" "$RUNS/$arm"
done

prognosis() {
  py evaluation_notebooks/run_prognosis.py --tasks "${TASKS[@]}" "$@" \
    --data-dir "$BUILD" --out-dir "$RUNS" --n-jobs 5 "${SWITCHES[@]}"
}
for arm in "${SYNTHETIC[@]}"; do
  if [[ $arm == unconditioned ]]; then gens=$GENS/uncond_g1; else gens=$GENS/g4; fi
  for size in 1000 10000; do
    prognosis --arm "real_plus_$arm" --sizes "$size" --datasets 0 1 2 3 4 --seeds 42 \
      --gens-dir "$gens"
  done
done
for arm in bootstrap jitter; do
  prognosis --arm "$arm" --sizes 1000 10000 100000 --datasets 0 1 2 3 4 --seeds 42
done
prognosis --arm oversample --seeds "${REAL_SEEDS[@]}"

py evaluation_notebooks/summarize_prognosis.py --out-dir "$RUNS" --view original \
  --threshold 0.5
real_plus=() baselines=(bootstrap:real jitter:real oversample:real jitter:bootstrap)
for arm in "${SYNTHETIC[@]}"; do
  real_plus+=("real_plus_$arm:real" "real_plus_$arm:$arm")
  baselines+=("$arm:bootstrap" "$arm:jitter")
done
py evaluation_notebooks/compare_prognosis.py --out-dir "$RUNS" \
  --stats-dir "$AUG/stats/real_plus" "${STATS[@]}" --families "${real_plus[@]}" \
  --family-sizes 1000 10000
py evaluation_notebooks/compare_prognosis.py --out-dir "$RUNS" \
  --stats-dir "$AUG/stats/baselines" "${STATS[@]}" --families "${baselines[@]}" \
  --family-sizes 1000 10000 100000
