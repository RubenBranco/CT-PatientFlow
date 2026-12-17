#!/usr/bin/env bash
# Fidelity, privacy and detection of the three synthetic arms, and the description of
# the data.
#
# Produces, in $CT_PFLOW_RESULTS:
#   - fidelity: the 10K datasets 0-19 of each arm against the training patients
#     (marginals, correlations, visits, event sequences), with the reproduction of
#     rare event sequences at 1K, 10K and 100K;
#   - privacy: distances to the closest record, membership and attribute inference
#     and PRDC, on whole datasets at 1K, 10K and 100K and on 10K datasets subsampled
#     to the size of the real splits;
#   - detection: a classifier telling real from synthetic patients (5 folds, datasets
#     0-4, at full size and size-matched);
#   - counts: the endpoint counts per task and split (against the forward-filled build);
#   - data_summary: the patient flow, visit counts and missingness of the data.
# Cost: about 30 minutes: fidelity 5 min and privacy 20 min (CPU), detection 25 min
#   (GPU), counts and data summary 3 min.
# Needs: scripts/03_generate.sh (and builds/forward of scripts/01_build_data.sh).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh
need_build
need_snapshots

ARMS=(conditioned_stratified conditioned_random unconditioned)

py evaluation_notebooks/evaluate_fidelity.py --data-dir "$BUILD" --gens-dir "$GENS" \
  --out-dir "$RESULTS/fidelity" --arms "${ARMS[@]}" --size 10000 \
  --datasets "${DATASETS[@]}" --reproduction-sizes 1000 10000 100000 \
  --n-permutations 999 --seed 42 --n-jobs 8 --no-withhold
py evaluation_notebooks/evaluate_privacy.py --data-dir "$BUILD" --gens-dir "$GENS" \
  --out-dir "$RESULTS/privacy" --arms "${ARMS[@]}" --size 10000 \
  --whole-sizes 1000 10000 100000 --datasets "${DATASETS[@]}" --seed 42 --n-jobs 8 \
  --no-withhold
py evaluation_notebooks/detection_score.py --data-dir "$BUILD" --gens-dir "$GENS" \
  --out-dir "$RESULTS/detection" --arms real unconditioned conditioned_random \
  conditioned_stratified --datasets 0 1 2 3 4 --folds 5 --seed 42 --epochs 200 \
  --batch-size 128 --device cuda
py evaluation_notebooks/endpoint_counts.py --data-dir "$BUILD" \
  --reference-dir "$DATA/builds/forward" --out-dir "$RESULTS/counts" --no-withhold
py evaluation_notebooks/dataset_summary.py --data-dir "$BUILD" \
  --snapshots "$SNAPSHOTS" --out-dir "$RESULTS/data_summary"
