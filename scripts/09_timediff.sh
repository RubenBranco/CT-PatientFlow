#!/usr/bin/env bash
# The TimeDiff baseline (docs/timediff_baseline.md): a conditioned diffusion model
# trained, sampled and scored as CT-PatientFlow's conditioned_random arm.
#
# Produces:
#   - third_party/TimeDiff: TimeDiff's code at the pinned commit (fetched, not ours);
#   - $CT_PFLOW_RESULTS/timediff/models: model s42 (132,000 steps, our conditioned
#     model's step count);
#   - $CT_PFLOW_RESULTS/gens/20_datasets/timediff: 20 datasets of each size, with the
#     prompts of the conditioned_random datasets of the same size and index;
#   - timediff/adherence: the grid run (grid_s42) and its tables (tables_s42), the
#     prompts of real patients (real_prompts_s42) and the no-event prompt
#     (no_event_s42);
#   - timediff/runs: links to the four arms of runs/ and to the full-trajectory arm,
#     and the prognosis runs of timediff_conditioned (8 sizes, datasets 0-19);
#     timediff/stats/<sizes>/paired (vs real and conditioned_random, Holm over the 40
#     cells), .../full (vs conditioned_random_full at 10K) and stats/vs_unconditioned;
#   - timediff/fidelity (10K datasets, reproduction at 10K), fidelity_reproduction
#     (reproduction at 1K, 10K and 100K), privacy and detection, as
#     scripts/06_analyses.sh.
# Cost: about 85 GPU hours: training 2 h, generation 44 h (100K 14 h, 75K 17 h), grid
#   6 h, prompts 20 min, prognosis 33 h (5 runs at a time), detection 15 min; fidelity,
#   privacy and statistics under an hour of CPU.
# Needs: scripts/08_full_trajectories.sh (whose 10K arm the stats compare with), and
#   so scripts/04_prognosis.sh; git and network access for the fetch.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh
need_build

T=$RESULTS/timediff
ARM=timediff_conditioned

run bash third_party/fetch_timediff.sh
py train_notebooks/train_timediff.py --seed 42 --steps 132000 --data-dir "$BUILD" \
  --out-dir "$T/models" --name s42

for size in "${SIZES[@]}"; do
  py evaluation_notebooks/generate_datasets_timediff.py --models-dir "$T/models" \
    --version s42 --sizes "$size" --num-datasets 20 --seed 42 --batch-size 4096 \
    --gens-dir "$GENS/timediff"
done

adherence=(--models-dir "$T/models" --version s42 --batch-size 4096
  --detector event_definition)
py evaluation_notebooks/run_adherence_timediff.py "${adherence[@]}" --seed 42 \
  --out-dir "$T/adherence/grid_s42"
py evaluation_notebooks/run_adherence.py --runs "$T/adherence/grid_s42" \
  --detector event_definition --data-dir "$BUILD" --tables-dir "$T/adherence/tables_s42"
py evaluation_notebooks/run_adherence_timediff.py "${adherence[@]}" \
  --prompts train test --latents 50 --seed 20261124 \
  --tables-dir "$T/adherence/real_prompts_s42"
py evaluation_notebooks/run_adherence_timediff.py "${adherence[@]}" --prompts none \
  --latents 10000 --seed 20261124 --tables-dir "$T/adherence/no_event_s42"

for arm in real unconditioned conditioned_random conditioned_stratified; do
  link "../../runs/$arm" "$T/runs/$arm"
done
link ../../ablation/runs/conditioned_random_full "$T/runs/conditioned_random_full"
for size in "${SIZES[@]}"; do
  py evaluation_notebooks/run_prognosis.py --arm "$ARM" --tasks "${TASKS[@]}" \
    --sizes "$size" --datasets "${DATASETS[@]}" --seeds 42 --data-dir "$BUILD" \
    --gens-dir "$GENS/timediff" --out-dir "$T/runs" --n-jobs 5 "${SWITCHES[@]}"
done
py evaluation_notebooks/summarize_prognosis.py --out-dir "$T/runs" --view original \
  --threshold 0.5
py evaluation_notebooks/compare_prognosis.py --out-dir "$T/runs" \
  --stats-dir "$T/stats/$SIZES_NAME/paired" "${STATS[@]}" \
  --families "$ARM:real" "$ARM:conditioned_random" --family-sizes "${SIZES[@]}"
py evaluation_notebooks/compare_prognosis.py --out-dir "$T/runs" \
  --stats-dir "$T/stats/$SIZES_NAME/full" "${STATS[@]}" \
  --families "$ARM:conditioned_random_full" --family-sizes 10000
py evaluation_notebooks/compare_prognosis.py --out-dir "$T/runs" \
  --stats-dir "$T/stats/vs_unconditioned" "${STATS[@]}" \
  --families "$ARM:unconditioned" --family-sizes "${SIZES[@]}"

fidelity=(--data-dir "$BUILD" --gens-dir "$GENS" --arms "$ARM" --size 10000
  --datasets "${DATASETS[@]}" --n-permutations 999 --seed 42 --n-jobs 8 --no-withhold)
py evaluation_notebooks/evaluate_fidelity.py "${fidelity[@]}" \
  --reproduction-sizes 10000 --out-dir "$T/fidelity"
py evaluation_notebooks/evaluate_fidelity.py "${fidelity[@]}" \
  --reproduction-sizes 1000 10000 100000 --out-dir "$T/fidelity_reproduction"
py evaluation_notebooks/evaluate_privacy.py --data-dir "$BUILD" --gens-dir "$GENS" \
  --out-dir "$T/privacy" --arms "$ARM" --size 10000 --whole-sizes 1000 10000 100000 \
  --datasets "${DATASETS[@]}" --seed 42 --n-jobs 4 --no-withhold
py evaluation_notebooks/detection_score.py --data-dir "$BUILD" --gens-dir "$GENS" \
  --out-dir "$T/detection" --arms real unconditioned "$ARM" --datasets 0 1 2 3 4 \
  --folds 5 --seed 42 --epochs 200 --batch-size 128 --device cuda
