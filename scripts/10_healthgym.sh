#!/usr/bin/env bash
# The Health Gym baseline (docs/healthgym_baseline.md): a conditioned GAN trained,
# sampled and scored as CT-PatientFlow's conditioned_random arm.
#
# Produces:
#   - $CT_PFLOW_RESULTS/healthgym/models: model s42, trained for 132,000 generator
#     updates in two stages of 66,000; the paper uses s42_stage1, the model saved after
#     the first stage (the second stage diverged), which the same call writes;
#   - $CT_PFLOW_RESULTS/gens/20_datasets/healthgym: 20 datasets of each size from
#     s42_stage1, with the prompts of the conditioned_random datasets of the same size
#     and index;
#   - healthgym/adherence: grid_s42_stage1 and its tables (tables_s42_stage1),
#     real_prompts_s42_stage1, no_event_s42_stage1;
#   - the checks of the generator after each stage (s42 and s42_stage1):
#     healthgym/adherence/sanity_<model> (the first 10,240 grid prompts) and its tables
#     (sanity_tables_<model>); the no-control reference, the same trajectories each
#     scored against another prompt's request (sanity_permuted_<model>, seed 42) and its
#     tables (sanity_permuted_tables_<model>); and 1,000 patients on the CPU
#     (healthgym/checks/gens_<model>), whose generation_1000.json reports duplicate
#     patients (the collapse report);
#   - healthgym/runs: links to the four arms of runs/, the full-trajectory arm and
#     TimeDiff's arm, and the prognosis runs of healthgym_conditioned (8 sizes, datasets
#     0-19); healthgym/stats/<sizes>/paired (vs real, conditioned_random and TimeDiff,
#     Holm over the 40 cells), .../full (vs conditioned_random_full at 10K) and
#     stats/vs_unconditioned;
#   - healthgym/fidelity, fidelity_reproduction, privacy and detection, as TimeDiff's.
# Cost: about 50 GPU hours: training 15.5 h (both stages), generation 6 h, adherence
#   and the checks under 5 min, prognosis 28 h (5 runs at a time), detection 15 min;
#   fidelity, privacy and statistics under an hour of CPU.
# Needs: scripts/09_timediff.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh
need_build

H=$RESULTS/healthgym
ARM=healthgym_conditioned
VERSION=s42_stage1

py train_notebooks/train_healthgym.py --seed 42 --generator-steps 132000 \
  --data-dir "$BUILD" --out-dir "$H/models" --name s42 --device cuda \
  --progress-every 100 --report-every 1000

for size in "${SIZES[@]}"; do
  py evaluation_notebooks/generate_datasets_healthgym.py --models-dir "$H/models" \
    --version "$VERSION" --sizes "$size" --num-datasets 20 --seed 42 \
    --batch-size 4096 --gens-dir "$GENS/healthgym"
done

adherence=(--models-dir "$H/models" --version "$VERSION" --batch-size 4096
  --detector event_definition)
py evaluation_notebooks/run_adherence_healthgym.py "${adherence[@]}" --seed 42 \
  --out-dir "$H/adherence/grid_$VERSION"
py evaluation_notebooks/run_adherence.py --runs "$H/adherence/grid_$VERSION" \
  --detector event_definition --data-dir "$BUILD" \
  --tables-dir "$H/adherence/tables_$VERSION"
py evaluation_notebooks/run_adherence_healthgym.py "${adherence[@]}" \
  --prompts train test --latents 50 --seed 20261124 \
  --tables-dir "$H/adherence/real_prompts_$VERSION"
py evaluation_notebooks/run_adherence_healthgym.py "${adherence[@]}" --prompts none \
  --latents 10000 --seed 20261124 --tables-dir "$H/adherence/no_event_$VERSION"

# The generator after each stage: adherence on the first 10,240 grid prompts, against
# its own prompts and against permuted ones, and duplicates among 1,000 patients.
for model in s42 s42_stage1; do
  a=$H/adherence
  py evaluation_notebooks/run_adherence_healthgym.py --models-dir "$H/models" \
    --version "$model" --batch-size 4096 --detector event_definition --seed 42 \
    --max-prompts 10240 --out-dir "$a/sanity_$model"
  py evaluation_notebooks/permute_adherence_run.py --run "$a/sanity_$model" \
    --seed 42 --max-prompts 10240 --out-dir "$a/sanity_permuted_$model"
  for run in sanity sanity_permuted; do
    py evaluation_notebooks/run_adherence.py --runs "$a/${run}_$model" \
      --detector event_definition --data-dir "$BUILD" \
      --tables-dir "$a/${run}_tables_$model"
  done
  # On the CPU, as recorded: the sampler's noise differs between devices.
  run env CUDA_VISIBLE_DEVICES= "$PYTHON" \
    evaluation_notebooks/generate_datasets_healthgym.py --models-dir "$H/models" \
    --version "$model" --sizes 1000 --num-datasets 1 --seed 42 --batch-size 4096 \
    --gens-dir "$H/checks/gens_$model"
done

for arm in real unconditioned conditioned_random conditioned_stratified; do
  link "../../runs/$arm" "$H/runs/$arm"
done
link ../../ablation/runs/conditioned_random_full "$H/runs/conditioned_random_full"
link ../../timediff/runs/timediff_conditioned "$H/runs/timediff_conditioned"
for size in "${SIZES[@]}"; do
  py evaluation_notebooks/run_prognosis.py --arm "$ARM" --tasks "${TASKS[@]}" \
    --sizes "$size" --datasets "${DATASETS[@]}" --seeds 42 --data-dir "$BUILD" \
    --gens-dir "$GENS/healthgym" --out-dir "$H/runs" --n-jobs 5 "${SWITCHES[@]}"
done
py evaluation_notebooks/summarize_prognosis.py --out-dir "$H/runs" --view original \
  --threshold 0.5
py evaluation_notebooks/compare_prognosis.py --out-dir "$H/runs" \
  --stats-dir "$H/stats/$SIZES_NAME/paired" "${STATS[@]}" \
  --families "$ARM:real" "$ARM:conditioned_random" "$ARM:timediff_conditioned" \
  --family-sizes "${SIZES[@]}"
py evaluation_notebooks/compare_prognosis.py --out-dir "$H/runs" \
  --stats-dir "$H/stats/$SIZES_NAME/full" "${STATS[@]}" \
  --families "$ARM:conditioned_random_full" --family-sizes 10000
py evaluation_notebooks/compare_prognosis.py --out-dir "$H/runs" \
  --stats-dir "$H/stats/vs_unconditioned" "${STATS[@]}" \
  --families "$ARM:unconditioned" --family-sizes "${SIZES[@]}"

fidelity=(--data-dir "$BUILD" --gens-dir "$GENS" --arms "$ARM" --size 10000
  --datasets "${DATASETS[@]}" --n-permutations 999 --seed 42 --n-jobs 8 --no-withhold)
py evaluation_notebooks/evaluate_fidelity.py "${fidelity[@]}" \
  --reproduction-sizes 10000 --out-dir "$H/fidelity"
py evaluation_notebooks/evaluate_fidelity.py "${fidelity[@]}" \
  --reproduction-sizes 1000 10000 100000 --out-dir "$H/fidelity_reproduction"
py evaluation_notebooks/evaluate_privacy.py --data-dir "$BUILD" --gens-dir "$GENS" \
  --out-dir "$H/privacy" --arms "$ARM" --size 10000 --whole-sizes 1000 10000 100000 \
  --datasets "${DATASETS[@]}" --seed 42 --n-jobs 4 --no-withhold
py evaluation_notebooks/detection_score.py --data-dir "$BUILD" --gens-dir "$GENS" \
  --out-dir "$H/detection" --arms real unconditioned "$ARM" --datasets 0 1 2 3 4 \
  --folds 5 --seed 42 --epochs 200 --batch-size 128 --device cuda
