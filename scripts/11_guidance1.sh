#!/usr/bin/env bash
# CT-PatientFlow without guidance: the conditioned_random arm sampled at gamma 1
# (arm conditioned_random_g1) as a prognosis arm, with its adherence, fidelity,
# privacy and detection.
#
# Produces:
#   - $CT_PFLOW_RESULTS/gens/20_datasets/g1: 20 datasets of each size from model
#     null_p0.1_s42 with random prompts at gamma 1 (one size per call, so each size has
#     the prompts and noise of the gamma-4 datasets of that size);
#   - guidance1/adherence: real_prompts_g1 and no_event_g1, the prompt sets of
#     scripts/05_adherence.sh at gamma 1;
#   - guidance1/runs: links to the four arms of runs/ and to TimeDiff's arm, and the
#     prognosis runs of conditioned_random_g1 (8 sizes, datasets 0-19);
#     guidance1/stats/<sizes>: its contrasts with real, conditioned_random,
#     unconditioned and TimeDiff (Holm over the 40 cells of each);
#   - guidance1/fidelity, fidelity_reproduction, privacy and detection, as the
#     baselines'.
# Cost: about 55 GPU hours: generation 10 h, adherence 10 min, prognosis 45 h (5 runs
#   at a time), detection 20 min; fidelity, privacy and statistics under an hour of CPU.
# Needs: scripts/05_adherence.sh (its gamma-1 grid run pairs the no-event prompt) and
#   scripts/09_timediff.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh
need_build

R=$RESULTS/guidance1
ARM=conditioned_random_g1

for size in "${SIZES[@]}"; do
  py evaluation_notebooks/generate_datasets_conditioned_random.py \
    --models-dir "$MODELS" --version null_p0.1_s42 --vae "$VAE" --data-dir "$BUILD" \
    --null token --gamma 1 --num-datasets 20 --sizes "$size" --gens-dir "$GENS/g1"
done

prompts=(--models-dir "$MODELS" --version "${VERSIONS[@]}" --vae "$VAE" --null token
  --gamma 1 --seed 20261124 --detector event_definition)
py evaluation_notebooks/run_adherence.py --prompts train test "${prompts[@]}" \
  --latents 50 --data-dir "$BUILD" --tables-dir "$R/adherence/real_prompts_g1"
py evaluation_notebooks/run_adherence.py --prompts none "${prompts[@]}" \
  --latents 10000 --paired-run "$RESULTS/adherence/null_p0.1_s42_g1" \
  --tables-dir "$R/adherence/no_event_g1"

for arm in real unconditioned conditioned_random conditioned_stratified; do
  link "../../runs/$arm" "$R/runs/$arm"
done
link ../../timediff/runs/timediff_conditioned "$R/runs/timediff_conditioned"
for size in "${SIZES[@]}"; do
  py evaluation_notebooks/run_prognosis.py --arm "$ARM" --tasks "${TASKS[@]}" \
    --sizes "$size" --datasets "${DATASETS[@]}" --seeds 42 --data-dir "$BUILD" \
    --gens-dir "$GENS/g1" --out-dir "$R/runs" --n-jobs 5 "${SWITCHES[@]}"
done
py evaluation_notebooks/summarize_prognosis.py --out-dir "$R/runs" --view original \
  --threshold 0.5
py evaluation_notebooks/compare_prognosis.py --out-dir "$R/runs" \
  --stats-dir "$R/stats/$SIZES_NAME" "${STATS[@]}" \
  --families "$ARM:real" "$ARM:conditioned_random" "$ARM:unconditioned" \
  "$ARM:timediff_conditioned" --family-sizes "${SIZES[@]}"

fidelity=(--data-dir "$BUILD" --gens-dir "$GENS" --arms "$ARM" --size 10000
  --datasets "${DATASETS[@]}" --n-permutations 999 --seed 42 --n-jobs 8 --no-withhold)
py evaluation_notebooks/evaluate_fidelity.py "${fidelity[@]}" \
  --reproduction-sizes 10000 --out-dir "$R/fidelity"
py evaluation_notebooks/evaluate_fidelity.py "${fidelity[@]}" \
  --reproduction-sizes 1000 10000 100000 --out-dir "$R/fidelity_reproduction"
py evaluation_notebooks/evaluate_privacy.py --data-dir "$BUILD" --gens-dir "$GENS" \
  --out-dir "$R/privacy" --arms "$ARM" --size 10000 --whole-sizes 1000 10000 100000 \
  --datasets "${DATASETS[@]}" --seed 42 --n-jobs 4 --no-withhold
py evaluation_notebooks/detection_score.py --data-dir "$BUILD" --gens-dir "$GENS" \
  --out-dir "$R/detection" --arms real unconditioned "$ARM" --datasets 0 1 2 3 4 \
  --folds 5 --seed 42 --epochs 200 --batch-size 128 --device cuda
