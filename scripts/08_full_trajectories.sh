#!/usr/bin/env bash
# Training examples ablation: the conditioned model trained on one full trajectory per
# training patient (the unconditioned model's examples, with their events) instead of
# event prefixes, scored as the paper's conditioned arms.
#
# Produces, in $CT_PFLOW_RESULTS/ablation:
#   - models: null_p0.1_full_s<seed>, seeds 42, 1, 2 (condition dropout 0.1, the VAE
#     of scripts/02_train.sh);
#   - gens/full_g4: 5 datasets of 10K from the seed-42 model at gamma 4, random and
#     stratified prompts (the prompts of the paper's 10K datasets 0-4);
#   - adherence: the grid of each seed at gamma 4, its tables over the three seeds
#     (detail/full_g4; the training support table, which counts prefix examples, is
#     removed), the prompts of real patients and the no-event prompt;
#   - runs: links to the four arms of runs/, and the arms conditioned_random_full and
#     conditioned_stratified_full at 10K, datasets 0-4; stats: their contrasts with
#     real, their prefix-trained arm and unconditioned (Holm over the 5 tasks);
#   - fidelity: the 10K datasets 0-4 of the paper's synthetic arms and the two new ones.
# Cost: about 4.5 GPU hours: training 35 min, generation 10 min, adherence 1 hour,
#   prognosis 2.5 hours; fidelity and statistics 10 minutes.
# Needs: scripts/04_prognosis.sh (and the VAE of scripts/02_train.sh).
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh
need_build

B=$RESULTS/ablation
M=$B/models
A=$B/adherence
FULL_VERSIONS=(null_p0.1_full_s42 null_p0.1_full_s1 null_p0.1_full_s2)
NEW_ARMS=(conditioned_random_full conditioned_stratified_full)

for seed in "${SEEDS[@]}"; do
  py train_notebooks/train_flow_matching.py --p-uncond 0.1 --examples full \
    --causal --seed "$seed" --epochs 3000 --data-dir "$BUILD" --vae "$VAE" \
    --out-dir "$M" --name "null_p0.1_full_s$seed"
done

model=(--models-dir "$M" --version null_p0.1_full_s42 --vae "$VAE" --data-dir "$BUILD"
  --null token --gamma 4 --sizes 10000 --num-datasets 5 --gens-dir "$B/gens/full_g4")
py evaluation_notebooks/generate_datasets_conditioned_random.py "${model[@]}"
py evaluation_notebooks/generate_datasets_conditioned_random_stratified.py \
  "${model[@]}" --prompt-order file

for seed in "${SEEDS[@]}"; do
  py evaluation_notebooks/run_adherence.py --models-dir "$M" \
    --version "null_p0.1_full_s$seed" --vae "$VAE" --null token --gamma 4 --seed 42 \
    --detector event_definition --out-dir "$A/null_p0.1_full_s${seed}_g4"
done
py evaluation_notebooks/run_adherence.py --runs "$A"/null_p0.1_full_s{42,1,2}_g4 \
  --detector event_definition --data-dir "$BUILD" --tables-dir "$A/detail/full_g4"
run rm -f "$A/detail/full_g4/support.csv"
prompts=(--models-dir "$M" --version "${FULL_VERSIONS[@]}" --vae "$VAE" --null token
  --gamma 4 --seed 20261124 --detector event_definition)
py evaluation_notebooks/run_adherence.py --prompts train test "${prompts[@]}" \
  --latents 50 --data-dir "$BUILD" --tables-dir "$A/real_prompts_g4"
py evaluation_notebooks/run_adherence.py --prompts none "${prompts[@]}" \
  --latents 10000 --paired-run "$A/null_p0.1_full_s42_g4" --tables-dir "$A/no_event_g4"

for arm in real unconditioned conditioned_random conditioned_stratified; do
  link "../../runs/$arm" "$B/runs/$arm"
done
for arm in "${NEW_ARMS[@]}"; do
  py evaluation_notebooks/run_prognosis.py --arm "$arm" --tasks "${TASKS[@]}" \
    --sizes 10000 --datasets 0 1 2 3 4 --seeds 42 --data-dir "$BUILD" \
    --gens-dir "$B/gens/full_g4" --out-dir "$B/runs" --n-jobs 5 "${SWITCHES[@]}"
done

# The fidelity script reads every arm from one folder.
link ../../gens/20_datasets/g4 "$B/fidelity_gens/g4"
link ../../gens/20_datasets/uncond_g1 "$B/fidelity_gens/uncond_g1"
link ../gens/full_g4 "$B/fidelity_gens/full_g4"
py evaluation_notebooks/evaluate_fidelity.py --data-dir "$BUILD" \
  --gens-dir "$B/fidelity_gens" --out-dir "$B/fidelity" \
  --arms unconditioned conditioned_random conditioned_stratified "${NEW_ARMS[@]}" \
  --size 10000 --datasets 0 1 2 3 4 --reproduction-sizes 10000 --n-permutations 999 \
  --seed 42 --n-jobs 8 --no-withhold

py evaluation_notebooks/summarize_prognosis.py --out-dir "$B/runs" --view original \
  --threshold 0.5
families=()
for arm in "${NEW_ARMS[@]}"; do
  families+=("$arm:real" "$arm:${arm%_full}" "$arm:unconditioned")
done
py evaluation_notebooks/compare_prognosis.py --out-dir "$B/runs" \
  --stats-dir "$B/stats" "${STATS[@]}" --families "${families[@]}" \
  --family-sizes 10000
