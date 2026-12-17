#!/usr/bin/env bash
# Generates the synthetic datasets of the paper's three CT-PatientFlow arms.
#
# Produces: $CT_PFLOW_RESULTS/gens/20_datasets: 20 datasets of each size (1K to 100K
#   patients) for
#   - conditioned_stratified (g4/conditioned_strat_oversample) and conditioned_random
#     (g4/conditioned_oversample): model null_p0.1_s42, guidance gamma 4 with the
#     learned null token, prompts copied from the training patients (stratified by
#     event combination, or drawn at random);
#   - unconditioned (uncond_g1): model uncond_s42 at gamma 1.
#   One size per call: each call seeds once, so a size's datasets do not depend on the
#   other sizes. Each file has its generation_<size>.json.
# Cost: about 30 GPU hours (100K: 3 to 4.5 hours per arm).
# Needs: scripts/02_train.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh
need_build

conditioned=(--models-dir "$MODELS" --version null_p0.1_s42 --vae "$VAE"
  --data-dir "$BUILD" --null token --gamma 4 --num-datasets 20)
for size in "${SIZES[@]}"; do
  py evaluation_notebooks/generate_datasets_conditioned_random_stratified.py \
    "${conditioned[@]}" --prompt-order file --sizes "$size" --gens-dir "$GENS/g4"
  py evaluation_notebooks/generate_datasets_conditioned_random.py \
    "${conditioned[@]}" --sizes "$size" --gens-dir "$GENS/g4"
  py evaluation_notebooks/generate_datasets_unconditioned.py --models-dir "$MODELS" \
    --version uncond_s42 --vae "$VAE" --data-dir "$BUILD" --gamma 1 \
    --num-datasets 20 --sizes "$size" --gens-dir "$GENS/uncond_g1"
done
