#!/usr/bin/env bash
# Trains CT-PatientFlow on the paper's data build.
#
# Produces: $CT_PFLOW_RESULTS/models: the VAE (vae_final.pt), the conditioned
#   flow-matching fields with condition dropout 0.1 (the null branch of classifier-free
#   guidance) for seeds 42, 1 and 2 (null_p0.1_s42 generates every conditioned
#   dataset; the three seeds are the adherence results), and the unconditioned fields
#   (uncond_s42). Each model has its config_<name>.json and losses.
# Cost: about 1.5 GPU hours (VAE 7 min, each conditioned model 24 min, the
#   unconditioned one 10 min, on one RTX 3090 Ti).
# Needs: scripts/01_build_data.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh
need_build

py train_notebooks/train_autoencoder.py --epochs 150 --data-dir "$BUILD" \
  --out-dir "$MODELS" --name final
for seed in "${SEEDS[@]}"; do
  py train_notebooks/train_flow_matching.py --p-uncond 0.1 --examples prefixes \
    --causal --seed "$seed" --epochs 3000 --data-dir "$BUILD" --vae "$VAE" \
    --out-dir "$MODELS" --name "null_p0.1_s$seed"
done
py train_notebooks/train_flow_matching.py --unconditioned --p-uncond 0 \
  --examples full --causal --seed 42 --epochs 3000 --data-dir "$BUILD" --vae "$VAE" \
  --out-dir "$MODELS" --name uncond_s42
