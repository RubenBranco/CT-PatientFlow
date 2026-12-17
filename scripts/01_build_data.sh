#!/usr/bin/env bash
# Builds the data of the paper from the BRAINTEASER snapshot file.
#
# Produces: $CT_PFLOW_DATA/builds/backfill, the build every model and analysis uses
#   (Height and Weight filled with the means of the training patients, ALSFRS-R items
#   filled forward then backward within each patient), and builds/forward (items
#   filled forward only), which endpoint_counts.py compares the endpoint counts with.
#   The patients of each split are those of $CT_PFLOW_DATA/train.csv and test.csv.
# Cost: a few minutes on the CPU.
# Needs: CT_PFLOW_DATA (the patient split) and CT_PFLOW_SNAPSHOTS.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/common.sh
need_data
need_snapshots

for fill in forward-backward forward; do
  case $fill in
    forward-backward) out=$BUILD ;;
    forward) out=$DATA/builds/forward ;;
  esac
  py preprocessing_notebooks/build_dataset.py --snapshots "$SNAPSHOTS" \
    --split-from "$DATA" --height-weight-mean train --alsfrs-fill "$fill" \
    --out-dir "$out"
done
