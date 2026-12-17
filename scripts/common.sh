# Settings shared by the numbered scripts of this folder, which source it after
# changing to the root of the repository. Not meant to be run on its own.
#
# Environment (see ct_patientflow/paths.py):
#   CT_PFLOW_DATA       the restricted data folder: the patient split (train.csv,
#                       test.csv, train_events.csv, test_events.csv) and builds/
#                       (default: data)
#   CT_PFLOW_SNAPSHOTS  the BRAINTEASER snapshot file (default:
#                       $CT_PFLOW_DATA/snapshots_critical_C1.csv)
#   CT_PFLOW_RESULTS    root of every output (default: results)
#   PYTHON              the interpreter (default: python, the one on the PATH)
#   DRY_RUN=1           print the commands without running them

set -euo pipefail

PYTHON=${PYTHON:-python}
DRY_RUN=${DRY_RUN:-0}
DATA=${CT_PFLOW_DATA:-data}
SNAPSHOTS=${CT_PFLOW_SNAPSHOTS:-$DATA/snapshots_critical_C1.csv}
RESULTS=${CT_PFLOW_RESULTS:-results}
# The data build of the paper (01_build_data.sh): train-only Height/Weight means,
# ALSFRS-R items filled forward then backward within each patient.
BUILD=$DATA/builds/backfill

MODELS=$RESULTS/models
VAE=$MODELS/vae_final.pt
GENS=$RESULTS/gens/20_datasets

SIZES=(1000 2000 5000 10000 25000 50000 75000 100000)
SIZES_NAME=$(IFS=_; echo "${SIZES[*]}")  # stats folder of the 8-size designs
DATASETS=($(seq 0 19))
TASKS=(1 2 3 4 5)
REAL_SEEDS=(42 1 2 3 4 5 6 7 8 9)
SEEDS=(42 1 2)  # seeds of the conditioned models trained for adherence
VERSIONS=(null_p0.1_s42 null_p0.1_s1 null_p0.1_s2)
# Prognosis switches of every run in the paper: the NIV, PEG and Tracheostomy flags
# left out of the static features, and censored windows left out.
SWITCHES=(--exclude-static-features NIV PEG Tracheostomy --exclude-censored)
# Bootstrap settings of every compare_prognosis.py call.
STATS=(--replicates 200000 --seed 20261124 --margin 0.05
  --primary conditioned_stratified
  --metric auroc balanced_accuracy auprc brier citl --n-jobs 5)

# run CMD...: print CMD, then run it unless DRY_RUN=1.
run() {
  printf '+'
  printf ' %q' "$@"
  printf '\n'
  if [[ $DRY_RUN != 1 ]]; then
    "$@"
  fi
}

# py ARGS...: run the interpreter with ARGS.
py() {
  run "$PYTHON" "$@"
}

# link TARGET NAME: the symbolic link NAME -> TARGET, TARGET relative to NAME's folder
# (so that the results folder can move).
link() {
  run mkdir -p "$(dirname "$2")"
  run ln -sfn "$1" "$2"
}

fail() {
  echo "error: $*" >&2
  exit 1
}

# need_data: CT_PFLOW_DATA holds the patient split.
need_data() {
  [[ $DRY_RUN == 1 ]] && return 0
  [[ -f $DATA/train.csv && -f $DATA/test.csv ]] \
    || fail "CT_PFLOW_DATA=$DATA holds no train.csv and test.csv; set CT_PFLOW_DATA" \
      "to the restricted data folder"
}

# need_snapshots: CT_PFLOW_SNAPSHOTS is a file.
need_snapshots() {
  [[ $DRY_RUN == 1 ]] && return 0
  [[ -f $SNAPSHOTS ]] \
    || fail "no snapshot file at $SNAPSHOTS; set CT_PFLOW_SNAPSHOTS to the" \
      "BRAINTEASER snapshot file (snapshots_critical_C1.csv)"
}

# need_build: the data build of 01_build_data.sh exists.
need_build() {
  need_data
  [[ $DRY_RUN == 1 ]] && return 0
  [[ -f $BUILD/build.json ]] \
    || fail "no data build in $BUILD (CT_PFLOW_DATA=$DATA); run" \
      "scripts/01_build_data.sh first"
}
