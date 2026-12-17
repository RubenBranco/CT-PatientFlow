"""Train the prognostic models of every arm and save per-snapshot test probabilities.

One script for all arms. Every classifier of a task, real or synthetic, trains for the
same number of steps, ``STEP_BUDGET[task]``: 1,024 epochs of 64-snapshot batches
over every training snapshot of the real patients before any exclusion. Each arm
otherwise follows the code path of the submitted version's ``run_metrics_*.py``
scripts (commit c7d4e0a):

- ``real``: WithEvents train split, batch size 64. The submitted version trained 1,024
  epochs of this split; here the arm trains for the step budget, like every other arm.
  ``--real-epochs 1024`` (into another ``--out-dir``) trains it as the submitted
  version did, for the supplement's check of the budget.
- ``unconditioned``, ``conditioned_random`` and ``conditioned_stratified``: each
  generated dataset is converted with the legacy module; the batch size is
  clip(n // 50, 64, 1024), used for training and for scoring.

Further arms (``FURTHER_ARMS``: the paper's baselines and supplementary analyses):
``real_plus_<arm>`` (the real training snapshots, then dataset j of a synthetic arm),
``bootstrap`` (cohorts of real training patients drawn with replacement), ``jitter``
(the bootstrap cohorts with label-preserving noise on the inputs), ``oversample`` (the
real snapshots with positives drawn until they equal the negatives),
``conditioned_{random,stratified}_full`` (datasets of the conditioned model trained on
full trajectories), ``timediff_conditioned`` (datasets of the conditioned TimeDiff
baseline, ``generate_datasets_timediff.py``), ``healthgym_conditioned`` (datasets of
the conditioned Health Gym baseline, ``generate_datasets_healthgym.py``) and
``conditioned_random_g1`` (datasets of the paper's conditioned model and random
prompts sampled at gamma 1, without guidance). Their training sets, batch sizes and
run.json fields: ``docs/output_schema.md``.

Every model is scored once on the legacy test set, a superset of the WithEvents
one; ``in_unified`` flags the snapshots that the WithEvents test set also holds.
Output layout and fields: ``docs/output_schema.md``, i.e.
``<out_dir>/<arm>/task=<k>/size=<n>/ds=<j>/seed=<s>/``, with ``predictions.parquet``,
``classifier.pt`` (the classifier's ``state_dict``) and ``run.json``.
A run whose ``run.json`` exists is skipped, so a sweep resumes after a crash.
``--counts-only`` trains nothing: it writes the train counts of every requested
run to ``<out_dir>/<arm>/train_counts.csv``.

The defaults are the paper's: the data build ``$CT_PFLOW_DATA/builds/backfill``; the
static features NIV, PEG and Tracheostomy left out of the classifiers' inputs
(``--exclude-static-features``); the windows with less than 180 days of follow-up of
patients who never reach the endpoint left out (``--exclude-censored``); each arm's
paper datasets (``ARM_GENS_DIRS``); and ``$CT_PFLOW_RESULTS/runs``, which holds only
runs with the paper's switches.

Example::

    python evaluation_notebooks/run_prognosis.py --arm conditioned_random \\
        --tasks 1 2 --sizes 1000 --datasets 0 1
"""

import argparse
import hashlib
import json
import os
import pickle
import platform
import subprocess
import sys
import time
import warnings
from datetime import datetime
from multiprocessing import cpu_count
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from torch.utils.data import TensorDataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ct_patientflow.augmentation import (  # noqa: E402
    JITTER_MAGNITUDES,
    concatenate,
    jitter_snapshots,
    oversample_positives,
    snapshot_indices,
)
from ct_patientflow.data import (
    _kept_static_features,  # reused, so that the kept columns follow data.py's rule
)
from ct_patientflow.data import (  # noqa: E402
    BrainteaserDataModule,
    BrainteaserDataModuleWithEvents,
    ContinuousFeature,
)
from ct_patientflow.metrics import predict_proba, train_prognostic_model  # noqa: E402
from ct_patientflow.paths import BUILD_DIR, RESULTS_DIR  # noqa: E402
from ct_patientflow.provenance import build_sha1  # noqa: E402

ARMS = ("real", "unconditioned", "conditioned_random", "conditioned_stratified")
FURTHER_ARMS = (
    "real_plus_unconditioned",
    "real_plus_conditioned_random",
    "real_plus_conditioned_stratified",
    "bootstrap",
    "jitter",
    "oversample",
    "conditioned_random_full",
    "conditioned_stratified_full",
    "timediff_conditioned",
    "healthgym_conditioned",
    "conditioned_random_g1",
)
# Trained on as many patients as the real arm: one run per seed at size "real",
# whatever --sizes and --datasets say.
REAL_SIZED_ARMS = ("real", "oversample")
TASKS = (1, 2, 3, 4, 5)
SIZES = (1000, 2000, 5000, 10000, 25000, 50000, 75000, 100000)
N_DATASETS = 20
DEFAULT_DATA_DIR = BUILD_DIR
DEFAULT_GENS_DIR = RESULTS_DIR / "gens" / "20_datasets"
DEFAULT_OUT_DIR = RESULTS_DIR / "runs"
# The paper's switches, the defaults: static features left out of the classifiers'
# inputs, and the censored windows left out.
PAPER_EXCLUDED_FEATURES = ["NIV", "PEG", "Tracheostomy"]
PAPER_EXCLUDE_CENSORED = True
# Hashed into run.json.
CODE_FILES = (
    "evaluation_notebooks/run_prognosis.py",
    "ct_patientflow/metrics.py",
    "ct_patientflow/data.py",
    "ct_patientflow/augmentation.py",
)

SEED = 42  # data-module seed of every producer script
K_DAYS = 180
REAL_EPOCHS = 1024
REAL_BATCH_SIZE = 64
# Generated datasets of each synthetic arm, relative to --gens-dir.
GENS_FILES = {
    "unconditioned": "UNCONDITIONED_NUM_EXAMPLES={n}.pkl",
    "conditioned_random": (
        "conditioned_oversample/CONDITIONED_UNBIASED_NUM_EXAMPLES={n}.pkl"
    ),
    "conditioned_stratified": (
        "conditioned_strat_oversample/CONDITIONED_UNBIASED_NUM_EXAMPLES={n}.pkl"
    ),
    # By generate_datasets_timediff.py, into a --gens-dir of ``<paper gens>/timediff``.
    "timediff_conditioned": "timediff_conditioned/TIMEDIFF_NUM_EXAMPLES={n}.pkl",
    # By generate_datasets_healthgym.py, in a --gens-dir of ``<paper gens>/healthgym``.
    "healthgym_conditioned": "healthgym_conditioned/HEALTHGYM_NUM_EXAMPLES={n}.pkl",
}
# Written by the parent arm's generator, into a --gens-dir of their own
# (conditioned_random_g1: the paper's conditioned model and prompts at gamma 1).
GENS_FILES.update(
    conditioned_random_full=GENS_FILES["conditioned_random"],
    conditioned_stratified_full=GENS_FILES["conditioned_stratified"],
    conditioned_random_g1=GENS_FILES["conditioned_random"],
)
# The --gens-dir default of each arm that reads generated datasets (``real_plus_<arm>``
# that of <arm>): the folder of the paper's datasets.
ARM_GENS_DIRS = {
    "unconditioned": DEFAULT_GENS_DIR / "uncond_g1",
    "conditioned_random": DEFAULT_GENS_DIR / "g4",
    "conditioned_stratified": DEFAULT_GENS_DIR / "g4",
    "conditioned_random_full": RESULTS_DIR / "ablation" / "gens" / "full_g4",
    "conditioned_stratified_full": RESULTS_DIR / "ablation" / "gens" / "full_g4",
    "timediff_conditioned": DEFAULT_GENS_DIR / "timediff",
    "healthgym_conditioned": DEFAULT_GENS_DIR / "healthgym",
    "conditioned_random_g1": DEFAULT_GENS_DIR / "g1",
}
# `reassign_seq_lengths_weights` in each producer's `encode_features` call.
REASSIGN_SEQ_LENGTHS_WEIGHTS = {
    "unconditioned": False,
    "conditioned_random": True,
    "conditioned_stratified": True,
    "conditioned_random_full": True,
    "conditioned_stratified_full": True,
    "timediff_conditioned": True,
    "healthgym_conditioned": True,
    "conditioned_random_g1": True,
}
# Leading entry of each random generator's key, one per purpose, so that no two
# purposes share a key.
BOOTSTRAP_KEY, JITTER_KEY, OVERSAMPLE_KEY = 1, 2, 3
# Step budget of every classifier of a task: REAL_EPOCHS epochs of
# full REAL_BATCH_SIZE batches over the legacy real train set built without the
# switches, i.e. every snapshot of the training patients before any exclusion (the
# legacy module also keeps patients whose endpoint item is never observed).
STEP_BUDGET = {1: 73728, 2: 92160, 3: 81920, 4: 58368, 5: 86016}
# Items that define each endpoint, as in `df_to_endpoint_tensor_dataset`.
ENDPOINT_ITEMS = {1: ["P12"], 2: ["P1"], 3: ["P3"], 4: ["P5", "P6"], 5: ["P8"]}


def load_data_modules(
    data_dir: Path,
) -> Tuple[BrainteaserDataModule, BrainteaserDataModuleWithEvents]:
    legacy = BrainteaserDataModule(SEED, 32, Path(data_dir))
    legacy.setup("fit")
    with_events = BrainteaserDataModuleWithEvents(
        SEED, 32, Path(data_dir), include_events=False, split_by_events=False
    )
    with_events.setup("fit")
    return legacy, with_events


def endpoint_dataset(
    module,
    static: torch.Tensor,
    temporal: torch.Tensor,
    seq_lengths: torch.Tensor,
    task: int,
    exclude_static_features: Optional[List[str]] = None,
    exclude_censored: bool = False,
) -> Tuple[TensorDataset, np.ndarray, pd.DataFrame]:
    """
    Patient tensors -> endpoint dataset of `task`, as in every producer script.
    Returns the dataset, the tensor row of each snapshot and the `sample_to_df`
    frame (whose `REF` is the tensor row).
    """
    frame = module.sample_to_df(
        static,
        temporal,
        seq_lengths,
        transform_categorical=False,
        transform_continuous=False,
    )
    dataset, patient_idx = module.df_to_endpoint_tensor_dataset(
        frame,
        K_DAYS,
        task,
        scale_time_delta=True,
        exclude_static_features=exclude_static_features,
        exclude_censored=exclude_censored,
        return_index=True,
    )
    return dataset, patient_idx, frame


def build_test_set(
    task: int,
    legacy: BrainteaserDataModule,
    with_events: BrainteaserDataModuleWithEvents,
    exclude_static_features: Optional[List[str]] = None,
    exclude_censored: bool = False,
) -> Tuple[TensorDataset, pd.DataFrame]:
    """
    The legacy test set of `task` and, per snapshot, `patient_ref`, `prefix_len`,
    `label` and `in_unified` (docs/output_schema.md).

    Asserts that the `in_unified` snapshots equal the WithEvents test
    set: all four tensors, in the same order, from the same patients.
    """
    switches = dict(
        exclude_static_features=exclude_static_features,
        exclude_censored=exclude_censored,
    )
    ds, idx, _ = endpoint_dataset(legacy, *legacy.test_dataset[:], task, **switches)
    ds_we, idx_we, _ = endpoint_dataset(
        with_events, *with_events.test_dataset[:], task, **switches
    )

    refs = np.asarray(legacy.test_refs, dtype=np.int64)[idx]
    refs_we = np.asarray(with_events.test_refs, dtype=np.int64)[idx_we]
    in_unified = np.isin(refs, refs_we)
    assert np.array_equal(refs[in_unified], refs_we), f"task {task}: refs differ"
    mask = torch.from_numpy(in_unified)
    for i, (a, b) in enumerate(zip(ds.tensors, ds_we.tensors)):
        assert torch.equal(a[mask], b), f"task {task}: test tensor {i} differs"

    columns = pd.DataFrame(
        {
            "patient_ref": refs,
            "prefix_len": ds.tensors[2].numpy().astype(np.int64),
            "label": ds.tensors[3].numpy().astype(np.int8),
            "in_unified": in_unified,
        }
    )
    return ds, columns


def count_all_missing_item_snapshots(
    frame: pd.DataFrame, patient_idx: np.ndarray, task: int
) -> int:
    """
    Snapshots from patients whose endpoint item(s) are code 0 (missing) at every
    visit. `frame` is the `sample_to_df` frame, `patient_idx` the tensor
    row of each snapshot.
    """
    missing = (frame[ENDPOINT_ITEMS[task]] == 0.0).all(axis=1).groupby(frame["REF"])
    missing = missing.all()
    return int(np.isin(patient_idx, missing.index[missing.to_numpy()]).sum())


def size_batch_size(n_patients: int) -> int:
    """The synthetic arms' batch size for `n_patients`: clip(n // 50, 64, 1024)."""
    return min(max(64, n_patients // 50), 1024)


def take(dataset: TensorDataset, indices: np.ndarray) -> TensorDataset:
    """The snapshots `indices` of `dataset`, in that order."""
    indices = torch.from_numpy(indices)
    return TensorDataset(*(tensor[indices] for tensor in dataset.tensors))


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def provenance() -> dict:
    """Git state, code hashes and package versions (read in the parent: the worker
    functions are pickled by value, and `torch.backends.cudnn` cannot be pickled)."""
    import lightning
    import sklearn

    def git(*args):
        return subprocess.run(
            ["git", "--no-optional-locks", *args],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout

    return {
        "git_commit": git("rev-parse", "HEAD").strip(),
        "git_dirty": bool(git("status", "--porcelain").strip()),
        "code_sha1": {
            name: hashlib.sha1((REPO_ROOT / name).read_bytes()).hexdigest()
            for name in CODE_FILES
        },
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "lightning": lightning.__version__,
            "sklearn": sklearn.__version__,
            "cuda": torch.version.cuda,
            # Reads the library version only; CUDA stays uninitialised.
            "cudnn": torch.backends.cudnn.version(),
        },
    }


def run_task(
    arm: str,
    task: int,
    sizes: List[int],
    datasets: List[int],
    seeds: List[int],
    legacy: BrainteaserDataModule,
    with_events: BrainteaserDataModuleWithEvents,
    gens_dir: Path,
    out_dir: Path,
    exclude_static_features: List[str],
    exclude_censored: bool,
    counts_only: bool,
    info: dict,
    real_epochs: Optional[int] = None,
) -> List[dict]:
    """
    Every requested run of one task (one joblib worker, as in the producers). With
    `counts_only`, returns the train counts of each run instead of training. With
    `real_epochs` (real arm), trains that many epochs instead of the step budget.
    """
    switches = dict(
        exclude_static_features=exclude_static_features,
        exclude_censored=exclude_censored,
    )
    test_ds, test_columns = build_test_set(task, legacy, with_events, **switches)
    grid = {"real": [0]} if arm in REAL_SIZED_ARMS else {n: datasets for n in sizes}
    # Built without the switches, so that they leave the budget unchanged.
    n_train = len(endpoint_dataset(legacy, *legacy.train_dataset[:], task)[0])
    max_steps = REAL_EPOCHS * (n_train // REAL_BATCH_SIZE)
    assert max_steps == STEP_BUDGET[task], (task, max_steps)
    if real_epochs is not None:
        max_steps = None
    # The synthetic arm whose generated datasets the runs read, if any.
    gens_arm = arm.removeprefix("real_plus_")
    n_real_patients = len(with_events.train_dataset)
    # Every arm but the synthetic ones builds on the real arm's training set.
    if arm not in GENS_FILES:
        real_ds, real_idx, _ = endpoint_dataset(
            with_events, *with_events.train_dataset[:], task, **switches
        )
    if arm == "jitter":
        # The training patients' static tensor in the columns of the snapshots (the
        # kept static features), and the positions of the continuous ones.
        features = with_events.features.static_features()
        kept = _kept_static_features(with_events.features, exclude_static_features)
        columns = [features.index_by_name(name) for name in kept]
        reference_static = with_events.train_dataset[:][0][:, columns]
        static_continuous = [
            i
            for i, name in enumerate(kept)
            if isinstance(features.get_feature_by_name(name), ContinuousFeature)
        ]

    counts = []
    for size, size_datasets in grid.items():
        todo = {}
        for j in size_datasets:
            for seed in seeds:
                path = Path(
                    out_dir,
                    arm,
                    f"task={task}",
                    f"size={size}",
                    f"ds={j}",
                    f"seed={seed}",
                )
                if counts_only or not (path / "run.json").exists():
                    todo.setdefault(j, {})[seed] = path
        if not todo:
            continue

        gens, gen_dfs = None, None
        if gens_arm in GENS_FILES:
            gens = (gens_dir / GENS_FILES[gens_arm].format(n=size)).resolve()
            with open(gens, "rb") as f:
                gen_dfs = pickle.load(f)
            assert max(size_datasets) < len(gen_dfs), (gens, len(gen_dfs))
            for gen_df in gen_dfs:
                assert gen_df["REF"].nunique() == size, gens

        for j, paths in todo.items():
            t0 = time.perf_counter()
            params = {}  # the further arms' parameters, for run.json
            if gen_dfs is None:
                train_ds, n_missing, batch_size = real_ds, None, REAL_BATCH_SIZE
            else:
                static, temporal, seq_lengths = legacy.patient_dfs_to_tensors(
                    legacy.encode_features(
                        gen_dfs[j].copy(),
                        reassign_seq_lengths_weights=REASSIGN_SEQ_LENGTHS_WEIGHTS[
                            gens_arm
                        ],
                        requires_median_delta_calc=False,
                    )
                )
                temporal[:, 0, -1] = 0.0
                train_ds, train_idx, frame = endpoint_dataset(
                    legacy, static, temporal, seq_lengths, task, **switches
                )
                n_missing = count_all_missing_item_snapshots(frame, train_idx, task)
                batch_size = size_batch_size(size)
                del frame
            if arm.startswith("real_plus_"):
                params = {
                    "n_real_patients": n_real_patients,
                    "train_n_real": len(real_ds),
                    "train_n_synthetic": len(train_ds),
                }
                train_ds = concatenate(real_ds, train_ds)
                batch_size = size_batch_size(n_real_patients + size)
            elif arm in ("bootstrap", "jitter"):
                # Keyed on the dataset alone: every task (worker) and every resume
                # draws the same cohort.
                key = [BOOTSTRAP_KEY, size, j]
                drawn = np.random.default_rng(key).integers(n_real_patients, size=size)
                train_ds = take(real_ds, snapshot_indices(real_idx, drawn))
                batch_size = size_batch_size(size)
                params = {"n_real_patients": n_real_patients, "bootstrap_key": key}
                if arm == "jitter":
                    key = [JITTER_KEY, size, j, task]
                    static, temporal = jitter_snapshots(
                        *train_ds.tensors[:3],
                        static_continuous,
                        reference_static,
                        np.random.default_rng(key),
                        **JITTER_MAGNITUDES,
                    )
                    train_ds = TensorDataset(static, temporal, *train_ds.tensors[2:])
                    params.update(jitter_key=key, jitter_magnitudes=JITTER_MAGNITUDES)
            convert_s = time.perf_counter() - t0

            for seed, path in paths.items():
                if arm == "oversample":
                    key = [OVERSAMPLE_KEY, task, seed]
                    rows = oversample_positives(
                        real_ds.tensors[3].numpy(), np.random.default_rng(key)
                    )
                    train_ds = take(real_ds, rows)
                    params = {"train_n_real": len(real_ds), "oversample_key": key}
                train_pos = int(train_ds.tensors[3].sum().item())
                if counts_only:
                    counts.append(
                        {
                            "arm": arm,
                            "task": task,
                            "size": size,
                            "dataset": j,
                            "train_n": len(train_ds),
                            "train_pos": train_pos,
                            "n_train_all_missing_item": n_missing,
                            "data_dir": info["data_dir"],
                            "gens_file": None if gens is None else str(gens),
                            "exclude_static_features": " ".join(
                                exclude_static_features
                            ),
                            "exclude_censored": exclude_censored,
                            **params,
                        }
                    )
                    # One row per dataset: its seeds share one training set, or
                    # (oversample) draw sets of the same counts.
                    break

                started_at, t0 = _now(), time.perf_counter()
                model = train_prognostic_model(
                    train_ds,
                    seed=seed,
                    batch_size=batch_size,
                    epochs=REAL_EPOCHS if real_epochs is None else real_epochs,
                    max_steps=max_steps,
                    data_loader_num_workers=cpu_count() // 5,
                    data_loader_context="fork",
                )
                t1 = time.perf_counter()
                # The producers' test loader used the training batch size.
                probs = predict_proba(model, test_ds, batch_size, device="cuda")
                t2 = time.perf_counter()

                meta = {
                    "arm": arm,
                    "task": task,
                    "size": size,
                    "dataset": j,
                    "seed": seed,
                    "epochs": real_epochs,
                    "max_steps": max_steps,
                    "batch_size": batch_size,
                    "train_n": len(train_ds),
                    "train_pos": train_pos,
                    "train_prevalence": train_pos / len(train_ds),
                    "n_train_all_missing_item": n_missing,
                    "test_n_legacy": len(test_ds),
                    "test_n_unified": int(test_columns["in_unified"].sum()),
                    "gens_file": None if gens is None else str(gens),
                    "exclude_static_features": exclude_static_features,
                    "exclude_censored": exclude_censored,
                    **params,
                    "wall_time_convert_s": convert_s,
                    "wall_time_train_s": t1 - t0,
                    "wall_time_predict_s": t2 - t1,
                    "started_at": started_at,
                    "finished_at": _now(),
                    **info,
                }
                path.mkdir(parents=True, exist_ok=True)
                test_columns.assign(prob=probs)[
                    ["patient_ref", "prefix_len", "label", "prob", "in_unified"]
                ].to_parquet(path / "predictions.parquet", index=False)
                torch.save(model.cpu().state_dict(), path / "classifier.pt")
                del model
                # run.json marks the run complete, so it is written atomically.
                tmp = path / "run.json.tmp"
                tmp.write_text(json.dumps(meta, indent=2) + "\n")
                os.replace(tmp, path / "run.json")
                print(
                    f"{arm} task={task} size={size} ds={j} seed={seed}:"
                    f" trained in {t1 - t0:.0f}s",
                    flush=True,
                )
    return counts


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--arm", required=True, choices=ARMS + FURTHER_ARMS)
    parser.add_argument(
        "--tasks", type=int, nargs="+", default=list(TASKS), choices=TASKS
    )
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=list(SIZES),
        choices=SIZES,
        help="default: %(default)s; ignored for the real-sized arms (real, oversample)",
    )
    parser.add_argument(
        "--datasets",
        type=int,
        nargs="+",
        default=list(range(N_DATASETS)),
        choices=range(N_DATASETS),
        metavar="J",
        help=(
            "dataset indices 0-19 within each pickle; ignored for the real-sized"
            " arms (real, oversample)"
        ),
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--gens-dir",
        type=Path,
        default=None,
        help="root of the arm's generated datasets (default: ARM_GENS_DIRS of the arm)",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--n-jobs", type=int, default=3)
    parser.add_argument(
        "--exclude-static-features",
        nargs="*",
        default=PAPER_EXCLUDED_FEATURES,
        metavar="FEATURE",
        help="default: %(default)s; the option alone keeps every feature",
    )
    parser.add_argument(
        "--exclude-censored",
        action=argparse.BooleanOptionalAction,
        default=PAPER_EXCLUDE_CENSORED,
    )
    parser.add_argument(
        "--counts-only",
        action="store_true",
        help="write the train counts of each run to train_counts.csv; train nothing",
    )
    parser.add_argument(
        "--real-epochs",
        type=int,
        default=None,
        metavar="N",
        help="real arm only: train N epochs instead of the step budget, as the"
        " submitted version did (1024); needs another --out-dir",
    )
    args = parser.parse_args(argv)

    # The layout has no switch component and resume goes by run.json alone, so the
    # default --out-dir holds runs with the paper's switches only.
    paper_switches = (
        args.exclude_static_features == PAPER_EXCLUDED_FEATURES
        and args.exclude_censored == PAPER_EXCLUDE_CENSORED
    )
    if not paper_switches and args.out_dir.resolve() == DEFAULT_OUT_DIR.resolve():
        parser.error(
            "--exclude-static-features/--exclude-censored other than the paper's need"
            f" an --out-dir other than {DEFAULT_OUT_DIR}"
        )
    if args.real_epochs is not None and (
        args.arm != "real"
        or args.real_epochs < 1
        or args.out_dir.resolve() == DEFAULT_OUT_DIR.resolve()
    ):
        parser.error(
            "--real-epochs needs --arm real, N >= 1 and an --out-dir other than"
            f" {DEFAULT_OUT_DIR}"
        )
    if args.gens_dir is None:
        args.gens_dir = ARM_GENS_DIRS.get(args.arm.removeprefix("real_plus_"))
    counts = args.out_dir / args.arm / "train_counts.csv"
    if args.counts_only and counts.exists():
        parser.error(f"{counts} exists; choose another --out-dir")
    # A repeated value would start two writers on the same run directories.
    for name in ("tasks", "sizes", "datasets", "seeds"):
        setattr(args, name, list(dict.fromkeys(getattr(args, name))))
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    # Raised once per visit by `encode_features`; its message holds data values.
    warnings.filterwarnings(
        "ignore", "Setting an item of incompatible dtype", FutureWarning
    )
    info = {
        **provenance(),
        "data_dir": str(args.data_dir.resolve()),
        "data_build_sha1": build_sha1(args.data_dir),
    }
    # Built once here and copied to each worker, as in the producers. Nothing in
    # this process touches CUDA.
    legacy, with_events = load_data_modules(args.data_dir)
    counts = Parallel(n_jobs=args.n_jobs)(
        delayed(run_task)(
            args.arm,
            task,
            args.sizes,
            args.datasets,
            args.seeds,
            legacy,
            with_events,
            args.gens_dir,
            args.out_dir,
            args.exclude_static_features,
            args.exclude_censored,
            args.counts_only,
            info,
            args.real_epochs,
        )
        for task in args.tasks
    )
    if args.counts_only:
        (args.out_dir / args.arm).mkdir(parents=True, exist_ok=True)
        pd.DataFrame([row for rows in counts for row in rows]).to_csv(
            args.out_dir / args.arm / "train_counts.csv", index=False
        )


if __name__ == "__main__":
    main()
