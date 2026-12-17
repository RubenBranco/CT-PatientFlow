"""Discriminative score: can a classifier tell synthetic patients from real ones?

Two comparisons per arm and generated dataset j at 10K, each against a random
draw of the arm's patients (`subsample_patients`, seed ``[seed, j]``):

- ``full``: the real train patients against as many synthetic patients;
- ``matched`` (size-matched): the real test patients against as many patients of
  the arm. For the reference arm ``real`` the draw is of real train patients, so
  "matched - reference" is the like-for-like contrast of each arm.

Both sides are harmonised to the real precision (`patient_frames`) and encoded
with the legacy data module's encoders as fit on real train, without a refit (a
real test level absent from train is coded -1, as in the prognosis runs). One
row per patient: the static features, the visits (P1-P12 and the days since the
previous visit) and the visit count; label 1 = the drawn patients.

The detector is the prognostic models' classifier (`PrognosticNetwork`, a GRU
`DetectorModule`) trained by `train_prognostic_model`. Folds: 5 by patient,
stratified by label; per fold the detector trains on the other folds for a fixed
budget (no early stopping, no validation) and is scored by AUROC on the held-out
fold. The budget (200 epochs) was picked on an inner split of one fold's training
part (unconditioned, dataset 0, fold 0: train on folds 2-4, validate on fold 1),
whose patients are the held-out patients of folds 1-4, a mild reuse. Per dataset
the fold AUROCs are averaged; per arm and comparison the summary is the mean and
SD (ddof=1) over datasets, with the full-size difference from the unconditioned
arm and the size-matched difference from the reference. 0.5 means the two sides
cannot be told apart. The conditioned arms copy each patient's visit count and
event timing from a real train prompt, so part of their difference from the
unconditioned arm is by construction. ``--arms`` also takes, not by default,
``evaluate_fidelity.FURTHER_ARMS``: conditioned arms, run like the paper's (the
TimeDiff and Health Gym baselines copy the visit counts and event timing of the
random arm's prompts).

Writes to ``--out-dir``: ``folds/<arm>/<comparison>/ds=<j>/fold=<f>.json`` per
training (a fold whose file exists is skipped, so a run resumes),
``detection_folds.csv`` (one row per fold), ``detection_summary.csv`` (one row per
arm) and ``provenance.json``, which also refuses a resume with other settings,
code, data build or generated files; prints the summary. Aggregates only: no
patient row or reference is written or printed.

Example::

    python evaluation_notebooks/detection_score.py --arms real unconditioned
"""

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import Tensor, nn
from torch.utils.data import TensorDataset

SCRIPT_DIR = Path(__file__).resolve().parent
for path in (SCRIPT_DIR.parent, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import run_prognosis  # noqa: E402
from evaluate_fidelity import ARM_FILES as GENS_FILES  # noqa: E402
from evaluate_fidelity import (  # noqa: E402
    DEFAULT_DATA_DIR,
    DEFAULT_GENS_DIR,
    FURTHER_ARMS,
    file_sha1,
)

from ct_patientflow import patient_frames as pf  # noqa: E402
from ct_patientflow.metrics import predict_proba, train_prognostic_model  # noqa: E402
from ct_patientflow.paths import RESULTS_DIR  # noqa: E402
from ct_patientflow.provenance import build_sha1, git_state, write_atomic  # noqa: E402

DEFAULT_OUT_DIR = RESULTS_DIR / "detection"
REFERENCE = "real"
BASELINE = "unconditioned"
COMPARISONS = ("full", "matched")
ARMS = run_prognosis.ARMS  # REFERENCE, BASELINE, the conditioned arms
ALL_ARMS = (*ARMS, *FURTHER_ARMS)  # and, not by default, the further ones
SIZE = 10000  # generated patients per dataset
# Fixed, no early stopping. Batch size as PatientFlow's detector; epochs where the
# validation AUROC of an inner split levels off (module docstring).
EPOCHS = 200
BATCH_SIZE = 128
LOADER_WORKERS = 2
CODE_FILES = (
    "evaluation_notebooks/detection_score.py",
    "evaluation_notebooks/evaluate_fidelity.py",
    "evaluation_notebooks/endpoint_counts.py",
    "evaluation_notebooks/run_prognosis.py",
    "ct_patientflow/metrics.py",
    "ct_patientflow/patient_frames.py",
    "ct_patientflow/data.py",
)
# Must equal those of a run being resumed (with each arm's generated file).
CHECKED_KEYS = ("data_dir", "data_build_sha1", "settings", "code_sha1")
FOLD_COLUMNS = [
    "arm",
    "comparison",
    "dataset",
    "fold",
    "n_train",
    "n_test",
    "auroc",
    "wall_time_s",
]
STATS = ("n_datasets", "auroc_mean", "auroc_sd")
CONSTRUCTION_NOTE = (
    "The conditioned arms copy each patient's visit count and event timing from a"
    " real train prompt, so part of their difference from the unconditioned arm is"
    " by construction."
)
Patients = Tuple[Tensor, Tensor, Tensor]  # static, visits, visit counts


def detection_dataset(real: Patients, other: Patients) -> TensorDataset:
    """(static, visits, visit count, label) of the patients of both sides, label 1 =
    `other`; the visits are zero-padded to the longer side."""
    visits = max(real[1].size(1), other[1].size(1))
    padded = [
        nn.functional.pad(t[1], (0, 0, 0, visits - t[1].size(1))) for t in (real, other)
    ]
    labels = torch.cat([torch.zeros(len(real[0])), torch.ones(len(other[0]))])
    return TensorDataset(
        torch.cat([real[0], other[0]]),
        torch.cat(padded),
        torch.cat([real[2], other[2]]),
        labels,
    )


def fold_ids(labels: np.ndarray, n_folds: int, seed: pf.Seed) -> np.ndarray:
    """The held-out fold of each patient (one per row): within each label the rows,
    in random order, are dealt to the folds in turn, so the folds partition the
    patients and hold each label in near-equal numbers."""
    rng = np.random.default_rng(seed)
    folds = np.empty(len(labels), dtype=np.int64)
    for label in np.unique(labels):
        rows = rng.permutation(np.flatnonzero(labels == label))
        folds[rows] = np.arange(len(rows)) % n_folds
    return folds


def fold_auroc(
    dataset: TensorDataset,
    folds: np.ndarray,
    fold: int,
    seed: int,
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    device: str = "cuda",
) -> dict:
    """Trains the detector on every fold but `fold` for `epochs` and returns its
    held-out AUROC on `fold`, with the sizes of both parts."""
    held_out = torch.from_numpy(folds == fold)
    train = TensorDataset(*(t[~held_out] for t in dataset.tensors))
    test = TensorDataset(*(t[held_out] for t in dataset.tensors))
    model = train_prognostic_model(
        train,
        seed=seed,
        batch_size=batch_size,
        accelerator="gpu" if device == "cuda" else "cpu",
        epochs=epochs,
        data_loader_num_workers=LOADER_WORKERS,
        data_loader_context="fork",
    )
    probs = predict_proba(model, test, batch_size, device)
    return {
        "n_train": len(train),
        "n_test": len(test),
        "auroc": float(roc_auc_score(test.tensors[3].numpy(), probs)),
    }


def fold_path(out_dir: Path, arm: str, comparison: str, j: int, fold: int) -> Path:
    return out_dir / "folds" / arm / comparison / f"ds={j}" / f"fold={fold}.json"


def run_dataset(
    arm: str, comparison: str, j: int, dataset: TensorDataset, args: argparse.Namespace
) -> None:
    """Every fold of dataset `j` of `arm` in `comparison` whose result is not on
    disk yet."""
    folds = fold_ids(dataset.tensors[3].numpy(), args.folds, [args.seed, j, 1])
    for fold in range(args.folds):
        path = fold_path(args.out_dir, arm, comparison, j, fold)
        if path.exists():
            continue
        t0 = time.perf_counter()
        result = fold_auroc(
            dataset, folds, fold, args.seed, args.epochs, args.batch_size, args.device
        )
        row = {"arm": arm, "comparison": comparison, "dataset": j, "fold": fold}
        row.update(result)
        row["wall_time_s"] = round(time.perf_counter() - t0, 1)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(path, lambda f: f.write(json.dumps(row).encode()))
        print(
            f"{arm} {comparison} ds={j} fold={fold}: AUROC {row['auroc']:.3f}"
            f" in {row['wall_time_s']:.0f}s",
            flush=True,
        )


def summarise(out_dir: Path, n_folds: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """The fold results on disk (one row per fold) and one row per arm: per
    comparison, the number of datasets with all `n_folds` folds and the mean and SD
    over them of the per-dataset mean fold AUROC; the full-size difference from the
    unconditioned arm and the size-matched one from the reference: the mean, SD and
    number of the per-dataset differences, over the dataset indices complete on
    both sides."""
    paths = out_dir.glob("folds/*/*/ds=*/fold=*.json")
    folds = pd.DataFrame(
        [json.loads(p.read_text()) for p in paths], columns=FOLD_COLUMNS
    )
    folds = folds.sort_values(
        ["arm", "comparison", "dataset", "fold"], ignore_index=True
    )
    keys = ["arm", "comparison", "dataset"]
    per_dataset = folds.groupby(keys)["auroc"].agg(["mean", "size"])
    per_dataset = per_dataset.loc[per_dataset["size"] == n_folds, "mean"]
    stats = per_dataset.groupby(level=["arm", "comparison"]).agg(
        n_datasets="size", auroc_mean="mean", auroc_sd="std"
    )
    summary = stats.unstack("comparison")
    summary.columns = [f"{comparison}_{stat}" for stat, comparison in summary.columns]
    summary = summary.reindex(
        index=[a for a in ALL_ARMS if a in summary.index],
        columns=[f"{c}_{stat}" for c in COMPARISONS for stat in STATS],
    )
    # Paired by dataset index: the same real side and folds for every arm.
    table = per_dataset.unstack("dataset")
    deltas = {
        "full_delta_vs_unconditioned": ("full", BASELINE),
        "matched_delta_vs_reference": ("matched", REFERENCE),
    }
    for column, (comparison, base) in deltas.items():
        rows = table[table.index.get_level_values("comparison") == comparison]
        rows = rows.droplevel("comparison")
        diff = rows.sub(rows.loc[base] if base in rows.index else np.nan, axis=1)
        diff = diff.reindex(summary.index)  # NaN unless both sides are complete
        summary[column] = diff.mean(axis=1)
        summary[f"{comparison}_delta_sd"] = diff.std(axis=1)
        summary[f"{comparison}_delta_n"] = diff.count(axis=1).astype("Int64")
        if base in summary.index:  # no difference of an arm from itself
            summary.loc[base, [column, f"{comparison}_delta_sd"]] = np.nan
            summary.loc[base, f"{comparison}_delta_n"] = pd.NA
    for comparison in COMPARISONS:
        n = f"{comparison}_n_datasets"
        summary[n] = summary[n].fillna(0).astype(int)
    return folds, summary.rename_axis("arm").reset_index()


def write_provenance(args: argparse.Namespace, gens: dict) -> None:
    """Writes ``provenance.json`` (code, data build, settings, generated files).
    Refuses to resume a run whose `CHECKED_KEYS` or an arm's generated file differ,
    so no summary mixes folds from two of them."""
    path = args.out_dir / "provenance.json"
    record = {
        "data_dir": str(args.data_dir.resolve()),
        "data_build_sha1": build_sha1(args.data_dir),
        "settings": {
            k: getattr(args, k) for k in ("seed", "folds", "epochs", "batch_size")
        },
        **git_state(CODE_FILES),
    }
    old = json.loads(path.read_text()) if path.exists() else {}
    changed = [k for k in CHECKED_KEYS if k in old and old[k] != record[k]]
    files = old.get("gens_files", {})
    for arm, gens_path in gens.items():
        entry = {"path": str(gens_path), "sha1": file_sha1(gens_path)}
        if files.get(arm, entry) != entry:
            changed.append(f"the generated file of {arm}")
        files[arm] = entry
    if changed:
        raise SystemExit(
            f"{path}: {', '.join(changed)} differ from this run's; use another"
            " --out-dir"
        )
    record["gens_files"] = files
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_atomic(
        path, lambda f: f.write((json.dumps(record, indent=2) + "\n").encode())
    )


def format_summary(summary: pd.DataFrame, n_folds: int) -> str:
    """Markdown table of `summarise`'s summary, with the construction note."""

    def cell(r, comparison: str) -> str:
        n, mean, sd = (getattr(r, f"{comparison}_{stat}") for stat in STATS)
        return "–" if np.isnan(mean) else f"{mean:.3f} ± {sd:.3f} ({n})"

    def delta(r, comparison: str, base: str) -> str:
        value = getattr(r, f"{comparison}_delta_vs_{base}")
        sd = getattr(r, f"{comparison}_delta_sd")
        n = getattr(r, f"{comparison}_delta_n")
        return "–" if np.isnan(value) else f"{value:+.3f} ± {sd:.3f} ({n})"

    lines = [
        f"AUROC ({n_folds}-fold), mean ± SD over datasets (datasets); Δ: mean ± SD"
        " of the per-dataset differences over the datasets complete in both arms",
        "",
        "| arm | full size | Δ vs unconditioned | size-matched | Δ vs reference |",
        "|---|---|---|---|---|",
    ]
    for r in summary.itertuples():
        lines.append(
            f"| {r.arm} | {cell(r, 'full')} | {delta(r, 'full', 'unconditioned')}"
            f" | {cell(r, 'matched')} | {delta(r, 'matched', 'reference')} |"
        )
    return "\n".join(lines + ["", CONSTRUCTION_NOTE])


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--gens-dir", type=Path, default=DEFAULT_GENS_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--arms", nargs="+", choices=ALL_ARMS, default=list(ARMS))
    parser.add_argument(
        "--datasets",
        type=int,
        nargs="+",
        default=list(range(5)),
        choices=range(run_prognosis.N_DATASETS),
        metavar="J",
        help="dataset indices 0-19 within each pickle (default: 0-4)",
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=pf.SEED)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args(argv)
    if args.folds < 2 or args.epochs < 1 or args.batch_size < 1:
        parser.error("--folds must be >= 2, --epochs and --batch-size >= 1")
    args.arms = list(dict.fromkeys(args.arms))
    args.datasets = list(dict.fromkeys(args.datasets))
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    # Raised once per visit by `encode_features`; its message holds data values.
    warnings.filterwarnings(
        "ignore", "Setting an item of incompatible dtype", FutureWarning
    )
    gens = {
        arm: (args.gens_dir / GENS_FILES[arm].format(n=SIZE)).resolve()
        for arm in args.arms
        if arm != REFERENCE
    }
    write_provenance(args, gens)
    real = pf.load_real(args.data_dir)
    module = real.module
    sides = {  # the real side of each comparison and the size of the draw
        "full": (pf.to_tensors(module, real.train), real.train["REF"].nunique()),
        "matched": (pf.to_tensors(module, real.test), real.test["REF"].nunique()),
    }

    for arm in args.arms:
        comparisons = ("matched",) if arm == REFERENCE else COMPARISONS
        todo = [
            (comparison, j)
            for comparison in comparisons
            for j in args.datasets
            if not all(
                fold_path(args.out_dir, arm, comparison, j, f).exists()
                for f in range(args.folds)
            )
        ]
        if not todo:
            continue
        generated = None
        if arm != REFERENCE:
            generated = pf.load_generated(gens[arm], real.sentinels)
        for comparison, j in todo:
            source = real.train if arm == REFERENCE else generated[j]
            real_side, n = sides[comparison]
            drawn = pf.subsample_patients(source, n, [args.seed, j])
            dataset = detection_dataset(real_side, pf.to_tensors(module, drawn))
            run_dataset(arm, comparison, j, dataset, args)
        del generated

    folds, summary = summarise(args.out_dir, args.folds)
    folds.to_csv(args.out_dir / "detection_folds.csv", index=False)
    summary.to_csv(args.out_dir / "detection_summary.csv", index=False)
    print(format_summary(summary, args.folds))


if __name__ == "__main__":
    main()
