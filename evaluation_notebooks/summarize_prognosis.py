"""Summarise the prognosis runs written by ``run_prognosis.py``.

Layout read (see docs/output_schema.md)::

    <out_dir>/<arm>/task=<k>/size=<n>/ds=<j>/seed=<s>/{predictions.parquet,run.json}

A run counts only once its ``run.json`` exists, so every step works on a
partial sweep. Steps:

- metrics per run (``binary_metrics``) on the ``original`` or ``unified`` view;
- mean and std (ddof=0) per (arm, task, size), and the training prevalence's
  std, minimum and maximum over runs, written to
  ``<out_dir>/summary_<view>_thr<threshold>[_seeds<s1-s2>].csv`` and printed
  as markdown;
- a progress block (completed runs per arm x size x task);
- ``--check-against DIR``: original-view balanced accuracy at 0.5, seed 42,
  compared cell by cell with the stored results of the submitted version (paper
  arms only), written to ``<out_dir>/check_against.csv``.

The default ``--out-dir`` is the paper's, ``$CT_PFLOW_RESULTS/runs``.

Example::

    python evaluation_notebooks/summarize_prognosis.py --view unified \\
        --out-dir results/runs
"""

import argparse
import hashlib
import json
import pickle
import sys
from collections import Counter
from pathlib import Path
from typing import List, Optional, Sequence

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ct_patientflow.metrics import binary_metrics  # noqa: E402
from ct_patientflow.paths import RESULTS_DIR  # noqa: E402

DEFAULT_OUT_DIR = str(RESULTS_DIR / "runs")
ARMS = ("real", "unconditioned", "conditioned_random", "conditioned_stratified")
SYNTHETIC_ARMS = ARMS[1:]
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
ALL_ARMS = ARMS + FURTHER_ARMS  # sort order; the paper arms keep their index
TASKS = (1, 2, 3, 4, 5)
SIZES = (1000, 2000, 5000, 10000, 25000, 50000, 75000, 100000)
N_DATASETS = 20
VIEWS = ("original", "unified")
METRICS = ("auroc", "balanced_accuracy", "auprc", "brier")
CHECK_SEED = 42
CHECK_THRESHOLD = 0.5
MATCH_TOL = 1e-6  # stored values are float32
MAX_MISMATCHES_PRINTED = 30
METRIC_NAMES = {  # display name
    "auroc": "AUROC",
    "balanced_accuracy": "Balanced Accuracy",
    "auprc": "AUPRC",
    "brier": "Brier Score",
}

# Stored results of the submitted version -> arm.
STORED_FILES = {
    "real": "real_prognostic_metrics.pkl",
    "unconditioned": "prognostic_metrics_unconditioned.pkl",
    "conditioned_random": "prognostic_metrics_conditioned_oversample.pkl",
    "conditioned_stratified": "prognostic_metrics_conditioned_oversample_stratified.pkl",
}

RUN_KEYS = (
    "arm",
    "task",
    "size",
    "dataset",
    "seed",
    "train_n",
    "train_prevalence",
    "n_train_all_missing_item",
)


def _size_key(size) -> int:
    return -1 if size == "real" else size


def _size_label(size) -> str:
    return "real" if size == "real" else f"{size // 1000}K"


def load_runs(
    out_dir,
    seeds: Optional[List[int]] = None,
    columns: Sequence[str] = ("label", "prob", "in_unified"),
) -> List[dict]:
    """Every complete run (``run.json`` present): its metadata plus ``predictions``,
    the ``columns`` of its ``predictions.parquet``."""
    runs = []
    for run_json in sorted(Path(out_dir).glob("*/task=*/size=*/ds=*/seed=*/run.json")):
        meta = json.loads(run_json.read_text())
        if seeds and meta["seed"] not in seeds:
            continue
        meta["predictions"] = pd.read_parquet(
            run_json.parent / "predictions.parquet", columns=list(columns)
        )
        runs.append(meta)
    return runs


def select_view(predictions: pd.DataFrame, arm: str, view: str) -> pd.DataFrame:
    """original: real -> ``in_unified`` rows, any other arm -> all rows.
    unified: ``in_unified`` rows for every arm.

    The further arms count as synthetic here (all rows in the original
    view), though most train on real patients. That is harmless for runs written
    with ``--exclude-censored``: their rows are all ``in_unified``, so both views
    give the same rows."""
    if view == "unified" or arm == "real":
        return predictions[predictions["in_unified"]]
    return predictions


def run_metrics(
    runs: List[dict], view: str = "original", threshold: float = 0.5
) -> pd.DataFrame:
    """One row per run: run metadata plus ``binary_metrics`` on the view."""
    rows = []
    for run in runs:
        pred = select_view(run["predictions"], run["arm"], view)
        metrics = binary_metrics(pred["label"], pred["prob"], threshold)
        rows.append({**{k: run[k] for k in RUN_KEYS}, **metrics})
    return pd.DataFrame(rows)


def _sort_cells(df: pd.DataFrame, order=("task", "_arm", "_size")) -> pd.DataFrame:
    """Sort by ``order``; ``_arm`` is ALL_ARMS order, ``_size`` puts real first."""
    keys = df.assign(
        _arm=df["arm"].map(ALL_ARMS.index), _size=df["size"].map(_size_key)
    )
    return (
        keys.sort_values(list(order), kind="stable")
        .drop(columns=["_arm", "_size"])
        .reset_index(drop=True)
    )


def aggregate(per_run: pd.DataFrame) -> pd.DataFrame:
    """Mean and std (ddof=0) per (arm, task, size), plus training-set facts:
    the training prevalence's mean, std (ddof=0), minimum and maximum over runs."""
    rows = []
    for (arm, task, size), g in per_run.groupby(["arm", "task", "size"], sort=False):
        row = {"arm": arm, "task": task, "size": size, "n_runs": len(g)}
        for m in METRICS:
            row[f"{m}_mean"] = g[m].mean()
            row[f"{m}_std"] = g[m].std(ddof=0)
        row["test_n_mean"] = g["n"].mean()
        row["train_prevalence_mean"] = g["train_prevalence"].mean()
        row["train_prevalence_std"] = g["train_prevalence"].std(ddof=0)
        row["train_prevalence_min"] = g["train_prevalence"].min()
        row["train_prevalence_max"] = g["train_prevalence"].max()
        missing = pd.to_numeric(g["n_train_all_missing_item"])  # None for real
        total_missing = missing.sum(min_count=1)
        row["n_train_all_missing_item_sum"] = total_missing
        row["train_n_sum"] = g["train_n"].sum()
        row["all_missing_share"] = total_missing / row["train_n_sum"]
        row["all_missing_share_max"] = (missing / g["train_n"]).max()
        rows.append(row)
    return _sort_cells(pd.DataFrame(rows))


def _fmt(value, digits: int = 3) -> str:
    return "nan" if pd.isna(value) else f"{value:.{digits}f}"


def _fmt_mean_std(row, metric: str) -> str:
    mean = _fmt(row[f"{metric}_mean"])
    if row["n_runs"] < 2:
        return mean
    return f"{mean} ± {_fmt(row[f'{metric}_std'])}"


def format_tables(summary: pd.DataFrame, view: str, threshold: float) -> str:
    """One markdown table per task; rows are arm x size, real first."""
    header = (
        "| arm | size | n_runs | AUROC | bal. acc. | AUPRC | Brier | train prev. "
        "| all-missing (max run) |\n|---|---|---|---|---|---|---|---|---|"
    )
    blocks = []
    for task, g in summary.groupby("task", sort=True):
        lines = [f"### C{task}  (view={view}, threshold={threshold:g})", "", header]
        for _, r in g.iterrows():
            share, share_max = r["all_missing_share"], r["all_missing_share_max"]
            missing = "-" if pd.isna(share) else f"{share:.2%} ({share_max:.2%})"
            lines.append(
                f"| {r['arm']} | {_size_label(r['size'])} | {r['n_runs']} "
                f"| {_fmt_mean_std(r, 'auroc')} "
                f"| {_fmt_mean_std(r, 'balanced_accuracy')} "
                f"| {_fmt_mean_std(r, 'auprc')} | {_fmt_mean_std(r, 'brier')} "
                f"| {_fmt(r['train_prevalence_mean'])} "
                f"| {missing} |"
            )
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _code_version(code_sha1: Optional[dict]) -> str:
    """Short hash of a run's ``code_sha1`` dict; ``none`` for runs without one."""
    if not code_sha1:
        return "none"
    return hashlib.sha1(json.dumps(code_sha1, sort_keys=True).encode()).hexdigest()[:8]


def format_progress(runs: List[dict], out_dir) -> str:
    """Completed runs per arm x size x task: out of `N_DATASETS` for the paper's
    synthetic arms, with the seeds (size ``real``) or the datasets present for
    the others."""
    if not runs:
        note = "" if Path(out_dir).is_dir() else " (directory does not exist)"
        return f"No completed runs (run.json) under {out_dir}{note}."

    counts = Counter((r["arm"], r["size"], r["task"]) for r in runs)
    cells = sorted(
        {(arm, size) for arm, size, _ in counts},
        key=lambda c: (ALL_ARMS.index(c[0]), _size_key(c[1])),
    )
    newest = max(r["finished_at"] for r in runs)
    lines = [
        f"### Progress: {len(runs)} completed runs, newest finished_at {newest}",
        "",
        "| arm | size | " + " | ".join(f"C{t}" for t in TASKS) + " | total |",
        "|---|---|" + "---|" * (len(TASKS) + 1),
    ]
    for arm, size in cells:
        per_task = [counts.get((arm, size, t), 0) for t in TASKS]
        if arm in SYNTHETIC_ARMS:
            cols = [f"{c}/{N_DATASETS}" for c in per_task]
            total = f"{sum(per_task)}/{N_DATASETS * len(TASKS)}"
        else:
            key = "seed" if size == "real" else "dataset"
            present = {r[key] for r in runs if (r["arm"], r["size"]) == (arm, size)}
            cols = [str(c) for c in per_task]
            total = f"{sum(per_task)} ({key}s {', '.join(map(str, sorted(present)))})"
        lines.append(f"| {arm} | {_size_label(size)} | {' | '.join(cols)} | {total} |")
    n_synth = sum(1 for r in runs if r["arm"] in SYNTHETIC_ARMS)
    n_grid = len(SYNTHETIC_ARMS) * len(SIZES) * len(TASKS) * N_DATASETS
    code_versions = Counter(_code_version(r.get("code_sha1")) for r in runs)
    lines += [
        "",
        f"Synthetic grid: {n_synth}/{n_grid} runs.",
        "Code versions (code_sha1): "
        + ", ".join(f"{v} ({n} runs)" for v, n in code_versions.most_common()),
    ]
    return "\n".join(lines)


def check_against(runs: List[dict], stored_dir) -> pd.DataFrame:
    """Original-view balanced accuracy at 0.5, seed 42, vs the stored values; one
    row per run."""
    runs = [r for r in runs if r["seed"] == CHECK_SEED and r["arm"] in ARMS]
    stored = {}
    for arm in {r["arm"] for r in runs}:
        with open(Path(stored_dir) / STORED_FILES[arm], "rb") as f:
            stored[arm] = pickle.load(f)
    rows = []
    for r in run_metrics(runs, "original", CHECK_THRESHOLD).itertuples(index=False):
        if r.arm == "real":
            old = float(stored["real"][r.task][0])  # 5 identical values per task
        else:
            old = float(stored[r.arm][r.task - 1, SIZES.index(r.size), r.dataset])
        new = r.balanced_accuracy
        rows.append(
            {
                "arm": r.arm,
                "task": r.task,
                "size": r.size,
                "dataset": r.dataset,
                "new": new,
                "stored": old,
                "abs_delta": abs(new - old),
                "match": abs(new - old) <= MATCH_TOL,
            }
        )
    columns = ["arm", "task", "size", "dataset", "new", "stored", "abs_delta", "match"]
    df = pd.DataFrame(rows, columns=columns)
    return _sort_cells(df, order=("_arm", "task", "_size", "dataset"))


def format_check(check: pd.DataFrame, stored_dir) -> str:
    lines = [
        f"### Reproduction check vs {stored_dir} "
        f"(original view, threshold {CHECK_THRESHOLD:g}, seed {CHECK_SEED})",
        "",
    ]
    if check.empty:
        lines.append("Cells compared: 0.")
        return "\n".join(lines)

    def stats(g):
        return (
            f"{len(g)} | {int(g['match'].sum())} | {g['abs_delta'].max():.3g} "
            f"| {g['abs_delta'].median():.3g}"
        )

    lines += [
        f"Cells compared: {len(check)}; exact matches (|Δ| ≤ {MATCH_TOL:g}): "
        f"{int(check['match'].sum())}; max |Δ| {check['abs_delta'].max():.3g}; "
        f"median |Δ| {check['abs_delta'].median():.3g}.",
        "",
        "| arm | compared | matches | max abs Δ | median abs Δ |",
        "|---|---|---|---|---|",
    ]
    for arm, g in check.groupby("arm", sort=False):
        lines.append(f"| {arm} | {stats(g)} |")

    mismatches = check[~check["match"]].sort_values("abs_delta", ascending=False)
    if mismatches.empty:
        lines.append("\nNo mismatching cells.")
    else:
        shown = mismatches.head(MAX_MISMATCHES_PRINTED)
        lines += [
            f"\nMismatching cells ({len(mismatches)}; largest |Δ| first, "
            f"showing {len(shown)}):",
            "",
            "| arm | task | size | dataset | new | stored |",
            "|---|---|---|---|---|---|",
        ]
        for r in shown.itertuples(index=False):
            lines.append(
                f"| {r.arm} | C{r.task} | {_size_label(r.size)} | {r.dataset} "
                f"| {r.new:.6f} | {r.stored:.6f} |"
            )
    return "\n".join(lines)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--view", choices=VIEWS, default="original")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument(
        "--check-against",
        default=None,
        help="dir with the stored results of the submitted version (see"
        " docs/output_schema.md)",
    )
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    runs = load_runs(out_dir, args.seeds)
    print(format_progress(runs, out_dir))
    if not runs:
        return

    per_run = run_metrics(runs, args.view, args.threshold)
    summary = aggregate(per_run)
    name = f"summary_{args.view}_thr{args.threshold:g}"
    if args.seeds:
        name += "_seeds" + "-".join(map(str, sorted(set(args.seeds))))
    csv_path = out_dir / f"{name}.csv"
    summary.to_csv(csv_path, index=False)
    print()
    print(format_tables(summary, args.view, args.threshold))
    print(f"\nWrote {csv_path}")

    if args.check_against:
        check = check_against(runs, args.check_against)
        check_csv = out_dir / "check_against.csv"
        check.to_csv(check_csv, index=False)
        print()
        print(format_check(check, args.check_against))
        print(f"\nWrote {check_csv}")


if __name__ == "__main__":
    main()
