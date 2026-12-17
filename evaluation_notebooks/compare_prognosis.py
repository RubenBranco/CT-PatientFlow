"""Paired bootstrap contrasts between the arms of the prognosis runs.

Reads the runs written by ``run_prognosis.py`` (layout in docs/output_schema.md) and
compares, per task C1-C5 and training size, the mean metric of two groups of
runs: an arm at a size (its datasets) against the real arm (its seeds), or two
arms at the same size. Method (``ct_patientflow/bootstrap.py``):

- per task, each replicate resamples the test patients once (multiplicities
  from Multinomial(P, 1/P)), shared by every run of the task: the contrasts
  are paired;
- per replicate, each group draws its runs with replacement and averages them;
- Δ = mean(A) - mean(B) on the full test set; its 95% interval is the 2.5th
  and 97.5th percentiles of the replicate differences;
- one-sided p-values (1 + count) / (B + 1), Holm-adjusted over the (task,
  size) cells of a family (below), each hypothesis type separately; no
  adjustment across families or metrics.

Families (``--families A:B ...``, Δ = A - B, any two arms of
``summarize_prognosis.ALL_ARMS``): by default each synthetic arm vs real, and
each pair of synthetic arms. The Holm family is the cells of a design, the 5
tasks x its sizes. By default these are the 8 sizes (40 cells) and a cell
without runs counts as never rejected. With ``--family-sizes`` they are the
sizes given, shared by every family of the call, and a cell without runs is an
error. A family whose arm A is real-sized (``real``, ``oversample``: size
``real``, its seeds) needs a real-sized arm B and has one cell per task,
whatever the sizes. Each group's random stream is keyed by its arm and size,
so a contrast does not depend on the other runs present and a design can have
a call (and a stats dir) of its own.

For AUROC vs real, superiority, non-inferiority (``--margin``) and inferiority
each give a flag at adjusted one-sided p < 0.025, and the label is superior,
else non-inferior, else inferior, else inconclusive. Every other contrast
(AUPRC, balanced accuracy at 0.5, Brier, calibration-in-the-large; families
whose arm B is not real) gets a two-sided Holm-adjusted p-value and no label.
Calibration-in-the-large (CITL) is the mean probability minus the observed
rate; a group's value is the bias of its mean prediction, so runs biased in
opposite directions cancel, and their spread is described apart (below). Each
adjusted p-value comes with its Monte-Carlo standard error, and a cell is
"borderline" when one lies within two errors of its level. Over m cells the
smallest adjusted p-value is m / (B + 1), so below m / 0.025 replicates (1,600
for 40 cells) no flag can hold.

The test set is a single view: every run must hold only ``in_unified`` rows
(as with ``--exclude-censored``), and all runs of a task the same rows in the
same order. Writes to ``<stats_dir>``, per metric, ``contrasts_<metric>.csv``
(one row per family, task and size) and ``groups_<metric>.csv`` (one row per
group: task, arm and size, with its mean and 95% interval), and prints one
markdown table per family. No patient reference is written or printed.
``provenance.json`` records the runs dir, the settings, the run time, and the
git state and SHA-1s of the code files (taken when the run starts).

Calibration, descriptive (no bootstrap, no p), written whatever ``--metric``:

- ``calibration_groups.csv``, one row per group: the mean CITL of its runs on
  the full test set (the group's point estimate above) and the run spread, the
  mean absolute per-run CITL; the expected calibration error (ECE: 10
  equal-mass bins of a run's predictions, sum over bins of the bin's share times
  |mean probability - observed rate|) as mean and std (ddof=0) over runs;
- ``reliability_curves.csv``, one row per bin of the curve of each arm at 1K,
  10K and 100K and of the real arm: the predictions of all the group's runs
  pooled, cut into 10 equal-mass bins, adjacent bins merged until each holds at
  least 5 patients with a positive snapshot in it and 5 without; per bin the
  mean probability, the observed rate (the only rate written; no run's own
  rate is) and the run spread, the std of the runs' observed rates in the bin
  weighted by their predictions there (NaN with under 2 runs in the bin). A
  curve that falls short even as one bin is withheld and named in the output.

The defaults are the paper's: the runs in ``$CT_PFLOW_RESULTS/runs``, the statistics
in ``$CT_PFLOW_RESULTS/stats``, 200,000 replicates and seed 20261124.

Examples, the paper's families and a design of its own::

    python evaluation_notebooks/compare_prognosis.py --n-jobs 5
    python evaluation_notebooks/compare_prognosis.py \\
        --out-dir results/augment/runs --stats-dir results/augment/stats/baselines \\
        --families bootstrap:real jitter:real jitter:bootstrap \\
        --family-sizes 1000 10000 100000 --n-jobs 5
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# The bootstrap's matrix products are small: one BLAS thread per process is
# about as fast on an idle machine, and much faster on a busy one or with
# --n-jobs, where every worker would otherwise start a thread per core. It must
# be set before numpy loads; a value already in the environment wins.
if __name__ == "__main__":
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(variable, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
for path in (SCRIPT_DIR.parent, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import summarize_prognosis as sp  # noqa: E402

from ct_patientflow.bootstrap import (  # noqa: E402
    GroupBootstrap,
    bootstrap_groups,
    contrast,
    holm,
    holm_monte_carlo_error,
    weighted_auprc,
    weighted_auroc,
    weighted_balanced_accuracy,
    weighted_brier,
    weighted_calibration_in_the_large,
)
from ct_patientflow.disclosure import MIN_PATIENTS  # noqa: E402
from ct_patientflow.paths import RESULTS_DIR  # noqa: E402
from ct_patientflow.provenance import git_state  # noqa: E402

DEFAULT_OUT_DIR = str(RESULTS_DIR / "runs")
DEFAULT_REPLICATES = 200_000
DEFAULT_SEED = 20261124
DEFAULT_MARGIN = 0.05
DEFAULT_PRIMARY = "conditioned_stratified"
HASHED_FILES = (
    "evaluation_notebooks/compare_prognosis.py",
    "evaluation_notebooks/summarize_prognosis.py",
    "ct_patientflow/bootstrap.py",
    "ct_patientflow/disclosure.py",
)
METRIC_FUNCTIONS = {
    "auroc": weighted_auroc,
    "auprc": weighted_auprc,
    "balanced_accuracy": partial(
        weighted_balanced_accuracy, threshold=sp.CHECK_THRESHOLD
    ),
    "brier": weighted_brier,
    "citl": weighted_calibration_in_the_large,
}
METRICS = (*sp.METRICS, "citl")
METRIC_NAMES = {**sp.METRIC_NAMES, "citl": "Calibration-in-the-large"}
READINGS = {  # how to read a two-sided contrast's Δ
    "brier": " (lower is better)",
    "citl": " in the bias of the group mean (mean probability - observed rate)",
}
PRIMARY_METRIC = "auroc"  # the only metric with labels
ONE_SIDED_LEVEL = 0.025  # one-sided level of a 95% interval
TWO_SIDED_LEVEL = 0.05
BORDERLINE_ERRORS = 2  # Monte-Carlo errors around the level
FAMILY_CELLS = len(sp.TASKS) * len(sp.SIZES)  # Holm family: every (task, size)
# Below this many replicates no Holm-adjusted one-sided flag can hold.
MIN_REPLICATES = round(FAMILY_CELLS / ONE_SIDED_LEVEL)
REAL_SIZED_ARMS = ("real", "oversample")  # trained at the real cohort, size "real"
PREDICTION_COLUMNS = ("patient_ref", "prefix_len", "label", "prob", "in_unified")
ROW_KEYS = ("patient_ref", "prefix_len", "label")  # equal in every run of a task
ONE_SIDED = ("superior", "non_inferior", "inferior")
SHORT_LABELS = {
    "superior": "sup",
    "non-inferior": "non-inf",
    "inferior": "inf",
    "inconclusive": "inconcl.",
}
HYPOTHESIS_NAMES = {
    "superior": "superiority",
    "non_inferior": "non-inferiority",
    "inferior": "inferiority",
    "two_sided": "two-sided",
}
COLUMNS = [
    "family",
    "arm_a",
    "arm_b",
    "metric",
    "task",
    "size",
    "n_runs_a",
    "n_runs_b",
    "test_patients",
    "positive_patients",
    "mean_a",
    "mean_b",
    "delta",
    "ci_low",
    "ci_high",
    "replicates",
    "replicates_undefined",
    "seed",
    "margin",
    "primary",
    *[
        f"p_{h}{suffix}"
        for h in (*ONE_SIDED, "two_sided")
        for suffix in ("", "_adj", "_adj_se")
    ],
    *ONE_SIDED,
    "label",
    "borderline",
]
GROUP_COLUMNS = [
    "metric",
    "task",
    "arm",
    "size",
    "n_runs",
    "mean",
    "ci_low",
    "ci_high",
    "replicates",
    "replicates_undefined",
    "seed",
]
CALIBRATION_BINS = 10  # equal-mass bins of the ECE and the reliability curves
CURVE_SIZES = (1000, 10000, 100000)  # and the real arm
CALIBRATION_COLUMNS = [
    "task",
    "arm",
    "size",
    "n_runs",
    "citl_mean",
    "citl_mean_abs",
    "ece_mean",
    "ece_std",
]
CURVE_COLUMNS = [
    "task",
    "arm",
    "size",
    "n_runs",
    "bin",
    "predictions",
    "mean_probability",
    "observed_rate",
    "observed_rate_std",
    "runs_in_bin",
]

Group = Tuple[str, object]  # (arm, size); the real arm's size is "real"


@dataclass
class TaskData:
    """
    The test rows of one task and the probabilities of its run groups.

    Attributes:
        labels: label per test row, shape (rows,).
        patient: patient index of each row, 0..P-1, shape (rows,).
        groups: (arm, size) -> probabilities of its runs, shape (runs, rows),
            runs ordered by dataset and seed.
    """

    labels: np.ndarray
    patient: np.ndarray
    groups: Dict[Group, np.ndarray]

    @property
    def n_patients(self) -> int:
        return int(self.patient.max()) + 1

    @property
    def positive_patients(self) -> int:
        return int(np.unique(self.patient[self.labels]).size)


def _run_name(run: dict) -> str:
    return (
        f"{run['arm']}/task={run['task']}/size={run['size']}"
        f"/ds={run['dataset']}/seed={run['seed']}"
    )


def task_data(runs: List[dict]) -> Dict[int, TaskData]:
    """
    Per task: the shared test rows and the probabilities of every group.

    Raises:
        ValueError: if a run holds rows outside the unified test set, or the
            runs of a task differ in their (patient_ref, prefix_len, label)
            rows or their order, so they cannot share one resample.
    """
    by_task = defaultdict(list)
    for run in runs:
        by_task[run["task"]].append(run)
    data = {}
    for task in sorted(by_task):
        task_runs = sorted(
            by_task[task],
            key=lambda r: (
                sp.ALL_ARMS.index(r["arm"]),
                sp._size_key(r["size"]),
                r["dataset"],
                r["seed"],
            ),
        )
        first = task_runs[0]
        reference = first["predictions"]
        groups = defaultdict(list)
        for run in task_runs:
            pred = run["predictions"]
            if not pred["in_unified"].all():
                raise ValueError(
                    f"{_run_name(run)} holds rows outside the unified test set; "
                    "this tool compares one view (runs with --exclude-censored)"
                )
            if not all(
                np.array_equal(pred[c].to_numpy(), reference[c].to_numpy())
                for c in ROW_KEYS
            ):
                raise ValueError(
                    f"{_run_name(run)} and {_run_name(first)} differ in their "
                    f"test rows ({', '.join(ROW_KEYS)}, in order); the runs of a "
                    "task must score the same rows to share a resample"
                )
            groups[(run["arm"], run["size"])].append(pred["prob"].to_numpy())
        patient = np.unique(reference["patient_ref"].to_numpy(), return_inverse=True)[1]
        data[task] = TaskData(
            labels=reference["label"].to_numpy().astype(bool),
            patient=patient,
            groups={key: np.stack(probs) for key, probs in groups.items()},
        )
    return data


def _stream(seed: int, task: int, group: Optional[Group] = None) -> List[int]:
    """Entropy of a random stream: the task's patients, or one group's draws.

    Fixed length, so no two keys coincide (numpy pads short ones with zeros).
    """
    if group is None:
        return [seed, task, 0, 0]
    arm, size = group
    return [seed, task, 1 + sp.ALL_ARMS.index(arm), 0 if size == "real" else int(size)]


def bootstrap_tasks(
    data: Dict[int, TaskData],
    metrics: Sequence[str],
    n_replicates: int,
    seed: int,
    n_jobs: int = 1,
) -> Dict[int, GroupBootstrap]:
    """
    `bootstrap_groups` for every task, ``n_jobs`` tasks at a time.

    Each task's patients and each group's run draws have their own random
    stream, keyed by seed, task, arm and size, so a contrast does not depend on
    ``n_jobs``, on the metrics asked for or on which other runs are present.
    """
    functions = {name: METRIC_FUNCTIONS[name] for name in metrics}
    jobs = {
        task: (
            d.labels,
            d.patient,
            d.groups,
            functions,
            n_replicates,
            np.random.default_rng(_stream(seed, task)),
            {g: np.random.default_rng(_stream(seed, task, g)) for g in d.groups},
        )
        for task, d in data.items()
    }
    if n_jobs == 1:
        return {task: bootstrap_groups(*args) for task, args in jobs.items()}
    with ProcessPoolExecutor(max_workers=n_jobs) as pool:
        futures = {
            task: pool.submit(bootstrap_groups, *args) for task, args in jobs.items()
        }
        return {task: future.result() for task, future in futures.items()}


def families(primary: str) -> List[Tuple[str, str]]:
    """(arm A, arm B) of every family, Δ = A - B: the primary arm vs real, the
    other synthetic arms vs real, then each pair of synthetic arms."""
    vs_real = [primary] + [arm for arm in sp.SYNTHETIC_ARMS if arm != primary]
    pairs = [(b, a) for a, b in combinations(sp.SYNTHETIC_ARMS, 2)]
    return [(arm, "real") for arm in vs_real] + pairs


def family_name(arm_a: str, arm_b: str) -> str:
    return f"{arm_a} vs {arm_b}"


def cell_sizes(arm_a: str, sizes: Sequence = sp.SIZES) -> tuple:
    """The sizes of a family's cells: ``sizes``, or "real" alone when arm A is
    real-sized."""
    return ("real",) if arm_a in REAL_SIZED_ARMS else tuple(sizes)


def cell_group(arm: str, size) -> Group:
    """An arm's group in a family's cell at ``size``; a real-sized arm's is at
    "real"."""
    return arm, "real" if arm in REAL_SIZED_ARMS else size


def missing_cells(
    data: Dict[int, TaskData], pairs: Sequence[Tuple[str, str]], sizes: Sequence
) -> List[str]:
    """The cells of the families ``pairs`` at ``sizes`` (every task) where a group
    has no runs, each named with the arms whose runs are missing."""
    missing = []
    for arm_a, arm_b in pairs:
        for task in sp.TASKS:
            groups = data[task].groups if task in data else {}
            for size in cell_sizes(arm_a, sizes):
                absent = [
                    a for a in (arm_a, arm_b) if cell_group(a, size) not in groups
                ]
                if absent:
                    missing.append(
                        f"{family_name(arm_a, arm_b)} C{task} {sp._size_label(size)}"
                        f" (no runs of {' or '.join(absent)})"
                    )
    return missing


def is_labelled(metric: str, arm_b: str) -> bool:
    """Superiority, non-inferiority and inferiority, with labels: AUROC vs real."""
    return metric == PRIMARY_METRIC and arm_b == "real"


def decision_label(superior: bool, non_inferior: bool, inferior: bool) -> str:
    """The decision rule's order: superior, else non-inferior, else inferior."""
    if superior:
        return "superior"
    if non_inferior:
        return "non-inferior"
    if inferior:
        return "inferior"
    return "inconclusive"


def is_borderline(adjusted, error, level: float):
    """An adjusted p-value within ``BORDERLINE_ERRORS`` Monte-Carlo errors of its
    level."""
    return np.abs(adjusted - level) <= BORDERLINE_ERRORS * error


def _adjust_family(cells: pd.DataFrame, labelled: bool, n_cells: int) -> pd.DataFrame:
    """Holm over the family's ``n_cells`` cells per hypothesis, flags, labels,
    borderline."""
    hypotheses = ONE_SIDED if labelled else ("two_sided",)
    level = ONE_SIDED_LEVEL if labelled else TWO_SIDED_LEVEL
    borderline = np.zeros(len(cells), dtype=bool)
    for h in hypotheses:
        p = cells[f"p_{h}"].to_numpy()
        adjusted = holm(p, n_cells)[0]
        error = holm_monte_carlo_error(p, cells["replicates"].to_numpy(), n_cells)
        cells[f"p_{h}_adj"] = adjusted
        cells[f"p_{h}_adj_se"] = error
        borderline |= is_borderline(adjusted, error, level)
        if labelled:
            cells[h] = adjusted < level
    if labelled:
        cells["label"] = [
            decision_label(*flags) for flags in cells[list(ONE_SIDED)].to_numpy()
        ]
    unused = [f"p_{h}" for h in (*ONE_SIDED, "two_sided") if h not in hypotheses]
    cells[unused] = np.nan
    cells["borderline"] = borderline
    return cells


def contrast_table(
    boot: Dict[int, GroupBootstrap],
    data: Dict[int, TaskData],
    metric: str,
    seed: int,
    primary: str,
    margin: float,
    pairs: Optional[Sequence[Tuple[str, str]]] = None,
    sizes: Sequence = sp.SIZES,
) -> pd.DataFrame:
    """
    One row per (family, task, size) present, in the columns of `COLUMNS`.

    Families ``pairs`` (default `families`) at ``sizes`` (see `cell_sizes`). A
    cell missing from a family (a group without runs) counts as never rejected
    in the Holm adjustment, which stays over all the family's cells (`main`
    refuses missing cells when the sizes are given). ``seed``, ``primary`` and
    ``margin`` are recorded in every row (the margin applies where
    ``p_non_inferior`` is given).
    """
    tables = []
    for arm_a, arm_b in pairs or families(primary):
        labelled = is_labelled(metric, arm_b)
        family_sizes = cell_sizes(arm_a, sizes)
        rows = []
        for task in sorted(boot):
            point = boot[task].point[metric]
            replicates = boot[task].replicates[metric]
            groups = data[task].groups
            for size in family_sizes:
                a, b = cell_group(arm_a, size), cell_group(arm_b, size)
                if a not in groups or b not in groups:
                    continue
                rows.append(
                    {
                        "family": family_name(arm_a, arm_b),
                        "arm_a": arm_a,
                        "arm_b": arm_b,
                        "metric": metric,
                        "task": task,
                        "size": size,
                        "n_runs_a": len(groups[a]),
                        "n_runs_b": len(groups[b]),
                        "test_patients": data[task].n_patients,
                        "positive_patients": data[task].positive_patients,
                        "mean_a": point[a],
                        "mean_b": point[b],
                        "replicates_undefined": boot[task].undefined,
                        "seed": seed,
                        "margin": margin,
                        "primary": primary,
                        **contrast(
                            point[a],
                            replicates[a],
                            point[b],
                            replicates[b],
                            margin if labelled else 0.0,
                        ),
                    }
                )
        if rows:
            n_cells = len(sp.TASKS) * len(family_sizes)
            tables.append(_adjust_family(pd.DataFrame(rows), labelled, n_cells))
    if not tables:
        return pd.DataFrame(columns=COLUMNS)
    return pd.concat(tables, ignore_index=True).reindex(columns=COLUMNS)


def group_table(
    boot: Dict[int, GroupBootstrap], data: Dict[int, TaskData], metric: str, seed: int
) -> pd.DataFrame:
    """One row per group (task, arm, size), in the columns of `GROUP_COLUMNS`:
    the mean of its runs on the full test set and the 2.5th and 97.5th
    percentiles of its replicate means (the replicates of the contrasts)."""
    rows = []
    for task in sorted(boot):
        for (arm, size), replicates in boot[task].replicates[metric].items():
            ci_low, ci_high = np.nanpercentile(replicates, [2.5, 97.5])
            rows.append(
                {
                    "metric": metric,
                    "task": task,
                    "arm": arm,
                    "size": size,
                    "n_runs": len(data[task].groups[arm, size]),
                    "mean": boot[task].point[metric][arm, size],
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "replicates": int(np.isfinite(replicates).sum()),
                    "replicates_undefined": boot[task].undefined,
                    "seed": seed,
                }
            )
    return pd.DataFrame(rows, columns=GROUP_COLUMNS)


def equal_mass_bins(probs, n_bins: int = CALIBRATION_BINS) -> np.ndarray:
    """Bin of each probability, 0 the lowest: ``n_bins`` bins of consecutive
    ranks whose sizes differ by at most one (ties split by position)."""
    probs = np.asarray(probs)
    ranks = np.empty(probs.size, dtype=np.int64)
    ranks[np.argsort(probs, kind="stable")] = np.arange(probs.size)
    return ranks * n_bins // probs.size


def expected_calibration_error(labels, probs, n_bins: int = CALIBRATION_BINS) -> float:
    """Sum over the `equal_mass_bins` of the bin's share of the rows times
    |mean probability - observed rate| in it."""
    probs = np.asarray(probs, dtype=np.float64)
    gaps = np.bincount(equal_mass_bins(probs, n_bins), weights=probs - labels)
    return float(np.abs(gaps).sum() / probs.size)


def _patients_with_and_without(members, labels, patient) -> Tuple[int, int]:
    """Patients with a positive row among ``members``, and patients with rows
    there but none positive."""
    with_positive = np.unique(patient[members & labels]).size
    return with_positive, np.unique(patient[members]).size - with_positive


def merge_bins(bins, labels, patient) -> Optional[np.ndarray]:
    """
    Merge adjacent bins until each holds at least `MIN_PATIENTS` patients with
    a positive row in it and as many with rows there but none positive.

    From the lowest bin up, bins join until the merged bin holds enough. What is
    left at the end joins the last merged bin, which then absorbs the one below
    it while it falls short (a merge can turn a patient "without" into "with").

    Args:
        bins: ordered bin of each row (e.g. `equal_mass_bins`).
        labels: bool label per row.
        patient: patient of each row.

    Returns:
        The merged bin of each row, numbered from 0, or None when even a single
        bin over all rows falls short.
    """
    bins, patient = np.asarray(bins), np.asarray(patient)
    labels = np.asarray(labels).astype(bool)

    def enough(group) -> bool:
        counts = _patients_with_and_without(np.isin(bins, group), labels, patient)
        return min(counts) >= MIN_PATIENTS

    merged, current = [], []
    for b in np.unique(bins):
        current.append(b)
        if enough(current):
            merged.append(current)
            current = []
    if current:
        merged.append(current)
    while len(merged) > 1 and not enough(merged[-1]):
        last = merged.pop()
        merged[-1] = merged[-1] + last
    if not enough(merged[-1]):
        return None
    out = np.empty(bins.size, dtype=np.int64)
    for i, group in enumerate(merged):
        out[np.isin(bins, group)] = i
    return out


def reliability_curve(
    labels, patient, probs, n_bins: int = CALIBRATION_BINS
) -> List[dict]:
    """
    Reliability curve of a group of runs scoring the same rows, runs pooled.

    The probabilities of every run and row are cut into ``n_bins`` equal-mass
    bins and merged by `merge_bins` (a patient counts once per bin, whichever
    runs put its rows there). Per bin, lowest first: the pooled predictions,
    their mean probability and observed rate; the run spread, the std of the
    runs' own observed rates in the bin weighted by their predictions there,
    around the observed rate (their weighted mean), NaN with under 2 runs in
    the bin. Like the observed rate, the spread is a statistic of the whole
    bin; no run's own rate and no patient count is returned.

    Args:
        labels: bool label per row; patient: patient index per row.
        probs: probabilities of the runs, shape (runs, rows).

    Returns:
        One dict per bin; none when the pooled rows fall short in a single bin.
    """
    probs = np.atleast_2d(probs)
    n_runs, n_rows = probs.shape
    labels = np.tile(np.asarray(labels).astype(bool), n_runs)
    patient = np.tile(patient, n_runs)
    run = np.repeat(np.arange(n_runs), n_rows)
    pooled = probs.ravel()
    merged = merge_bins(equal_mass_bins(pooled, n_bins), labels, patient)
    if merged is None:
        return []
    curve = []
    for b in range(merged.max() + 1):
        members = merged == b
        rows = np.bincount(run[members], minlength=n_runs)
        positives = np.bincount(run[members], labels[members], minlength=n_runs)
        observed = positives.sum() / rows.sum()
        present = rows > 0
        spread = np.sqrt(
            np.average(
                (positives[present] / rows[present] - observed) ** 2,
                weights=rows[present],
            )
        )
        curve.append(
            {
                "bin": b,
                "predictions": int(rows.sum()),
                "mean_probability": float(pooled[members].mean()),
                "observed_rate": float(observed),
                "observed_rate_std": float(spread) if present.sum() > 1 else np.nan,
                "runs_in_bin": int(present.sum()),
            }
        )
    return curve


def calibration_table(data: Dict[int, TaskData]) -> pd.DataFrame:
    """One row per group (task, arm, size), in the columns of
    `CALIBRATION_COLUMNS`: the mean and the mean absolute CITL of its runs on the
    full test set, and the mean and std (ddof=0) of their ECE."""
    rows = []
    for task, d in data.items():
        unit = np.ones(d.n_patients)
        for (arm, size), probs in d.groups.items():
            citl = np.array(
                [
                    weighted_calibration_in_the_large(d.labels, p, d.patient, unit)
                    for p in probs
                ]
            )
            ece = np.array([expected_calibration_error(d.labels, p) for p in probs])
            rows.append(
                {
                    "task": task,
                    "arm": arm,
                    "size": size,
                    "n_runs": len(probs),
                    "citl_mean": float(np.mean(citl)),
                    "citl_mean_abs": float(np.mean(np.abs(citl))),
                    "ece_mean": float(np.mean(ece)),
                    "ece_std": float(np.std(ece)),
                }
            )
    return pd.DataFrame(rows, columns=CALIBRATION_COLUMNS)


def curve_table(data: Dict[int, TaskData]) -> Tuple[pd.DataFrame, List[str]]:
    """The `reliability_curve` of each arm at `CURVE_SIZES` and of the real arm,
    one row per bin, in the columns of `CURVE_COLUMNS`, and the groups whose curve
    is withheld."""
    rows, withheld = [], []
    for task, d in data.items():
        for (arm, size), probs in d.groups.items():
            if size != "real" and size not in CURVE_SIZES:
                continue
            curve = reliability_curve(d.labels, d.patient, probs)
            if not curve:
                withheld.append(f"C{task} {arm} {sp._size_label(size)}")
            for b in curve:
                rows.append(
                    {
                        "task": task,
                        "arm": arm,
                        "size": size,
                        "n_runs": len(probs),
                        **b,
                    }
                )
    return pd.DataFrame(rows, columns=CURVE_COLUMNS), withheld


def _cell_text(row, labelled: bool) -> str:
    text = f"{row['delta']:+.3f} [{row['ci_low']:+.3f}, {row['ci_high']:+.3f}]"
    if labelled:
        label = SHORT_LABELS[row["label"]]
        if row["non_inferior"] and row["inferior"]:
            label = f"{SHORT_LABELS['non-inferior']}, {SHORT_LABELS['inferior']}"
        text += f" {label}"
    else:
        text += f" p {row['p_two_sided_adj']:.2g}"
    return text + (" †" if row["borderline"] else "")


def format_family(
    cells: pd.DataFrame, primary: str, margin: float, sizes: Sequence = sp.SIZES
) -> str:
    """Markdown table of one family (sizes x tasks, sizes by `cell_sizes`) with
    its caption."""
    first = cells.iloc[0]
    arm_a, arm_b, metric = first["arm_a"], first["arm_b"], first["metric"]
    labelled = is_labelled(metric, arm_b)
    sizes = cell_sizes(arm_a, sizes)
    n_cells = len(sp.TASKS) * len(sizes)
    title = f"### {family_name(arm_a, arm_b)}: {METRIC_NAMES[metric]}"
    if labelled and arm_a == primary:
        title += " (primary)"
    if labelled:
        caption = (
            f"Δ = {arm_a} - {arm_b} [95% interval]. Intervals unadjusted, labels "
            f"Holm-adjusted over {n_cells} cells (one-sided p < "
            f"{ONE_SIDED_LEVEL:g}; non-inferiority margin {margin:g})."
        )
        level = ONE_SIDED_LEVEL
    else:
        reading = READINGS.get(metric, "")
        caption = (
            f"Δ = {arm_a} - {arm_b}{reading} [95% interval], two-sided p "
            f"Holm-adjusted over {n_cells} cells; intervals unadjusted."
        )
        level = TWO_SIDED_LEVEL
    by_cell = {(r["task"], r["size"]): r for _, r in cells.iterrows()}
    lines = [
        title,
        "",
        caption,
        "",
        "| size | " + " | ".join(f"C{t}" for t in sp.TASKS) + " |",
        "|---|" + "---|" * len(sp.TASKS),
    ]
    for size in sizes:
        texts = [
            _cell_text(by_cell[t, size], labelled) if (t, size) in by_cell else "-"
            for t in sp.TASKS
        ]
        lines.append(f"| {sp._size_label(size)} | " + " | ".join(texts) + " |")

    notes = []
    if len(cells) < n_cells:
        notes.append(
            f"Family incomplete: {len(cells)}/{n_cells} cells; the missing "
            "cells count as never rejected in the Holm adjustment."
        )
    hypotheses = ONE_SIDED if labelled else ("two_sided",)
    marked = []
    for _, r in cells[cells["borderline"]].iterrows():
        for h in hypotheses:
            adjusted, error = r[f"p_{h}_adj"], r[f"p_{h}_adj_se"]
            if is_borderline(adjusted, error, level):
                marked.append(
                    f"C{r['task']} {sp._size_label(r['size'])} {HYPOTHESIS_NAMES[h]} "
                    f"{adjusted:.4f} ± {error:.4f}"
                )
    if marked:
        notes.append(
            f"† Borderline: adjusted p within {BORDERLINE_ERRORS} Monte-Carlo "
            f"errors of {level:g} (adjusted p ± error): " + "; ".join(marked) + "."
        )
    return "\n".join(lines + ([""] + notes if notes else []))


def format_header(
    data: Dict[int, TaskData],
    boot: Dict[int, GroupBootstrap],
    n_runs: int,
    args: argparse.Namespace,
    sizes: Sequence = sp.SIZES,
) -> str:
    """Settings, test sets, undefined replicates, the run-resampling note and,
    with too few replicates for any flag in the largest family of the design's
    ``sizes``, a warning."""
    test_sets = "; ".join(
        f"C{task} {d.labels.size} snapshots of {d.n_patients} patients, "
        f"{d.positive_patients} with a positive snapshot"
        for task, d in data.items()
    )
    undefined = ", ".join(f"C{task} {b.undefined}" for task, b in boot.items())
    runs_per_group = defaultdict(set)
    for d in data.values():
        for (_, size), probs in d.groups.items():
            runs_per_group[size == "real"].add(len(probs))

    def understatement(real: bool, what: str) -> List[str]:
        return [
            f"{r - 1}/{r} for {r} {what}" for r in sorted(runs_per_group[real]) if r > 1
        ]

    understated = understatement(True, "seeds") + understatement(False, "datasets")
    cells = max(len(sp.TASKS) * len(cell_sizes(a, sizes)) for a, _ in args.families)
    lines = [
        "## Paired bootstrap contrasts",
        "",
        f"{n_runs} runs from {args.out_dir}; {args.replicates} replicates "
        f"(seed {args.seed}); balanced accuracy at "
        f"threshold {sp.CHECK_THRESHOLD:g}.",
        f"Test sets: {test_sets}.",
        f"Replicates without a positive or a negative (dropped): {undefined}.",
    ]
    if understated:
        lines.append(
            "Runs are drawn with replacement in every replicate, which understates "
            "the run-to-run variance by (R - 1)/R: " + ", ".join(understated) + "."
        )
    if cells / (args.replicates + 1) >= ONE_SIDED_LEVEL:
        lines.append(
            f"**Warning:** with {args.replicates} replicates the smallest "
            f"Holm-adjusted p over {cells} cells is {cells}/"
            f"{args.replicates + 1} >= {ONE_SIDED_LEVEL:g}: no flag can hold, "
            "every label is inconclusive"
            f". Use at least {round(cells / ONE_SIDED_LEVEL)} replicates."
        )
    return "\n".join(lines)


def format_metric(
    table: pd.DataFrame,
    groups: pd.DataFrame,
    metric: str,
    primary: str,
    margin: float,
    sizes: Sequence = sp.SIZES,
) -> str:
    """The real arm's interval half-widths and the family tables at ``sizes``."""
    half_widths = [
        f"C{r.task} {(r.ci_high - r.ci_low) / 2:.3f}"
        for r in groups[groups["arm"] == "real"].itertuples()
    ]
    blocks = [f"## {METRIC_NAMES[metric]}"]
    if half_widths:
        blocks.append(
            "Real arm, half-width of the 95% interval of its mean (information): "
            + ", ".join(half_widths)
            + "."
        )
    for _, cells in table.groupby("family", sort=False):
        blocks.append(format_family(cells, primary, margin, sizes))
    return "\n\n".join(blocks)


def _family(text: str) -> Tuple[str, str]:
    """``A:B`` -> (A, B): two different arms."""
    arms = tuple(text.split(":"))
    if len(arms) != 2 or arms[0] == arms[1] or not set(arms) <= set(sp.ALL_ARMS):
        raise argparse.ArgumentTypeError(
            f"{text!r}: expected A:B, two different arms of {', '.join(sp.ALL_ARMS)}"
        )
    return arms


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--out-dir", default=DEFAULT_OUT_DIR, help="runs dir of run_prognosis.py"
    )
    parser.add_argument(
        "--stats-dir",
        default=None,
        help="dir for the CSVs (default <out-dir>/../stats)",
    )
    parser.add_argument(
        "--replicates",
        type=int,
        default=DEFAULT_REPLICATES,
        help=f"bootstrap replicates; below {MIN_REPLICATES} no Holm-adjusted flag "
        f"over {FAMILY_CELLS} cells can hold (a warning is printed)",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--metric", choices=METRICS, nargs="+", default=list(METRICS))
    parser.add_argument(
        "--margin",
        type=float,
        default=DEFAULT_MARGIN,
        help="AUROC non-inferiority margin",
    )
    parser.add_argument("--primary", choices=sp.SYNTHETIC_ARMS, default=DEFAULT_PRIMARY)
    parser.add_argument(
        "--families",
        type=_family,
        nargs="+",
        default=None,
        metavar="A:B",
        help="families to compute, Δ = A - B (default: each synthetic arm vs "
        "real, the primary first, then each pair of synthetic arms)",
    )
    parser.add_argument(
        "--family-sizes",
        type=int,
        nargs="+",
        choices=sp.SIZES,
        default=None,
        metavar="SIZE",
        help="the design's sizes, shared by every family: Holm over the tasks x "
        "these sizes (the tasks alone for a real-sized arm A), and every cell "
        "must have runs (default: the 8 sizes, a cell without runs counting as "
        "never rejected)",
    )
    parser.add_argument("--n-jobs", type=int, default=1, help="tasks in parallel")
    args = parser.parse_args(argv)
    if args.replicates < 1 or args.n_jobs < 1 or args.margin < 0:
        parser.error("--replicates and --n-jobs must be >= 1, --margin >= 0")
    if args.families is None:
        args.families = families(args.primary)
    if len(set(args.families)) < len(args.families):
        parser.error("--families: a family is given twice")
    for arm_a, arm_b in args.families:
        if arm_a in REAL_SIZED_ARMS and arm_b not in REAL_SIZED_ARMS:
            parser.error(
                f"--families {arm_a}:{arm_b}: arm A is real-sized, so arm B must "
                f"be too ({', '.join(REAL_SIZED_ARMS)})"
            )
    if args.family_sizes:
        args.family_sizes = sorted(set(args.family_sizes))
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    start = time.time()
    code = git_state(HASHED_FILES)  # the code that runs, before any edit
    out_dir = Path(args.out_dir)
    stats_dir = Path(args.stats_dir) if args.stats_dir else out_dir.parent / "stats"
    runs = sp.load_runs(out_dir, columns=PREDICTION_COLUMNS)
    if not runs:
        print(f"No completed runs (run.json) under {out_dir}.")
        return
    data = task_data(runs)
    sizes = args.family_sizes or sp.SIZES
    missing = missing_cells(data, args.families, sizes) if args.family_sizes else []
    if missing:
        raise ValueError(
            "--family-sizes: designed cells without runs: " + "; ".join(missing)
        )
    metrics = [m for m in METRICS if m in args.metric]
    boot = bootstrap_tasks(data, metrics, args.replicates, args.seed, args.n_jobs)

    stats_dir.mkdir(parents=True, exist_ok=True)
    print(format_header(data, boot, len(runs), args, sizes))
    for metric in metrics:
        table = contrast_table(
            boot,
            data,
            metric,
            args.seed,
            args.primary,
            args.margin,
            args.families,
            sizes,
        )
        groups = group_table(boot, data, metric, args.seed)
        paths = [stats_dir / f"{kind}_{metric}.csv" for kind in ("contrasts", "groups")]
        table.to_csv(paths[0], index=False)
        groups.to_csv(paths[1], index=False)
        print()
        print(format_metric(table, groups, metric, args.primary, args.margin, sizes))
        print(f"\nWrote {paths[0]} and {paths[1]}")

    calibration = calibration_table(data)
    curves, withheld = curve_table(data)
    paths = [
        stats_dir / f"{n}.csv" for n in ("calibration_groups", "reliability_curves")
    ]
    calibration.to_csv(paths[0], index=False)
    curves.to_csv(paths[1], index=False)
    if withheld:
        print(
            f"\nReliability curves withheld (under {MIN_PATIENTS} patients with or "
            "without a positive snapshot even as one bin): " + ", ".join(withheld)
        )
    provenance = {
        "out_dir": str(out_dir.resolve()),
        "runs": len(runs),
        "replicates": args.replicates,
        "seed": args.seed,
        "metrics": metrics,
        "margin": args.margin,
        "primary": args.primary,
        "families": [f"{a}:{b}" for a, b in args.families],
        "family_sizes": args.family_sizes,
        "n_jobs": args.n_jobs,
        "seconds": round(time.time() - start),
        **code,
    }
    (stats_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"\nWrote {paths[0]}, {paths[1]} and provenance.json")


if __name__ == "__main__":
    main()
