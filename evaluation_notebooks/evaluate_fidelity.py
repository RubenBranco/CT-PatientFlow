"""Fidelity of the generated datasets against the real train patients (F1-F4).

Each arm's datasets of ``--size`` generated patients are subsampled at random (seed
``[--seed, dataset, n]``, never the head) to the real train size and to the real test
size, and compared with real train by ``ct_patientflow.fidelity.compare``: marginals
(F1), joint structure, progression and missingness (F2), the clinical rules (F3) and
events (F4). The reference row is real test against real train, the noise floor of the
test-size rows. Visit counts are compared for the unconditioned arm only (the
conditioned arms copy them from real train prompts), and for the conditioned arms the
events measure adherence to those prompts rather than fidelity. The share of the event
combinations unique in real train that a dataset reproduces is computed on the whole
datasets of each ``--reproduction-sizes``.

Values of real patients are published by ``ct_patientflow.disclosure.shown``, but
the real rows' numeric missingness and never-observed items in whole percent and
withheld for real test (``fidelity.published_real``), as ``dataset_summary.py``
publishes them. ``--no-withhold`` publishes the values that ``shown`` would bound or
withhold as they are; the coarsening of the real rows stays. The G statistic and
Jensen-Shannon distance of each categorical
column are published only as the arms' mean and SD over datasets, since with the
other side's levels they pin a real table. No event combination is written or
printed.

Writes to ``--out-dir``:

- ``fidelity_summary.csv``: per metric and comparison (``real_train``, ``real_test`` or
  an arm), generated size and sample size, the mean and SD over datasets (or the
  published real value, empty when bounded or withheld) and ``display``, the
  published value (an arm's as mean ± SD);
- ``fidelity_datasets.csv``: per arm, generated size, sample size and dataset, every
  metric's value but the per-column G statistic and Jensen-Shannon distance;
- ``provenance.json``: data build SHA-1, files read with their SHA-1, seed and
  settings, git state and code SHA-1s (taken when the run starts), runtimes.

Example (one dataset of one arm, to time it)::

    python evaluation_notebooks/evaluate_fidelity.py --arms unconditioned \\
        --datasets 0 --reproduction-sizes 1000 --out-dir /tmp/fidelity
"""

import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed

SCRIPT_DIR = Path(__file__).resolve().parent
for path in (SCRIPT_DIR.parent, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from endpoint_counts import DEFAULT_FINAL_DIR as DEFAULT_DATA_DIR  # noqa: E402
from endpoint_counts import markdown  # noqa: E402
from run_prognosis import GENS_FILES  # noqa: E402

from ct_patientflow import fidelity as fd  # noqa: E402
from ct_patientflow.disclosure import (  # noqa: E402
    MIN_PATIENTS,
    WITHHELD,
    Metric,
    Rate,
    shown,
    value,
)
from ct_patientflow.paths import RESULTS_DIR  # noqa: E402
from ct_patientflow.patient_frames import (  # noqa: E402
    ITEMS,
    NUMERIC,
    combination_keys,
    drop_all_missing,
    event_visits,
    load_generated,
    load_real,
    subsample_patients,
)
from ct_patientflow.provenance import build_sha1, git_state  # noqa: E402

DEFAULT_GENS_DIR = RESULTS_DIR / "gens" / "20_datasets"
DEFAULT_OUT_DIR = RESULTS_DIR / "fidelity"
# The final generated files of each arm, relative to --gens-dir (gamma 4 for the
# conditioned arms, gamma 1 for the unconditioned one).
ARMS = {
    "conditioned_stratified": "g4/" + GENS_FILES["conditioned_stratified"],
    "conditioned_random": "g4/" + GENS_FILES["conditioned_random"],
    "unconditioned": "uncond_g1/" + GENS_FILES["unconditioned"],
}
# Not in the default --arms: the conditioned model trained on full trajectories, its
# datasets written with the conditioned arms' file names, the conditioned TimeDiff
# and Health Gym baselines, and the paper's conditioned model and random prompts
# sampled at gamma 1.
FURTHER_ARMS = {
    "conditioned_random_full": "full_g4/" + GENS_FILES["conditioned_random"],
    "conditioned_stratified_full": "full_g4/" + GENS_FILES["conditioned_stratified"],
    "timediff_conditioned": "timediff/" + GENS_FILES["timediff_conditioned"],
    "healthgym_conditioned": "healthgym/" + GENS_FILES["healthgym_conditioned"],
    "conditioned_random_g1": "g1/" + GENS_FILES["conditioned_random"],
}
ARM_FILES = {**ARMS, **FURTHER_ARMS}
VISIT_COUNT_ARMS = ("unconditioned",)
REAL_TRAIN, REAL_TEST = "real_train", "real_test"
# With the other side's levels, each pins a real table: published only as the arms'
# mean and SD over datasets.
SUMMARY_ONLY = ("F1/g_stat/", "F1/js/")
CODE_FILES = (
    "evaluation_notebooks/evaluate_fidelity.py",
    "evaluation_notebooks/endpoint_counts.py",
    "evaluation_notebooks/run_prognosis.py",
    "ct_patientflow/fidelity.py",
    "ct_patientflow/disclosure.py",
    "ct_patientflow/patient_frames.py",
    "ct_patientflow/data.py",
    "preprocessing_notebooks/build_dataset.py",
)
HEADLINE = (
    "F1/ks_failing_share",
    "F1/welch_failing_share",
    "F1/g_failing_share",
    "F1/support_coverage",
    *(f"F1/{t}/{c}" for c in NUMERIC for t in ("below_3sd", "above_3sd")),
    "F2/static_pcd",
    "F2/temporal_pcd",
    "F2/emsas",
    "F2/lag1_gap",
    "F2/intervals_ks",
    "F2/visit_counts_ks",
    "F2/comissing_pcd",
    "F2/mixed_any_item",
    "F2/subscore_gap",
    "F3/R1_onset",
    "F3/R2_recovery",
    "F4/occurrence_gap",
    "F4/cooccurrence_gap",
    "F4/order_gap",
    "F4/simultaneous",
)


def file_sha1(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha1").hexdigest()


def compare_samples(
    ref: fd.Reference,
    samples: Dict[int, pd.DataFrame],
    seed: Sequence[int],
    emsas_real: Dict[int, pd.DataFrame],
    with_visit_counts: bool,
    n_permutations: int,
) -> Dict[int, Dict[str, Metric]]:
    """`fd.compare` of each sample (by number of patients) with real train, on one
    torch thread."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", "std\\(\\): degrees of freedom", UserWarning
            )
            return {
                n: fd.compare(
                    ref,
                    sample,
                    np.random.default_rng([*seed, n, 1]),
                    emsas_real[n],
                    with_visit_counts,
                    n_permutations,
                )
                for n, sample in samples.items()
            }
    finally:
        torch.set_num_threads(threads)


def reproduction(
    ref: fd.Reference, path: Path, datasets: Sequence[int]
) -> List[Dict[str, Rate]]:
    """Per dataset, the share of the combinations unique in real train that some of
    its patients hold, per level; loads only the items."""
    frames = load_generated(path, ref.sentinels, columns=ITEMS)
    out = []
    for j in datasets:
        visits = event_visits(drop_all_missing(frames[j]))
        out.append(
            {
                f"F4/{level}_reproduced": fd.reproduced(
                    ref.keys[level], combination_keys(visits, level)
                )
                for level in fd.RARE_LEVELS
            }
        )
    return out


def real_count_bound(rate: Rate, withhold: bool = True):
    """`shown` of an arm's rate whose count (not its linked counts, which count
    generated patients) is of real patients."""
    return shown(Rate(rate.count, rate.total), withhold=withhold)


def published(metric: Metric, counts_real: bool, withhold: bool = True):
    """The value of `metric`, or `real_count_bound` if its count is of real patients
    (`counts_real`)."""
    return real_count_bound(metric, withhold) if counts_real else value(metric)


def plus_minus(mean: float, sd: float) -> str:
    """`mean` to 4 significant digits and `sd` to the same decimals."""
    if not np.isfinite(mean):
        return "nan"
    decimals = max(0, 3 - int(np.floor(np.log10(abs(mean))))) if mean else 4
    return f"{mean:.{decimals}f} ± {sd:.{decimals}f}"


def summary_row(
    metric: str,
    records: List[Optional[Metric]],
    real: bool,
    population: Optional[int] = None,
    withhold: bool = True,
    **labels,
) -> Dict[str, object]:
    """
    Mean and SD over `records` (one per dataset, or the one real value, None when
    withheld) and the published value. A real value is published by `shown` (bounds
    over `population` patients, `withhold`), as is its mean. An arm's share of
    reproduced train-unique combinations counts real patients: when any dataset's
    value is bounded (as in the per-dataset file), so is the summary (that bound if
    every dataset shares it, else withheld), since a mean and SD next to the other
    datasets' values would give the bounded ones away.
    """
    row = {**labels, "metric": metric, "n_datasets": 0 if real else len(records)}
    if real:
        record = records[0]
        out = (
            WITHHELD
            if record is None
            else fd.published_real(metric, record, population, withhold)
        )
        mean = np.nan if isinstance(out, str) else out
        return {**row, "mean": mean, "sd": np.nan, "display": out}
    if metric.endswith("_reproduced"):
        bounds = [real_count_bound(m, withhold) for m in records]
        if any(isinstance(b, str) for b in bounds):
            out = bounds[0] if len(set(bounds)) == 1 else WITHHELD
            return {**row, "mean": np.nan, "sd": np.nan, "display": out}
    values = np.array([value(m) for m in records], dtype=float)
    mean = float(np.nanmean(values)) if np.isfinite(values).any() else np.nan
    sd = float(np.nanstd(values, ddof=1)) if np.isfinite(values).sum() > 1 else np.nan
    return {**row, "mean": mean, "sd": sd, "display": plus_minus(mean, sd)}


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--gens-dir", type=Path, default=DEFAULT_GENS_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument(
        "--arms", nargs="+", choices=sorted(ARM_FILES), default=list(ARMS)
    )
    parser.add_argument("--size", type=int, default=10000)
    parser.add_argument("--datasets", nargs="+", type=int, default=list(range(20)))
    parser.add_argument(
        "--reproduction-sizes", nargs="*", type=int, default=[1000, 10000, 100000]
    )
    parser.add_argument("--n-permutations", type=int, default=fd.N_PERMUTATIONS)
    parser.add_argument(
        "--withhold",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="bound or withhold values of 1 to 4 real patients (default);"
        " --no-withhold publishes them as they are",
    )
    args = parser.parse_args(argv)
    if args.out_dir.resolve().is_relative_to(args.data_dir.resolve()):
        parser.error(f"--out-dir must lie outside {args.data_dir}")
    return args


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    # pandas prints data values in this warning.
    warnings.filterwarnings(
        "ignore", "Setting an item of incompatible dtype", FutureWarning
    )
    started = time.time()
    code = git_state(CODE_FILES)  # the code that runs, before any edit
    runtime = {}
    real = load_real(args.data_dir)
    ref = fd.make_reference(real.train, real.sentinels, real.module, real.test)
    n_train, n_test = real.train["REF"].nunique(), real.test["REF"].nunique()
    sizes = (n_train, n_test)
    emsas_real = {
        n_train: real.train,
        n_test: subsample_patients(real.train, n_test, [args.seed]),
    }
    reference_row = compare_samples(
        ref, {n_test: real.test}, [args.seed], emsas_real, True, args.n_permutations
    )[n_test]
    reference_row = {
        k: v for k, v in reference_row.items() if not k.startswith(SUMMARY_ONLY)
    }
    test_visits = event_visits(real.test)
    reproduced = {
        f"F4/{level}_reproduced": fd.reproduced(
            ref.keys[level], combination_keys(test_visits, level)
        )
        for level in fd.RARE_LEVELS
    }
    for name in ref.withheld_gaps:
        reference_row[name] = None
    runtime["real"] = time.time() - started

    train_row = dict(ref.described)
    for level, keys in ref.keys.items():
        counts = keys.value_counts()
        train_row[f"F4/{level}_train_unique_patients"] = Rate(
            int((counts == 1).sum()), n_train
        )
        train_row[f"F4/{level}_distinct"] = float(len(counts))
    withhold = args.withhold
    real_train = dict(comparison=REAL_TRAIN, size="", sample=n_train)
    real_test = dict(comparison=REAL_TEST, size="", sample=n_test)
    rows = [
        summary_row(m, [r], True, n_train, withhold, **real_train)
        for m, r in train_row.items()
    ]
    rows += [
        summary_row(m, [r], True, n_test, withhold, **real_test)
        for m, r in reference_row.items()
    ]
    # Counts of real train patients (combinations unique in train).
    rows += [
        summary_row(m, [r], True, n_train, withhold, **real_test)
        for m, r in reproduced.items()
    ]
    per_dataset = []

    files = {}
    for arm in args.arms:
        arm_started = time.time()
        path = args.gens_dir / ARM_FILES[arm].format(n=args.size)
        files[str(path)] = file_sha1(path)
        frames = load_generated(path, real.sentinels)
        all_missing, samples = {}, {}
        for j in args.datasets:
            frame = frames[j]
            patients = frame["REF"].nunique()
            kept = drop_all_missing(frame)["REF"].nunique()
            all_missing[j] = Rate(patients - kept, patients)
            samples[j] = {
                n: subsample_patients(frame, n, [args.seed, j, n]) for n in sizes
            }
        del frames
        results = Parallel(n_jobs=args.n_jobs)(
            delayed(compare_samples)(
                ref,
                samples[j],
                [args.seed, j],
                emsas_real,
                arm in VISIT_COUNT_ARMS,
                args.n_permutations,
            )
            for j in args.datasets
        )
        for j, result in zip(args.datasets, results):
            for n, metrics in result.items():
                per_dataset.append(
                    {
                        "arm": arm,
                        "size": args.size,
                        "sample": n,
                        "dataset": j,
                        **metrics,
                    }
                )
            per_dataset.append(
                {
                    "arm": arm,
                    "size": args.size,
                    "sample": "all",
                    "dataset": j,
                    "F2/all_missing": all_missing[j],
                }
            )
        runtime[f"{arm} compare"] = time.time() - arm_started
        for size in args.reproduction_sizes:
            size_started = time.time()
            path = args.gens_dir / ARM_FILES[arm].format(n=size)
            files[str(path)] = file_sha1(path)
            for j, metrics in zip(
                args.datasets, reproduction(ref, path, args.datasets)
            ):
                per_dataset.append(
                    {"arm": arm, "size": size, "sample": "all", "dataset": j, **metrics}
                )
            runtime[f"{arm} reproduction {size}"] = time.time() - size_started

    datasets = pd.DataFrame(per_dataset)
    keys = ["arm", "size", "sample", "dataset"]
    metrics = [c for c in datasets.columns if c not in keys]
    for (arm, size, sample), group in datasets.groupby(
        ["arm", "size", "sample"], sort=False
    ):
        for metric in metrics:
            records = group[metric].dropna().tolist()
            if records:
                rows.append(
                    summary_row(
                        metric,
                        records,
                        False,
                        withhold=withhold,
                        comparison=arm,
                        size=size,
                        sample=sample,
                    )
                )
    summary = pd.DataFrame(rows)
    per_metric = {}
    for metric in metrics:
        if metric.startswith(SUMMARY_ONLY):
            continue
        counts_real = metric.endswith("_reproduced")
        per_metric[metric] = [
            m if pd.isna(m) else published(m, counts_real, withhold)
            for m in datasets[metric]
        ]
    datasets = pd.concat([datasets[keys], pd.DataFrame(per_metric)], axis=1)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out_dir / "fidelity_summary.csv", index=False)
    datasets.to_csv(args.out_dir / "fidelity_datasets.csv", index=False)
    runtime["total"] = time.time() - started
    record = {
        "data_dir": str(args.data_dir.resolve()),
        "data_build_sha1": build_sha1(args.data_dir),
        "gens_dir": str(args.gens_dir.resolve()),
        "files_sha1": files,
        "seed": args.seed,
        "size": args.size,
        "datasets": args.datasets,
        "reproduction_sizes": args.reproduction_sizes,
        "n_permutations": args.n_permutations,
        "p_threshold": fd.P_THRESHOLD,
        "min_patients": MIN_PATIENTS,
        "withhold": withhold,
        "n_train": n_train,
        "n_test": n_test,
        "onsets_compared": list(ref.onsets),
        "runtime_seconds": {k: round(v, 1) for k, v in runtime.items()},
        **code,
    }
    (args.out_dir / "provenance.json").write_text(json.dumps(record, indent=2) + "\n")

    def cell(comparison, sample, metric, size=None):
        match = summary[
            (summary["comparison"] == comparison)
            & (summary["metric"] == metric)
            & (summary["sample"] == sample)
        ]
        if size is not None:
            match = match[match["size"] == size]
        return str(match["display"].iloc[0]) if len(match) else ""

    columns = {
        REAL_TRAIN: (REAL_TRAIN, n_train),
        f"{REAL_TEST} vs train": (REAL_TEST, n_test),
    }
    for arm in args.arms:
        columns[f"{arm} ({n_train})"] = (arm, n_train)
        columns[f"{arm} ({n_test})"] = (arm, n_test)
    headline = pd.DataFrame(
        {name: [cell(c, s, m) for m in HEADLINE] for name, (c, s) in columns.items()},
        index=pd.Index(HEADLINE, name="metric"),
    )
    print(markdown(headline))
    reproduced_rows = [f"F4/{level}_reproduced" for level in fd.RARE_LEVELS]
    table = pd.DataFrame(
        {
            f"{arm} {size}": [cell(arm, "all", m, size) for m in reproduced_rows]
            for arm in args.arms
            for size in args.reproduction_sizes
        },
        index=pd.Index(reproduced_rows, name="metric"),
    )
    table[REAL_TEST] = [cell(REAL_TEST, n_test, m) for m in reproduced_rows]
    print("\n" + markdown(table))
    print(f"\nruntime (s): {record['runtime_seconds']}")
    print(f"Wrote {args.out_dir}")


if __name__ == "__main__":
    main()
