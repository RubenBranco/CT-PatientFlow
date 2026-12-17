"""The values of the paper's hand-typed tables, from the aggregate outputs.

Reads aggregate outputs only, never a patient-level file, under ``--final-dir`` (the
results root of ``scripts/``):

- ``adherence/detail/final_g<gamma>`` (gamma 1, 2, 3, 4 and 6), and the baselines'
  ``timediff/adherence/tables_s42`` and ``healthgym/adherence/tables_s42_stage1``:
  ``timing.csv``, ``prompts.csv`` and ``config.json`` of the exhaustive grid
  (``run_adherence.py --runs``);
- ``fidelity/fidelity_summary.csv`` (``evaluate_fidelity.py``),
  ``privacy/{p2_attack,p2_dcr,p2_matches,p3_summary,f6_prdc}.csv``
  (``evaluate_privacy.py``) and ``detection/detection_summary.csv``
  (``detection_score.py``) of the paper's arms and, under ``timediff/`` and
  ``healthgym/``, of the baselines, whose rare sequences at 1K, 10K and 100K are in
  ``fidelity_reproduction/``;
- ``contrasts_<metric>.csv`` and ``groups_auroc.csv`` (``compare_prognosis.py``) in
  ``stats``, ``augment/stats/baselines``, ``timediff/stats``, ``healthgym/stats`` and
  ``guidance1/stats``;
- Health Gym's training losses ``healthgym/models/losses_s42.csv``
  (``train_healthgym.py``), the grid tables of its checks
  ``healthgym/adherence/sanity_tables_<v>`` and ``sanity_permuted_tables_<v>``
  (``run_adherence.py --runs``) and their collapse reports
  ``healthgym/checks/gens_<v>/healthgym_conditioned/generation_1000.json``
  (``generate_datasets_healthgym.py``), for ``<v>`` = ``s42`` and ``s42_stage1``;
- the ``run.json`` of each prognosis run in ``runs`` and ``runs_real_epochs``
  (``run_prognosis.py``), with ``stats_epochs`` (``compare_prognosis.py``);
- the saved networks of the conditioned model in ``models`` (for their parameter
  counts only) and the baselines' ``config_*.json``.

Writes to ``--out-dir`` one CSV per table, each value a string as the paper prints
it (its decimals; percent where the table gives percent):

- ``table1_adherence.csv`` (``tab:gamma``): a row per guidance scale (the three
  models pooled, with the lowest and highest model's on-time rate) and per baseline;
- ``table3_fidelity.csv`` (``tab:fidelity``): a row per measure and sample size, a
  column per arm and the held-out patients (``--``: no value at that size);
- ``table4_privacy.csv`` (``tab:privacy``): a row per arm and release size, and the
  reference row. A rare-sequence share that the stored summary does not publish (a
  bound, or withheld) is written as stored;
- ``baseline_contrasts.csv`` (``tab:s-baseline-contrasts``): a row per comparison,
  its significant cells as ``C<task>: <sizes>``;
- ``contrast_counts.csv``: the counts of AUROC (and other metrics') contrasts that the
  text states: ``key`` names what is counted, ``count`` of ``cells``, with the range
  of Δ over the counted cells and the cells themselves (``where``);
- ``healthgym_divergence.csv``: the numbers of the supplement's paragraph on Health
  Gym's divergence in its second stage (``key``, ``value``);
- ``text_values.csv``: other numbers of the text (passes per labeled snapshot, the
  budget check, the most exact copies in one release) and the parameter counts of
  ``tab:s-baseline-settings`` (``key``, ``value``).

A difference is significant when its two-sided Holm-adjusted p-value is below 0.05,
and a label is the ``label`` column of a contrast with real data
(``compare_prognosis.py``). Δ is the first arm minus the second.

Example::

    python evaluation_notebooks/paper_values.py --final-dir results \\
        --out-dir results/paper_values
"""

import argparse
import json
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
for path in (SCRIPT_DIR.parent, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import compare_prognosis as cp  # noqa: E402
import summarize_prognosis as sp  # noqa: E402

from ct_patientflow.adherence import EVENTS  # noqa: E402
from ct_patientflow.disclosure import MIN_PATIENTS  # noqa: E402
from ct_patientflow.paths import RESULTS_DIR  # noqa: E402

POOLED = "pooled"  # run of the grid rows pooled over the model seeds
MODEL_SEEDS = 3  # conditioned models whose grid runs are pooled
SIZES_NAME = "_".join(str(size) for size in sp.SIZES)  # stats folder of 8 sizes

# --- Table 1 ----------------------------------------------------------------------
# Row: (tables folder, run). A guidance scale pools the three models; a baseline is one
# model without guidance.
ADHERENCE_ROWS = {
    **{str(g): (f"adherence/detail/final_g{g}", POOLED) for g in (1, 2, 3, 4, 6)},
    "TimeDiff": ("timediff/adherence/tables_s42", "grid_s42"),
    "Health Gym": ("healthgym/adherence/tables_s42_stage1", "grid_s42_stage1"),
}

# --- Tables 3 and 4 ---------------------------------------------------------------
# Column: (folder of the arm's fidelity, privacy and detection outputs, arm there).
ARMS = {
    "conditioned_stratified": ("", "conditioned_stratified"),
    "conditioned_random": ("", "conditioned_random"),
    "unconditioned": ("", "unconditioned"),
    "timediff": ("timediff", "timediff_conditioned"),
    "healthgym": ("healthgym", "healthgym_conditioned"),
}
ARM_NAMES = {
    "conditioned_stratified": "Conditioned (stratified)",
    "conditioned_random": "Conditioned (random)",
    "unconditioned": "Unconditioned",
    "timediff": "TimeDiff",
    "healthgym": "Health Gym",
}
REAL = "real_test"  # the held-out patients
FIDELITY_SIZE = 10000  # the datasets that the fidelity samples and detection use
# (measure, sample, source, key): the mean of metric `key` in fidelity_summary.csv,
# column `key` of f6_prdc.csv (full distance), or column `key` of
# detection_summary.csv (size-matched at 150 patients, full size at 1,370).
FIDELITY_ROWS = [
    ("Temporal correlation distance", 150, "fidelity", "F2/temporal_pcd"),
    ("Lag-1 dependence gap", 150, "fidelity", "F2/lag1_gap"),
    ("Onset-site subscore gap", 150, "fidelity", "F2/subscore_gap"),
    ("Implausible recovery (patients)", 150, "fidelity", "F3/R2_recovery"),
    ("Co-missingness distance", 150, "fidelity", "F2/comissing_pcd"),
    ("Event occurrence gap", 150, "fidelity", "F4/occurrence_gap"),
    ("Event co-occurrence gap", 150, "fidelity", "F4/cooccurrence_gap"),
    ("Event order gap", 150, "fidelity", "F4/order_gap"),
    ("Inter-visit interval KS", 150, "fidelity", "F2/intervals_ks"),
    ("Detection AUROC", 150, "detection", "matched_auroc_mean"),
    ("Numeric statics failing KS", 1370, "fidelity", "F1/ks_failing_share"),
    ("Categorical statics failing chi-square", 1370, "fidelity", "F1/g_failing_share"),
    ("Co-missingness distance", 1370, "fidelity", "F2/comissing_pcd"),
    ("Recall", 1370, "prdc", "recall"),
    ("Coverage", 1370, "prdc", "coverage"),
    ("Detection AUROC", 1370, "detection", "full_auroc_mean"),
]
REAL_SAMPLE = 150  # the held-out patients are a reference at this size only
NOT_COMPUTED = "--"
PRIVACY_SIZES = (1000, 10000, 100000)
# The run holding an arm's rare sequences at every privacy size: the paper's arms'
# fidelity run, and for a baseline a run of its own (its fidelity run has 10K only).
REPRODUCTION_DIR = {
    "": "fidelity",
    "timediff": "fidelity_reproduction",
    "healthgym": "fidelity_reproduction",
}
RARE_TIMED = "F4/timed_reproduced"
PRIVACY_COLUMNS = (
    "membership_auroc",
    "closer_to_training",
    "near_exact_matches",
    "attribute_leakage",
    "rare_timed_sequences",
)
# The reference row: the values expected without disclosure (membership AUROC and the
# share closer to training at chance, the 1st percentile that defines a near-exact
# match, no leakage); its rare sequences are those of the held-out patients.
REFERENCE = {
    "membership_auroc": 0.5,
    "closer_to_training": 0.5,
    "near_exact_matches": 0.01,
    "attribute_leakage": 0.0,
}

# --- Prognosis contrasts ----------------------------------------------------------
STATS = {
    "paper": "stats",
    "augment": "augment/stats/baselines",
    "timediff": f"timediff/stats/{SIZES_NAME}/paired",
    "timediff_uncond": "timediff/stats/vs_unconditioned",
    "timediff_full": f"timediff/stats/{SIZES_NAME}/full",
    "healthgym": f"healthgym/stats/{SIZES_NAME}/paired",
    "healthgym_uncond": "healthgym/stats/vs_unconditioned",
    "healthgym_full": f"healthgym/stats/{SIZES_NAME}/full",
    "guidance1": f"guidance1/stats/{SIZES_NAME}",
}
OUR_ARMS = ("conditioned_stratified", "conditioned_random", "unconditioned")
CONDITIONED = OUR_ARMS[:2]
RANDOM, UNCONDITIONED = OUR_ARMS[1:]
TIMEDIFF, HEALTHGYM = "timediff_conditioned", "healthgym_conditioned"
G1 = "conditioned_random_g1"  # random prompts without guidance (gamma 1)
FULL = "conditioned_random_full"  # the conditioned model trained on full trajectories
COPIES = ("bootstrap", "jitter")  # augmentation arms that copy real patients
LABELS = ("superior", "non-inferior", "inconclusive", "inferior")
# The rows of tab:s-baseline-contrasts: (row, stats, arm_a, arm_b, sign). The row's Δ
# is `sign` times the stored arm_a minus arm_b, so that its first arm comes first.
BASELINE_CONTRASTS = [
    ("TimeDiff - random prompts", "timediff", TIMEDIFF, RANDOM, 1),
    ("TimeDiff - unconditioned", "timediff_uncond", TIMEDIFF, UNCONDITIONED, 1),
    ("Health Gym - random prompts", "healthgym", HEALTHGYM, RANDOM, 1),
    ("Health Gym - unconditioned", "healthgym_uncond", HEALTHGYM, UNCONDITIONED, 1),
    ("Health Gym - TimeDiff", "healthgym", HEALTHGYM, TIMEDIFF, 1),
    ("Random, gamma 1 - random prompts", "guidance1", G1, RANDOM, 1),
    ("Random, gamma 1 - unconditioned", "guidance1", G1, UNCONDITIONED, 1),
    ("TimeDiff - no guidance", "guidance1", G1, TIMEDIFF, -1),
    ("TimeDiff - full trajectories", "timediff_full", TIMEDIFF, FULL, 1),
    ("Health Gym - full trajectories", "healthgym_full", HEALTHGYM, FULL, 1),
]
# Where the AUROC means of the five synthetic arms are (groups_auroc.csv).
MEANS = {
    **{arm: "paper" for arm in OUR_ARMS},
    TIMEDIFF: "timediff",
    HEALTHGYM: "healthgym",
}

# --- Health Gym's divergence ------------------------------------------------------
HG_LOSSES = "healthgym/models/losses_s42.csv"  # both training stages of model s42
GP_BLOCK = 1000  # generator updates per block of the gradient penalty's median
GP_LOW = 2.0
# Generator: its version. The checks of each: the first grid prompts with its own
# request and with another prompt's (sanity_tables_<v>, sanity_permuted_tables_<v>),
# and the collapse report of 1,000 generated patients (checks/gens_<v>).
HG_GENERATORS = {"final": "s42", "stage1": "s42_stage1"}
HG_REPORT = "healthgym_conditioned/generation_1000.json"
HG_STAGE1_CONFIG = "healthgym/models/config_s42_stage1.json"  # the model of the paper

# --- Other numbers of the text ----------------------------------------------------
RUNS = "runs"  # the paper's prognosis runs (run.json per run)
RUNS_EPOCHS = "runs_real_epochs"  # the real arm trained 1,024 epochs instead
STATS_EPOCHS = "stats_epochs"  # their contrasts with the paper's synthetic arms
RUN_KEYS = ("arm", "task", "size", "epochs", "max_steps", "batch_size", "train_n")
PASSES_SIZES = (1000, 100000)  # synthetic sizes whose passes the text gives
EXACT_MAX = "exact_max"  # p2_matches.csv: most exact copies in one release
G1_PRIVACY = "guidance1"  # folder of the gamma-1 arm's privacy outputs
# Networks of CT-PatientFlow's conditioned model of the paper (models/<name>.pt).
VAE_FILES = ("vae_final",)
FLOW_FILES = tuple(
    f"{net}_null_p0.1_s42"
    for net in ("net_static", "net_temporal", "events_embeddings")
)


# --- Reading and formatting -------------------------------------------------------
def read(path: Path) -> pd.DataFrame:
    """A CSV with every column as text, empty cells as ""."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def one(frame: pd.DataFrame, **match) -> pd.Series:
    """The one row of `frame` whose columns equal `match` (compared as text)."""
    mask = pd.Series(True, index=frame.index)
    for column, value in match.items():
        mask &= frame[column] == str(value)
    if mask.sum() != 1:
        raise ValueError(f"{match}: {mask.sum()} rows, expected 1")
    return frame[mask].iloc[0]


def rounded(value, decimals: int = 3, scale: int = 1) -> Decimal:
    """`value` times `scale`, rounded half up at `decimals` from its shortest decimal
    form, as the paper rounds (a share of 0.9455 is 94.6 percent, where binary
    formatting of 94.55 gives 94.5)."""
    exact = Decimal(repr(float(value))) * scale
    return exact.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)


def fixed(value, decimals: int = 3) -> str:
    return f"{rounded(value, decimals):f}"


def shown(text: str) -> str:
    """A stored value to 3 decimals, or as stored when it is not a number: a bound
    (``< 0.005``) or withheld, where the stored output applies the small-count rule
    of ``ct_patientflow.disclosure``."""
    try:
        return fixed(text)
    except ValueError:
        return text


def percent(share) -> str:
    """A share as a percent with one decimal."""
    return f"{rounded(share, 1, scale=100):f}"


def signed(value) -> str:
    return f"{rounded(value):+f}"


def size_label(size: int) -> str:
    return f"{size // 1000}K"


# --- Table 1: adherence on the grid -----------------------------------------------
def adherence_row(final_dir: Path, folder: str, run: str) -> Dict[str, str]:
    """The grid's on-time and occurrence rates of `run` in the tables of `folder`,
    and for the pooled run the lowest and highest model's on-time rate."""
    timing = read(final_dir / folder / "timing.csv")
    timing = timing[timing["prompt_set"] == "grid"]
    prompts = read(final_dir / folder / "prompts.csv")
    prompts = prompts[prompts["prompt_set"] == "grid"]
    overall = one(timing, run=run, by="all")
    row = {
        "on_time": percent(overall["on_time_requested"]),
        "on_time_low": "",
        "on_time_high": "",
        "all_on_time": percent(one(prompts, run=run, by="all")["all_on_time"]),
        "occurred": percent(overall["occurrence"]),
    }
    for event in EVENTS:
        on_time = one(timing, run=run, by="event", event=event)["on_time_requested"]
        row[event] = percent(on_time)
    if run == POOLED:
        models = timing[(timing["by"] == "all") & (timing["run"] != POOLED)]
        if len(models) != MODEL_SEEDS:
            raise ValueError(f"{folder}: {len(models)} model runs, not {MODEL_SEEDS}")
        shares = models["on_time_requested"].astype(float)
        row["on_time_low"] = percent(shares.min())
        row["on_time_high"] = percent(shares.max())
    return row


def check_gamma(final_dir: Path, folder: str, gamma: float) -> None:
    """Every run of the tables in `folder` was generated at guidance `gamma`."""
    config = json.loads((final_dir / folder / "config.json").read_text())
    gammas = {float(run["gamma"]) for run in config["runs"]}
    if gammas != {gamma}:
        raise ValueError(f"{folder}: runs at gamma {sorted(gammas)}, not {gamma}")


def table1(final_dir: Path) -> pd.DataFrame:
    rows = []
    for name, (folder, run) in ADHERENCE_ROWS.items():
        if run == POOLED:
            check_gamma(final_dir, folder, float(name))
        rows.append({"row": name, **adherence_row(final_dir, folder, run)})
    return pd.DataFrame(rows)


# --- Table 3: fidelity and diversity ----------------------------------------------
def fidelity_value(final_dir: Path, folder: str, arm: str, sample: int, source, key):
    """`arm`'s value of `key` in `source` at `sample` patients (`REAL`: the held-out
    patients), to 3 decimals."""
    base = final_dir / folder
    if source == "fidelity":
        frame = read(base / "fidelity" / "fidelity_summary.csv")
        size = "" if arm == REAL else FIDELITY_SIZE
        row = one(frame, comparison=arm, size=size, sample=sample, metric=key)
        return fixed(row["mean"])
    if source == "prdc":
        frame = read(base / "privacy" / "f6_prdc.csv")
        row = one(frame, arm=arm, size=FIDELITY_SIZE, sample=sample, distance="full")
        return fixed(row[key])
    frame = read(base / "detection" / "detection_summary.csv")
    return fixed(one(frame, arm="real" if arm == REAL else arm)[key])


def table3(final_dir: Path) -> pd.DataFrame:
    rows = []
    for measure, sample, source, key in FIDELITY_ROWS:
        row = {"sample": sample, "measure": measure}
        for column, (folder, arm) in ARMS.items():
            row[column] = fidelity_value(final_dir, folder, arm, sample, source, key)
        row[REAL] = (
            fidelity_value(final_dir, "", REAL, sample, source, key)
            if sample == REAL_SAMPLE
            else NOT_COMPUTED
        )
        rows.append(row)
    return pd.DataFrame(rows)


# --- Table 4: privacy -------------------------------------------------------------
def rare_timed(summary: pd.DataFrame, arm: str, size) -> str:
    """The share of rare timed sequences that `arm` reproduces at `size`, or, when the
    summary does not publish its value, its published form (a bound, or withheld)."""
    row = one(summary, comparison=arm, size=size, sample="all", metric=RARE_TIMED)
    return row["mean"] or row["display"]


def table4(final_dir: Path) -> pd.DataFrame:
    rows = []
    for column, (folder, arm) in ARMS.items():
        privacy = final_dir / folder / "privacy"
        attack = read(privacy / "p2_attack.csv")
        dcr = read(privacy / "p2_dcr.csv")
        matches = read(privacy / "p2_matches.csv")
        leakage = read(privacy / "p3_summary.csv")
        rare = read(
            final_dir / folder / REPRODUCTION_DIR[folder] / "fidelity_summary.csv"
        )
        for size in PRIVACY_SIZES:
            values = [
                one(attack, arm=arm, size=size, component="total")["auroc"],
                one(dcr, arm=arm, size=size, component="total")["closer_to_train"],
                one(matches, arm=arm, size=size)["near_exact_rate"],
                one(leakage, arm=arm, size=size)["median_leakage"],
                rare_timed(rare, arm, size),
            ]
            row = {"arm": ARM_NAMES[column], "size": size_label(size)}
            rows.append({**row, **dict(zip(PRIVACY_COLUMNS, map(shown, values)))})
    fidelity = read(final_dir / "fidelity" / "fidelity_summary.csv")
    real = one(fidelity, comparison=REAL, sample=REAL_SAMPLE, metric=RARE_TIMED)["mean"]
    reference = {name: fixed(value) for name, value in REFERENCE.items()}
    rows.append({"arm": "Reference", "size": "", **reference})
    rows[-1]["rare_timed_sequences"] = fixed(real)
    return pd.DataFrame(rows)


# --- Prognosis contrasts ----------------------------------------------------------
def contrasts(
    final_dir: Path,
    stats: str,
    arm_a: Optional[str] = None,
    arm_b: Optional[str] = None,
    sign: int = 1,
    metric: str = "auroc",
) -> pd.DataFrame:
    """The cells of the comparison `arm_a` vs `arm_b` in `STATS[stats]` (every
    comparison there when both are None), sorted by task and size, with Δ and its
    interval times `sign`, ``significant`` (two-sided, adjusted) and ``label``."""
    frame = pd.read_csv(final_dir / STATS[stats] / f"contrasts_{metric}.csv")
    if arm_a is not None:
        frame = frame[(frame["arm_a"] == arm_a) & (frame["arm_b"] == arm_b)]
        if frame.empty:
            raise ValueError(f"{STATS[stats]}: no {metric} contrast {arm_a} vs {arm_b}")
    cells = frame.copy()
    if cells[["arm_a", "arm_b", "task", "size"]].duplicated().any():
        raise ValueError(f"{STATS[stats]}: a {metric} cell appears twice")
    cells["size"] = cells["size"].astype(int)
    low, high = sign * cells["ci_low"], sign * cells["ci_high"]
    cells["delta"] = sign * cells["delta"]
    cells["ci_low"] = low if sign > 0 else high
    cells["ci_high"] = high if sign > 0 else low
    cells["significant"] = cells["p_two_sided_adj"] < cp.TWO_SIDED_LEVEL
    cells["label"] = cells["label"].fillna("")
    return cells.sort_values(["task", "size"], kind="stable").reset_index(drop=True)


def cell_list(cells: pd.DataFrame) -> str:
    """The cells as ``C<task>: <sizes>``, task by task (cells repeated in several
    comparisons are listed once)."""
    return "; ".join(
        f"C{task}: " + ", ".join(size_label(s) for s in sorted(set(group["size"])))
        for task, group in cells.groupby("task")
    )


def delta_range(cells: pd.DataFrame) -> tuple:
    if cells.empty or "delta" not in cells:
        return "", ""
    return signed(cells["delta"].min()), signed(cells["delta"].max())


def baseline_contrasts(final_dir: Path) -> pd.DataFrame:
    rows = []
    for name, stats, arm_a, arm_b, sign in BASELINE_CONTRASTS:
        cells = contrasts(final_dir, stats, arm_a, arm_b, sign)
        significant = cells[cells["significant"]]
        low, high = delta_range(cells)
        rows.append(
            {
                "comparison": name,
                "cells": len(cells),
                "first_arm_higher": int((cells["delta"] > 0).sum()),
                "significant_higher": int((significant["delta"] > 0).sum()),
                "significant_lower": int((significant["delta"] < 0).sum()),
                "delta_min": low,
                "delta_max": high,
                "significant_cells": cell_list(significant),
            }
        )
    return pd.DataFrame(rows)


def auroc_means(final_dir: Path) -> pd.DataFrame:
    """Mean AUROC of each synthetic arm of `MEANS` (a column each), by task and size,
    with the arm of the highest and of the lowest mean."""
    means = {}
    for arm, stats in MEANS.items():
        groups = pd.read_csv(final_dir / STATS[stats] / "groups_auroc.csv")
        groups = groups[groups["arm"] == arm].astype({"size": int})
        means[arm] = groups.set_index(["task", "size"])["mean"]
    table = pd.DataFrame(means)
    if table.isna().any().any() or len(table) != len(sp.TASKS) * len(sp.SIZES):
        raise ValueError("the five arms do not all have a mean at every task and size")
    arms = list(MEANS)
    table["highest"] = table[arms].idxmax(axis=1)
    table["lowest"] = table[arms].idxmin(axis=1)
    return table.reset_index()


def contrast_counts(final_dir: Path) -> pd.DataFrame:
    """The counts of contrasts that the text states: the main text's prognosis and
    baseline sections, then the supplement's (labels with real data, secondary
    metrics of the baselines, Holm's adjustment)."""
    rows: List[dict] = []

    def cells(*args, **kwargs) -> pd.DataFrame:
        return contrasts(final_dir, *args, **kwargs)

    def add(key: str, frame: pd.DataFrame, selected) -> None:
        chosen = frame[selected]
        low, high = delta_range(chosen)
        rows.append(
            {
                "key": key,
                "count": len(chosen),
                "cells": len(frame),
                "delta_min": low,
                "delta_max": high,
                "where": cell_list(chosen),
            }
        )

    def significant(frame: pd.DataFrame, direction: int = 0) -> pd.Series:
        """Significant cells, with Δ of the sign of `direction` unless it is 0."""
        return frame["significant"] & (
            (frame["delta"] * direction > 0) | (direction == 0)
        )

    # Prognostic performance: secondary metrics, calibration, augmentation.
    for metric in ("auprc", "balanced_accuracy"):
        frame = cells("paper", metric=metric)
        add(f"paper arms and real, {metric}: significant", frame, significant(frame))
    frame = pd.concat([cells("paper", arm, "real", metric="brier") for arm in OUR_ARMS])
    add("paper arms vs real, brier: significant, higher", frame, significant(frame, 1))
    frame = cells("paper", UNCONDITIONED, "real", metric="brier")
    add(
        "unconditioned vs real, brier: significant, lower",
        frame,
        significant(frame, -1),
    )
    frame = pd.concat(
        [cells("paper", arm, "real", metric="citl") for arm in CONDITIONED]
    )
    add("conditioned arms vs real, citl: significant", frame, significant(frame))
    frame = pd.concat(
        [cells("augment", arm, copy) for arm in OUR_ARMS for copy in COPIES]
    )
    add("paper arms vs copies: higher mean", frame, frame["delta"] > 0)
    add("paper arms vs copies: significant", frame, significant(frame))
    add("paper arms vs copies: significant, higher", frame, significant(frame, 1))

    # Baselines: the five synthetic arms' means, and the contrasts.
    means = auroc_means(final_dir)
    frame = means[means["size"] >= 25000]
    add("five arms, from 25K: timediff highest", frame, frame["highest"] == TIMEDIFF)
    frame = means[means["size"] <= 10000]
    add(
        "five arms, up to 10K: a paper arm highest",
        frame,
        frame["highest"].isin(OUR_ARMS),
    )
    add("five arms: healthgym lowest", means, means["lowest"] == HEALTHGYM)
    frame = cells("timediff", TIMEDIFF, RANDOM)
    add(
        "timediff vs conditioned_random: significant, higher",
        frame,
        significant(frame, 1),
    )
    frame = cells("timediff_uncond", TIMEDIFF, UNCONDITIONED)
    add("timediff vs unconditioned: significant, higher", frame, significant(frame, 1))
    frame = cells("guidance1", G1, RANDOM)
    add("gamma 1 vs conditioned_random: significant", frame, significant(frame))
    frame = frame[(frame["task"] == 4) & (frame["size"] >= 5000)]
    add(
        "gamma 1 vs conditioned_random, C4 from 5K: higher mean",
        frame,
        frame["delta"] > 0,
    )
    frame = cells("guidance1", G1, TIMEDIFF, sign=-1)
    add("timediff vs gamma 1: significant", frame, significant(frame))
    add("timediff vs gamma 1: higher mean", frame, frame["delta"] > 0)
    add(
        "timediff vs gamma 1: interval excludes 0",
        frame,
        (frame["ci_low"] > 0) | (frame["ci_high"] < 0),
    )
    frame = frame[frame["size"] >= 25000]
    add("timediff vs gamma 1, from 25K: higher mean", frame, frame["delta"] > 0)

    # Labels of the baselines and of gamma 1 against real data.
    frame = cells("timediff", TIMEDIFF, "real")
    for label in ("superior", "non-inferior"):
        add(f"timediff vs real: {label}", frame, frame["label"] == label)
    add("timediff vs real: borderline label", frame, frame["borderline"])
    frame = cells("healthgym", HEALTHGYM, "real")
    add("healthgym vs real: lower mean", frame, frame["delta"] < 0)
    for label in ("inferior", "inconclusive"):
        add(f"healthgym vs real: {label}", frame, frame["label"] == label)
    below = (frame["label"] == "inconclusive") & (frame["ci_high"] < 0)
    add("healthgym vs real: inconclusive, interval below 0", frame, below)
    add("healthgym vs real: borderline label", frame, frame["borderline"])
    frame = cells("guidance1", G1, "real")
    for label in LABELS:
        add(f"gamma 1 vs real: {label}", frame, frame["label"] == label)

    # Secondary metrics of the baselines.
    for metric in ("auprc", "brier", "citl", "balanced_accuracy"):
        frame = cells("timediff", TIMEDIFF, "real", metric=metric)
        add(f"timediff vs real, {metric}: significant", frame, significant(frame))
    frame = cells("timediff", TIMEDIFF, RANDOM, metric="brier")
    add(
        "timediff vs conditioned_random, brier: significant, lower",
        frame,
        significant(frame, -1),
    )
    frame = cells("timediff", TIMEDIFF, RANDOM, metric="balanced_accuracy")
    key = "timediff vs conditioned_random, balanced_accuracy"
    add(f"{key}: lower mean", frame, frame["delta"] < 0)
    add(f"{key}: significant, higher", frame, significant(frame, 1))
    add(f"{key}: significant, lower", frame, significant(frame, -1))
    for metric in ("brier", "auprc", "balanced_accuracy", "citl"):
        frame = cells("healthgym", HEALTHGYM, "real", metric=metric)
        add(f"healthgym vs real, {metric}: significant", frame, significant(frame))
    frame = cells("healthgym", HEALTHGYM, "real", metric="brier")
    add(
        "healthgym vs real, brier: significant, borderline",
        frame,
        significant(frame) & frame["borderline"],
    )

    # Holm's adjustment: labels and differences with and without it.
    for arm in OUR_ARMS:
        frame = cells("paper", arm, "real")
        add(f"{arm} vs real: superior", frame, frame["label"] == "superior")
        unadjusted = frame["p_superior"] < cp.ONE_SIDED_LEVEL
        add(f"{arm} vs real: superior, unadjusted", frame, unadjusted)
    frame = cells("paper")
    frame = frame[frame["arm_b"] != "real"]
    add("paper arm pairs: significant", frame, significant(frame))
    unadjusted = frame["p_two_sided"] < cp.TWO_SIDED_LEVEL
    add("paper arm pairs: significant, unadjusted", frame, unadjusted)
    return pd.DataFrame(rows)


# --- Health Gym's divergence ------------------------------------------------------
def healthgym_divergence(final_dir: Path) -> pd.DataFrame:
    """The numbers of Health Gym's divergence in its second training stage: the
    critic's median gradient penalty per block of `GP_BLOCK` generator updates (the
    blocks before the highest one, how many of them are below `GP_LOW`, the last
    update before the highest block, and its median); then, for the final and the
    first-stage generator, the on-time rate on the check's grid prompts, scored
    against each prompt's own request and against another prompt's, and the percent
    of 1,000 generated patients whose categorical values repeat another's; last, the
    first-stage model's generator and critic updates."""
    losses = pd.read_csv(final_dir / HG_LOSSES, usecols=["stage", "step", "GP"])
    second = losses[losses["stage"] == losses["stage"].max()]
    medians = second.groupby((second["step"] - 1) // GP_BLOCK)["GP"].median()
    peak = medians.idxmax()
    before = medians[medians.index < peak]
    values = {
        "gp_blocks_before_peak": len(before),
        "gp_blocks_before_peak_below_2": int((before < GP_LOW).sum()),
        "gp_last_update_before_peak": peak * GP_BLOCK,
        "gp_peak_median": fixed(medians[peak], 0),
    }
    prompts, patients = set(), set()
    adherence = final_dir / "healthgym" / "adherence"
    for request in ("own", "other"):
        folder = "sanity_tables" if request == "own" else "sanity_permuted_tables"
        for name, version in HG_GENERATORS.items():
            tables = adherence / f"{folder}_{version}"
            timing = one(read(tables / "timing.csv"), prompt_set="grid", by="all")
            key = f"on_time_{request}_request_{name}"
            values[key] = percent(timing["on_time_requested"])
            prompts.add(one(read(tables / "prompts.csv"), by="all")["prompts"])
    for name, version in HG_GENERATORS.items():
        path = final_dir / "healthgym" / "checks" / f"gens_{version}" / HG_REPORT
        (dataset,) = json.loads(path.read_text())["collapse"]["datasets"]
        patients.add(dataset["patients"])
        share = dataset["categorical_duplicate_share"]
        values[f"categorical_duplicates_{name}"] = percent(share)
    if len(prompts) != 1 or len(patients) != 1:
        raise ValueError(f"the checks differ: prompts {prompts}, patients {patients}")
    values["grid_prompts"] = prompts.pop()
    values["generated_patients"] = patients.pop()
    config = json.loads((final_dir / HG_STAGE1_CONFIG).read_text())
    critic_per_generator = config["hyperparameters"]["Hyper003_G_iter"]
    values["stage1_generator_updates"] = config["steps_done"]
    values["stage1_critic_updates"] = config["steps_done"] * critic_per_generator
    return pd.DataFrame({"key": list(values), "value": list(map(str, values.values()))})


# --- Other numbers of the text ----------------------------------------------------
def run_records(final_dir: Path, folder: str, arms) -> pd.DataFrame:
    """`RUN_KEYS` of the run.json of every prognosis run of `arms` in `folder`."""
    rows = []
    for arm in arms:
        for path in sorted((final_dir / folder / arm).glob("task=*/*/*/*/run.json")):
            record = json.loads(path.read_text())
            rows.append({key: record[key] for key in RUN_KEYS})
    if not rows:
        raise ValueError(f"{folder}: no run of {list(arms)}")
    return pd.DataFrame(rows)


def passes(final_dir: Path) -> Dict[str, str]:
    """How many times a classifier sees each labeled training snapshot (steps times
    batch size over training snapshots): lowest and highest run of the real arm and
    of the paper's synthetic arms at each of `PASSES_SIZES`."""
    runs = run_records(final_dir, RUNS, ("real", *OUR_ARMS))
    runs["passes"] = runs["max_steps"] * runs["batch_size"] / runs["train_n"]
    groups = {"real": runs[runs["arm"] == "real"]}
    for size in PASSES_SIZES:
        groups[size_label(size)] = runs[runs["size"].astype(str) == str(size)]
    values = {}
    for name, group in groups.items():
        if group.empty:
            raise ValueError(f"no prognosis run for the passes at {name}")
        values[f"passes, {name}: lowest"] = fixed(group["passes"].min(), 0)
        values[f"passes, {name}: highest"] = fixed(group["passes"].max(), 0)
    return values


def budget_check(final_dir: Path) -> Dict[str, str]:
    """The real arm trained 1,024 epochs of its labeled snapshots against the step
    budget: its share of fewer steps, its AUROC gain, and the labels with real data
    of the paper's synthetic arms that change against it."""
    budget = run_records(final_dir, RUNS, ("real",)).groupby("task")["max_steps"]
    epochs = run_records(final_dir, RUNS_EPOCHS, ("real",))
    batches = -(-epochs["train_n"] // epochs["batch_size"])  # no batch is dropped
    steps = (epochs["epochs"] * batches).groupby(epochs["task"])
    if budget.nunique().max() != 1 or steps.nunique().max() != 1:
        raise ValueError("the runs of a task differ in their number of steps")
    fewer = 1 - steps.first() / budget.first()
    values = {
        "budget check, fewer steps (percent): lowest": fixed(100 * fewer.min(), 0),
        "budget check, fewer steps (percent): highest": fixed(100 * fewer.max(), 0),
    }
    means = {}
    for name, stats in (("budget", STATS["paper"]), ("epochs", STATS_EPOCHS)):
        groups = pd.read_csv(final_dir / stats / "groups_auroc.csv")
        means[name] = groups[groups["arm"] == "real"].set_index("task")["mean"]
    gain = means["epochs"] - means["budget"]
    values["budget check, real AUROC gain: lowest"] = fixed(gain.min())
    values["budget check, real AUROC gain: highest"] = fixed(gain.max())
    labels = {}
    for name, stats in (("budget", STATS["paper"]), ("epochs", STATS_EPOCHS)):
        frame = pd.read_csv(final_dir / stats / "contrasts_auroc.csv")
        frame = frame[frame["arm_b"] == "real"]
        labels[name] = frame.set_index(["arm_a", "task", "size"])["label"]
    both = pd.DataFrame(labels).dropna()
    for group, arms in (
        ("conditioned", CONDITIONED),
        ("unconditioned", (UNCONDITIONED,)),
    ):
        cells = both[both.index.get_level_values("arm_a").isin(arms)]
        changed = cells[cells["budget"] != cells["epochs"]]
        values[f"budget check, {group}: cells"] = str(len(cells))
        values[f"budget check, {group}: changed labels"] = str(len(changed))
        for (old, new), count in changed.value_counts(sort=False).items():
            values[f"budget check, {group}: {old} to {new}"] = str(count)
    values["budget check: inferior cells"] = str((both["epochs"] == "inferior").sum())
    return values


def most_exact_copies(final_dir: Path, folders) -> str:
    """The most exact copies in one release of the arms in `folders` (column
    `EXACT_MAX` of p2_matches.csv; "" when a file lacks it). When no release holds
    `MIN_PATIENTS` or more and some count is stored as a bound (``<5``), the bound."""
    numbers, bounds = [0.0], set()
    for folder in folders:
        matches = read(final_dir / folder / "privacy" / "p2_matches.csv")
        if EXACT_MAX not in matches:
            return ""
        for value in matches.loc[matches["size"] != "", EXACT_MAX]:
            try:
                numbers.append(float(value))
            except ValueError:
                bounds.add(value)
    if bounds and max(numbers) < MIN_PATIENTS:
        return "/".join(sorted(bounds))
    return fixed(max(numbers), 0)


def parameter_counts(final_dir: Path) -> Dict[str, str]:
    """Parameters of the paper's conditioned model (its VAEs and its flow matching
    networks, from the saved modules in models/) and of the baselines (from their
    training records), in millions with 2 decimals."""
    import torch

    def count(names) -> int:
        total = 0
        for name in names:
            path = final_dir / "models" / f"{name}.pt"
            module = torch.load(path, map_location="cpu", weights_only=False)
            total += sum(p.numel() for p in module.parameters())
        return total

    timediff = json.loads((final_dir / "timediff/models/config_s42.json").read_text())
    healthgym = json.loads((final_dir / HG_STAGE1_CONFIG).read_text())["parameters"]
    counts = {
        "CT-PatientFlow, VAEs": count(VAE_FILES),
        "CT-PatientFlow, flow matching networks": count(FLOW_FILES),
        "TimeDiff": timediff["parameters"],
        "Health Gym, generator": healthgym["G"],
        "Health Gym, critic": healthgym["D"],
    }
    counts["CT-PatientFlow"] = (
        counts["CT-PatientFlow, VAEs"]
        + counts["CT-PatientFlow, flow matching networks"]
    )
    counts["Health Gym"] = healthgym["G"] + healthgym["D"]
    return {f"parameters (M), {k}": fixed(v / 1e6, 2) for k, v in counts.items()}


def text_values(final_dir: Path) -> pd.DataFrame:
    """Other numbers of the supplement's text (passes per snapshot, the budget check,
    exact copies per release) and the parameter counts of the settings table."""
    values = {**passes(final_dir), **budget_check(final_dir)}
    arms = sorted({folder for folder, _ in ARMS.values()})
    values["exact copies, most in a release: table 4 arms"] = most_exact_copies(
        final_dir, arms
    )
    values["exact copies, most in a release: gamma 1"] = most_exact_copies(
        final_dir, (G1_PRIVACY,)
    )
    values.update(parameter_counts(final_dir))
    return pd.DataFrame({"key": list(values), "value": list(values.values())})


TABLES = {
    "table1_adherence": table1,
    "table3_fidelity": table3,
    "table4_privacy": table4,
    "baseline_contrasts": baseline_contrasts,
    "contrast_counts": contrast_counts,
    "healthgym_divergence": healthgym_divergence,
    "text_values": text_values,
}


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--final-dir",
        type=Path,
        default=RESULTS_DIR,
        help="results root holding the aggregate outputs (default: %(default)s)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=RESULTS_DIR / "paper_values",
        help="folder of the CSVs (default: %(default)s)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    tables = {name: build(args.final_dir) for name, build in TABLES.items()}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(args.out_dir / f"{name}.csv", index=False)
        print(f"wrote {args.out_dir / name}.csv ({len(table)} rows)")


if __name__ == "__main__":
    main()
