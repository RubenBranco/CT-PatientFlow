"""Figures and generated tables of the paper, from the aggregate results.

Reads aggregate CSVs only, never a patient-level file, under ``--final-dir`` (the root
of the results, ``$CT_PFLOW_RESULTS`` by default):

- ``adherence/detail/final_g4`` and ``adherence/detail/final_g1``: timing of the
  requested events on the exhaustive grid of prompts at γ = 4 and γ = 1, and
  ``adherence/real_prompts_g4``: prompts from the event sequences of training and
  held-out patients at γ = 4 (``run_adherence.py``; the rows pooled over the three
  model seeds are used, and each folder's ``config.json`` must hold the γ named);
- ``stats``: ``groups_<metric>.csv``, ``contrasts_<metric>.csv``,
  ``calibration_groups.csv``, ``reliability_curves.csv`` and ``provenance.json`` of
  the real arm and our three synthetic arms (``compare_prognosis.py``);
- ``guidance1/stats/<8 sizes>``, ``timediff/stats/<8 sizes>/paired`` and
  ``healthgym/stats/<8 sizes>/paired``: the same files for random prompts at γ = 1
  (arm ``conditioned_random_g1``: our conditioned model, random prompts, no
  guidance) and for the TimeDiff and Health Gym baselines (`EXTRA_STATS`), of which
  only each arm's own groups and its contrast with real are read;
- ``augment/stats/baselines`` and ``augment/stats/real_plus``: the same files for
  the augmentation arms and real plus synthetic training (``compare_prognosis.py``
  with ``--families``);
- ``runs/summary_original_thr0.5.csv`` and
  ``guidance1/runs/summary_original_thr0.5.csv`` (``summarize_prognosis.py``);
- ``data_summary/visit_counts.csv`` (``dataset_summary.py``).

Writes each item of `ITEMS`, or those named with ``--only``, to ``--out-dir``: figures
as PDF at their printed size, tables as complete LaTeX ``table`` environments to
``\\input`` (booktabs, ``makecell`` and ``amssymb``). The values each item shows go
to ``--data-dir`` as ``<item>.csv``, read back from that file before drawing, so the
CSV is exactly what the item shows. "Our arms" are the unconditioned arm and the
conditioned arms with random and stratified prompts, at γ = 4:

- ``fig_adherence_timing`` (adherence): share of the requested events by timing
  error (never, ≤ -3 ... ≥ +3 snapshots), over all requests and per event, for the
  grid at γ = 4 and the held-out patients' prompts; ``tab_timing``: the same for
  the four prompt sets above;
- ``fig_prognosis_auroc_baselines`` (``stats`` and the baselines' runs): mean and
  95% bootstrap interval of AUROC per task, arm and size for our arms and the two
  baselines, the real arm as a band, and the contrast with real marked
  (`figure_mark`); ``fig_prognosis_auprc``, ``fig_prognosis_balanced_accuracy`` and
  ``fig_prognosis_brier`` (``stats``): the same for our arms;
- ``tab_auroc_means_g1`` (``stats`` and every run of `EXTRA_STATS`): the AUROC mean
  and 95% interval of every arm, size and task;
- ``tab_contrasts_main_baselines`` (``stats`` and the baselines' runs): Δ AUROC
  against real of our arms and the baselines at 1K, 10K and 100K, with the label
  counts of each arm over its 40 cells;
- ``tab_contrasts_auroc_baselines_g1`` (``stats`` and every run of `EXTRA_STATS`):
  two tables of Δ AUROC against real per task and size with its 95% interval and
  marks, one of our arms and one of the γ = 1 arm and the baselines, whose cells
  also give the arm's mean, under a row of the real arm's means;
- ``tab_contrasts_auroc_arms`` (``stats``): Δ AUROC between pairs of our arms;
- ``tab_calibration`` (``stats``): ECE and calibration-in-the-large of the real arm
  and of our arms at 1K, 10K and 100K;
- ``fig_reliability`` (``stats``): reliability curves of the real arm and of our
  arms at 1K and 100K;
- ``tab_prevalence_g1`` (the two summaries): positive rate of the training sets of
  the real arm, our arms and the γ = 1 arm, per size and task;
- ``tab_augment`` (``augment/stats``): Δ AUROC against real of the augmentation
  arms and of real plus synthetic training, per arm, task and size, with each arm's
  Holm family;
- ``fig_visits`` (``data_summary``): final training patients by number of visits.

Counts of patients appear only in ``fig_visits``. Its bins are those of
``visit_counts.csv`` (each of at least ``MIN_PATIENTS`` patients there) up to the
first that is not a single number of visits; that bin and the rest pool into one
open bin (a sum of published counts). A withheld count is drawn as withheld,
never inferred, and so is a pooled bin that holds one.

Example::

    python evaluation_notebooks/paper_figures.py --only fig_visits tab_timing
"""

import argparse
import json
import math
import sys
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.ticker import (  # noqa: E402
    FixedLocator,
    MaxNLocator,
    MultipleLocator,
    NullFormatter,
)
from matplotlib.transforms import Affine2D, ScaledTranslation  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
for path in (SCRIPT_DIR.parent, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import compare_prognosis as cp  # noqa: E402
import summarize_prognosis as sp  # noqa: E402

from ct_patientflow.adherence import EVENTS, TIMING_BINS  # noqa: E402
from ct_patientflow.disclosure import MIN_PATIENTS, WITHHELD  # noqa: E402
from ct_patientflow.paths import RESULTS_DIR  # noqa: E402

STATS_DIR = "stats"  # the compare_prognosis run of the real arm and our arms
G1_ARM = "conditioned_random_g1"  # random prompts at γ = 1
BASELINE_ARMS = ("timediff_conditioned", "healthgym_conditioned")
OTHER_ARMS = (G1_ARM, *BASELINE_ARMS)  # the arms of `EXTRA_STATS`
# Their compare_prognosis runs, over the 8 sizes (Holm over the 40 cells of each
# family), each with its own copy of the real arm.
SIZES_NAME = "_".join(str(size) for size in sp.SIZES)
EXTRA_STATS = {
    G1_ARM: f"guidance1/stats/{SIZES_NAME}",
    "timediff_conditioned": f"timediff/stats/{SIZES_NAME}/paired",
    "healthgym_conditioned": f"healthgym/stats/{SIZES_NAME}/paired",
}
# Row, line and legend order: γ = 1 right after γ = 4, the baselines after our arms.
ARM_ORDER = (
    "real",
    "unconditioned",
    "conditioned_random",
    G1_ARM,
    "conditioned_stratified",
    *BASELINE_ARMS,
)
AUGMENT_STATS = ("augment/stats/baselines", "augment/stats/real_plus")
AUGMENT_ARMS = (  # of sp.FURTHER_ARMS, in table order
    "oversample",
    "bootstrap",
    "jitter",
    "real_plus_unconditioned",
    "real_plus_conditioned_random",
    "real_plus_conditioned_stratified",
)
SUMMARY_FILE = "runs/summary_original_thr0.5.csv"  # our arms
G1_SUMMARY_FILE = "guidance1/runs/summary_original_thr0.5.csv"  # the γ = 1 arm
VISITS_FILE = "data_summary/visit_counts.csv"

# --- Adherence -------------------------------------------------------------------
POOLED = "pooled"  # run name of the rows pooled over the model seeds


@dataclass(frozen=True)
class PromptSet:
    folder: str  # under the final dir, holding timing_histogram.csv and config.json
    prompt_set: str  # its rows in the histogram
    gamma: float  # guidance scale that config.json must hold
    title: str


PROMPT_SETS = {
    "grid_g4": PromptSet(
        "adherence/detail/final_g4",
        "grid",
        4.0,
        "Exhaustive grid of prompts, $\\gamma = 4$",
    ),
    "grid_g1": PromptSet(
        "adherence/detail/final_g1",
        "grid",
        1.0,
        "Exhaustive grid of prompts, $\\gamma = 1$ (no guidance)",
    ),
    "train_g4": PromptSet(
        "adherence/real_prompts_g4",
        "train",
        4.0,
        "Prompts from training patients, $\\gamma = 4$",
    ),
    "held_out_g4": PromptSet(
        "adherence/real_prompts_g4",
        "test",
        4.0,
        "Prompts from held-out patients, $\\gamma = 4$",
    ),
}
FIGURE_PROMPT_SETS = {  # panels of fig_adherence_timing, (a) and (b)
    "grid_g4": "Exhaustive grid of prompts",
    "held_out_g4": "Held-out patients' prompts",
}
ALL_EVENTS = "All"  # row of every requested event
ON_TIME = "0"  # the bin of TIMING_BINS at the requested snapshot
SHARE_LIMITS = (-0.265, 0.10)  # x axis of fig_adherence_timing: early < 0 < late
SHARE_TICKS = (-0.2, -0.1, 0.0, 0.1)
SHARE_TOLERANCE = 0.005  # sum of a row's shares; real-prompt shares have 3 decimals

# --- Prognosis -------------------------------------------------------------------
# Metrics of the figures of our arms alone; AUROC has a figure with the baselines.
SECONDARY_METRICS = tuple(m for m in sp.METRICS if m != cp.PRIMARY_METRIC)
LOWER_IS_BETTER = ("brier",)
METRIC_LABELS = {
    "auroc": "AUROC",
    "auprc": "AUPRC",
    "balanced_accuracy": f"Balanced accuracy (threshold {sp.CHECK_THRESHOLD:g})",
    "brier": "Brier score",
}
SUMMARY_SIZES = (1000, 10000, 100000)  # tab_contrasts_main_baselines, tab_calibration
RELIABILITY_SIZES = (1000, 100000)  # of cp.CURVE_SIZES
LABELLED_SIZES = SUMMARY_SIZES  # x tick labels; the other sizes get ticks only
ARM_NAMES = {
    "real": "Real data",
    "unconditioned": "Unconditioned",
    "conditioned_random": "Conditioned, random prompts",
    "conditioned_stratified": "Conditioned, stratified prompts",
    "oversample": "Oversampled positives",
    "bootstrap": "Patient bootstrap",
    "jitter": "Input jitter",
    "real_plus_unconditioned": "Real data plus unconditioned",
    "real_plus_conditioned_random": "Real data plus conditioned, random prompts",
    "real_plus_conditioned_stratified": "Real data plus conditioned, stratified prompts",
    "timediff_conditioned": "TimeDiff, random prompts",
    "healthgym_conditioned": "Health Gym, random prompts",
    G1_ARM: "Conditioned, random prompts, $\\gamma = 1$",
}
# The Arm column of tab_contrasts_main_baselines: each arm's name, a line per row.
ARM_CELLS = {
    "unconditioned": ("Unconditioned",),
    "conditioned_random": ("Conditioned", "(random)"),
    "conditioned_stratified": ("Conditioned", "(stratified)"),
    "timediff_conditioned": ("TimeDiff", "(random)"),
    "healthgym_conditioned": ("Health Gym", "(random)"),
}
G1_SECTION = "Section~\\ref{sup:baselines.g1}"  # where the paper describes the arm
# Marks of a contrast with real. AUROC (labelled by compare_prognosis): superior,
# non-inferior, inferior. Other metrics: "differs", a Holm-adjusted two-sided p below
# the level, which a figure splits into better and worse than real.
LABELS = ("superior", "non-inferior", "inconclusive", "inferior")
DIFFERS = "differs"
MARK_NAMES = {  # under the legend's heading, "Contrast with real" or "Difference"
    "superior": "Superior",
    "non-inferior": "Non-inferior",
    "inferior": "Inferior",
    "better": "Better",
    "worse": "Worse",
}
MARK_SHAPES = {  # filled: better than real; hollow: not worse; cross: worse
    "superior": "filled",
    "better": "filled",
    "non-inferior": "hollow",
    "inferior": "cross",
    "worse": "cross",
}
GLYPHS = {  # LaTeX marks of the tables
    "superior": r"$\bullet$",
    "non-inferior": r"$\circ$",
    "inferior": r"$\times$",
    DIFFERS: r"$\ast$",
}
BORDERLINE_GLYPH = r"$^{\dagger}$"
MARK_BOX = "0.9em"  # room for a glyph after a number

# --- Style -----------------------------------------------------------------------
CM = 1 / 2.54  # inches
TEXT_WIDTH = 11.4 * CM  # main text
SUPPLEMENT_WIDTH = 345 / 72.27  # supplement (elsarticle review, 10pt): 345pt
SERIF_FONTS = ("Times New Roman", "TeX Gyre Termes", "Nimbus Roman", "Liberation Serif")
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
# One colour per arm in every figure: the real arm in a dark neutral, the synthetic
# arms in the first three categorical slots of the data-visualisation palette. Over
# all pairs, the worst separation under simulated protanopia or deuteranopia is
# ΔE 9.2 (OKLab x 100) and without simulation 21.8. The stratified arm's aqua is
# below 3:1 contrast on white, so every value is also in the data CSV and the tables.
ARM_COLOURS = {
    "real": INK_SECONDARY,
    "unconditioned": "#2a78d6",
    "conditioned_random": "#eb6834",
    "conditioned_stratified": "#1baf7a",
    # The baselines, each also with its own dash pattern. Each is at least ΔE 11.5
    # from every other arm, real included, without simulation and under simulated
    # protanopia, deuteranopia or tritanopia (Machado 2009, severity 1), so the worst
    # pair is still that of our arms, 9.2.
    "timediff_conditioned": "#750080",
    "healthgym_conditioned": "#b82e95",
}
# Timing figure: only the misses are bars, around the on-time line; on time and
# never are printed. Diverging scale (ColorBrewer RdBu): early in blue, late in red,
# darker the farther from the requested snapshot. Neighbours in a bar are at least
# ΔE 12.2 apart under simulated colour-vision deficiency (OKLab x 100), and each bin
# also has a fixed place from the on-time line.
EARLY_BINS = ("-1", "-2", "<=-3")  # outward from the requested snapshot
LATE_BINS = ("+1", "+2", ">=+3")
NEVER = "never"
MISS_COLOURS = dict(
    zip(
        EARLY_BINS + LATE_BINS,
        ("#92c5de", "#4393c3", "#2166ac", "#f4a582", "#d6604d", "#b2182b"),
    )
)
TIMING_NAMES = dict(
    zip(TIMING_BINS, ("Never", "≤ −3", "−2", "−1", "On time", "+1", "+2", "≥ +3"))
)
TIMING_TEX = dict(
    zip(
        TIMING_BINS,
        ("Never", r"$\leq -3$", "$-2$", "$-1$", "0", "$+1$", "$+2$", r"$\geq +3$"),
    )
)
LINE_WIDTH = 1.0
# Prognosis figures: the real arm is the reference layer, an opaque neutral band
# under the synthetic arms' lighter bands; each synthetic arm also has its own dash
# pattern, so the arms stay apart in greyscale and under colour-vision deficiency.
ARM_LINE_WIDTH = 1.15
ARM_DASHES = {
    "unconditioned": "solid",
    "conditioned_random": (0, (3.2, 1.4)),
    "conditioned_stratified": (0, (4.2, 1.2, 1.0, 1.2)),
    "timediff_conditioned": (0, (1.0, 1.1)),
    "healthgym_conditioned": (0, (5.0, 1.2, 1.0, 1.2, 1.0, 1.2)),
}
BAND_ALPHA = 0.10
REAL_BAND_COLOUR = "#e4e3dd"
MARKER_SIZE = 4.2


def serif_font() -> str:
    """
    The first of `SERIF_FONTS` that matplotlib has as a TrueType file: PDF font type
    42 embeds TrueType outlines, and a font with CFF outlines (the OpenType files of
    TeX Gyre Termes and Nimbus Roman) would be written under a font type that does
    not match its data.
    """
    truetype = {
        font.name
        for font in font_manager.fontManager.ttflist
        if font.fname.lower().endswith(".ttf")
    }
    for name in SERIF_FONTS:
        if name in truetype:
            return name
    raise RuntimeError(f"none of {SERIF_FONTS} is installed as a TrueType font")


def style() -> dict:
    """matplotlib settings of every figure: 7-7.5 pt serif text, thin recessive axes."""
    font = serif_font()
    return {
        "pdf.fonttype": 42,
        "font.family": "serif",
        "font.serif": [font],
        # Mathtext in the text face, for the bold panel letters. The custom set also
        # looks up a calligraphic face, which is cursive by default and not installed.
        "mathtext.fontset": "custom",
        "mathtext.rm": font,
        "mathtext.bf": f"{font}:bold",
        "mathtext.cal": font,
        "font.size": 7.5,
        "axes.titlesize": 7.5,
        "axes.labelsize": 7.5,
        "figure.labelsize": 7.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "legend.title_fontsize": 7,
        "legend.frameon": False,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.titlelocation": "left",
        "axes.titlepad": 3,
        "grid.color": GRID,
        "grid.linewidth": 0.4,
        "xtick.color": AXIS,
        "ytick.color": AXIS,
        "xtick.labelcolor": INK_SECONDARY,
        "ytick.labelcolor": INK_SECONDARY,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.minor.width": 0.4,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5,
        "lines.linewidth": LINE_WIDTH,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "figure.constrained_layout.h_pad": 0.03,
        "figure.constrained_layout.w_pad": 0.03,
    }


# --- Inputs ----------------------------------------------------------------------


def read_stats(final_dir: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(final_dir / STATS_DIR / f"{name}.csv")


def read_extra_stats(final_dir: Path, name: str, arms: Sequence[str]) -> pd.DataFrame:
    """
    The rows of each of `arms` from its own compare_prognosis run in `EXTRA_STATS`:
    its groups (``groups_<metric>``) or its contrast with real (``contrasts_<metric>``),
    in the order of `arms`. Each run must have the replicates, seed, margin and real
    group of the run in `STATS_DIR`, so that its rows sit beside those of our arms.
    """
    ours = json.loads((final_dir / STATS_DIR / "provenance.json").read_text())
    metric = name.split("_", 1)[1]
    our_real = read_stats(final_dir, f"groups_{metric}").query("arm == 'real'")
    frames = []
    for arm in arms:
        folder = EXTRA_STATS[arm]
        table = pd.read_csv(final_dir / folder / f"{name}.csv")
        provenance = json.loads((final_dir / folder / "provenance.json").read_text())
        for key in ("replicates", "seed", "margin"):
            if provenance[key] != ours[key]:
                raise ValueError(f"{folder}: {key} {provenance[key]} != {ours[key]}")
        # The arm's contrasts were tested against its run's real group, so it must be
        # the one beside it (the band and line the figure draws).
        real = pd.read_csv(final_dir / folder / f"groups_{metric}.csv").query(
            "arm == 'real'"
        )
        columns = ["task", "n_runs", "mean", "ci_low", "ci_high"]
        mine = real[columns].sort_values("task").reset_index(drop=True)
        theirs = our_real[columns].sort_values("task").reset_index(drop=True)
        if not mine.equals(theirs):
            raise ValueError(f"{folder}: its real group differs from {STATS_DIR}'s")
        if name.startswith("contrasts_"):
            rows = table[(table["arm_a"] == arm) & (table["arm_b"] == "real")]
        else:
            rows = table[table["arm"] == arm]
        if rows.empty:
            raise ValueError(f"{folder}/{name}.csv: no rows of {arm}")
        if name.startswith("contrasts_"):
            check_provenance(final_dir, rows, folder)
        frames.append(rows)
    return pd.concat(frames, ignore_index=True)


def read_all_stats(
    final_dir: Path, name: str, extra: Sequence[str] = ()
) -> pd.DataFrame:
    """`read_stats`, followed by the rows of the `extra` arms (`read_extra_stats`)."""
    table = read_stats(final_dir, name)
    if not extra:
        return table
    extra_rows = read_extra_stats(final_dir, name, extra)
    return pd.concat([table, extra_rows], ignore_index=True)


def synthetic_arms(table: pd.DataFrame) -> List[str]:
    """The synthetic arms of `table`, in `ARM_ORDER`."""
    present = set(table["arm"])
    return [arm for arm in ARM_ORDER[1:] if arm in present]


def size_key(size) -> int:
    """Sort key of a size, the real arm's ("real") first."""
    return -1 if size == "real" else int(size)


def sort_groups(table: pd.DataFrame, by: Sequence[str] = ()) -> pd.DataFrame:
    """Rows by `by`, then arm in `ARM_ORDER`, then size (real first)."""
    keys = table.assign(
        _arm=table["arm"].map(ARM_ORDER.index), _size=table["size"].map(size_key)
    )
    keys = keys.sort_values([*by, "_arm", "_size"], kind="stable")
    return keys.drop(columns=["_arm", "_size"]).reset_index(drop=True)


def guidance_scales(config: dict) -> set:
    """The γ of every model run behind an adherence folder's ``config.json``."""
    if "runs" in config:
        return {run["gamma"] for run in config["runs"]}
    return {config["gamma"]}


# --- Adherence: data -------------------------------------------------------------


def timing_shares(histogram: pd.DataFrame, prompt_set: str) -> pd.DataFrame:
    """
    Shares of the requests of `prompt_set` in each of `TIMING_BINS`, from the rows of
    a ``timing_histogram.csv`` pooled over the model seeds: one row over all requests
    (``ALL_EVENTS``), then one per event in `EVENTS` order. Raises if a share is
    withheld or missing, or a row's shares do not sum to 1.
    """
    rows = histogram[
        (histogram["prompt_set"] == prompt_set) & (histogram["run"] == POOLED)
    ]
    overall = rows[rows["by"] == "all"].assign(row=ALL_EVENTS)
    events = rows[rows["by"] == "event"].assign(row=lambda r: r["event"])
    shares = pd.concat([overall, events.set_index("event").loc[list(EVENTS)]])
    shares = shares[["row", *TIMING_BINS]].reset_index(drop=True)
    if len(shares) != 1 + len(EVENTS):
        raise ValueError(f"{prompt_set}: expected one pooled row overall and per event")
    if shares[list(TIMING_BINS)].isin([WITHHELD]).any().any():
        raise ValueError(f"{prompt_set}: a share is {WITHHELD}; it cannot be drawn")
    shares[list(TIMING_BINS)] = shares[list(TIMING_BINS)].astype(float)
    total = shares[list(TIMING_BINS)].sum(axis=1)
    if total.isna().any() or (total - 1).abs().max() > SHARE_TOLERANCE:
        raise ValueError(f"{prompt_set}: shares do not sum to 1: {total.tolist()}")
    return shares


def timing_data(final_dir: Path, names: Sequence[str]) -> pd.DataFrame:
    """`timing_shares` of each of the `PROMPT_SETS` named, in that order."""
    tables = []
    for name in names:
        source = PROMPT_SETS[name]
        folder = final_dir / source.folder
        gammas = guidance_scales(json.loads((folder / "config.json").read_text()))
        if gammas != {source.gamma}:
            raise ValueError(f"{folder}: γ {gammas}, expected {source.gamma}")
        histogram = pd.read_csv(folder / "timing_histogram.csv", dtype=str)
        tables.append(
            timing_shares(histogram, source.prompt_set).assign(prompt_set=name)
        )
    table = pd.concat(tables, ignore_index=True)
    return table[["prompt_set", "row", *TIMING_BINS]]


# --- Adherence: figure and table -------------------------------------------------


def plot_adherence_timing(shares: pd.DataFrame) -> Figure:
    """
    One panel per prompt set, side by side: the early (left) and late (right) shares
    of the requests as bars around the on-time line, stacked outward and darker the
    farther from the requested snapshot, with the on-time and never shares printed in
    two columns beside each panel. The key spans the top.
    """
    early = shares[list(EARLY_BINS)].sum(axis=1).max()
    late = shares[list(LATE_BINS)].sum(axis=1).max()
    if early > -SHARE_LIMITS[0] or late > SHARE_LIMITS[1]:
        raise ValueError(
            f"largest early share {early:.3f} or late share {late:.3f} is beyond "
            f"the axis, {SHARE_LIMITS}"
        )
    fig = plt.figure(figsize=(TEXT_WIDTH, 5.9 * CM), layout="constrained")
    grid = fig.add_gridspec(
        2, 4, height_ratios=[0.95, 4], width_ratios=[3.3, 1.5, 3.3, 1.5]
    )
    draw_timing_key(fig.add_subplot(grid[0, :]))
    bar_axes = []
    for column, (name, title) in enumerate(FIGURE_PROMPT_SETS.items()):
        first = bar_axes[0] if bar_axes else None
        ax = fig.add_subplot(grid[1, 2 * column], sharex=first, sharey=first)
        numbers = fig.add_subplot(grid[1, 2 * column + 1], sharey=ax)
        bar_axes.append(ax)
        rows = shares[shares["prompt_set"] == name].reset_index(drop=True)
        # "All" first, set apart from the events by a little space.
        y = np.array([0.0] + [0.3 + i for i in range(1, len(rows))])
        for sign, bins in ((-1, EARLY_BINS), (1, LATE_BINS)):
            start = np.zeros(len(rows))
            for timing in bins:
                share = rows[timing].to_numpy()
                ax.barh(
                    y,
                    sign * share,
                    left=sign * start,
                    height=0.62,
                    color=MISS_COLOURS[timing],
                    edgecolor="white",
                    linewidth=0.3,
                )
                start = start + share
        ax.axvline(0, color=INK, lw=0.6, zorder=3)
        ax.xaxis.grid(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, labelleft=column == 0)
        ax.set_title(f"$\\bf{{({'ab'[column]})}}$ {title}", pad=7)
        numbers.axis("off")
        numbers.set_xlim(0, 1)
        for x, timing, header in ((0.4, ON_TIME, "on time"), (0.96, NEVER, "never")):
            numbers.text(x, -0.75, header, ha="right", va="bottom", color=INK_SECONDARY)
            for yi, share in zip(y, rows[timing]):
                numbers.text(x, yi, f"{100 * share:.1f}", ha="right", va="center")
        ax.text(-0.012, -0.75, "early", ha="right", va="bottom", color=INK_SECONDARY)
        ax.text(0.012, -0.75, "late", ha="left", va="bottom", color=INK_SECONDARY)
    # The panels share the y axis and every prompt set has the same rows.
    first = bar_axes[0]
    first.set_yticks(y, labels=rows["row"])
    first.set_ylim(y[-1] + 0.55, y[0] - 0.95)
    first.set_xlim(*SHARE_LIMITS)
    first.set_xticks(SHARE_TICKS, labels=[f"{abs(100 * t):.0f}" for t in SHARE_TICKS])
    for ax in bar_axes:
        ax.spines["bottom"].set_bounds(*SHARE_LIMITS)
    fig.supxlabel("Share of requests (%)", x=0.48)
    return fig


def draw_timing_key(ax) -> None:
    """
    Key of `plot_adherence_timing`, laid out in centimetres about the middle of `ax`:
    its title, then the six miss bins in bar order with the on-time line between the
    two ramps, under a bracket for early and one for late.
    """
    ax.axis("off")
    to_cm = (
        Affine2D().scale(CM)
        + ax.figure.dpi_scale_trans
        + ScaledTranslation(0.5, 0.0, ax.transAxes)
    )
    cell, sep, height, y0 = 0.62, 0.03, 0.24, 0.42
    title_width, zero_gap = 4.1, 0.25  # room for the title; gap around the line
    order = EARLY_BINS[::-1] + LATE_BINS
    strip = len(order) * cell + (len(order) - 1) * sep + zero_gap
    x = (title_width - strip) / 2  # title and strip centred together
    ax.text(
        x - 0.25,
        y0 + height / 2,
        "Snapshots from the requested one",
        transform=to_cm,
        ha="right",
        va="center",
    )
    centres = {}
    for timing in order:
        ax.add_patch(
            Rectangle(
                (x, y0), cell, height, transform=to_cm, color=MISS_COLOURS[timing], lw=0
            )
        )
        centres[timing] = x + cell / 2
        ax.text(
            centres[timing],
            y0 - 0.08,
            TIMING_NAMES[timing],
            transform=to_cm,
            ha="center",
            va="top",
        )
        x += cell + sep
        if timing == EARLY_BINS[0]:  # the on-time line, mid-gap
            zero = x + (zero_gap - sep) / 2
            ax.plot(
                [zero, zero],
                [y0 - 0.05, y0 + height + 0.05],
                transform=to_cm,
                color=INK,
                lw=0.6,
                clip_on=False,
            )
            ax.text(zero, y0 - 0.08, "0", transform=to_cm, ha="center", va="top")
            x += zero_gap
    for word, bins in (("early", EARLY_BINS), ("late", LATE_BINS)):
        x0 = min(centres[t] for t in bins) - cell / 2
        x1 = max(centres[t] for t in bins) + cell / 2
        yb = y0 + height + 0.1
        ax.plot(
            [x0, x0, x1, x1],
            [yb, yb + 0.06, yb + 0.06, yb],
            transform=to_cm,
            color=INK_SECONDARY,
            lw=0.5,
            clip_on=False,
        )
        ax.text(
            (x0 + x1) / 2, yb + 0.1, word, transform=to_cm, ha="center", va="bottom"
        )


def timing_table(shares: pd.DataFrame) -> str:
    """`tab_timing`: the timing shares in percent, one block per prompt set."""
    blocks = []
    for name, source in PROMPT_SETS.items():
        rows = shares[shares["prompt_set"] == name]
        lines = [
            " & ".join([row["row"]] + [f"{100 * row[t]:.1f}" for t in TIMING_BINS])
            for _, row in rows.iterrows()
        ]
        blocks.append((source.title, lines))
    header = "Events & " + " & ".join(TIMING_TEX[t] for t in TIMING_BINS)
    caption = (
        "Timing error of the requested events: the percentage of requests whose "
        "event first occurs at each number of snapshots from the requested one "
        "(0: on time), or never, over all requested events and per event. Pooled "
        "over the three model seeds. Exhaustive grid: every set of 1 to 5 distinct "
        "events at every tuple of snapshots 0 to 9 (161,050 prompts), 5 latents per "
        "prompt; $\\gamma = 1$ generates without guidance. Prompts from training "
        "and held-out patients: one prompt per patient, requesting the patient's "
        "own events at their first visits (patients without an event request "
        "none), 50 latents per prompt. Rows may not sum to 100 because of "
        "rounding."
    )
    return latex_table(
        "@{}l" + "r" * len(TIMING_BINS) + "@{}",
        header,
        blocks,
        caption,
        "tab:s-timing",
    )


# --- Prognosis: data -------------------------------------------------------------


def contrast_mark(row: pd.Series) -> str:
    """
    The mark of a row of ``contrasts_<metric>.csv``: its label when compare_prognosis
    labels it (AUROC vs real), "" for inconclusive; otherwise `DIFFERS` when its
    Holm-adjusted two-sided p is below the level, else "".
    """
    if cp.is_labelled(row["metric"], row["arm_b"]):
        return "" if row["label"] == "inconclusive" else row["label"]
    return DIFFERS if row["p_two_sided_adj"] < cp.TWO_SIDED_LEVEL else ""


def figure_mark(row: pd.Series) -> str:
    """`contrast_mark`, with `DIFFERS` split into "better" and "worse" than real."""
    mark = contrast_mark(row)
    if mark != DIFFERS:
        return mark
    lower = row["metric"] in LOWER_IS_BETTER
    return "better" if (row["delta"] < 0) == lower else "worse"


def prognosis_points(groups: pd.DataFrame, contrasts: pd.DataFrame) -> pd.DataFrame:
    """
    One row per task, arm and size of a ``groups_<metric>.csv``: mean and 95%
    interval, and the `figure_mark` of the arm's contrast with real at that size
    ("" for the real arm, whose size is "real").
    """
    vs_real = contrasts[contrasts["arm_b"] == "real"]
    marks = pd.DataFrame(
        {
            "task": vs_real["task"],
            "arm": vs_real["arm_a"],
            "size": vs_real["size"].astype(str),
            "mark": vs_real.apply(figure_mark, axis=1),
        }
    )
    points = groups.assign(size=groups["size"].astype(str)).merge(
        marks, on=["task", "arm", "size"], how="left", validate="one_to_one"
    )
    points["mark"] = points["mark"].fillna("")
    columns = ["metric", "task", "arm", "size", "n_runs", "mean", "ci_low", "ci_high"]
    return sort_groups(points[columns + ["mark", "replicates"]], by=["task"])


def prognosis_data(
    final_dir: Path, metric: str, extra: Sequence[str] = ()
) -> pd.DataFrame:
    """`prognosis_points` of our arms and the `extra` arms."""
    groups = read_all_stats(final_dir, f"groups_{metric}", extra)
    contrasts = read_all_stats(final_dir, f"contrasts_{metric}", extra)
    return prognosis_points(groups, contrasts)


def check_provenance(
    final_dir: Path, contrasts: pd.DataFrame, folder: str = STATS_DIR
) -> None:
    """The replicates, seed and margin of `contrasts` are one value each, the run's."""
    provenance = json.loads((final_dir / folder / "provenance.json").read_text())
    for key in ("replicates", "seed", "margin"):
        values = contrasts[key].unique()
        if len(values) != 1 or values[0] != provenance[key]:
            raise ValueError(f"{key}: {values} in the contrasts, {provenance[key]} run")


def contrast_cells(
    contrasts: pd.DataFrame, vs_real: bool, means: bool = False
) -> pd.DataFrame:
    """
    The rows of a ``contrasts_<metric>.csv`` against real (`vs_real`, in `ARM_ORDER`)
    or between synthetic arms (file order), with their `contrast_mark`, and with the
    group means of both arms (``mean_a``, ``mean_b``) when `means`. Each family must
    hold every task and size.
    """
    rows = contrasts[(contrasts["arm_b"] == "real") == vs_real].copy()
    families = list(dict.fromkeys(rows["family"]))
    if vs_real:
        families.sort(key=lambda f: ARM_ORDER.index(f.split(" vs ")[0]))
    for family in families:
        if (rows["family"] == family).sum() != cp.FAMILY_CELLS:
            raise ValueError(f"{family}: expected {cp.FAMILY_CELLS} cells")
    rows["mark"] = rows.apply(contrast_mark, axis=1)
    rows["_family"] = rows["family"].map(families.index)
    rows = rows.sort_values(["_family", "size", "task"], kind="stable")
    columns = ["family", "arm_a", "arm_b", "metric", "task", "size", "n_runs_a"]
    columns += ["n_runs_b", "delta", "ci_low", "ci_high", "mark", "borderline"]
    columns += ["replicates", "seed", "margin"]
    if means:
        columns += ["mean_a", "mean_b"]
    return rows[columns].reset_index(drop=True)


def contrast_data(
    final_dir: Path,
    metric: str,
    vs_real: bool = True,
    extra: Sequence[str] = (),
    means: bool = False,
) -> pd.DataFrame:
    """`contrast_cells` of our arms and the `extra` arms."""
    contrasts = read_all_stats(final_dir, f"contrasts_{metric}", extra)
    check_provenance(final_dir, contrasts)
    return contrast_cells(contrasts, vs_real, means)


def main_contrast_data(final_dir: Path) -> pd.DataFrame:
    """
    `contrast_data` of AUROC against real of our arms and the baselines at
    `SUMMARY_SIZES`, each row with its family's label counts over all of its cells
    (``n_<label>``).
    """
    cells = contrast_data(final_dir, "auroc", extra=BASELINE_ARMS)
    labels = cells["mark"].replace("", "inconclusive")
    counts = pd.crosstab(cells["family"], labels).reindex(columns=LABELS, fill_value=0)
    counts.columns = [f"n_{label.replace('-', '_')}" for label in LABELS]
    shown = cells[cells["size"].isin(SUMMARY_SIZES)]
    return shown.merge(counts, left_on="family", right_index=True)


def augment_data(final_dir: Path) -> pd.DataFrame:
    """
    AUROC against real of each of `AUGMENT_ARMS`, from the compare_prognosis runs in
    `AUGMENT_STATS` (rows in arm, size and task order), with its `contrast_mark` and
    the cells of its Holm family (``family_cells``). Each arm must come from one run,
    with one run count and every task at each size of that run (the real size only
    for `cp.REAL_SIZED_ARMS`); the runs must share replicates, seed, margin and the
    real arm's run count, which the caption states once.
    """
    parts = []
    for folder in AUGMENT_STATS:
        contrasts = pd.read_csv(
            final_dir / folder / "contrasts_auroc.csv", dtype={"size": str}
        )
        check_provenance(final_dir, contrasts, folder)
        provenance = json.loads((final_dir / folder / "provenance.json").read_text())
        rows = contrasts[contrasts["arm_b"] == "real"]
        for arm, cells in rows.groupby("arm_a"):
            sizes = (
                ["real"] if arm in cp.REAL_SIZED_ARMS else provenance["family_sizes"]
            )
            expected = sorted((str(size), task) for size in sizes for task in sp.TASKS)
            if sorted(zip(cells["size"], cells["task"])) != expected:
                raise ValueError(f"{arm} vs real: not every task at sizes {sizes}")
            if cells["family"].nunique() != 1 or cells["n_runs_a"].nunique() != 1:
                raise ValueError(f"{arm} vs real: one family and run count expected")
        parts.append(rows)
    rows = pd.concat(parts, ignore_index=True)
    if sorted(rows["arm_a"].unique()) != sorted(AUGMENT_ARMS):
        raise ValueError(f"arms {sorted(rows['arm_a'].unique())}, not {AUGMENT_ARMS}")
    if rows.duplicated(["arm_a", "size", "task"]).any():
        raise ValueError("an arm vs real appears in more than one run")
    for key in ("replicates", "seed", "margin", "n_runs_b"):
        if rows[key].nunique() != 1:
            raise ValueError(f"{key}: {sorted(rows[key].unique())} across the runs")
    rows["mark"] = rows.apply(contrast_mark, axis=1)
    rows["family_cells"] = rows.groupby("family")["family"].transform("size")
    keys = rows.assign(
        _arm=rows["arm_a"].map(AUGMENT_ARMS.index), _size=rows["size"].map(size_key)
    )
    rows = keys.sort_values(["_arm", "_size", "task"], kind="stable")
    columns = ["family", "arm_a", "arm_b", "metric", "task", "size", "n_runs_a"]
    columns += ["n_runs_b", "delta", "ci_low", "ci_high", "mark", "borderline"]
    columns += ["family_cells", "replicates", "seed", "margin"]
    return rows[columns].reset_index(drop=True)


def prevalence_data(final_dir: Path) -> pd.DataFrame:
    """
    Training positive rate per arm (the real arm, our arms and the γ = 1 arm), size
    and task: mean and std over runs.
    """
    summary = pd.read_csv(final_dir / SUMMARY_FILE, dtype={"size": str})
    g1 = pd.read_csv(final_dir / G1_SUMMARY_FILE, dtype={"size": str})
    g1 = g1[g1["arm"] == G1_ARM]
    if g1.empty:
        raise ValueError(f"{G1_SUMMARY_FILE}: no rows of {G1_ARM}")
    summary = pd.concat([summary[summary["arm"].isin(sp.ARMS)], g1])
    table = summary.rename(
        columns={"train_prevalence_mean": "mean", "train_prevalence_std": "std"}
    )[["arm", "size", "task", "n_runs", "mean", "std"]]
    real = table[table["arm"] == "real"]
    if not np.allclose(real["std"], 0, atol=1e-9):
        raise ValueError("the real training sets of one task differ between seeds")
    return sort_groups(table, by=["task"])


def calibration_data(final_dir: Path) -> pd.DataFrame:
    """
    ECE (mean and std over runs) and calibration-in-the-large (group mean and 95%
    interval) of the real arm and of each synthetic arm at `SUMMARY_SIZES`.
    """
    sizes = ["real"] + [str(s) for s in SUMMARY_SIZES]
    calibration = pd.read_csv(
        final_dir / STATS_DIR / "calibration_groups.csv", dtype={"size": str}
    )
    citl = read_stats(final_dir, "groups_citl").astype({"size": str})
    table = calibration.merge(
        citl[["task", "arm", "size", "mean", "ci_low", "ci_high"]],
        on=["task", "arm", "size"],
        validate="one_to_one",
    )
    if not np.allclose(table["citl_mean"], table["mean"]):
        raise ValueError("calibration_groups.csv and groups_citl.csv disagree")
    table = table[table["size"].isin(sizes)].rename(
        columns={"ci_low": "citl_ci_low", "ci_high": "citl_ci_high"}
    )
    columns = ["task", "arm", "size", "n_runs", "ece_mean", "ece_std", "citl_mean"]
    return sort_groups(table[columns + ["citl_ci_low", "citl_ci_high"]], by=["task"])


def reliability_data(final_dir: Path) -> pd.DataFrame:
    """Bins of the reliability curves of the real arm and of `RELIABILITY_SIZES`."""
    curves = read_stats(final_dir, "reliability_curves").astype({"size": str})
    sizes = ["real"] + [str(s) for s in RELIABILITY_SIZES]
    curves = curves[curves["size"].isin(sizes)]
    columns = ["task", "arm", "size", "bin", "mean_probability", "observed_rate"]
    return sort_groups(curves[columns], by=["task"])  # stable: bins stay in order


# --- Prognosis: figures ----------------------------------------------------------


def marker_style(mark: str, colour: str) -> dict:
    """Line2D keywords of a mark's marker in `colour`, by `MARK_SHAPES`."""
    shape = MARK_SHAPES[mark]
    if shape == "cross":
        return dict(marker="x", markersize=MARKER_SIZE, color=colour, mew=1.0)
    if shape == "filled":  # a white ring keeps it apart from the line below it
        size, face, edge, width = MARKER_SIZE + 0.6, colour, "white", 0.6
    else:
        size, face, edge, width = MARKER_SIZE, "white", colour, 1.0
    return dict(
        marker="o", markersize=size, mfc=face, mec=edge, mew=width, color=colour
    )


def format_size_axis(ax, labels: bool) -> None:
    """Log axis of the synthetic sizes: labels at `LABELLED_SIZES`, ticks at all."""
    ax.set_xscale("log")
    ax.set_xlim(sp.SIZES[0] / 1.35, sp.SIZES[-1] * 1.35)
    ax.set_xticks(LABELLED_SIZES, labels=[sp._size_label(s) for s in LABELLED_SIZES])
    minor = [s for s in sp.SIZES if s not in LABELLED_SIZES]
    ax.xaxis.set_minor_locator(FixedLocator(minor))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="x", labelbottom=labels)


def value_axis(points: pd.DataFrame) -> Tuple[Tuple[float, float], float]:
    """
    The value range of every panel of `plot_prognosis` (all intervals, padded by 3%
    of their span) and its tick step.
    """
    low, high = points["ci_low"].min(), points["ci_high"].max()
    pad = 0.03 * (high - low)
    return (low - pad, high + pad), 0.1 if high - low > 0.3 else 0.05


def plot_prognosis(points: pd.DataFrame, metric: str) -> Figure:
    """
    One panel per task, all on one value scale: each synthetic arm's mean (line, in
    its colour and dash pattern) and 95% interval (band) against size, the real arm's
    mean (line) and interval (band) across the panel, and each synthetic cell's mark.
    The sixth cell holds the legend.
    """
    fig, axes = plt.subplots(
        2, 3, figsize=(TEXT_WIDTH, 9 * CM), layout="constrained", sharey=True
    )
    for i, (ax, task) in enumerate(zip(axes.flat, sp.TASKS)):
        task_points = points[points["task"] == task]
        real = task_points[task_points["arm"] == "real"].iloc[0]
        ax.axhspan(
            real["ci_low"], real["ci_high"], color=REAL_BAND_COLOUR, lw=0, zorder=0
        )
        ax.axhline(real["mean"], color=INK_MUTED, lw=0.8, zorder=0.5)
        for arm in synthetic_arms(points):
            group = task_points[task_points["arm"] == arm]
            x = group["size"].astype(int).to_numpy()
            colour = ARM_COLOURS[arm]
            ax.fill_between(
                x,
                group["ci_low"],
                group["ci_high"],
                color=colour,
                alpha=BAND_ALPHA,
                lw=0,
                zorder=1,
            )
            ax.plot(
                x,
                group["mean"],
                color=colour,
                lw=ARM_LINE_WIDTH,
                linestyle=ARM_DASHES[arm],
                zorder=2,
            )
            for mark in MARK_SHAPES:
                chosen = (group["mark"] == mark).to_numpy()
                if chosen.any():
                    ax.plot(
                        x[chosen],
                        group["mean"].to_numpy()[chosen],
                        linestyle="none",
                        zorder=3,
                        **marker_style(mark, colour),
                    )
        ax.set_title(f"C{task}")
        ax.yaxis.grid(True)
        # Size labels on the bottom row and wherever no panel sits below.
        format_size_axis(ax, labels=i + axes.shape[1] >= len(sp.TASKS))
    # The panels share one y axis, so its range and ticks are set once.
    limits, step = value_axis(points)
    axes.flat[0].set_ylim(*limits)
    axes.flat[0].yaxis.set_major_locator(MultipleLocator(step))
    axes.flat[0].yaxis.set_major_formatter("{x:.2f}" if step < 0.1 else "{x:.1f}")
    legend_ax = axes.flat[len(sp.TASKS)]
    legend_ax.axis("off")
    legend_ax.legend(
        *prognosis_legend(points, metric),
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
        loc="center left",
        alignment="left",
        borderaxespad=0,
        handlelength=2.4,
        labelspacing=0.42,
    )
    label = METRIC_LABELS[metric]
    if metric in LOWER_IS_BETTER:
        label += " (lower is better)"
    fig.supylabel(label)
    fig.supxlabel("Synthetic training patients (log scale)")
    return fig


def prognosis_legend(points: pd.DataFrame, metric: str) -> Tuple[list, List[str]]:
    """
    Legend of `plot_prognosis`. Each arm is its band with its mean line drawn over
    it. The marks follow in a neutral colour, since they apply to every arm, under a
    heading naming the test: for AUROC the labels a contrast with real can take
    (superior, non-inferior, inferior), for the other metrics better and worse than
    real. A last, markerless entry says what an unmarked cell is (inconclusive, or
    no difference).
    """
    seeds = points.loc[points["arm"] == "real", "n_runs"].iloc[0]
    real_band = Patch(facecolor=REAL_BAND_COLOUR, lw=0)
    handles = [(real_band, Line2D([], [], color=INK_MUTED, lw=0.8))]
    labels = [f"{ARM_NAMES['real']} ({seeds} seeds)"]
    for arm in synthetic_arms(points):
        # Darker than in the panels, so the small patch still reads as a band.
        band = Patch(facecolor=ARM_COLOURS[arm], alpha=1.6 * BAND_ALPHA, lw=0)
        line = Line2D(
            [], [], color=ARM_COLOURS[arm], lw=ARM_LINE_WIDTH, linestyle=ARM_DASHES[arm]
        )
        handles.append((band, line))
        labels.append(ARM_NAMES[arm])
    labelled = metric == cp.PRIMARY_METRIC
    marks = (
        ("superior", "non-inferior", "inferior") if labelled else ("better", "worse")
    )
    handles.append(Line2D([], [], linestyle="none"))
    labels.append(
        "Contrast with real (Holm):" if labelled else "Difference from real (Holm):"
    )
    for mark in marks:
        style = marker_style(mark, INK_SECONDARY)
        handles.append(Line2D([], [], linestyle="none", **style))
        labels.append(MARK_NAMES[mark])
    handles.append(Line2D([], [], linestyle="none"))
    labels.append("No marker: " + ("inconclusive" if labelled else "no difference"))
    return handles, labels


def plot_reliability(curves: pd.DataFrame) -> Figure:
    """
    Reliability curves, one row per size in `RELIABILITY_SIZES` and one column per
    task: the real arm and each synthetic arm at that size, over the diagonal. Axes
    are shared within a task.
    """
    fig, axes = plt.subplots(
        len(RELIABILITY_SIZES),
        len(sp.TASKS),
        figsize=(SUPPLEMENT_WIDTH, 6.6 * CM),
        sharex="col",
        sharey="col",
        layout="constrained",
    )
    for col, task in enumerate(sp.TASKS):
        task_curves = curves[curves["task"] == task]
        top = task_curves[["mean_probability", "observed_rate"]].to_numpy().max()
        limit = math.ceil(top * 10) / 10
        for row, size in enumerate(RELIABILITY_SIZES):
            ax = axes[row, col]
            ax.plot([0, limit], [0, limit], color=AXIS, lw=0.6)
            for arm in sp.ARMS:
                arm_size = "real" if arm == "real" else str(size)
                curve = task_curves[
                    (task_curves["arm"] == arm) & (task_curves["size"] == arm_size)
                ]
                ax.plot(
                    curve["mean_probability"],
                    curve["observed_rate"],
                    color=ARM_COLOURS[arm],
                    lw=0.9,
                    marker="o",
                    markersize=2.4,
                    mec="white",
                    mew=0.3,
                )
            ax.set_xlim(0, limit)
            ax.set_ylim(0, limit)
            ax.set_aspect("equal")
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_major_locator(MaxNLocator(2))
                axis.set_major_formatter("{x:.1f}")
            ax.set_title(f"C{task}, {sp._size_label(size)}")
    fig.supxlabel("Mean predicted probability")
    fig.supylabel("Observed rate")
    handles = [Line2D([], [], color=ARM_COLOURS[arm]) for arm in sp.ARMS]
    fig.legend(
        handles,
        [ARM_NAMES[arm] for arm in sp.ARMS],
        loc="outside upper center",
        ncols=len(sp.ARMS),
        columnspacing=1.2,
    )
    return fig


# --- Prognosis: tables -----------------------------------------------------------


def signed(value: float, digits: int = 3) -> str:
    """`value` with its sign ("+0.043", "-0.004"); one that rounds to 0 has none."""
    text = f"{value:+.{digits}f}"
    return f"{0:.{digits}f}" if float(text) == 0 else text


def marked(text: str, mark: str, borderline: bool = False, boxed: bool = False) -> str:
    """
    `text` followed by the glyphs of `mark` and of `borderline`: in a box of
    `MARK_BOX` when `boxed` (given to every cell of a column, marked or not, so the
    numbers line up and the glyphs stay inside the table), else in no width
    (``\\rlap``), for a cell whose wider second line leaves room for them.
    """
    glyphs = GLYPHS.get(mark, "") + (BORDERLINE_GLYPH if borderline else "")
    if boxed:
        return text + rf"\makebox[{MARK_BOX}][l]{{\,{glyphs}}}"
    return text + (rf"\rlap{{\,{glyphs}}}" if glyphs else "")


def contrast_cell(
    delta: float,
    low: float,
    high: float,
    mark: str,
    borderline: bool,
    mean: Optional[float] = None,
) -> str:
    """
    Two-line cell: Δ with its marks, after the arm's `mean` when given, and its 95%
    interval (in math mode, since a bracket right after ``\\\\`` would be read as its
    optional argument).
    """
    first = "" if mean is None else f"{mean:.3f}, "
    first = marked(first + f"${signed(delta)}$", mark, borderline)
    return rf"\makecell{{{first} \\ $[{signed(low)}, {signed(high)}]$}}"


def latex_table(
    columns: str,
    header: str,
    blocks: Sequence[Tuple[Optional[str], Sequence[str]]],
    caption: str,
    label: str,
    font: str = r"\scriptsize",
    spacing: str = r"\setlength{\tabcolsep}{4pt}",
    placement: str = "htbp",
) -> str:
    """
    A booktabs ``table`` at `placement`: the `header` row, then each block after a
    rule, under its title in italics (when not None). The body is set in `font` at
    single spacing (the class spaces the text 1.5 lines) with the column `spacing`,
    the caption below it as in the paper.
    """
    width = header.count("&") + 1
    lines = [
        rf"\begin{{table}}[{placement}]",
        r"\centering",
        r"{\def\baselinestretch{1}" + font,
        spacing,
        rf"\begin{{tabular}}{{{columns}}}",
        r"\toprule",
        header + r" \\",
    ]
    for title, rows in blocks:
        lines.append(r"\midrule")
        if title is not None:
            lines.append(subheader(title, width) + r" \\")
        lines += [row + r" \\" for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}}", rf"\caption{{{caption}}}"]
    lines += [rf"\label{{{label}}}", r"\end{table}", ""]
    return "\n".join(lines)


def summary_sizes_text() -> str:
    """`SUMMARY_SIZES` in words: "1K, 10K and 100K"."""
    sizes = [sp._size_label(size) for size in SUMMARY_SIZES]
    return ", ".join(sizes[:-1]) + f" and {sizes[-1]}"


def subheader(title: str, width: int) -> str:
    """A table row holding only `title`, in italics, across its `width` columns."""
    return rf"\multicolumn{{{width}}}{{@{{}}l}}{{\textit{{{title}}}}}"


def task_header(first: str) -> str:
    return " & ".join([first] + [f"C{task}" for task in sp.TASKS])


def family_title(arm_a: str, arm_b: str) -> str:
    return f"{ARM_NAMES[arm_a]} vs {ARM_NAMES[arm_b].lower()}"


def bootstrap_text(cells: pd.DataFrame, runs: Optional[str] = None) -> str:
    """
    Caption sentence on Δ and its interval, with the run counts (`runs`, or those
    of the first row) and replicates.
    """
    first = cells.iloc[0]
    if runs is None and first["arm_b"] == "real":
        runs = (
            f"mean over an arm's {first['n_runs_a']} datasets minus mean over the "
            f"{first['n_runs_b']} real-data seeds"
        )
    elif runs is None:
        runs = f"means over the {first['n_runs_a']} datasets of each arm"
    return (
        f"Each cell gives $\\Delta$ ({runs}) and its 95\\% interval from a paired "
        f"patient-level bootstrap of the test set with {first['replicates']:,} "
        "replicates, which also resamples the runs of each arm."
    )


def holm_text(
    labelled: bool,
    margin: float,
    family: str = f"the {cp.FAMILY_CELLS} cells of each comparison",
) -> str:
    if labelled:
        return (
            f"{GLYPHS['superior']} superior, {GLYPHS['non-inferior']} non-inferior "
            f"(margin {margin:g}), {GLYPHS['inferior']} inferior; no mark: "
            f"inconclusive. One-sided tests at {cp.ONE_SIDED_LEVEL:g}, p-values "
            f"Holm-adjusted over {family}."
        )
    return (
        f"{GLYPHS[DIFFERS]} two-sided p below {cp.TWO_SIDED_LEVEL:g} after Holm "
        f"adjustment over {family}."
    )


BORDERLINE_TEXT = (
    f"{BORDERLINE_GLYPH} Borderline: an adjusted p-value within "
    f"{cp.BORDERLINE_ERRORS} Monte-Carlo standard errors of its level."
)


def contrast_rows(
    rows: pd.DataFrame, sizes: Sequence, size_label: Callable, means: bool = False
) -> list:
    """
    One table row per size of a family's `rows`: its `contrast_cell` per task, with
    the mean of the first arm when `means`.
    """
    by_cell = {(r["size"], r["task"]): r for _, r in rows.iterrows()}
    return [
        " & ".join(
            [size_label(size)]
            + [
                contrast_cell(
                    *by_cell[size, task][["delta", "ci_low", "ci_high", "mark"]],
                    by_cell[size, task]["borderline"],
                    by_cell[size, task]["mean_a"] if means else None,
                )
                for task in sp.TASKS
            ]
        )
        for size in sizes
    ]


def contrast_table(cells: pd.DataFrame, label: str) -> str:
    """
    A table of `contrast_cells` against real or between synthetic arms: one block
    per family, sizes by tasks.
    """
    first = cells.iloc[0]
    metric, vs_real = first["metric"], first["arm_b"] == "real"
    labelled = cp.is_labelled(metric, first["arm_b"])
    blocks = [
        (
            family_title(*rows.iloc[0][["arm_a", "arm_b"]]),
            contrast_rows(rows, sp.SIZES, sp._size_label),
        )
        for _, rows in cells.groupby("family", sort=False)
    ]
    what = (
        "of each synthetic arm against real data"
        if vs_real
        else "between pairs of synthetic arms"
    )
    sentences = [
        f"{METRIC_LABELS[metric]} contrasts {what}, per task (C1--C5) and "
        "number of synthetic training patients; $\\Delta$ is the first arm minus "
        "the second.",
        bootstrap_text(cells),
        holm_text(labelled, first["margin"]),
        "Intervals are not adjusted"
        + (", so one can exclude zero without a label." if labelled else "."),
    ]
    if cells["borderline"].any():
        sentences.append(BORDERLINE_TEXT)
    return latex_table(
        "@{}l" + "c" * len(sp.TASKS) + "@{}",
        task_header("Size"),
        blocks,
        " ".join(sentences),
        label,
    )


def augment_size_label(size) -> str:
    return "Real" if str(size) == "real" else sp._size_label(int(size))


def augment_table(cells: pd.DataFrame) -> str:
    """
    ``tab_augment``: `augment_data` as one block per arm, sizes by tasks, each title
    giving the arm's runs and the cells of its Holm family.
    """
    cells = cells.assign(size=cells["size"].astype(str))
    blocks = []
    for _, rows in cells.groupby("family", sort=False):
        first = rows.iloc[0]
        unit = "seeds" if first["arm_a"] in cp.REAL_SIZED_ARMS else "datasets"
        title = (
            f"{family_title(first['arm_a'], first['arm_b'])} ({first['n_runs_a']} "
            f"{unit}; Holm over {first['family_cells']} cells)"
        )
        sizes = list(dict.fromkeys(rows["size"]))
        blocks.append((title, contrast_rows(rows, sizes, augment_size_label)))
    first = cells.iloc[0]
    runs = (
        "mean over an arm's runs minus mean over the "
        f"{first['n_runs_b']} real-data seeds"
    )
    sentences = [
        "AUROC contrasts against real data of simple augmentations of the "
        "training patients and of training on real and synthetic patients "
        "together, per task (C1--C5) and number of patients drawn (patient "
        "bootstrap, input jitter) or added to the real ones (real data plus a "
        "synthetic arm); Real: the size of the real training set. $\\Delta$ is the "
        "first arm "
        "minus the second.",
        bootstrap_text(cells, runs),
        holm_text(
            True,
            first["margin"],
            "the cells of each comparison (in its title), fewer than the "
            f"{cp.FAMILY_CELLS} of Table~\\ref{{tab:s-contrasts-auroc}}",
        ),
        "Intervals are not adjusted.",
    ]
    if cells["borderline"].any():
        sentences.append(BORDERLINE_TEXT)
    return latex_table(
        "@{}l" + "c" * len(sp.TASKS) + "@{}",
        task_header("Size"),
        blocks,
        " ".join(sentences),
        "tab:s-augment",
    )


def main_contrast_table(cells: pd.DataFrame) -> str:
    """
    ``tab_contrasts_main_baselines``: Δ AUROC against real with marks at
    `SUMMARY_SIZES`, one block per arm, named in the first column (`ARM_CELLS`).
    """
    blocks, counts = [], []
    for family, rows in cells.groupby("family", sort=False):
        arm = rows.iloc[0]["arm_a"]
        names = ARM_CELLS[arm]
        by_cell = {(r["size"], r["task"]): r for _, r in rows.iterrows()}
        lines = [
            " & ".join(
                [names[i] if i < len(names) else "", sp._size_label(size)]
                + [
                    marked(
                        f"${signed(by_cell[size, task]['delta'])}$",
                        by_cell[size, task]["mark"],
                        boxed=True,
                    )
                    for task in sp.TASKS
                ]
            )
            for i, size in enumerate(SUMMARY_SIZES)
        ]
        blocks.append((None, lines))
        numbers = " / ".join(
            str(rows.iloc[0][f"n_{label.replace('-', '_')}"]) for label in LABELS
        )
        counts.append(f"{name_in_text(arm)} {numbers}")
    caption = (
        "AUROC of each synthetic arm minus that of real data ($\\Delta$), per task, "
        f"for {summary_sizes_text()} synthetic training patients. "
        f"{holm_text(True, cells.iloc[0]['margin'])} Labels over all "
        f"{cp.FAMILY_CELLS} cells ({len(sp.SIZES)} sizes; "
        + " / ".join(LABELS)
        + "): "
        + "; ".join(counts)
        + ". 95\\% intervals for every size: \\suppref{S6}. Each TimeDiff and Health "
        "Gym dataset uses the prompts of the matching random-prompt dataset."
    )
    return latex_table(
        "@{}ll" + "c" * len(sp.TASKS) + "@{}",
        "Arm & " + task_header("Size"),
        blocks,
        caption,
        "tab:contrasts",
        font=r"\footnotesize",
        placement="t",
    )


def name_in_text(arm: str) -> str:
    """`ARM_NAMES[arm]` inside a sentence: lower case, but for the baselines' names."""
    name = ARM_NAMES[arm]
    return name if arm in BASELINE_ARMS else name.lower()


def one_value(values: pd.Series, what: str):
    """The single value of `values`, which a caption states once."""
    unique = values.unique()
    if len(unique) != 1:
        raise ValueError(f"{what}: {sorted(unique)}; the caption states one")
    return unique[0]


def auroc_means_table(points: pd.DataFrame) -> str:
    """
    ``tab_auroc_means_g1``: mean and 95% interval per arm, size and task, the γ = 1
    arm after the γ = 4 one.
    """
    blocks = []
    for arm in ["real"] + synthetic_arms(points):
        lines = []
        for size, group in points[points["arm"] == arm].groupby("size", sort=False):
            by_task = group.set_index("task")
            first = ARM_NAMES[arm] if size == "real" else sp._size_label(int(size))
            cells = [
                "{:.3f} [{:.3f}, {:.3f}]".format(
                    *by_task.loc[task, ["mean", "ci_low", "ci_high"]]
                )
                for task in sp.TASKS
            ]
            lines.append(" & ".join([first] + cells))
        blocks.append((None if arm == "real" else ARM_NAMES[arm], lines))
    real = points["arm"] == "real"
    caption = (
        "AUROC on the test set per training set and task: mean over the runs of a "
        f"cell ({one_value(points.loc[~real, 'n_runs'], 'synthetic runs')} synthetic "
        f"datasets; real data: {one_value(points.loc[real, 'n_runs'], 'real runs')} "
        "seeds) and its 95\\% interval from a patient-level bootstrap of the test set "
        f"with {one_value(points['replicates'], 'replicates'):,} replicates, which "
        "also resamples the runs. Our conditioned arms use $\\gamma = 4$, except the "
        "block marked $\\gamma = 1$, which has the same prompts and noise "
        f"({G1_SECTION}). TimeDiff and Health Gym take the prompts of the "
        "random-prompt dataset with the same index."
    )
    return latex_table(
        "@{}l" + "c" * len(sp.TASKS) + "@{}",
        task_header("Size"),
        blocks,
        caption,
        "tab:s-auroc-means",
        spacing=r"\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{0.95}",
    )


CONTRASTS_LABEL = "tab:s-contrasts-auroc"  # the first table of auroc_contrast_tables


def auroc_contrast_tables(cells: pd.DataFrame) -> str:
    """
    ``tab_contrasts_auroc_baselines_g1``: the `contrast_table` of our arms against
    real, then `other_arms_table` of the γ = 1 arm and the baselines.
    """
    ours = cells["arm_a"].isin(sp.SYNTHETIC_ARMS)
    return (
        contrast_table(cells[ours], CONTRASTS_LABEL)
        + "\n"
        + other_arms_table(cells[~ours])
    )


def other_arms_table(cells: pd.DataFrame) -> str:
    """
    AUROC against real of the γ = 1 arm and the baselines (`contrast_cells` with
    means): the real arm's means, then one block per arm, sizes by tasks, each cell
    giving the arm's mean and Δ with its marks over its 95% interval.
    """
    real = cells.groupby("task")["mean_b"].first()
    blocks = [
        (None, [" & ".join([ARM_NAMES["real"]] + [f"{real[t]:.3f}" for t in sp.TASKS])])
    ]
    for _, rows in cells.groupby("family", sort=False):
        title = family_title(*rows.iloc[0][["arm_a", "arm_b"]])
        blocks.append((title, contrast_rows(rows, sp.SIZES, sp._size_label, True)))
    caption = (
        "AUROC against real data of random prompts without guidance ($\\gamma = 1$) "
        "and of the two baselines. Each cell gives the mean over the "
        f"{one_value(cells['n_runs_a'], 'runs')} datasets and $\\Delta$ (arm minus "
        "real data), with the 95\\% interval of $\\Delta$ below. Marks, tests and "
        f"intervals are those of Table~\\ref{{{CONTRASTS_LABEL}}}. Random prompts at "
        "$\\gamma = 1$ use the same prompts and noise as at $\\gamma = 4$ "
        f"({G1_SECTION}). TimeDiff and Health Gym generate each dataset from the "
        "prompts of the dataset of the random-prompt arm with the same index."
    )
    return latex_table(
        "@{}l" + "c" * len(sp.TASKS) + "@{}",
        task_header("Size"),
        blocks,
        caption,
        "tab:s-contrasts-auroc-baselines",
    )


def prevalence_table(table: pd.DataFrame) -> str:
    """
    ``tab_prevalence_g1``: positive rate of the training sets, mean (std), the γ = 1
    arm after the γ = 4 one.
    """
    blocks = []
    for arm in ["real"] + synthetic_arms(table):
        rows = table[table["arm"] == arm]
        lines = []
        for size, group in rows.groupby("size", sort=False):
            by_task = group.set_index("task")
            if arm == "real":
                cells = [f"{by_task.loc[t, 'mean']:.3f}" for t in sp.TASKS]
                lines.append(" & ".join([ARM_NAMES[arm]] + cells))
            else:
                cells = [
                    f"{by_task.loc[t, 'mean']:.3f} ({by_task.loc[t, 'std']:.3f})"
                    for t in sp.TASKS
                ]
                lines.append(" & ".join([sp._size_label(int(size))] + cells))
        blocks.append((None if arm == "real" else ARM_NAMES[arm], lines))
    runs = table.loc[table["arm"] != "real", "n_runs"].unique()
    caption = (
        "Share of positive training snapshots per task: in the real training set, "
        "and in the synthetic training sets of each arm and size as mean (standard "
        f"deviation) over the {'/'.join(map(str, runs))} datasets of each cell. Our "
        "conditioned arms use $\\gamma = 4$, except the block marked $\\gamma = 1$ "
        f"({G1_SECTION})."
    )
    return latex_table(
        "@{}l" + "c" * len(sp.TASKS) + "@{}",
        task_header("Training set"),
        blocks,
        caption,
        "tab:s-prevalence",
    )


def calibration_table(table: pd.DataFrame) -> str:
    """
    ``tab_calibration``: ECE (mean ± std over runs) and CITL (mean and interval), each
    in a panel with the real arm first and each synthetic arm's sizes under its name.
    """

    def panel(title: str, cell: Callable[[pd.Series], str]) -> List[str]:
        rows = [rf"& \multicolumn{{{len(sp.TASKS)}}}{{c}}{{{title}}}"]
        previous = None
        for (arm, size), group in table.groupby(["arm", "size"], sort=False):
            if size == "real":
                first = ARM_NAMES[arm]
            else:
                if arm != previous:
                    rows.append(subheader(ARM_NAMES[arm], len(sp.TASKS) + 1))
                first = sp._size_label(int(size))
            previous = arm
            by_task = group.set_index("task")
            rows.append(" & ".join([first] + [cell(by_task.loc[t]) for t in sp.TASKS]))
        return rows

    ece = panel(
        "Expected calibration error, mean $\\pm$ standard deviation",
        lambda r: f"{r['ece_mean']:.3f} $\\pm$ {r['ece_std']:.3f}",
    )
    citl = panel(
        "Calibration-in-the-large, mean and 95\\% interval",
        lambda r: contrast_cell(
            r["citl_mean"], r["citl_ci_low"], r["citl_ci_high"], "", False
        ),
    )
    caption = (
        "Calibration on the test set of the real arm and of each of our arms at "
        f"$\\gamma = 4$ at {summary_sizes_text()} synthetic training patients. Expected "
        f"calibration error (ECE, {cp.CALIBRATION_BINS} equal-mass bins of a run's "
        "predictions): mean $\\pm$ standard deviation over the runs of a group. "
        "Calibration-in-the-large "
        "(mean predicted probability minus observed rate; positive: risk "
        "over-predicted): mean over the runs of a group and its 95\\% interval from "
        "the paired patient-level bootstrap."
    )
    return latex_table(
        "@{}l" + "c" * len(sp.TASKS) + "@{}",
        task_header(""),
        [(None, ece), (None, citl)],
        caption,
        "tab:s-calibration",
    )


# --- Visits ----------------------------------------------------------------------


def visit_bins(visit_counts: pd.DataFrame, split: str = "train") -> pd.DataFrame:
    """
    The bins of `split` in ``visit_counts.csv`` up to the first that is not a single
    number of visits with a published count of at least `MIN_PATIENTS`; that bin
    and every later one pool into one open bin ("≥ N"), whose count is their sum, or
    `WITHHELD` if one of them is withheld. Raises if a bin to draw holds fewer than
    `MIN_PATIENTS` patients.
    """
    rows = visit_counts[visit_counts["split"] == split].reset_index(drop=True)
    patients = pd.to_numeric(rows["patients"], errors="coerce")
    single = (rows["max_visits"] == rows["min_visits"]) & (patients >= MIN_PATIENTS)
    tail = int(np.argmin(single)) if not single.all() else len(rows)
    bins = [
        (split, int(visits), int(visits), str(int(visits)), int(count))
        for visits, count in zip(rows["min_visits"][:tail], patients[:tail])
    ]
    if tail < len(rows):
        pooled = patients[tail:]
        start = int(rows["min_visits"][tail])
        count = WITHHELD if pooled.isna().any() else int(pooled.sum())
        bins.append((split, start, pd.NA, f"≥{start}", count))
    if any(count != WITHHELD and count < MIN_PATIENTS for *_, count in bins):
        raise ValueError(f"a bin of {split} holds fewer than {MIN_PATIENTS} patients")
    columns = ["split", "min_visits", "max_visits", "label", "patients"]
    return pd.DataFrame(bins, columns=columns).astype({"max_visits": "Int64"})


def visits_data(final_dir: Path) -> pd.DataFrame:
    return visit_bins(pd.read_csv(final_dir / VISITS_FILE, dtype={"patients": str}))


def plot_visits(bins: pd.DataFrame) -> Figure:
    """Training patients per bin of visits, a withheld bin marked as such."""
    fig, ax = plt.subplots(figsize=(SUPPLEMENT_WIDTH, 4.8 * CM), layout="constrained")
    x = np.arange(len(bins))
    withheld = (bins["patients"].astype(str) == WITHHELD).to_numpy()
    counts = pd.to_numeric(bins["patients"], errors="coerce").to_numpy()
    ax.bar(x[~withheld], counts[~withheld], width=0.7, color=ARM_COLOURS["real"])
    for xi in x[withheld]:
        ax.text(xi, 0, WITHHELD, rotation=90, ha="center", va="bottom", color=INK_MUTED)
    ax.set_xticks(x, labels=bins["label"])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, len(bins) - 0.4)
    ax.yaxis.grid(True)
    ax.set_xlabel("Visits per patient")
    ax.set_ylabel("Training patients")
    return fig


# --- Items -----------------------------------------------------------------------


@dataclass(frozen=True)
class Item:
    """
    `data` reads the values of an item from the final dir; `render` draws them, as a
    Figure (written as PDF) or LaTeX source (a ``.tex`` table).
    """

    data: Callable[[Path], pd.DataFrame]
    render: Callable[[pd.DataFrame], Union[Figure, str]]


ITEMS: Dict[str, Item] = {
    "fig_adherence_timing": Item(
        partial(timing_data, names=list(FIGURE_PROMPT_SETS)), plot_adherence_timing
    ),
    "tab_timing": Item(partial(timing_data, names=list(PROMPT_SETS)), timing_table),
    "fig_prognosis_auroc_baselines": Item(
        partial(prognosis_data, metric="auroc", extra=BASELINE_ARMS),
        partial(plot_prognosis, metric="auroc"),
    ),
    **{
        f"fig_prognosis_{metric}": Item(
            partial(prognosis_data, metric=metric),
            partial(plot_prognosis, metric=metric),
        )
        for metric in SECONDARY_METRICS
    },
    "tab_auroc_means_g1": Item(
        partial(prognosis_data, metric="auroc", extra=OTHER_ARMS), auroc_means_table
    ),
    "tab_contrasts_main_baselines": Item(main_contrast_data, main_contrast_table),
    "tab_contrasts_auroc_baselines_g1": Item(
        partial(contrast_data, metric="auroc", extra=OTHER_ARMS, means=True),
        auroc_contrast_tables,
    ),
    "tab_contrasts_auroc_arms": Item(
        partial(contrast_data, metric="auroc", vs_real=False),
        partial(contrast_table, label="tab:s-contrasts-auroc-arms"),
    ),
    "tab_calibration": Item(calibration_data, calibration_table),
    "fig_reliability": Item(reliability_data, plot_reliability),
    "tab_prevalence_g1": Item(prevalence_data, prevalence_table),
    "tab_augment": Item(augment_data, augment_table),
    "fig_visits": Item(visits_data, plot_visits),
}


def build(name: str, final_dir: Path, out_dir: Path, data_dir: Path) -> Path:
    """
    Write item `name`'s values to ``<data_dir>/<name>.csv``, read them back (so the
    item shows exactly that file) and write the item to `out_dir`.
    """
    item = ITEMS[name]
    data_path = data_dir / f"{name}.csv"
    item.data(final_dir).to_csv(data_path, index=False)
    output = item.render(pd.read_csv(data_path, keep_default_na=False))
    if isinstance(output, Figure):
        path = out_dir / f"{name}.pdf"
        output.savefig(path)
        plt.close(output)
    else:
        path = out_dir / f"{name}.tex"
        path.write_text(output)
    return path


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--final-dir",
        type=Path,
        default=RESULTS_DIR,
        help="the root of the results, as scripts 01-11 write it (default: "
        "$CT_PFLOW_RESULTS, else %(default)s)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="where the figures and tables go (default: <final-dir>/paper)",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="where the values of each item go (default: <final-dir>/paper_data)",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=list(ITEMS),
        metavar="ITEM",
        help="build these items only, of: %(choices)s",
    )
    args = parser.parse_args(argv)
    args.out_dir = args.out_dir or args.final_dir / "paper"
    args.data_dir = args.data_dir or args.final_dir / "paper_data"
    return args


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    args.data_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(style()):
        for name in args.only or ITEMS:
            path = build(name, args.final_dir, args.out_dir, args.data_dir)
            print(f"Wrote {path} and {args.data_dir / name}.csv")


if __name__ == "__main__":
    main()
