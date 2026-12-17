"""
Build the train and test CSVs, with and without the events column, from the BRAINTEASER
snapshot file.

This ports the two notebooks that built the submitted data into one script:
`preprocessing.ipynb` of the earlier PatientFlow repository (static fills, ALSFRS-R fill,
column drops, patient split) and `events_preprocessing.ipynb` of the submitted version
(commit c7d4e0a; the events column). The submitted data came from
``snapshots_critical_C1.csv``, although the saved notebook reads
``snapshots_independent.csv``.

Two switches choose how missing values are filled:

- ``--height-weight-mean``: Height and Weight take the snapshot mean of the train patients
  (``train``, the default) or of all patients (``cohort``, as the notebook did, so test
  patients informed the statistic). Both splits get the same value.
- ``--alsfrs-fill``: within each patient, the ALSFRS-R items carry the last observation
  forward (``forward``) or are then also back-filled from the first later observation
  (``forward-backward``, the default, as the notebook did, so a leading missing visit
  took a future value). What stays missing becomes -1.

Every other fill is the notebook's constant: 0 for Age_onset and "Unknown" for the
categorical columns. The defaults, ``train`` with ``forward-backward``, give the
paper's build (``$CT_PFLOW_DATA/builds/backfill``); ``cohort`` with
``forward-backward`` rebuilds the submitted data.

The patients of each split are the REFs of ``--split-from`` (default
``$CT_PFLOW_DATA``, whose restricted ``train.csv`` and ``test.csv`` hold the submitted
data), so the split does not depend on the scikit-learn version; ``build.json``
records whether ``train_test_split(test_size=0.1, random_state=42)``, as in the
notebook, still gives the same split (for the paper's build it does not, so the REF
lists are the split).

Writes ``train.csv``, ``test.csv``, ``train_events.csv``, ``test_events.csv`` and
``build.json`` (settings, SHA-1 of the input, of the split files and of each output,
git state) to ``--out-dir``, and prints how many cells each fill rule filled, per split
and column. Counts that involve fewer than 5 patients are shown as "<5". The snapshot
file is ``--snapshots`` (default ``$CT_PFLOW_SNAPSHOTS``).

Examples (the paper's build; the build without back-fill that ``endpoint_counts.py``
compares it with; the submitted data)::

    python preprocessing_notebooks/build_dataset.py --out-dir data/builds/backfill
    python preprocessing_notebooks/build_dataset.py --alsfrs-fill forward \\
        --out-dir data/builds/forward
    python preprocessing_notebooks/build_dataset.py --height-weight-mean cohort \\
        --out-dir data/builds/legacy
"""

import argparse
import hashlib
import json
import sys
import warnings
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ct_patientflow.paths import DATA_DIR, SNAPSHOTS  # noqa: E402
from ct_patientflow.provenance import git_state  # noqa: E402

DEFAULT_SNAPSHOTS = SNAPSHOTS
DEFAULT_SPLIT_FROM = DATA_DIR
SPLITS = ("train", "test")

UNKNOWN_FILLED = (
    "Gender",
    "Ethnicity",
    "NIV",
    "Tracheostomy",
    "PEG",
    "UMNvsLMN",
    "Onset",
    "Limb_O",
    "Limbs_Impairment",
    "Limbs_Side",
    "Weightloss_>10%",
    "ALS_familiar_history",
    "Ever_smoked",
    "Blood_hypertension",
    "Diabetes",
    "Dyslipidemia",
    "Thyroid",
    "Autoimmune",
    "Stroke",
    "Cardiac_disease",
    "Primary_cancer",
    "SOD1 Mutation",
    "C9orf72",
    "TARDBP mutation",
    "FUS mutation",
)
CONSTANT_FILLS = {"Age_onset": 0, **{column: "Unknown" for column in UNKNOWN_FILLED}}
MEAN_FILLED = ("Height (m)", "Weight")
ITEMS = tuple(f"P{i}" for i in range(1, 13))
# The notebook also drops the ALSFRS-R sums and MITOS stage, which the C1 file lacks.
DROPPED = (
    "Birth_year",
    "Date_NIV",
    "Date_PEG",
    "DateOf1stSymptoms",
    "DateOfDiagnosis",
    "progRate1",
    "progRate2",
    "progRate3",
    "Date_Critical",
    "old10",
    "%FVC",
    "firstDate",
    "lastDate",
)
# Event: (items, highest score). The event occurs at a patient's first snapshot in which
# any of its items scores from 0 to that score; -1 (missing) never counts.
EVENTS = {
    "C1": (("P12",), 3),
    "C2": (("P1",), 1),
    "C3": (("P3",), 2),
    "C4": (("P5", "P6"), 1),
    "C5": (("P8",), 1),
}

Masks = Dict[Tuple[str, str], pd.Series]


def sha1(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def load_snapshots(path: Path) -> pd.DataFrame:
    """
    Returns the snapshots ordered by patient (each patient's rows in file order), with
    the notebook's clean-up of the gene columns.
    """
    snapshots = pd.read_csv(path).sort_values("REF", kind="stable", ignore_index=True)
    sod1 = snapshots["SOD1 Mutation"].str.rstrip()
    snapshots["SOD1 Mutation"] = sod1.mask(sod1.str.lower() == "no", "no")
    snapshots["C9orf72"] = snapshots["C9orf72"].str.lower()
    snapshots["TARDBP mutation"] = snapshots["TARDBP mutation"].str.rstrip()
    return snapshots


def reference_split(split_from: Path, refs: pd.Series) -> pd.Series:
    """
    Returns, per snapshot, whether its patient is in the train split of `split_from`.
    Raises if the two splits of `split_from` overlap or do not cover `refs`.
    """
    train, test = (
        set(pd.read_csv(split_from / f"{split}.csv", usecols=["REF"])["REF"])
        for split in SPLITS
    )
    patients = set(refs)
    if train & test or train | test != patients:
        raise ValueError(
            f"the splits in {split_from} ({len(train)} / {len(test)} patients, "
            f"{len(train & test)} in both) do not partition the {len(patients)} patients"
        )
    return refs.isin(train)


def matches_notebook_split(refs: pd.Series, is_train: pd.Series) -> bool:
    """Whether the notebook's `train_test_split` of the patients gives this split."""
    train, _ = train_test_split(sorted(set(refs)), test_size=0.1, random_state=42)
    return set(train) == set(refs[is_train])


def fill_constants(snapshots: pd.DataFrame) -> Masks:
    """Fills `CONSTANT_FILLS` in place; returns the mask of the filled cells per column."""
    masks = {}
    for column, value in CONSTANT_FILLS.items():
        masks[column, "constant"] = snapshots[column].isna()
        snapshots[column] = snapshots[column].fillna(value)
    return masks


def fill_means(snapshots: pd.DataFrame, is_train: pd.Series, statistic: str) -> Masks:
    """
    Fills Height and Weight in place with their snapshot mean over the train patients
    (`statistic` "train") or over all patients ("cohort"); returns the filled masks.
    """
    basis = snapshots if statistic == "cohort" else snapshots[is_train]
    masks = {}
    for column in MEAN_FILLED:
        masks[column, "mean"] = snapshots[column].isna()
        snapshots[column] = snapshots[column].fillna(basis[column].mean())
    return masks


def fill_items(snapshots: pd.DataFrame, alsfrs_fill: str) -> Masks:
    """
    Fills `ITEMS` in place within each patient: forward, then (`alsfrs_fill`
    "forward-backward") backward, then -1. Returns the masks of the cells each rule filled.
    """
    by = snapshots["REF"]
    raw = snapshots[list(ITEMS)]
    forward = raw.groupby(by).ffill()
    filled = (
        forward.groupby(by).bfill() if alsfrs_fill == "forward-backward" else forward
    )
    masks = {}
    for column in ITEMS:
        masks[column, "forward"] = raw[column].isna() & forward[column].notna()
        masks[column, "backward"] = forward[column].isna() & filled[column].notna()
        masks[column, "-1"] = filled[column].isna()
    snapshots[list(ITEMS)] = filled.fillna(-1)
    return masks


def add_events(snapshots: pd.DataFrame) -> pd.DataFrame:
    """
    Returns a copy of `snapshots` with the events column: per snapshot, the list of
    `EVENTS` that occur there for the first time in its patient, in `EVENTS` order.
    """
    first = {}
    for event, (items, highest) in EVENTS.items():
        scores = snapshots[list(items)]
        hit = (scores.ge(0) & scores.le(highest)).any(axis=1)
        first[event] = hit & (hit.groupby(snapshots["REF"]).cumsum() == 1)
    first = pd.DataFrame(first)
    out = snapshots.copy()
    out["events"] = [[e for e, f in zip(EVENTS, row) if f] for row in first.to_numpy()]
    return out


def fill_counts(masks: Masks, refs: pd.Series, is_train: pd.Series) -> pd.DataFrame:
    """
    Returns the number of cells and of patients each rule filled, per column and split;
    counts that involve 1 to 4 patients are replaced by "<5".
    """
    rows = []
    for (column, rule), mask in masks.items():
        row = {"column": column, "rule": rule}
        for split, in_split in zip(SPLITS, (is_train, ~is_train)):
            cells = mask & in_split
            patients = refs[cells].nunique()
            small = 0 < patients < 5
            row[f"{split} cells"] = "<5" if small else int(cells.sum())
            row[f"{split} patients"] = "<5" if small else patients
        rows.append(row)
    return pd.DataFrame(rows)


def build(
    snapshots: pd.DataFrame, is_train: pd.Series, statistic: str, alsfrs_fill: str
) -> Tuple[Dict[str, pd.DataFrame], pd.DataFrame]:
    """
    Fills, drops and splits `snapshots` (as from `load_snapshots`). Returns the four
    output frames by file stem and the fill counts.
    """
    snapshots = snapshots.copy()
    snapshots["medianDate"] = pd.to_datetime(snapshots["medianDate"], format="%d/%m/%Y")
    # The ALSFRS-R fill relies on each patient's rows being in visit order.
    if (snapshots.groupby("REF")["medianDate"].diff() < pd.Timedelta(0)).any():
        raise ValueError("medianDate decreases within a patient")
    masks = {
        **fill_constants(snapshots),
        **fill_means(snapshots, is_train, statistic),
        **fill_items(snapshots, alsfrs_fill),
    }
    counts = fill_counts(masks, snapshots["REF"], is_train)
    snapshots = snapshots.drop(columns=list(DROPPED))
    if snapshots.isna().any().any():
        raise ValueError("missing values remain after the fills")
    outputs = {}
    for split, in_split in zip(SPLITS, (is_train, ~is_train)):
        outputs[split] = snapshots[in_split].reset_index(drop=True)
        outputs[f"{split}_events"] = add_events(outputs[split])
    return outputs, counts


def main(args: argparse.Namespace) -> None:
    snapshots = load_snapshots(args.snapshots)
    is_train = reference_split(args.split_from, snapshots["REF"])
    same_split = matches_notebook_split(snapshots["REF"], is_train)
    print(f"train_test_split(seed 42) gives the reference split: {same_split}")
    outputs, counts = build(
        snapshots, is_train, args.height_weight_mean, args.alsfrs_fill
    )
    print(counts.to_string(index=False))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    outputs_sha1 = {}
    for stem, frame in outputs.items():
        path = args.out_dir / f"{stem}.csv"
        frame.to_csv(path, index=False)
        outputs_sha1[path.name] = sha1(path)
        print(f"{path.name}: {len(frame)} snapshots, {frame['REF'].nunique()} patients")
    record = {
        "settings": {
            "snapshots": str(args.snapshots.resolve()),
            "split_from": str(args.split_from.resolve()),
            "height_weight_mean": args.height_weight_mean,
            "alsfrs_fill": args.alsfrs_fill,
        },
        "snapshots_sha1": sha1(args.snapshots),
        "split_from_sha1": {
            f"{split}.csv": sha1(args.split_from / f"{split}.csv") for split in SPLITS
        },
        "split_matches_train_test_split": same_split,
        "outputs_sha1": outputs_sha1,
        **git_state([str(Path(__file__).resolve().relative_to(REPO_ROOT))]),
    }
    (args.out_dir / "build.json").write_text(json.dumps(record, indent=2) + "\n")
    print(f"Wrote {args.out_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--snapshots", type=Path, default=DEFAULT_SNAPSHOTS)
    parser.add_argument(
        "--split-from",
        type=Path,
        default=DEFAULT_SPLIT_FROM,
        help="directory whose train.csv and test.csv give the patients of each split",
    )
    parser.add_argument(
        "--height-weight-mean", choices=("train", "cohort"), default="train"
    )
    parser.add_argument(
        "--alsfrs-fill",
        choices=("forward", "forward-backward"),
        default="forward-backward",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    return parser.parse_args()


if __name__ == "__main__":
    # pandas prints data values in this warning.
    warnings.filterwarnings(
        "ignore", "Setting an item of incompatible dtype", FutureWarning
    )
    main(parse_args())
