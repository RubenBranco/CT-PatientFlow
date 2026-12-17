"""Endpoint counts per task and split of the real data, with small cells withheld.

For every task C1-C5 and both splits of the real arm (the WithEvents train and test
sets that ``run_prognosis.py`` builds), this script counts:

- patients: those with no usable snapshot, either because the endpoint item is
  never observed (missing at every visit) or because the event is already at their
  first snapshot; those contributing at least one snapshot; those with a positive
  snapshot;
- snapshots, positives, prevalence, and the snapshots at or after the event (not
  used);
- the windows that ``--exclude-censored`` drops (no event and under ``K_DAYS`` days
  of follow-up);
- snapshots, prevalence and contributing patients with censored windows excluded
  (the final setting). Censoring drops only windows without an event, so positives
  and patients with a positive are the same either way and appear once.

The counts are taken on the final build (``builds/backfill``) and, as a difference,
against a reference build of the same patients (``builds/forward``, no back-fill of
the ALSFRS-R items), which shows how back-fill moves events to the first snapshot.
The reference build's own counts are not published. Excluding static features
changes no count, so there is no switch for it.

A cell that describes 1 to ``MIN_PATIENTS`` - 1 patients is withheld, and so is a
cell whose patients differ from those of the same cell of another task of its split
by 1 to ``MIN_PATIENTS`` - 1 (``cross_task_linked``), and so are the cells that would
give either away (``withhold``); every withheld cell shows the same marker,
``WITHHELD``. Only the withheld table is written (``endpoint_counts.csv``,
with the builds' directories and ``build.json`` SHA-1s, the setting, git state and
code SHA-1s in ``endpoint_counts.json``) and printed. ``--no-withhold`` withholds
no cell.

Example::

    python evaluation_notebooks/endpoint_counts.py --out-dir /tmp/counts
"""

import argparse
import json
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
for path in (SCRIPT_DIR.parent, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from run_prognosis import (  # noqa: E402
    ENDPOINT_ITEMS,
    K_DAYS,
    TASKS,
    endpoint_dataset,
    load_data_modules,
)

from ct_patientflow.disclosure import MIN_PATIENTS, WITHHELD  # noqa: E402
from ct_patientflow.paths import BUILD_DIR, DATA_DIR, RESULTS_DIR  # noqa: E402
from ct_patientflow.provenance import build_sha1, git_state  # noqa: E402

SPLITS = ("train", "test")
DEFAULT_FINAL_DIR = BUILD_DIR
DEFAULT_REFERENCE_DIR = DATA_DIR / "builds" / "forward"
DEFAULT_OUT_DIR = RESULTS_DIR / "counts"
CODE_FILES = (
    "evaluation_notebooks/endpoint_counts.py",
    "evaluation_notebooks/run_prognosis.py",
    "ct_patientflow/data.py",
    "ct_patientflow/disclosure.py",
)
# Rows of `withhold`: the final build's counts, their difference from the
# reference build's, and the reference build's (never published).
FINAL, DIFFERENCE, REFERENCE = "final", "difference", "reference"

# Per-patient counts. The patient columns are 0 or 1 for each patient, the others
# count snapshots.
PATIENT_COLUMNS = (
    "patients",
    "item_never_observed",
    "event_at_first_snapshot",
    "no_usable_snapshot",
    "contributing_patients",
    "patients_with_positive",
    "contributing_patients_excl_censored",
    "patients_all_windows_censored",
)
COUNT_COLUMNS = PATIENT_COLUMNS + (
    "snapshots",
    "positives",
    "snapshots_at_or_after_event",
    "censored_windows",
    "snapshots_excl_censored",
)
# Counted but not published; they follow from the published columns, so they are
# protected like published cells.
HIDDEN_COLUMNS = ("patients_all_windows_censored",)
# Final-build cells that the prognosis results state anyway (the patients of each
# task's test set): not withheld for what they share with other tasks, nor taken
# as partners.
STATED_ELSEWHERE = {"test": ("contributing_patients_excl_censored",)}
OUTPUT_COLUMNS = (
    "patients",
    "item_never_observed",
    "event_at_first_snapshot",
    "no_usable_snapshot",
    "contributing_patients",
    "patients_with_positive",
    "snapshots",
    "positives",
    "prevalence",
    "snapshots_at_or_after_event",
    "censored_windows",
    "snapshots_excl_censored",
    "prevalence_excl_censored",
    "contributing_patients_excl_censored",
    "note",
)
# (numerator, denominator) of each prevalence column.
PREVALENCES = {
    "prevalence": ("positives", "snapshots"),
    "prevalence_excl_censored": ("positives", "snapshots_excl_censored"),
}
# Identities that hold for every patient, so also for the counts of a build and for
# the difference between two builds: the first column is the sum of the others.
IDENTITIES = (
    ("no_usable_snapshot", "item_never_observed", "event_at_first_snapshot"),
    ("patients", "no_usable_snapshot", "contributing_patients"),
    (
        "contributing_patients",
        "contributing_patients_excl_censored",
        "patients_all_windows_censored",
    ),
    ("snapshots", "snapshots_excl_censored", "censored_windows"),
)


def patient_counts(
    frame: pd.DataFrame,
    task: int,
    patient_idx: np.ndarray,
    labels: np.ndarray,
    kept_idx: np.ndarray,
    kept_labels: np.ndarray,
) -> pd.DataFrame:
    """
    The `COUNT_COLUMNS` of each patient (one row per `REF` of `frame`, the
    `sample_to_df` frame) for `task`, read off the snapshots that
    `df_to_endpoint_tensor_dataset` built from `frame`: the patient (`REF`) and
    label of each snapshot without `exclude_censored` (`patient_idx`, `labels`) and
    with it (`kept_idx`, `kept_labels`).

    A patient whose endpoint item is missing (code 0) at every visit gets no
    snapshot, and so does one at the endpoint from the first visit; one who reaches
    the endpoint at visit w gets the w earlier prefixes, and one who never reaches
    it gets every prefix.
    """
    refs = pd.Index(np.unique(frame["REF"]), name="REF")
    visits = frame.groupby("REF").size().reindex(refs).to_numpy()
    never = (frame[ENDPOINT_ITEMS[task]] == 0.0).all(axis=1).groupby(frame["REF"])
    never = never.all().reindex(refs).to_numpy(dtype=bool)

    def per_patient(idx: np.ndarray, weights: np.ndarray) -> np.ndarray:
        idx = np.asarray(idx, dtype=np.int64)
        assert np.isin(idx, refs).all(), "a snapshot of an unknown patient"
        sums = pd.Series(np.asarray(weights, dtype=np.int64)).groupby(idx).sum()
        return sums.reindex(refs, fill_value=0).to_numpy()

    for values in (labels, kept_labels):
        assert np.isin(values, (0, 1)).all(), "labels must be 0 or 1"
    snapshots = per_patient(patient_idx, np.ones(len(patient_idx)))
    positives = per_patient(patient_idx, labels)
    kept = per_patient(kept_idx, np.ones(len(kept_idx)))
    assert (snapshots <= visits).all() and not snapshots[never].any(), task
    assert (kept <= snapshots).all(), task
    # Censoring drops only windows without an event, so no positive.
    assert np.array_equal(per_patient(kept_idx, kept_labels), positives), task

    return pd.DataFrame(
        {
            "patients": 1,
            "item_never_observed": never,
            "event_at_first_snapshot": ~never & (snapshots == 0),
            "no_usable_snapshot": snapshots == 0,
            "contributing_patients": snapshots > 0,
            "patients_with_positive": positives > 0,
            "contributing_patients_excl_censored": kept > 0,
            "patients_all_windows_censored": (snapshots > 0) & (kept == 0),
            "snapshots": snapshots,
            "positives": positives,
            "snapshots_at_or_after_event": np.where(never, 0, visits - snapshots),
            "censored_windows": snapshots - kept,
            "snapshots_excl_censored": kept,
        },
        index=refs,
    ).astype(np.int64)


def split_counts(module, split: str, task: int) -> pd.DataFrame:
    """`patient_counts` of `task` on the `split` patients of `module`, keyed by the
    patient's tensor row."""
    tensors = (module.train_dataset if split == "train" else module.test_dataset)[:]
    dataset, patient_idx, frame = endpoint_dataset(module, *tensors, task)
    kept, kept_idx, _ = endpoint_dataset(module, *tensors, task, exclude_censored=True)
    return patient_counts(
        frame,
        task,
        patient_idx,
        dataset.tensors[3].numpy(),
        kept_idx,
        kept.tensors[3].numpy(),
    )


def _unknown(
    withheld: pd.DataFrame, support: pd.DataFrame, row: str, column: str
) -> bool:
    """Whether a reader lacks the cell: a reference cell, a hidden one or a withheld
    one, unless it describes no patient (then it is taken as known to be 0)."""
    if support.loc[row, column] == 0:
        return False
    return row == REFERENCE or column in HIDDEN_COLUMNS or withheld.loc[row, column]


def _add_partners(
    withheld: pd.DataFrame,
    protected: pd.DataFrame,
    values: pd.DataFrame,
    support: pd.DataFrame,
    row: str,
    keep: Sequence[str] = (),
) -> None:
    """
    Withholds, in `row`, the published cell with the smallest absolute value (not
    one of `keep`) of each identity whose only unknown cell is `protected` (must stay
    unknown), since subtraction would give that cell away; the partner is protected
    in turn. In the first identity this merges "item never observed" and "event at
    first snapshot" into "no usable snapshot" whenever either is small.
    """
    changed = True
    while changed:
        changed = False
        for identity in IDENTITIES:
            unknown = [c for c in identity if _unknown(withheld, support, row, c)]
            if len(unknown) != 1 or not protected.loc[row, unknown[0]]:
                continue
            candidates = [
                c
                for c in identity
                if c not in unknown
                and c not in HIDDEN_COLUMNS
                and c not in keep
                and support.loc[row, c] > 0
            ]
            partner = min(candidates, key=lambda c: abs(values.loc[row, c]))
            withheld.loc[row, partner] = protected.loc[row, partner] = True
            changed = True


def _check_unrecoverable(
    withheld: pd.DataFrame, support: pd.DataFrame, small: pd.DataFrame
) -> None:
    """
    Raises if a small cell of the final, difference or reference row follows from
    the published cells, the cells known to be 0, the identities in each row and
    final = difference + reference in each column: that is, if its unit vector lies
    in the span of those equations over the unknown cells.
    """
    rows = (FINAL, DIFFERENCE, REFERENCE)
    unknown = [
        (row, column)
        for row in rows
        for column in COUNT_COLUMNS
        if _unknown(withheld, support, row, column)
    ]
    position = {cell: i for i, cell in enumerate(unknown)}
    equations = [
        [(row, total, 1)] + [(row, part, -1) for part in parts]
        for row in rows
        for total, *parts in IDENTITIES
    ]
    equations += [
        [(FINAL, column, 1), (DIFFERENCE, column, -1), (REFERENCE, column, -1)]
        for column in COUNT_COLUMNS
    ]
    system = np.zeros((len(equations), len(unknown)))
    for i, terms in enumerate(equations):
        for row, column, sign in terms:
            if (row, column) in position:
                system[i, position[row, column]] = sign
    rank = np.linalg.matrix_rank(system)
    for cell in unknown:
        if small.loc[cell]:
            unit = np.eye(len(unknown))[position[cell]]
            if np.linalg.matrix_rank(np.vstack([system, unit])) == rank:
                raise RuntimeError(f"{cell} follows from the published cells")


def cross_task_linked(
    own: Tuple[pd.DataFrame, pd.DataFrame],
    others: Sequence[Tuple[pd.DataFrame, pd.DataFrame]],
) -> pd.DataFrame:
    """
    The patient columns of the final, difference and reference rows (as in
    `withhold`) whose patients, those with a count other than 0, differ from those
    of the same row and column in another task of the split by 1 to
    `MIN_PATIENTS` - 1, either way: published side by side, the two counts would give
    that difference away where one set nests in the other. `own` and each of
    `others` are the final and reference `patient_counts` of a task.
    """

    def patient_sets(final: pd.DataFrame, reference: pd.DataFrame) -> dict:
        tables = {FINAL: final, DIFFERENCE: final - reference, REFERENCE: reference}
        return {row: t[list(PATIENT_COLUMNS)].ne(0) for row, t in tables.items()}

    own_sets = patient_sets(*own)
    linked = pd.DataFrame(False, index=list(own_sets), columns=list(COUNT_COLUMNS))
    for other in others:
        other_sets = patient_sets(*other)
        for row, patients in own_sets.items():
            for a, b in ((patients, other_sets[row]), (other_sets[row], patients)):
                apart = (a & ~b).sum()
                small = (apart > 0) & (apart < MIN_PATIENTS)
                linked.loc[row, list(PATIENT_COLUMNS)] |= small
    return linked


def withhold(
    final: pd.DataFrame,
    reference: pd.DataFrame,
    min_patients: int = MIN_PATIENTS,
    linked: Optional[pd.DataFrame] = None,
    keep: Sequence[str] = (),
) -> pd.DataFrame:
    """
    The counts of the final build and their difference from the reference build
    (rows `FINAL` and `DIFFERENCE`, columns `OUTPUT_COLUMNS`), as published, from
    the `patient_counts` of the same patients in both builds.

    A cell describes the patients whose own count is not 0 (final and reference
    rows) or differs between the builds (difference row); it is small if they are 1
    to `min_patients` - 1, or if `linked` (`cross_task_linked`) marks it and it
    describes some patient, unless it is a final cell of `keep` (stated elsewhere,
    and never taken as a partner). Withheld, shown as `WITHHELD`:
    - small cells of the final row, then their partners (`_add_partners`);
    - the whole difference row when 1 to `min_patients` - 1 patients differ between
      the builds (left blank, with a note);
    - otherwise the difference cells that are small or whose reference count (final
      minus difference) is small next to a published final cell, then their
      partners; and the difference cells whose final cell is withheld;
    - snapshots at or after the event wherever "item never observed" is withheld,
      since other tasks would give it away;
    - a prevalence whose numerator or denominator is withheld.
    `_check_unrecoverable` then makes sure that no small cell can be recovered.
    """
    tables = {FINAL: final, DIFFERENCE: final - reference, REFERENCE: reference}
    values = pd.DataFrame({row: t.sum() for row, t in tables.items()}).T
    support = pd.DataFrame({row: t.ne(0).sum() for row, t in tables.items()}).T
    values, support = values[list(COUNT_COLUMNS)], support[list(COUNT_COLUMNS)]
    small = (support > 0) & (support < min_patients)
    if linked is not None:
        linked = linked.copy()
        linked.loc[FINAL, list(keep)] = False
        small |= linked & (support > 0)
    differing = int(tables[DIFFERENCE].ne(0).any(axis=1).sum())

    # Cells that must stay unknown; a difference withheld only because its final
    # cell is gives nothing away (the reference count stays unknown).
    protected = small.loc[[FINAL, DIFFERENCE]].copy()
    withheld = protected.copy()
    _add_partners(withheld, protected, values, support, FINAL, keep)
    note = ""
    if 0 < differing < min_patients:
        withheld.loc[DIFFERENCE] = True
        note = f"fewer than {min_patients} patients differ"
    else:
        protected.loc[DIFFERENCE] |= small.loc[REFERENCE] & ~withheld.loc[FINAL]
        withheld.loc[DIFFERENCE] = protected.loc[DIFFERENCE] | withheld.loc[FINAL]
        _add_partners(withheld, protected, values, support, DIFFERENCE)
    # Visits do not depend on the task, so across tasks snapshots plus snapshots at
    # or after the event give differences in the never-observed patients' visits.
    after, never = "snapshots_at_or_after_event", "item_never_observed"
    for row in (FINAL, DIFFERENCE):
        withheld.loc[row, after] = withheld.loc[row, after] | withheld.loc[row, never]
    _check_unrecoverable(withheld, support, small)

    published = [c for c in COUNT_COLUMNS if c not in HIDDEN_COLUMNS]
    shown = values.loc[[FINAL, DIFFERENCE], published].astype(object)
    shown = shown.mask(withheld[published], WITHHELD)
    for name, (numerator, denominator) in PREVALENCES.items():
        shown[name] = pd.Series(np.nan, index=shown.index, dtype=object)
        if withheld.loc[FINAL, [numerator, denominator]].any():
            shown.loc[FINAL, name] = WITHHELD
        elif values.loc[FINAL, denominator] > 0:
            shown.loc[FINAL, name] = (
                values.loc[FINAL, numerator] / values.loc[FINAL, denominator]
            )
    if note:
        shown.loc[DIFFERENCE] = np.nan
    shown["note"] = ["", note]
    return shown[list(OUTPUT_COLUMNS)]


def withheld_tables(
    final, reference, withhold_small: bool = True
) -> Dict[Tuple[int, str], pd.DataFrame]:
    """`withhold` of each task and split (task by task) of the data modules `final`
    and `reference`, with the cells it shares with the other tasks of its split
    (`cross_task_linked`), keeping those in `STATED_ELSEWHERE`. With
    `withhold_small` False, no cell is withheld: a cell is small if it describes 1
    to `min_patients` - 1 patients, none at 1."""
    counts = {
        (task, split): (
            split_counts(final, split, task),
            split_counts(reference, split, task),
        )
        for task in TASKS
        for split in SPLITS
    }
    if not withhold_small:
        return {key: withhold(*pair, min_patients=1) for key, pair in counts.items()}
    return {
        (task, split): withhold(
            *pair,
            linked=cross_task_linked(
                pair, [counts[other, split] for other in TASKS if other != task]
            ),
            keep=STATED_ELSEWHERE.get(split, ()),
        )
        for (task, split), pair in counts.items()
    }


def markdown(table: pd.DataFrame) -> str:
    """`table` as a markdown table, its index as the first column."""

    def cell(value) -> str:
        if isinstance(value, float):
            return "" if np.isnan(value) else f"{value:.3f}"
        return str(value)

    header = [str(table.index.name or "")] + [str(c) for c in table.columns]
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    for label, row in table.iterrows():
        lines.append("| " + " | ".join([str(label)] + [cell(v) for v in row]) + " |")
    return "\n".join(lines)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_FINAL_DIR,
        help="the final build (default: %(default)s)",
    )
    parser.add_argument(
        "--reference-dir",
        type=Path,
        default=DEFAULT_REFERENCE_DIR,
        help="a build of the same patients to compare with (default: %(default)s)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="directory the CSV (and its provenance JSON) is written to"
        " (default: %(default)s)",
    )
    parser.add_argument(
        "--withhold",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="withhold cells of 1 to 4 patients and those that give them away"
        " (default); --no-withhold publishes every count",
    )
    args = parser.parse_args(argv)
    for data_dir in (args.data_dir, args.reference_dir):
        if args.out_dir.resolve().is_relative_to(data_dir.resolve()):
            parser.error(f"--out-dir must lie outside {data_dir}")
    return args


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    code = git_state(CODE_FILES)  # the code that runs, before any edit
    # Raised once per visit by `encode_features`; its message holds data values.
    warnings.filterwarnings(
        "ignore", "Setting an item of incompatible dtype", FutureWarning
    )
    final = load_data_modules(args.data_dir)[1]
    reference = load_data_modules(args.reference_dir)[1]
    for split in SPLITS:
        if getattr(final, f"{split}_refs") != getattr(reference, f"{split}_refs"):
            raise ValueError(f"the builds hold different {split} patients")
    name = args.data_dir.resolve().name
    reference_name = args.reference_dir.resolve().name
    builds = {FINAL: name, DIFFERENCE: f"{name} - {reference_name}"}

    tables = [
        table.assign(task=f"C{task}", split=split).rename_axis("build").reset_index()
        for (task, split), table in withheld_tables(
            final, reference, args.withhold
        ).items()
    ]
    table = pd.concat(tables, ignore_index=True)
    table = table.sort_values("build", key=lambda s: s.ne(FINAL), kind="stable")
    table["build"] = table["build"].map(builds)
    table = table[["build", "task", "split", *OUTPUT_COLUMNS]]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / "endpoint_counts.csv"
    table.to_csv(path, index=False)
    provenance = {
        key: {"dir": str(data_dir.resolve()), "build_sha1": build_sha1(data_dir)}
        for key, data_dir in (
            ("data", args.data_dir),
            ("reference", args.reference_dir),
        )
    }
    record = {**provenance, "withhold": args.withhold, **code}
    path.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
    for split in SPLITS:
        rows = table[table["split"] == split].set_index(["build", "task"])
        wide = rows[list(OUTPUT_COLUMNS)].T
        wide.columns = [
            task if build == name else f"Δ{task}" for build, task in wide.columns
        ]
        print(f"\n### {split}: {name}; Δ = {builds[DIFFERENCE]}\n")
        print(markdown(wide.rename_axis("count")))
    print(
        f'\n"{WITHHELD}": describes 1-{MIN_PATIENTS - 1} patients, or would give such'
        " a cell away. Censored windows: no event and under"
        f" {K_DAYS} days of follow-up; censoring drops only windows without an"
        " event, so positives and patients with a positive are the same with"
        " censored windows excluded."
    )
    for key, build in provenance.items():
        print(f"{key}: {build['dir']} (build.json sha1 {build['build_sha1']})")
    print(f"Wrote {path} and {path.with_suffix('.json').name}")


if __name__ == "__main__":
    main()
