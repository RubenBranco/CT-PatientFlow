"""Aggregates of the real data: the patient flow, visits per patient and missingness.

The counts come from the snapshot file that the build reads (checked against the
SHA-1 in its ``build.json``), the build's patient split and the patients that the
data module keeps (``patient_frames.load_real``). A snapshot is one visit. Writes to
``--out-dir``:

- ``flow.csv``: patients and snapshots at each stage: the source cohort
  (``source``); the patient split (``split``), made before any exclusion; the
  patients whose items P1-P12 are missing at every visit, whom the data module drops
  (``all_items_missing``); the train and test patients the models see (``final``);
  and the final train patients with one visit (``single_visit``) or more
  (``multi_visit``). The conditioned model trains on one prefix per change of events
  of a patient (``BrainteaserDataModuleWithEvents`` with ``split_by_events``, as
  ``train_flow_matching.py`` builds it), and a patient with one visit gives none:
  ``training_examples`` counts the prefixes.
- ``visit_counts.csv``: per split of final patients, the patients by number of
  visits (``min_visits`` to ``max_visits``). From one visit up, adjacent counts
  merge until a bin holds ``MIN_PATIENTS`` patients, a short remainder joins the
  last bin, and the last bin is open (no ``max_visits``), so the most visits of a
  patient is only bounded from below.
- ``missingness.csv``: per item and numeric static column, the share of visits
  where it is missing in the snapshot file, before any fill, and the share of
  patients who never observe it. ``build_dataset.build`` fills the static columns
  with a constant or the train mean and the items within each patient; the data
  module fills nothing, and ``medianDate`` is never missing (the build raises
  otherwise). The items are given over the final train patients, the numeric
  columns over the source cohort (the population of Table S1; per split, they
  would give away the excluded patients' counts by difference with it). Table S1
  holds the categorical columns' missing level ("Unknown").
- ``descriptive_statistics.csv``: Table S1, the static columns of the source cohort,
  one value per patient (its first recorded one; these columns are constant within
  a patient): the quartiles (``Q1``, ``median``, ``Q3``) of each numeric column over
  the patients with a value, and the patients and percent of the cohort at each
  level of each categorical column, a missing value as "Unknown", the levels that
  hold fewer than ``MIN_PATIENTS`` patients merged as ``TABLE_S1_MERGED`` gives.
- ``provenance.json``: the snapshot file and data build with their SHA-1s (the
  build's ``build.json`` must exist), git state and code SHA-1s (taken when the run
  starts), runtime.

Shares are published in whole percent (``ct_patientflow.fidelity.whole_percent``)
over populations where one step covers at least ``COARSE_STEP_PATIENTS`` patients
(and more visits), so each leaves its count open over that many values and no
difference with another published value pins a count of 1 to ``MIN_PATIENTS`` - 1
(audited against ``flow.csv``, ``endpoint_counts.csv`` and the real rows of
``evaluate_fidelity.py``, which gives these shares in whole percent too); hence no
missingness for the test split. Within a column, a share of patients over 1 to
``MIN_PATIENTS`` - 1 of them, or all but so many, is a bound, and a share of visits
is withheld when 1 to ``MIN_PATIENTS`` - 1 patients have a missing visit or an
observed one. The script stops, writing nothing, if a stage of the flow holds 1 to
``MIN_PATIENTS`` - 1 patients, or all but so many of the stage above, since the
other stages would give it away.

Example::

    python evaluation_notebooks/dataset_summary.py --out-dir /tmp/data_summary
"""

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
for path in (SCRIPT_DIR.parent, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from endpoint_counts import DEFAULT_FINAL_DIR, markdown  # noqa: E402

from ct_patientflow import patient_frames as pf  # noqa: E402
from ct_patientflow.data import BrainteaserDataModuleWithEvents  # noqa: E402
from ct_patientflow.disclosure import MIN_PATIENTS, Rate, shown  # noqa: E402
from ct_patientflow.fidelity import (  # noqa: E402
    COARSE_DECIMALS,
    COARSE_STEP_PATIENTS,
    whole_percent,
)
from ct_patientflow.paths import DATA_DIR, RESULTS_DIR  # noqa: E402
from ct_patientflow.provenance import build_sha1, git_state  # noqa: E402

bd = pf.build_dataset
DEFAULT_OUT_DIR = RESULTS_DIR / "data_summary"
SPLITS = ("train", "test")
CODE_FILES = (
    "evaluation_notebooks/dataset_summary.py",
    "evaluation_notebooks/endpoint_counts.py",
    "evaluation_notebooks/run_prognosis.py",
    "ct_patientflow/disclosure.py",
    "ct_patientflow/fidelity.py",
    "ct_patientflow/patient_frames.py",
    "ct_patientflow/data.py",
    "preprocessing_notebooks/build_dataset.py",
)
# Table S1. The numeric static columns, and the categorical ones in the table's order.
NUMERIC_STATICS = ("Age_onset", "Height (m)", "Weight")
CATEGORICAL_STATICS = (
    *bd.UNKNOWN_FILLED[:18],
    "SOD1 Mutation",
    "Stroke",
    "Cardiac_disease",
    "Primary_cancer",
    "C9orf72",
    "TARDBP mutation",
    "FUS mutation",
)
# Column: (the levels kept, the level that every other one merges into), where a level
# holds fewer than MIN_PATIENTS patients (the gene columns after the clean-up of
# `build_dataset.load_snapshots`: the variants, and C9orf72's unlabeled "_").
TABLE_S1_MERGED = {
    "Gender": (("male",), "female or Unknown"),
    "Ethnicity": (("caucasian", "african"), "asian or Unknown"),
    "SOD1 Mutation": (("Unknown", "no"), "any variant"),
    "C9orf72": (("no", "yes"), "Unknown or unlabeled"),
    "TARDBP mutation": (("Unknown",), "No or a variant"),
    "FUS mutation": (("Unknown",), "No or a variant"),
}


def flow_table(
    visits: pd.Series,
    split_refs: Dict[str, Sequence[int]],
    final_refs: Dict[str, Sequence[int]],
    training_examples: int,
) -> pd.DataFrame:
    """
    The rows of ``flow.csv`` from the number of visits of each patient of the source
    cohort (`visits`, indexed by REF), the patients of each split, the final ones of
    each split, and the conditioned model's `training_examples` (all from the
    multi-visit final train patients). Raises if a stage holds 1 to
    `MIN_PATIENTS` - 1 patients, or all but so many of the stage above it.
    """
    cohort = set(visits.index)
    split = {s: set(split_refs[s]) for s in SPLITS}
    final = {s: set(final_refs[s]) for s in SPLITS}
    single = {ref for ref in final["train"] if visits[ref] == 1}
    stages = [("source", "all", cohort, cohort)]
    stages += [("split", s, split[s], cohort) for s in SPLITS]
    stages += [("all_items_missing", s, split[s] - final[s], split[s]) for s in SPLITS]
    stages += [("final", s, final[s], split[s]) for s in SPLITS]
    stages += [
        ("single_visit", "train", single, final["train"]),
        ("multi_visit", "train", final["train"] - single, final["train"]),
    ]
    examples = {"single_visit": 0, "multi_visit": training_examples}
    rows = []
    for stage, s, refs, above in stages:
        if isinstance(shown(Rate(len(refs), len(above))), str):
            raise ValueError(
                f"the {stage} {s} stage holds 1 to {MIN_PATIENTS - 1} patients, or all"
                " but so many of the stage above"
            )
        rows.append(
            {
                "stage": stage,
                "split": s,
                "patients": len(refs),
                "snapshots": int(visits.loc[list(refs)].sum()),
                "training_examples": examples.get(stage, ""),
            }
        )
    return pd.DataFrame(rows)


def visit_histogram(visits: pd.Series) -> pd.DataFrame:
    """
    Patients by number of visits (`visits`, one value per patient), in bins of
    adjacent counts from 1 up, each closed once it holds `MIN_PATIENTS` patients; a
    short remainder joins the last bin, which is open (``max_visits`` missing).
    Columns ``min_visits``, ``max_visits``, ``patients``.
    """
    bins, low, held = [], 1, 0
    for count, patients in visits.value_counts().sort_index().items():
        held += patients
        if held >= MIN_PATIENTS:
            bins.append([low, count, held])
            low, held = count + 1, 0
    bins[-1][1:] = [None, bins[-1][2] + held]
    table = pd.DataFrame(bins, columns=["min_visits", "max_visits", "patients"])
    return table.astype({"max_visits": "Int64"})


def missingness(raw: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """
    Per column of `columns` in `raw` (visit rows with ``REF``, missing as NaN): the
    visits and patients, the share of visits where it is missing and the share of
    patients who never observe it, in `whole_percent`; the share of visits is
    withheld when 1 to `MIN_PATIENTS` - 1 patients have a missing visit or an
    observed one. Raises if one rounding step covers fewer than
    `COARSE_STEP_PATIENTS` patients.
    """
    missing = raw[list(columns)].isna()
    by_patient = missing.groupby(raw["REF"])
    some, every = by_patient.any(), by_patient.all()
    visits, patients = len(raw), len(some)
    if patients * 10.0**-COARSE_DECIMALS < COARSE_STEP_PATIENTS:
        raise ValueError(
            f"a step of {10.0 ** -COARSE_DECIMALS} covers fewer than"
            f" {COARSE_STEP_PATIENTS} patients"
        )
    rows = []
    for column in columns:
        never = int(every[column].sum())
        linked = (int(some[column].sum()), patients - never)
        rows.append(
            {
                "column": column,
                "visits": visits,
                "patients": patients,
                "missing_visit_share": whole_percent(
                    Rate(int(missing[column].sum()), visits, linked)
                ),
                "never_observed_share": whole_percent(Rate(never, patients)),
            }
        )
    return pd.DataFrame(rows)


def conditioned_examples(data_dir: Path) -> Tuple[int, Set[int]]:
    """The conditioned model's training examples (the train set of the module
    ``train_flow_matching.training_tensors`` builds by default, ``--examples
    prefixes``) and the patients (REFs) they come from."""
    module = BrainteaserDataModuleWithEvents(
        pf.SEED, 32, data_dir, include_events=True, split_by_events=True
    )
    with warnings.catch_warnings():
        # Raised once per visit by `encode_features`; its message holds data values.
        warnings.filterwarnings(
            "ignore", "Setting an item of incompatible dtype", FutureWarning
        )
        module.setup("fit")
    return len(module.train_dataset), set(module.train_refs)


def descriptive_statistics(raw: pd.DataFrame) -> pd.DataFrame:
    """
    Table S1 from the snapshots `raw` (as `build_dataset.load_snapshots` reads them):
    rows of feature, level, value (a quartile, to 2 decimals), patients and percent
    (of the cohort, to 2 decimals). Raises if a published level holds fewer than
    `MIN_PATIENTS` patients.
    """
    first = raw.groupby("REF").first()
    n = len(first)
    rows = []
    for column in NUMERIC_STATICS:
        values = pd.to_numeric(first[column], errors="coerce").dropna()
        quartiles = values.quantile([0.25, 0.5, 0.75]).round(2)
        for level, value in zip(("Q1", "median", "Q3"), quartiles):
            rows.append({"feature": column, "level": level, "value": value})
    for column in CATEGORICAL_STATICS:
        levels = first[column].fillna("Unknown").astype(str)
        if column in TABLE_S1_MERGED:
            kept, merged = TABLE_S1_MERGED[column]
            levels = levels.where(levels.isin(kept), merged)
        counts = levels.value_counts()
        counts = counts.iloc[np.lexsort((counts.index, -counts.to_numpy()))]
        if (counts < MIN_PATIENTS).any():
            raise ValueError(
                f"a level of {column} holds 1 to {MIN_PATIENTS - 1} patients"
            )
        for level, patients in counts.items():
            percent = round(100 * patients / n, 2)
            rows.append(
                {
                    "feature": column,
                    "level": level,
                    "patients": patients,
                    "percent": percent,
                }
            )
    table = pd.DataFrame(
        rows, columns=["feature", "level", "value", "patients", "percent"]
    )
    return table.astype({"patients": "Int64"})


def summarize(data_dir: Path, snapshots: Path) -> Dict[str, pd.DataFrame]:
    """
    The published tables (``flow``, ``visit_counts``, ``missingness``) of the build
    in `data_dir` and its snapshot file `snapshots`. Raises if the patients the data
    module drops are not those whose items are missing at every visit, if its
    visits differ from the snapshot file's, or if the conditioned training examples
    do not come from exactly the multi-visit final train patients.
    """
    raw = bd.load_snapshots(snapshots)
    is_train = bd.reference_split(data_dir, raw["REF"])
    real = pf.load_real(data_dir)
    visits = raw.groupby("REF").size()
    every_missing = raw[list(pf.ITEMS)].isna().all(axis=1).groupby(raw["REF"]).all()
    split_refs = {
        s: raw["REF"][in_split].unique()
        for s, in_split in zip(SPLITS, (is_train, ~is_train))
    }
    final_refs = {s: getattr(real.module, f"{s}_refs") for s in SPLITS}
    for s in SPLITS:
        dropped = set(split_refs[s]) - set(final_refs[s])
        if dropped != set(every_missing.index[every_missing]) & set(split_refs[s]):
            raise ValueError(f"the data module drops other {s} patients")
        module_visits = getattr(real, s).groupby("REF").size().to_numpy()
        if not np.array_equal(visits.loc[final_refs[s]].to_numpy(), module_visits):
            raise ValueError(f"the {s} visits differ from {snapshots}")
    examples, contributing = conditioned_examples(data_dir)
    multi_visit = {ref for ref in final_refs["train"] if visits[ref] > 1}
    if contributing != multi_visit:
        raise ValueError("the training examples come from other patients")

    histograms = {s: visit_histogram(visits.loc[final_refs[s]]) for s in SPLITS}
    missing = {
        "cohort": missingness(raw, pf.NUMERIC),
        "train": missingness(raw[raw["REF"].isin(final_refs["train"])], pf.ITEMS),
    }
    by_split = [
        pd.concat(tables, names=["split"]).droplevel(1).reset_index()
        for tables in (histograms, missing)
    ]
    return {
        "flow": flow_table(visits, split_refs, final_refs, examples),
        "visit_counts": by_split[0],
        "missingness": by_split[1],
        "descriptive_statistics": descriptive_statistics(raw),
    }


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
        "--snapshots",
        type=Path,
        default=bd.DEFAULT_SNAPSHOTS,
        help="the snapshot file the build read (default: %(default)s)",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)
    for restricted in (DATA_DIR, args.data_dir, args.snapshots.parent):
        if args.out_dir.resolve().is_relative_to(restricted.resolve()):
            parser.error(f"--out-dir must lie outside {restricted}")
    return args


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    started = time.time()
    code = git_state(CODE_FILES)  # the code that runs, before any edit
    snapshots_sha1 = bd.sha1(args.snapshots)
    build = json.loads((args.data_dir / "build.json").read_text())
    if build["snapshots_sha1"] != snapshots_sha1:
        raise ValueError(f"the build in {args.data_dir} read another snapshot file")
    tables = summarize(args.data_dir, args.snapshots)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(args.out_dir / f"{name}.csv", index=False)
    record = {
        "snapshots": str(args.snapshots.resolve()),
        "snapshots_sha1": snapshots_sha1,
        "data_dir": str(args.data_dir.resolve()),
        "data_build_sha1": build_sha1(args.data_dir),
        "runtime_seconds": round(time.time() - started, 1),
        **code,
    }
    (args.out_dir / "provenance.json").write_text(json.dumps(record, indent=2) + "\n")

    print("### Patient flow\n")
    print(markdown(tables["flow"].set_index("stage")))
    for s in SPLITS:
        histogram = tables["visit_counts"].query("split == @s").set_index("min_visits")
        print(f"\n### Visits per patient, final {s}\n")
        histogram = histogram[["max_visits", "patients"]].astype(object)
        print(markdown(histogram.where(histogram.notna(), "")))
    missing = tables["missingness"].set_index(["split", "column"])
    missing.index = [" ".join(key) for key in missing.index]
    print("\n### Missing before the build's fills (final train, cohort)\n")
    print(markdown(missing.iloc[:, 2:].astype(str).rename_axis("column")))
    print(f"\nWrote {args.out_dir}")


if __name__ == "__main__":
    main()
