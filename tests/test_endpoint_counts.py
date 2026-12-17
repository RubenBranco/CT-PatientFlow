"""
Tests for evaluation_notebooks/endpoint_counts.py.

The toy patients are invented; the real-data test reads the restricted data in
place and writes nothing derived from it.
"""

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset

from ct_patientflow.data import (
    BrainteaserDataModuleWithEvents,
    CategoricalFeature,
    ContinuousFeature,
    FeatureList,
    FeatureTemporality,
)

SCRIPT = (
    Path(__file__).resolve().parents[1] / "evaluation_notebooks" / "endpoint_counts.py"
)
_spec = importlib.util.spec_from_file_location("endpoint_counts", SCRIPT)
ec = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ec)

FINAL, DIFFERENCE, X = ec.FINAL, ec.DIFFERENCE, ec.WITHHELD

# Invented C1 patients (P12 codes 1-4 reach the endpoint, 0 is missing): P12 code
# and days since the previous visit at each of three visits.
KINDS = {
    # P12 missing at every visit
    "never": ([0, 0, 0], [0, 100, 100]),
    # at the endpoint from the first visit
    "first": ([2, 2, 2], [0, 100, 100]),
    # endpoint at day 200: the prefix at day 0 is negative, the one at day 100
    # positive; the same patient as "first" without the back-fill of P12
    "later": ([0, 0, 2], [0, 100, 100]),
    # no endpoint, 300 days of follow-up: the prefix at day 300 is censored
    "followed": ([5, 5, 5], [0, 100, 200]),
    # no endpoint, 100 days of follow-up: every prefix is censored
    "censored": ([5, 5, 5], [0, 50, 50]),
}
# The counts of one patient of each kind, in `ec.COUNT_COLUMNS` order: patients,
# never observed, first, no usable, contributing, with a positive, contributing
# (censoring on), all windows censored, snapshots, positives, at or after the
# event, censored windows, snapshots (censoring on).
EXPECTED = {
    "never": [1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "first": [1, 0, 1, 1, 0, 0, 0, 0, 0, 0, 3, 0, 0],
    "later": [1, 0, 0, 0, 1, 1, 1, 0, 2, 1, 1, 0, 2],
    "followed": [1, 0, 0, 0, 1, 0, 1, 0, 3, 0, 0, 1, 2],
    "censored": [1, 0, 0, 0, 1, 0, 0, 1, 3, 0, 0, 3, 0],
}

needs_data = pytest.mark.skipif(
    not (ec.DEFAULT_FINAL_DIR.is_dir() and ec.DEFAULT_REFERENCE_DIR.is_dir()),
    reason=f"restricted data not found at {ec.DEFAULT_FINAL_DIR.parent}",
)
# Raised once per visit by `encode_features`; its message holds data values.
pytestmark = pytest.mark.filterwarnings(
    "ignore:Setting an item of incompatible dtype:FutureWarning"
)


def toy_module(kinds):
    """
    A WithEvents module whose train and test splits hold one invented patient per
    entry of `kinds`, with one static feature and the temporal features P12 and
    medianDate (in days, so that its scaler is the identity).
    """
    module = BrainteaserDataModuleWithEvents(42, 32)
    days = ContinuousFeature(
        "medianDate",
        FeatureTemporality.TEMPORAL,
        StandardScaler().fit([[-1.0], [1.0]]),
    )
    module.features = FeatureList(
        [
            ContinuousFeature("Age", FeatureTemporality.STATIC),
            CategoricalFeature("P12", FeatureTemporality.TEMPORAL, list(range(6))),
            days,
        ]
    )
    module._temporal_features = ["P12", "medianDate"]
    temporal = torch.tensor(
        [list(zip(*KINDS[kind])) for kind in kinds], dtype=torch.float32
    )
    module.train_dataset = module.test_dataset = TensorDataset(
        torch.zeros(len(kinds), 1), temporal, torch.full((len(kinds),), 3)
    )
    return module


def cohort(**sizes):
    """The `patient_counts` of a toy C1 test split with `sizes[kind]` patients of
    each kind, in the order given."""
    kinds = [kind for kind, n in sizes.items() for _ in range(n)]
    return ec.split_counts(toy_module(kinds), "test", 1)


def assert_safe(shown, k=ec.MIN_PATIENTS):
    """
    One marker only; every published patient count, and every reference count that
    a published final count and its published difference imply, is 0 or at least
    `k`; no identity of published columns has exactly one withheld cell.
    """
    cells = shown.drop(columns="note").to_numpy().ravel()
    assert {v for v in cells if isinstance(v, str)} <= {X}

    def numbers(row):
        return {
            c: shown.loc[row, c]
            for c in ec.PATIENT_COLUMNS
            if c in shown and shown.loc[row, c] != X and not pd.isna(shown.loc[row, c])
        }

    final, difference = numbers(FINAL), numbers(DIFFERENCE)
    for value in [*final.values(), *difference.values()]:
        assert value == 0 or abs(value) >= k
    for column in final.keys() & difference.keys():
        implied = final[column] - difference[column]
        assert implied == 0 or implied >= k, column
    for row in (FINAL, DIFFERENCE):
        for identity in ec.IDENTITIES:
            if not set(identity) & set(ec.HIDDEN_COLUMNS):
                assert sum(shown.loc[row, c] == X for c in identity) != 1, identity


# Each kind of patient gets the counts that `df_to_endpoint_tensor_dataset`
# implies, through the same calls as on real data.
def test_split_counts_of_known_patients():
    counts = cohort(never=1, first=1, later=1, followed=1, censored=1)
    expected = pd.DataFrame(
        list(EXPECTED.values()), columns=list(ec.COUNT_COLUMNS), index=range(5)
    )
    pd.testing.assert_frame_equal(
        counts.reset_index(drop=True), expected, check_dtype=False
    )


def test_patient_counts_c4_needs_both_items_missing():
    # Patient 0: P5 missing throughout, P6 observed (3, no endpoint); patient 1:
    # both missing throughout.
    frame = pd.DataFrame(
        {
            "REF": [0, 0, 1, 1],
            "P5": [0.0, 0.0, 0.0, 0.0],
            "P6": [3.0, 3.0, 0.0, 0.0],
        }
    )
    counts = ec.patient_counts(
        frame, 4, np.array([0, 0]), np.array([0, 0]), np.array([0]), np.array([0])
    )
    assert counts["item_never_observed"].tolist() == [0, 1]
    assert counts["snapshots"].tolist() == [2, 0]
    assert counts["censored_windows"].tolist() == [1, 0]
    with pytest.raises(AssertionError):  # a positive in a censored window
        ec.patient_counts(
            frame, 4, np.array([0, 0]), np.array([0, 1]), np.array([0]), np.array([0])
        )


def test_withhold_publishes_large_cells():
    counts = cohort(never=5, first=5, later=5, followed=5, censored=5)
    shown = ec.withhold(counts, counts)
    assert list(shown.columns) == list(ec.OUTPUT_COLUMNS)
    published = [c for c in ec.COUNT_COLUMNS if c not in ec.HIDDEN_COLUMNS]
    totals = dict(zip(ec.COUNT_COLUMNS, map(sum, zip(*EXPECTED.values()))))
    assert shown.loc[FINAL, published].tolist() == [5 * totals[c] for c in published]
    assert shown.loc[FINAL, "prevalence"] == pytest.approx(5 / 40)
    assert shown.loc[FINAL, "prevalence_excl_censored"] == pytest.approx(5 / 20)
    assert (shown.loc[DIFFERENCE, published] == 0).all()
    assert shown.loc[DIFFERENCE, list(ec.PREVALENCES)].isna().all()
    assert shown["note"].tolist() == ["", ""]


# "Visits of never-observed patients" minus "item never observed" would count
# their extra visits, which pins how many have more than one (under 5).
def test_no_visit_counts_are_published():
    assert not [c for c in ec.OUTPUT_COLUMNS if "visit" in c]


# With "<5" for small counts and a marker for the others, a reader would know that it
# is 0 or at least 5, and never observed = 1 would give first snapshot = 5.
def test_one_marker_merges_the_small_cell():
    shown = ec.withhold(
        *[cohort(never=1, first=5, later=6, followed=6, censored=6)] * 2
    )
    assert shown.loc[FINAL, "item_never_observed"] == X
    assert shown.loc[FINAL, "event_at_first_snapshot"] == X
    assert shown.loc[FINAL, "no_usable_snapshot"] == 6
    assert_safe(shown)


# Final 8 and difference 6 published together would give a reference count of
# 2. Withholding the difference takes its partners along.
def test_reference_counts_are_protected():
    final = cohort(never=6, first=8, later=6, followed=6, censored=6)
    reference = cohort(never=6, first=2, later=12, followed=6, censored=6)
    shown = ec.withhold(final, reference)
    assert shown.loc[FINAL, "event_at_first_snapshot"] == 8
    for column in ("event_at_first_snapshot", "no_usable_snapshot"):
        assert shown.loc[DIFFERENCE, column] == X
    assert shown.loc[DIFFERENCE, "snapshots"] == -12
    assert_safe(shown)


# As for C1 on the test split: a difference withheld only because its final cell
# is (merged) gives nothing away, so it takes no partners and "no usable snapshot"
# still shows the six moved patients.
def test_difference_next_to_a_withheld_final_cell():
    final = cohort(never=3, first=8, later=6, followed=6, censored=6)
    reference = cohort(never=3, first=2, later=12, followed=6, censored=6)
    shown = ec.withhold(final, reference)
    assert shown.loc[FINAL, "event_at_first_snapshot"] == X
    assert shown.loc[DIFFERENCE, "event_at_first_snapshot"] == X
    assert shown.loc[DIFFERENCE, "no_usable_snapshot"] == 6
    assert shown.loc[DIFFERENCE, "contributing_patients"] == -6
    assert_safe(shown)


# Visits do not depend on the task, so snapshots plus snapshots at
# or after the event, compared across tasks, give exact differences in the visits
# of never-observed patients; with the split's visits known, a withheld "item never
# observed" would follow. The rank check sees one task only, hence this rule.
def test_snapshots_after_event_go_with_item_never_observed():
    final = cohort(never=3, first=8, later=6, followed=6, censored=6)
    reference = cohort(never=3, first=2, later=12, followed=6, censored=6)
    shown = ec.withhold(final, reference)
    for row in (FINAL, DIFFERENCE):
        assert shown.loc[row, "item_never_observed"] == X
        assert shown.loc[row, "snapshots_at_or_after_event"] == X


# A difference of 1-4 patients is a note, not a row of withheld zeros.
def test_difference_of_few_patients_is_a_note():
    final = cohort(never=6, first=8, later=6, followed=6, censored=6)
    reference = cohort(never=6, first=5, later=9, followed=6, censored=6)
    shown = ec.withhold(final, reference)
    assert shown.loc[FINAL, "event_at_first_snapshot"] == 8
    assert shown.loc[DIFFERENCE].drop("note").isna().all()
    assert shown.loc[DIFFERENCE, "note"] == "fewer than 5 patients differ"
    assert_safe(shown)


# Two tasks whose "item never observed" patients nest and differ by 2 (as do their
# "event at first snapshot" patients): alone each count is published, side by side
# they would give the two away, so both tasks withhold them.
def test_nested_patients_of_two_tasks_are_withheld():
    a = cohort(never=7, first=6, later=6, followed=6, censored=6)
    b = cohort(never=5, first=8, later=6, followed=6, censored=6)
    for own, other in ((a, b), (b, a)):
        assert ec.withhold(own, own).loc[FINAL, "item_never_observed"] != X
        linked = ec.cross_task_linked((own, own), [(other, other)])
        shown = ec.withhold(own, own, linked=linked)
        for column in ("item_never_observed", "event_at_first_snapshot"):
            assert shown.loc[FINAL, column] == X
        assert shown.loc[FINAL, "no_usable_snapshot"] == 13
        assert_safe(shown)


# Patients who lose every window are not published, but contributing patients with
# and without censoring would give three of them away.
def test_hidden_small_count_is_protected():
    shown = ec.withhold(
        *[cohort(never=6, first=6, later=6, followed=6, censored=3)] * 2
    )
    assert shown.loc[FINAL, "contributing_patients"] == 15
    assert shown.loc[FINAL, "contributing_patients_excl_censored"] == X
    assert_safe(shown)


# Positives = prevalence x snapshots, so the prevalences go with the positives.
def test_prevalence_is_withheld_with_positives():
    shown = ec.withhold(
        *[cohort(never=6, first=6, later=3, followed=6, censored=6)] * 2
    )
    for column in ("patients_with_positive", "positives", *ec.PREVALENCES):
        assert shown.loc[FINAL, column] == X
    assert_safe(shown)


# The last check fails loudly if the rules leave a small count recoverable: here,
# without partners, the reference count of leak 3.
def test_check_fails_loudly_without_partners(monkeypatch):
    monkeypatch.setattr(ec, "_add_partners", lambda *args: None)
    final = cohort(never=6, first=8, later=6, followed=6, censored=6)
    reference = cohort(never=6, first=2, later=12, followed=6, censored=6)
    with pytest.raises(RuntimeError, match="follows from the published cells"):
        ec.withhold(final, reference)


def test_main_writes_the_withheld_table(tmp_path, monkeypatch):
    modules = {
        "backfill": toy_module(["first"] * 8 + ["censored"] * 6 + ["later"] * 6),
        "forward": toy_module(
            ["first"] * 5 + ["later"] * 3 + ["censored"] * 6 + ["later"] * 6
        ),
    }
    for module in modules.values():
        module.train_refs = module.test_refs = list(range(20))
    monkeypatch.setattr(
        ec, "load_data_modules", lambda path: (None, modules[path.name])
    )
    monkeypatch.setattr(ec, "TASKS", (1,))
    (tmp_path / "backfill").mkdir()
    (tmp_path / "backfill" / "build.json").write_text("{}\n")
    argv = [
        "--data-dir",
        str(tmp_path / "backfill"),
        "--reference-dir",
        str(tmp_path / "forward"),
        "--out-dir",
        str(tmp_path / "out"),
    ]
    ec.main(argv)

    table = pd.read_csv(
        tmp_path / "out" / "endpoint_counts.csv", dtype=str, keep_default_na=False
    )
    assert list(table.columns) == ["build", "task", "split", *ec.OUTPUT_COLUMNS]
    assert table[["build", "task", "split"]].values.tolist() == [
        ["backfill", "C1", "train"],
        ["backfill", "C1", "test"],
        ["backfill - forward", "C1", "train"],
        ["backfill - forward", "C1", "test"],
    ]
    assert table["event_at_first_snapshot"].tolist() == ["8", "8", "", ""]
    assert table["note"].tolist() == ["", ""] + ["fewer than 5 patients differ"] * 2
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [
        "endpoint_counts.csv",
        "endpoint_counts.json",
    ]
    provenance = json.loads((tmp_path / "out" / "endpoint_counts.json").read_text())
    assert provenance["data"] == {
        "dir": str((tmp_path / "backfill").resolve()),
        "build_sha1": hashlib.sha1(b"{}\n").hexdigest(),
    }
    assert provenance["reference"] == {
        "dir": str((tmp_path / "forward").resolve()),
        "build_sha1": None,
    }
    assert set(provenance["code_sha1"]) == set(ec.CODE_FILES)
    assert provenance["withhold"] is True

    with pytest.raises(SystemExit):
        ec.parse_args(argv[:-1] + [str(tmp_path / "backfill" / "out")])

    # --no-withhold publishes every count.
    ec.main(argv[:-1] + [str(tmp_path / "exact"), "--no-withhold"])
    table = pd.read_csv(
        tmp_path / "exact" / "endpoint_counts.csv", dtype=str, keep_default_na=False
    )
    assert table["event_at_first_snapshot"].tolist() == ["8", "8", "3", "3"]
    assert table["note"].tolist() == [""] * 4
    assert not table.isin([ec.WITHHELD]).any().any()
    provenance = json.loads((tmp_path / "exact" / "endpoint_counts.json").read_text())
    assert provenance["withhold"] is False


# The final setting on the final data, as in the real arm's run.json and its
# predictions: test snapshots with censored windows excluded and 83-95 contributing
# patients; train snapshots and positives as trained on. The published tables, with
# the cells that tasks share withheld, still show the test snapshots, contributing
# patients and train positives, and pass the checks of `withhold`.
@needs_data
def test_real_data_counts():
    final = ec.load_data_modules(ec.DEFAULT_FINAL_DIR)[1]
    reference = ec.load_data_modules(ec.DEFAULT_REFERENCE_DIR)[1]
    test_n = {1: 395, 2: 443, 3: 401, 4: 349, 5: 405}
    train_n = {1: 3486, 2: 4280, 3: 3934, 4: 2969, 5: 4127}
    train_pos = {1: 625, 2: 361, 3: 432, 4: 625, 5: 477}
    for task in ec.TASKS:
        train = ec.split_counts(final, "train", task)
        assert train["snapshots_excl_censored"].sum() == train_n[task]
        assert train["positives"].sum() == train_pos[task]
        test = ec.split_counts(final, "test", task)
        assert test["snapshots_excl_censored"].sum() == test_n[task]
        assert 83 <= test["contributing_patients_excl_censored"].sum() <= 95
    contributing = {1: 95, 2: 94, 3: 83, 4: 91, 5: 94}
    tables = ec.withheld_tables(final, reference)
    for task in ec.TASKS:
        test = tables[task, "test"].loc[FINAL]
        assert test["snapshots_excl_censored"] == test_n[task]
        assert test["contributing_patients_excl_censored"] == contributing[task]
        assert tables[task, "train"].loc[FINAL, "positives"] == train_pos[task]
        for split in ec.SPLITS:
            assert_safe(tables[task, split])
