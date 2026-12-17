"""
Tests for preprocessing_notebooks/build_dataset.py.

Every frame here is invented; no test reads the restricted data.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from ct_patientflow import paths

SCRIPT = (
    Path(__file__).resolve().parents[1] / "preprocessing_notebooks" / "build_dataset.py"
)
_spec = importlib.util.spec_from_file_location("build_dataset", SCRIPT)
bd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bd)

nan = np.nan
# Patient 1: leading, middle and trailing gaps; 2: all missing; 3: leading gap. The
# all-missing patient sits between two others, so a fill across patients would show.
REFS = [1, 1, 1, 1, 1, 2, 2, 3, 3]
RAW = [nan, 2, nan, 3, nan, nan, nan, nan, 1]
FILLED = {
    "forward": [-1, 2, 2, 3, 3, -1, -1, -1, 1],
    "forward-backward": [2, 2, 2, 3, 3, -1, -1, 1, 1],
}
# Cells filled per item by each rule: forward, backward, -1.
RULE_COUNTS = {"forward": (2, 0, 4), "forward-backward": (2, 2, 2)}


def items_frame(values, refs=REFS) -> pd.DataFrame:
    return pd.DataFrame({"REF": refs, **{item: values for item in bd.ITEMS}})


@pytest.mark.parametrize("alsfrs_fill", sorted(FILLED))
def test_fill_items_within_patient(alsfrs_fill):
    frame = items_frame(RAW)
    masks = bd.fill_items(frame, alsfrs_fill)
    for item in bd.ITEMS:
        assert frame[item].tolist() == FILLED[alsfrs_fill]
        counts = tuple(
            int(masks[item, rule].sum()) for rule in ("forward", "backward", "-1")
        )
        assert counts == RULE_COUNTS[alsfrs_fill]


def test_fill_means_train_versus_cohort():
    is_train = pd.Series([True, True, True, False, False])
    frame = pd.DataFrame(
        {
            "REF": [1, 1, 2, 3, 3],
            "Height (m)": [1.6, nan, 1.8, nan, 2.3],
            "Weight": [60.0, 70.0, nan, nan, 110.0],
        }
    )
    expected = {
        "train": {"Height (m)": 1.7, "Weight": 65.0},
        "cohort": {"Height (m)": (1.6 + 1.8 + 2.3) / 3, "Weight": 80.0},
    }
    for statistic, means in expected.items():
        filled = frame.copy()
        masks = bd.fill_means(filled, is_train, statistic)
        for column, mean in means.items():
            missing = frame[column].isna()
            assert masks[column, "mean"].equals(missing)
            # Both splits take the same value.
            assert filled.loc[missing, column].tolist() == pytest.approx(
                [mean] * int(missing.sum())
            )
            assert filled.loc[~missing, column].equals(frame.loc[~missing, column])


def test_events_first_occurrence_and_bounds():
    frame = items_frame([4] * 5, refs=[1, 1, 1, 2, 2])
    # Patient 1: -1 is missing, not an event; C1 (P12 <= 3) and C2 (P1 <= 1) first at
    # row 1, again at row 2; C4 from P6 at row 1, from P5 at row 2.
    frame["P12"] = [-1, 3, 0, 4, 4]
    frame["P1"] = [-1, 1, 0, 4, 4]
    frame["P6"] = [4, 1, 4, 4, 4]
    frame["P5"] = [4, 4, 0, 4, 4]
    # Patient 2: C3 (P3 <= 2) and C5 (P8 <= 1) at its first row; scores just above the
    # bounds elsewhere.
    frame["P3"] = [3, 3, 3, 2, 3]
    frame["P8"] = [2, 2, 2, 1, 1]
    events = bd.add_events(frame)["events"].tolist()
    assert events == [[], ["C1", "C2", "C4"], [], ["C3", "C5"], []]


def test_fill_counts_withholds_fewer_than_five_patients():
    refs = pd.Series([1, 2, 3, 4, 5, 6, 6])
    is_train = pd.Series([True] * 5 + [False] * 2)
    masks = {
        ("A", "constant"): pd.Series([True] * 5 + [True, True]),
        ("B", "constant"): pd.Series([True] + [False] * 6),
    }
    counts = bd.fill_counts(masks, refs, is_train).set_index("column")
    assert counts.loc["A", "train cells"] == 5
    assert counts.loc["A", "train patients"] == 5
    assert counts.loc["A", "test cells"] == "<5"
    assert counts.loc["A", "test patients"] == "<5"
    assert counts.loc["B", "train cells"] == "<5"
    assert counts.loc["B", "test cells"] == 0


def invented_snapshots() -> pd.DataFrame:
    """Every input column, for 3 patients with 2 snapshots each, with gaps."""
    refs = [1, 1, 2, 2, 3, 3]
    frame = pd.DataFrame({"REF": refs})
    for column, value in bd.CONSTANT_FILLS.items():
        frame[column] = [nan, value, value, value, value, value]
    # Snapshot mean over train 1.7 (the patient mean would be 1.75).
    frame["Height (m)"] = [1.6, 1.6, 1.9, nan, nan, nan]
    frame["Weight"] = [nan, 70.0, 80.0, 80.0, 90.0, nan]
    for item in bd.ITEMS:
        frame[item] = [nan, 3.0, 2.0, nan, nan, nan]
    for column in bd.DROPPED:
        frame[column] = nan
    frame["medianDate"] = ["01/02/2000"] * 6
    return frame


def test_build_outputs():
    is_train = pd.Series([True, True, True, True, False, False])
    outputs, counts = bd.build(invented_snapshots(), is_train, "train", "forward")
    assert sorted(outputs) == ["test", "test_events", "train", "train_events"]
    for split, n in (("train", 4), ("test", 2)):
        plain, with_events = outputs[split], outputs[f"{split}_events"]
        assert len(plain) == n
        assert not set(bd.DROPPED) & set(plain.columns)
        assert list(with_events.columns) == list(plain.columns) + ["events"]
        assert with_events.drop(columns="events").equals(plain)
        assert plain["medianDate"].dt.month.eq(2).all()
    assert outputs["test"]["Height (m)"].tolist() == pytest.approx([1.7, 1.7])
    # The train mean of Weight is 230/3; the cohort mean would be 80.
    assert outputs["test"]["Weight"].tolist() == pytest.approx([90.0, 230 / 3])
    assert outputs["train"]["P12"].tolist() == [-1, 3, 2, 2]
    # Every item shares the values, so P3 = 2 also gives C3.
    assert outputs["train_events"]["events"].tolist() == [
        [],
        ["C1"],
        ["C1", "C3"],
        [],
    ]
    # old10 and %FVC are dropped unfilled.
    items = {f"P{i}" for i in range(1, 13)}
    assert set(counts["column"]) == set(bd.CONSTANT_FILLS) | set(bd.MEAN_FILLED) | items


def test_build_rejects_visits_out_of_date_order():
    snapshots = invented_snapshots()
    snapshots.loc[1, "medianDate"] = "01/01/2000"
    with pytest.raises(ValueError, match="medianDate"):
        bd.build(snapshots, pd.Series([True] * 4 + [False] * 2), "train", "forward")


def test_reference_split_must_partition(tmp_path):
    refs = pd.Series([1.0, 1.0, 2.0, 3.0])
    pd.DataFrame({"REF": [1.0, 2.0]}).to_csv(tmp_path / "train.csv", index=False)
    pd.DataFrame({"REF": [3.0]}).to_csv(tmp_path / "test.csv", index=False)
    assert bd.reference_split(tmp_path, refs).tolist() == [True, True, True, False]
    pd.DataFrame({"REF": [2.0, 3.0]}).to_csv(tmp_path / "test.csv", index=False)
    with pytest.raises(ValueError):
        bd.reference_split(tmp_path, refs)


def test_defaults_are_the_papers_build(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["build_dataset.py", "--out-dir", "out"])
    args = bd.parse_args()
    assert (args.height_weight_mean, args.alsfrs_fill) == ("train", "forward-backward")
    assert (args.snapshots, args.split_from) == (paths.SNAPSHOTS, paths.DATA_DIR)


def test_matches_notebook_split():
    refs = pd.Series(np.repeat(np.arange(20.0), 2))
    train, _ = train_test_split(list(range(20)), test_size=0.1, random_state=42)
    is_train = refs.isin(train)
    assert bd.matches_notebook_split(refs, is_train)
    assert not bd.matches_notebook_split(refs, ~is_train)
