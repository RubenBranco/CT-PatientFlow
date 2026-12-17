"""
Tests for evaluation_notebooks/dataset_summary.py.

The toy patients are invented; the real-data test reads the restricted data in
place and writes nothing derived from it.
"""

import importlib.util
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ct_patientflow import paths
from ct_patientflow import patient_frames as pf
from ct_patientflow.disclosure import WITHHELD, Rate

SCRIPT = (
    Path(__file__).resolve().parents[1] / "evaluation_notebooks" / "dataset_summary.py"
)
_spec = importlib.util.spec_from_file_location("dataset_summary", SCRIPT)
ds = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ds)

bd = pf.build_dataset
nan = np.nan
_spec = importlib.util.spec_from_file_location(
    "endpoint_counts", SCRIPT.parent / "endpoint_counts.py"
)
ec = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ec)

needs_data = pytest.mark.skipif(
    not (
        ec.DEFAULT_FINAL_DIR.is_dir()
        and ec.DEFAULT_REFERENCE_DIR.is_dir()
        and bd.DEFAULT_SNAPSHOTS.is_file()
    ),
    reason="restricted data not found",
)
# Raised once per visit by `encode_features`; its message holds data values.
pytestmark = pytest.mark.filterwarnings(
    "ignore:Setting an item of incompatible dtype:FutureWarning"
)


def test_visit_histogram_merges_adjacent_counts_up_to_five_patients():
    # 4 patients at one visit close no bin; the fifth, at two, does. The remainder
    # after the bin at three visits (4 patients) joins it, which becomes open.
    visits = pd.Series([1] * 4 + [2] + [3] * 5 + [4] * 3 + [7])
    table = ds.visit_histogram(visits)
    assert table.columns.tolist() == ["min_visits", "max_visits", "patients"]
    assert table.astype(object).fillna("open").values.tolist() == [
        [1, 2, 5],
        [3, "open", 9],
    ]
    # Exactly five patients close a bin; the bins cover every count from 1.
    table = ds.visit_histogram(pd.Series([1] * 5 + [2] * 6 + [5] * 5))
    assert table["min_visits"].tolist() == [1, 2, 3]
    assert table["patients"].tolist() == [5, 6, 5]


def test_missingness_shares_and_their_disclosure():
    # 1,000 patients of two visits, so that a whole-percent step covers 10 of them.
    # A: missing at both visits of 500; B: at the first visit of 2; C: at both
    # visits of 3; D: observed by 2 patients only; E: missing at the second visit of
    # 5. A share of visits is withheld when 1-4 patients have a missing visit (B, C)
    # or an observed one (D).
    refs = np.repeat(np.arange(1000), 2)
    visit = np.tile([0, 1], 1000)
    raw = pd.DataFrame(
        {
            "REF": refs,
            "A": np.where(refs < 500, nan, 1.0),
            "B": np.where((refs < 2) & (visit == 0), nan, 1.0),
            "C": np.where(refs < 3, nan, 1.0),
            "D": np.where(refs < 998, nan, 1.0),
            "E": np.where((refs < 5) & (visit == 1), nan, 1.0),
        }
    )
    table = ds.missingness(raw, list("ABCDE")).set_index("column")
    assert (table["visits"] == 2000).all() and (table["patients"] == 1000).all()
    visits = table["missing_visit_share"].tolist()
    # E rounds to 0 but is not 0: a bound.
    assert visits == [0.5, WITHHELD, WITHHELD, WITHHELD, "< 0.01"]
    never = table["never_observed_share"].tolist()
    assert never == [0.5, 0.0, "< 0.005", "> 0.995", 0.0]


def test_whole_percent_shares_do_not_pin_a_small_difference():
    # 1,000 patients of one visit. F is never observed by 0-21 and G by 0-19: the
    # sets nest and differ by 2 patients, but both show 2%, which fits any two counts
    # from 15 to 24, so no difference from 0 to 9 is ruled out.
    refs = np.arange(1000)
    raw = pd.DataFrame(
        {
            "REF": refs,
            "F": np.where(refs < 22, nan, 1.0),
            "G": np.where(refs < 20, nan, 1.0),
        }
    )
    table = ds.missingness(raw, ["F", "G"])
    assert table["never_observed_share"].tolist() == [0.02, 0.02]
    assert table["missing_visit_share"].tolist() == [0.02, 0.02]
    # Under 1,000 patients, a step covers fewer than 10 of them.
    with pytest.raises(ValueError, match="covers fewer than 10 patients"):
        ds.missingness(raw.iloc[:999], ["F"])


# Patients 1-20 train, 21-30 test: 1-5 have every item missing, 6-10 one visit,
# the others more.
VISITS = pd.Series([2] * 5 + [1] * 5 + [3] * 10 + [2] * 10, index=range(1, 31))
SPLIT_REFS = {"train": range(1, 21), "test": range(21, 31)}
FINAL_REFS = {"train": range(6, 21), "test": range(21, 31)}


def test_flow_counts_each_stage():
    flow = ds.flow_table(VISITS, SPLIT_REFS, FINAL_REFS, training_examples=20)
    assert flow.columns.tolist() == [
        "stage",
        "split",
        "patients",
        "snapshots",
        "training_examples",
    ]
    assert flow.values.tolist() == [
        ["source", "all", 30, 65, ""],
        ["split", "train", 20, 45, ""],
        ["split", "test", 10, 20, ""],
        ["all_items_missing", "train", 5, 10, ""],
        ["all_items_missing", "test", 0, 0, ""],
        ["final", "train", 15, 35, ""],
        ["final", "test", 10, 20, ""],
        ["single_visit", "train", 5, 5, 0],
        ["multi_visit", "train", 10, 30, 20],
    ]


@pytest.mark.parametrize(
    "final_train",
    [
        range(4, 21),  # 3 train patients dropped
        [*range(6, 11), 11, 12],  # all but 2 final train patients with one visit
    ],
)
def test_flow_stops_at_a_stage_of_one_to_four_patients(final_train):
    with pytest.raises(ValueError, match="holds 1 to 4 patients"):
        ds.flow_table(VISITS, SPLIT_REFS, {**FINAL_REFS, "train": final_train}, 0)


def invented_snapshots() -> pd.DataFrame:
    """
    The snapshot file of the `VISITS` patients, with every item at 4 but: missing at
    every visit of 1-5; P12 missing at the first visit of 11-15 (the build
    back-fills it); P12 at 3 (event C1) at the last visit of 11-30. Age_onset is
    missing for 6, 11, 12, 21 and 22.
    """
    rows = []
    for ref, n in VISITS.items():
        for visit in range(n):
            items = {item: 4.0 for item in pf.ITEMS}
            if ref <= 5:
                items = {item: nan for item in pf.ITEMS}
            if 11 <= ref <= 15 and visit == 0:
                items["P12"] = nan
            if ref >= 11 and visit == n - 1:
                items["P12"] = 3.0
            static = {column: "no" for column in pf.CATEGORICAL}
            static.update(
                {
                    "Gender": ["male", "female"][ref % 2],
                    "Age_onset": nan if ref in (6, 11, 12, 21, 22) else 50.0 + ref,
                    "Height (m)": 1.6 + (ref % 10) / 100,
                    "Weight": 60.0 + ref,
                }
            )
            rows.append(
                {
                    "REF": ref,
                    **static,
                    **items,
                    **{column: nan for column in bd.DROPPED},
                    "medianDate": f"{1 + 10 * visit:02d}/01/2020",
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture
def toy_build(tmp_path):
    """The invented snapshot file and its build (with `build_dataset.py`)."""
    snapshots = tmp_path / "raw" / "snapshots.csv"
    split = tmp_path / "split"
    data = tmp_path / "build"
    for path in (snapshots.parent, split):
        path.mkdir()
    invented_snapshots().to_csv(snapshots, index=False)
    for name, refs in SPLIT_REFS.items():
        pd.DataFrame({"REF": list(refs)}).to_csv(split / f"{name}.csv", index=False)
    bd.main(
        Namespace(
            snapshots=snapshots,
            split_from=split,
            height_weight_mean="train",
            alsfrs_fill="forward-backward",
            out_dir=data,
        )
    )
    return snapshots, data


def test_main_on_an_invented_build(toy_build, tmp_path, monkeypatch):
    snapshots, data = toy_build
    # A toy build is far too small for whole-percent steps of 10 patients.
    monkeypatch.setattr(ds, "COARSE_STEP_PATIENTS", 0)
    out = tmp_path / "out"
    ds.main(
        ["--data-dir", str(data), "--snapshots", str(snapshots), "--out-dir", str(out)]
    )

    # The flow as `test_flow_counts_each_stage` has it: the data module drops 1-5,
    # and 11-20 give two examples each (the prefix before C1, and the whole).
    flow = pd.read_csv(out / "flow.csv", keep_default_na=False)
    expected = ds.flow_table(VISITS, SPLIT_REFS, FINAL_REFS, training_examples=20)
    assert flow.astype(str).equals(expected.astype(str))

    visit_counts = pd.read_csv(out / "visit_counts.csv", keep_default_na=False)
    assert visit_counts.astype(str).values.tolist() == [
        ["train", "1", "1", "5"],
        ["train", "2", "", "10"],
        ["test", "1", "", "10"],
    ]

    missing = pd.read_csv(out / "missingness.csv", dtype=str).set_index(
        ["split", "column"]
    )
    assert set(missing.index) == {("cohort", c) for c in pf.NUMERIC} | {
        ("train", c) for c in pf.ITEMS
    }
    # Measured before the fills: the five first visits of P12 count as missing,
    # though the build back-fills them.
    assert missing.loc[("train", "P12")].tolist() == ["35", "15", "0.14", "0.0"]
    built = pd.read_csv(data / "train.csv")
    assert not built.loc[built["REF"].isin(FINAL_REFS["train"]), "P12"].eq(-1).any()
    assert missing.loc[("train", "P1")].tolist() == ["35", "15", "0.0", "0.0"]
    # Numeric static columns over the source cohort only, the dropped patients
    # included.
    assert missing.loc[("cohort", "Age_onset")].tolist() == [
        "65",
        "30",
        "0.17",
        "0.17",
    ]
    assert missing.loc[("cohort", "Weight")].tolist()[2:] == ["0.0", "0.0"]

    table_s1 = pd.read_csv(out / "descriptive_statistics.csv")
    gender = table_s1.query("feature == 'Gender'")
    assert set(gender["level"]) == {"male", "female or Unknown"}

    provenance = json.loads((out / "provenance.json").read_text())
    assert provenance["snapshots_sha1"] == bd.sha1(snapshots)
    assert set(ds.CODE_FILES) == set(provenance["code_sha1"])


def test_main_rejects_another_snapshot_file_no_build_record_or_restricted_out_dir(
    toy_build, tmp_path
):
    snapshots, data = toy_build
    other = tmp_path / "raw" / "other.csv"
    other.write_text(snapshots.read_text() + "\n")
    with pytest.raises(ValueError, match="another snapshot file"):
        ds.main(
            ["--data-dir", str(data), "--snapshots", str(other)]
            + ["--out-dir", str(tmp_path / "out")]
        )
    for inside in (data / "out", snapshots.parent / "out", paths.DATA_DIR / "o"):
        with pytest.raises(SystemExit):
            ds.parse_args(
                ["--data-dir", str(data), "--snapshots", str(snapshots)]
                + ["--out-dir", str(inside)]
            )
    (data / "build.json").unlink()
    with pytest.raises(FileNotFoundError):
        ds.main(
            ["--data-dir", str(data), "--snapshots", str(snapshots)]
            + ["--out-dir", str(tmp_path / "out")]
        )


# The patient flow of the paper, with the single-visit train patients and the
# conditioned training examples; the final patients, and the train patients who never
# observe an endpoint item, where both publish them, as endpoint_counts.py counts them.
@needs_data
def test_real_flow_matches_the_survey_and_the_endpoint_counts():
    tables = ds.summarize(ds.DEFAULT_FINAL_DIR, bd.DEFAULT_SNAPSHOTS)
    flow = tables["flow"].set_index(["stage", "split"])
    patients = flow["patients"].to_dict()
    assert patients == {
        ("source", "all"): 1560,
        ("split", "train"): 1404,
        ("split", "test"): 156,
        ("all_items_missing", "train"): 34,
        ("all_items_missing", "test"): 6,
        ("final", "train"): 1370,
        ("final", "test"): 150,
        ("single_visit", "train"): 336,
        ("multi_visit", "train"): 1034,
    }
    snapshots = flow["snapshots"]
    assert snapshots[("source", "all")] == 8066
    assert snapshots[("final", "train")] == 7265
    # The test count is not printed; it is the build's test visits.
    real = pf.load_real(ds.DEFAULT_FINAL_DIR)
    assert snapshots[("final", "test")] == len(real.test)
    assert snapshots[("source", "all")] == (
        snapshots[("split", "train")] + snapshots[("split", "test")]
    )
    for split in ds.SPLITS:
        assert snapshots[("split", split)] == (
            snapshots[("final", split)] + snapshots[("all_items_missing", split)]
        )
    assert flow.loc[("multi_visit", "train"), "training_examples"] == 2764

    histogram = tables["visit_counts"]
    first = histogram[histogram["split"] == "train"].iloc[0]
    assert (first["min_visits"], first["max_visits"], first["patients"]) == (1, 1, 336)
    assert (histogram["patients"] >= 5).all()
    for split in ds.SPLITS:
        in_split = histogram["split"] == split
        assert histogram.loc[in_split, "patients"].sum() == patients[("final", split)]

    final = ec.load_data_modules(ec.DEFAULT_FINAL_DIR)[1]
    reference = ec.load_data_modules(ec.DEFAULT_REFERENCE_DIR)[1]
    counts = {
        key: t.loc[ec.FINAL] for key, t in ec.withheld_tables(final, reference).items()
    }
    for task in ec.TASKS:
        for split in ds.SPLITS:
            assert counts[task, split]["patients"] == patients[("final", split)]
    missing = tables["missingness"].set_index(["split", "column"])
    assert set(missing.index.get_level_values("split")) == {"cohort", "train"}
    n = patients[("final", "train")]
    for task, item in ((1, "P12"), (2, "P1"), (3, "P3"), (5, "P8")):
        never = counts[task, "train"]["item_never_observed"]
        if never != ec.WITHHELD:
            share = missing.loc[("train", item), "never_observed_share"]
            assert share == ds.whole_percent(Rate(int(never), n))


def table_s1_snapshots() -> pd.DataFrame:
    """Two visits of each of 20 patients: the statics on the first, missing on the
    second (each patient's first recorded value counts), and the gene columns'
    small levels to merge."""
    n = 20
    static = {column: ["no"] * n for column in ds.CATEGORICAL_STATICS}
    static.update(
        {
            "Gender": ["male"] * 12 + ["female"] * 6 + [nan] * 2,
            "Ethnicity": ["caucasian"] * 15 + ["african"] * 5,
            "SOD1 Mutation": [nan] * 8 + ["no"] * 7 + ["A4V"] * 3 + ["D90A"] * 2,
            "C9orf72": ["no"] * 9 + ["yes"] * 5 + ["_"] * 2 + [nan] * 4,
            "TARDBP mutation": [nan] * 14 + ["No"] * 4 + ["G298S"] * 2,
            "FUS mutation": [nan] * n,
            "Age_onset": [nan] + [50.0 + ref for ref in range(1, n)],
            "Height (m)": [1.6 + ref / 100 for ref in range(n)],
            "Weight": [60.0 + ref for ref in range(n)],
        }
    )
    first = pd.DataFrame({"REF": range(n), **static})
    second = first.assign(**{c: nan for c in static})
    return pd.concat([first, second]).sort_values("REF", kind="stable")


def test_descriptive_statistics_merges_the_small_levels():
    table = ds.descriptive_statistics(table_s1_snapshots()).set_index(
        ["feature", "level"]
    )
    assert list(dict.fromkeys(table.index.get_level_values(0))) == [
        *ds.NUMERIC_STATICS,
        *ds.CATEGORICAL_STATICS,
    ]
    # Quartiles over the patients with a value (Age_onset of 51 to 69).
    assert table.loc["Age_onset", "value"].tolist() == [55.5, 60.0, 64.5]
    assert table.loc["Weight", "value"].tolist() == [64.75, 69.5, 74.25]
    levels = {
        feature: table.loc[feature, ["patients", "percent"]].values.tolist()
        for feature in ("Gender", "SOD1 Mutation", "C9orf72", "TARDBP mutation")
    }
    assert levels == {
        "Gender": [[12, 60.0], [8, 40.0]],
        "SOD1 Mutation": [[8, 40.0], [7, 35.0], [5, 25.0]],
        "C9orf72": [[9, 45.0], [6, 30.0], [5, 25.0]],
        "TARDBP mutation": [[14, 70.0], [6, 30.0]],
    }
    assert table.loc["Gender"].index.tolist() == ["male", "female or Unknown"]
    assert table.loc["SOD1 Mutation"].index.tolist() == ["Unknown", "no", "any variant"]
    assert table.loc["C9orf72"].index.tolist() == ["no", "Unknown or unlabeled", "yes"]
    assert table.loc["TARDBP mutation"].index.tolist() == ["Unknown", "No or a variant"]
    assert table.loc["FUS mutation"].index.tolist() == ["Unknown"]
    assert table.loc["Ethnicity"].index.tolist() == ["caucasian", "african"]


def test_descriptive_statistics_refuses_a_level_of_one_to_four_patients():
    snapshots = table_s1_snapshots()
    snapshots.loc[snapshots["REF"] < 2, "Onset"] = "bulbar"
    with pytest.raises(ValueError, match="Onset"):
        ds.descriptive_statistics(snapshots)


# Table S1 of the paper: a few of its cells, every level of 5 patients or more and
# every categorical column summing to the cohort.
@needs_data
def test_real_descriptive_statistics_are_table_s1():
    table = ds.descriptive_statistics(bd.load_snapshots(bd.DEFAULT_SNAPSHOTS))
    table = table.set_index(["feature", "level"])
    assert table.loc["Age_onset", "value"].tolist() == [55.0, 64.0, 72.0]
    assert table.loc["Height (m)", "value"].tolist() == [1.58, 1.64, 1.71]
    assert table.loc[("Gender", "female or Unknown"), "patients"] == 688
    assert table.loc[("SOD1 Mutation", "any variant"), "patients"] == 7
    assert table.loc[("C9orf72", "Unknown or unlabeled"), "patients"] == 971
    assert table.loc[("FUS mutation", "No or a variant"), "patients"] == 62
    categorical = table["patients"].dropna()
    assert (categorical >= 5).all()
    assert categorical.groupby(level="feature").sum().eq(1560).all()
