"""
Tests for ct_patientflow/patient_frames.py.

Every patient here is invented; no test reads the restricted data.
"""

import pickle

import numpy as np
import pandas as pd
import pytest
from conftest import SENTINELS, UNSEEN, full, invented_build, scores, visits_frame

from ct_patientflow import patient_frames as pf


def test_harmonise_rounds_to_the_real_precision_and_snaps_to_sentinels():
    height, weight = SENTINELS["Height (m)"], SENTINELS["Weight"]
    frame = visits_frame(
        [
            ({"Age_onset": 63.4, "Height (m)": 1.7249, "Weight": 70.6}, [full(4)]),
            # within float error of the Height and Weight sentinels
            (
                {
                    "Age_onset": 0.3,
                    "Height (m)": height + 2e-7,
                    "Weight": weight - 2e-5,
                },
                [full(4)],
            ),
            # near the sentinels, beyond float error: recorded values
            ({"Age_onset": 0.6, "Height (m)": 1.6639, "Weight": 71.24}, [full(4)]),
        ]
    )
    out = pf.harmonise(frame, SENTINELS)
    assert out["Age_onset"].tolist() == [63.0, 0.0, 1.0]
    assert out["Height (m)"].tolist() == [1.72, height, 1.66]
    assert out["Weight"].tolist() == [71.0, weight, 71.0]  # whole kg
    assert frame["Age_onset"].iloc[0] == 63.4  # a copy


def test_harmonise_rounds_intervals_and_zeroes_the_first_visit():
    frame = visits_frame([({}, [full(4)] * 3), ({}, [full(4)] * 2)])
    frame["medianDate"] = [12.4, 30.6, 29.4, -3.0, 10.5]
    out = pf.harmonise(frame, SENTINELS)
    assert out["medianDate"].tolist() == [0.0, 31.0, 29.0, 0.0, 10.0]


def test_static_frame_turns_sentinels_into_missing_indicators():
    frame = visits_frame(
        [
            ({"Age_onset": 0.0, "Height (m)": SENTINELS["Height (m)"]}, [full(4)] * 2),
            ({"Weight": SENTINELS["Weight"]}, [full(3)]),
        ]
    )
    static = pf.static_frame(frame, SENTINELS)
    assert static.index.tolist() == [0, 1]
    assert static["Age_onset missing"].tolist() == [True, False]
    assert static["Height (m) missing"].tolist() == [True, False]
    assert static["Weight missing"].tolist() == [False, True]
    assert static["Age_onset"].isna().tolist() == [True, False]
    assert static["Weight"].tolist()[0] == 70.0
    assert (static[list(pf.CATEGORICAL)] == "no").all().all()


def test_subsample_patients_is_random_never_the_head_and_reproducible():
    frame = visits_frame([({}, [full(4)] * (1 + ref % 3)) for ref in range(200)])
    sample = pf.subsample_patients(frame, 20, seed=0)
    refs = sample["REF"].unique()
    assert len(refs) == 20 and set(refs) != set(range(20))
    assert refs.max() > 100  # spread over the frame, not its head
    # every visit of a chosen patient is kept, in order
    assert sample.groupby("REF").size().tolist() == [1 + r % 3 for r in refs]
    again = pf.subsample_patients(frame, 20, seed=0)
    pd.testing.assert_frame_equal(sample, again)
    other = pf.subsample_patients(frame, 20, seed=[0, 1])
    assert set(other["REF"]) != set(refs)
    with pytest.raises(ValueError):
        pf.subsample_patients(frame, 201, seed=0)


def test_subsample_patients_drops_all_missing_patients():
    frame = visits_frame(
        [({}, [full(-1)] * 2), ({}, [full(3), full(-1)]), ({}, [full(4)])]
    )
    assert pf.drop_all_missing(frame)["REF"].unique().tolist() == [1, 2]
    assert sorted(pf.subsample_patients(frame, 2, seed=0)["REF"].unique()) == [1, 2]
    with pytest.raises(ValueError):
        pf.subsample_patients(frame, 3, seed=0)


def test_event_visits_first_occurrence_per_event():
    frame = visits_frame(
        [
            # C1 (P12 <= 3) at visit 1; C2 (P1 <= 1) and C4 (P6 <= 1) at visit 2
            ({}, [scores(), scores(P12=3), scores(P12=0, P1=1, P6=0)]),
            # -1 never counts: P3 missing, then C3 (P3 <= 2) at visit 2
            ({}, [scores(P3=-1), scores(P3=-1), scores(P3=2)]),
            # no event
            ({}, [scores(), scores(P8=2)]),
            # C5 (P8 <= 1) and C4 (P5 <= 1) at the first visit
            ({}, [scores(P8=1, P5=1)]),
        ]
    )
    visits = pf.event_visits(frame)
    nan = np.nan
    expected = pd.DataFrame(
        [
            [1, 2, nan, 2, nan],
            [nan, nan, 2, nan, nan],
            [nan, nan, nan, nan, nan],
            [nan, nan, nan, 0, 0],
        ],
        index=pd.Index([0, 1, 2, 3], name="REF"),
        columns=list(pf.EVENTS),
    )
    pd.testing.assert_frame_equal(visits, expected, check_names=False)


def test_event_visits_without_any_event():
    visits = pf.event_visits(visits_frame([({}, [full(4)] * 2)]))
    assert visits.shape == (1, 5) and visits.isna().all().all()


def test_combination_keys_levels():
    nan = np.nan
    visits = pd.DataFrame(
        [
            [1, 2, nan, 2, nan],  # C1 before C2 = C4
            [3, 5, nan, 5, nan],  # same order, other visits
            [2, 1, nan, 2, nan],  # other order, same set
            [nan, nan, nan, nan, nan],
            [1, 2, nan, 3, nan],  # as the first, but C2 before C4: no tie
        ],
        columns=list(pf.EVENTS),
    )
    keys = {level: pf.combination_keys(visits, level) for level in pf.LEVELS}
    assert keys["set"][0] == keys["set"][1] == keys["set"][2] != keys["set"][3]
    assert keys["set"][4] == keys["set"][0]
    assert keys["order"][0] == keys["order"][1] != keys["order"][2]
    assert keys["order"][4] != keys["order"][0]  # the tie is part of the order
    assert keys["timed"].nunique() == 5
    for key in keys.values():
        assert key.map(hash).notna().all()
    with pytest.raises(ValueError):
        pf.combination_keys(visits, "dates")


def test_load_real_round_trip_on_an_invented_build(tmp_path):
    invented_build(tmp_path)
    real = pf.load_real(tmp_path)
    assert real.sentinels == pytest.approx(SENTINELS)
    assert real.train["REF"].nunique() == 11  # the all-missing patient dropped
    assert real.test["REF"].nunique() == 4
    assert set(real.train.columns) == pf.COLUMNS
    static = pf.static_frame(real.train, real.sentinels)
    assert static[[f"{c} missing" for c in pf.NUMERIC]].sum().tolist() == [1, 1, 1]
    first = ~real.train["REF"].duplicated()
    assert (real.train.loc[first, "medianDate"] == 0).all()
    assert set(real.train.loc[~first, "medianDate"]) <= set(range(30, 42))


def test_load_generated_harmonises_and_checks_the_schema(tmp_path):
    height = SENTINELS["Height (m)"] + 1e-7
    frame = visits_frame([({"Age_onset": 63.4, "Height (m)": height}, [full(4)] * 2)])
    path = tmp_path / "gen.pkl"
    path.write_bytes(pickle.dumps([frame, frame]))
    datasets = pf.load_generated(path, SENTINELS)
    assert len(datasets) == 2
    assert datasets[0]["Age_onset"].tolist() == [63.0, 63.0]
    assert datasets[0]["Height (m)"].tolist() == [SENTINELS["Height (m)"]] * 2
    items_only = pf.load_generated(path, SENTINELS, columns=pf.ITEMS)
    assert items_only[0].columns.tolist() == ["REF", *pf.ITEMS]
    path.write_bytes(pickle.dumps([frame.drop(columns="Weight")]))
    with pytest.raises(ValueError):
        pf.load_generated(path, SENTINELS)


def test_load_real_keeps_the_build_categorical_values(tmp_path):
    invented_build(tmp_path)
    real = pf.load_real(tmp_path)
    for split in ("train", "test"):
        raw = pd.read_csv(tmp_path / f"{split}.csv").set_index("REF")
        refs = getattr(real.module, f"{split}_refs")
        expected = raw.loc[refs, list(pf.CATEGORICAL)].reset_index(drop=True)
        frame = getattr(real, split)[list(pf.CATEGORICAL)]
        pd.testing.assert_frame_equal(frame, expected, check_names=False)
    # the legacy round trip alone relabels the unseen level as a train level
    assert UNSEEN in set(real.test["FUS mutation"])
    module_frame = real.module.sample_to_df(*real.module.test_dataset[:])
    assert UNSEEN not in set(module_frame["FUS mutation"])
