"""Tests for ct_patientflow/adherence.py, the prompts and tables of run_adherence.py,
run_adherence_timediff.py and run_adherence_healthgym.py, and the permuted runs of
permute_adherence_run.py.

Only the TimeDiff and Health Gym smoke tests read the restricted data (in place,
asserting aggregates only); they skip without it or, for TimeDiff, without its clone.
"""

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import math
import os
import pickle
import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import full, invented_build, scores, visits_frame

from ct_patientflow import paths
from ct_patientflow.adherence import (
    EVENTS,
    TIMING_BINS,
    by_support,
    disclose,
    first_occurrences,
    load_adherence,
    pair_support,
    prompt_frame,
    requests,
    summarize,
    summarize_prompts,
    support_bin,
    timing_histogram,
    unwanted_events,
)
from ct_patientflow.disclosure import WITHHELD
from ct_patientflow.healthgym import (
    HEALTHGYM_COMMIT,
    HYPERPARAMETERS,
    ConditionedHealthGym,
    checkpoint_paths,
    data_types,
)
from ct_patientflow.timediff import (
    TIMEDIFF_COMMIT,
    ChannelLayout,
    build_diffusion,
    condition_channels,
    data_module,
    timediff_dir,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "evaluation_notebooks" / "run_adherence.py"
_spec = importlib.util.spec_from_file_location("run_adherence", SCRIPT)
ra = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ra)
TIMEDIFF_SCRIPT = REPO_ROOT / "evaluation_notebooks" / "run_adherence_timediff.py"
_spec = importlib.util.spec_from_file_location(
    "run_adherence_timediff", TIMEDIFF_SCRIPT
)
rat = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rat)
HEALTHGYM_SCRIPT = REPO_ROOT / "evaluation_notebooks" / "run_adherence_healthgym.py"
_spec = importlib.util.spec_from_file_location(
    "run_adherence_healthgym", HEALTHGYM_SCRIPT
)
rah = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rah)
PERMUTE_SCRIPT = REPO_ROOT / "evaluation_notebooks" / "permute_adherence_run.py"
_spec = importlib.util.spec_from_file_location("permute_adherence_run", PERMUTE_SCRIPT)
pa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pa)
BUILD_SCRIPT = REPO_ROOT / "preprocessing_notebooks" / "build_dataset.py"
_spec = importlib.util.spec_from_file_location("build_dataset", BUILD_SCRIPT)
bd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bd)

# Decoded item columns (classes; class 0 = no score) read by the detector.
P1, P3, P5, P6, P8, P12 = 0, 2, 4, 5, 7, 11
nan = np.nan


def empty_trajectories(n):
    """`n` patients of 10 steps in which no event occurs."""
    return torch.zeros((n, 10, 12))


def diffs(x_t_hat, events, events_idx, detector="paper"):
    """First occurrence of the `events` minus their requested steps `events_idx`."""
    first = first_occurrences(x_t_hat, detector)
    return (first.gather(1, torch.tensor(events)) - torch.tensor(events_idx)).tolist()


def test_detector_on_time_early_late_never():
    x = empty_trajectories(1)
    x[0, 3, P12] = 2  # C1 at step 3, and again at step 7
    x[0, 7, P12] = 3
    x[0, 1, P8] = 1  # C5 at step 1
    x[0, 6, P1] = 1  # C2 at step 6
    out = diffs(x, [[0, 4, 1, 2]], [[3, 4, 2, 5]])
    assert out[0][:3] == [0.0, -3.0, 4.0]  # on time, early, late
    assert math.isnan(out[0][3])  # C3 never occurs


def test_detector_hit_at_step_0():
    x = empty_trajectories(2)
    x[0, 0, P8] = 1  # C5 at step 0 in the first patient, never in the second
    out = diffs(x, [[4], [4]], [[2], [2]])
    assert out[0] == [-2.0]
    assert math.isnan(out[1][0])


def test_detector_c4_reads_p5_or_p6():
    x = empty_trajectories(3)
    x[0, 2, P6] = 2
    x[1, 5, P5] = 1
    x[2, :, P5] = 3  # class 3 counts at neither item
    x[2, :, P6] = 3
    out = diffs(x, [[3], [3], [3]], [[0], [5], [0]])
    assert out[:2] == [[2.0], [0.0]]
    assert math.isnan(out[2][0])


def test_detector_keeps_the_notebook_thresholds():
    # Classes the notebook's detector does not count: C1 above class 3, C2
    # above class 1, C3 above class 2, C5 above class 1.
    x = empty_trajectories(1)
    x[0, :, P12] = 4
    x[0, :, P1] = 2
    x[0, :, P3] = 3
    x[0, :, P8] = 2
    assert all(math.isnan(d) for d in diffs(x, [[0, 1, 2, 4]], [[0, 0, 0, 0]])[0])
    x[0, 9, P3] = 2  # now C3 occurs at the last step
    assert diffs(x, [[2]], [[0]]) == [[9.0]]


def test_event_definition_detector_follows_the_built_events():
    """Every score of every item of each event, as `build_dataset.EVENTS` defines it."""
    assert tuple(bd.EVENTS) == EVENTS  # C1-C5 are the event classes 0-4
    cases = [
        (event, int(item[1:]) - 1, score, 0 <= score <= highest)
        for event, (items, highest) in enumerate(bd.EVENTS.values())
        for item in items
        for score in range(-1, 5)
    ]
    x = torch.full((len(cases), 1, 12), 5.0)  # score 4 everywhere: no event
    for row, (_, column, score, _) in enumerate(cases):
        x[row, 0, column] = score + 1  # decoded class = score + 1
    first = first_occurrences(x, "event_definition")
    out = first[torch.arange(len(cases)), [event for event, *_ in cases]]
    assert (~out.isnan()).tolist() == [occurs for *_, occurs in cases]


def test_detector_defaults_to_the_event_definition():
    x = empty_trajectories(1)
    x[0, 4, P12] = 4  # score 3: C1 by the event definition only
    assert first_occurrences(x)[0, 0] == 4
    assert math.isnan(first_occurrences(x, "paper")[0, 0])


def invented_frame():
    """
    Five requests over three prompts: on time, early, never, late, on time.
    Requested steps are objects with None, as in the stored files.
    """
    return pd.DataFrame(
        {
            "latent": [0, 0, 1],
            "C1": pd.Series([3, 2, 4], dtype=object),
            "C1_Diff": [0.0, -1.0, 0.0],
            "C2": pd.Series([None, 5, None], dtype=object),
            "C2_Diff": [nan, nan, nan],
            "C3": pd.Series([None, None, 0], dtype=object),
            "C3_Diff": [nan, nan, 2.0],
            "C4": pd.Series([None, None, None], dtype=object),
            "C4_Diff": [nan, nan, nan],
            "C5": pd.Series([None, None, None], dtype=object),
            "C5_Diff": [nan, nan, nan],
            "C1_FalsePositive": [None, None, None],
        }
    )


@pytest.mark.parametrize("stored_as_tuple", [True, False])
def test_load_adherence_casts_requested_steps(tmp_path, stored_as_tuple):
    path = tmp_path / "adherence.pkl"
    frame = invented_frame()
    with open(path, "wb") as f:
        pickle.dump((frame, [torch.zeros(2, 5)]) if stored_as_tuple else frame, f)
    loaded = load_adherence(path)
    for event in ("C1", "C2", "C3", "C4", "C5"):
        assert pd.api.types.is_numeric_dtype(loaded[event])
    assert loaded["C2"].isna().tolist() == [True, False, True]


def test_summary_overall(tmp_path):
    path = tmp_path / "adherence.pkl"
    with open(path, "wb") as f:
        pickle.dump(invented_frame(), f)
    row = summarize(load_adherence(path)).loc["all"]
    assert row["requests"] == 5
    assert row["occurrence"] == pytest.approx(4 / 5)
    assert row[["on_time_occurred", "early_occurred", "late_occurred"]].tolist() == (
        pytest.approx([2 / 4, 1 / 4, 1 / 4])
    )
    assert row[
        ["on_time_requested", "early_requested", "late_requested"]
    ].tolist() == pytest.approx([2 / 5, 1 / 5, 1 / 5])
    assert row["mean_bias"] == pytest.approx(1 / 4)
    assert row["abs_error"] == pytest.approx(3 / 4)
    # Quartiles of -1, 0, 0, 2 with linear interpolation.
    assert row[["q25", "median", "q75"]].tolist() == pytest.approx([-0.25, 0, 0.5])


def test_summary_groups():
    frame = invented_frame()
    by_event = summarize(frame, "event")
    assert by_event.index.tolist() == ["C1", "C2", "C3"]
    assert by_event.loc["C1", "on_time_occurred"] == pytest.approx(2 / 3)
    assert by_event.loc["C1", "mean_bias"] == pytest.approx(-1 / 3)
    assert by_event.loc["C2", "occurrence"] == 0
    assert math.isnan(by_event.loc["C2", "on_time_occurred"])
    assert by_event.loc["C3", "late_requested"] == 1

    by_latent = summarize(frame, "latent")
    assert by_latent["requests"].tolist() == [3, 2]
    assert by_latent["occurrence"].tolist() == pytest.approx([2 / 3, 1])

    by_count = summarize(frame, "n_requested")
    assert by_count["requests"].to_dict() == {1: 1, 2: 4}


def test_summary_per_prompt():
    # All occurred: yes, no (C2 never), yes. All on time: yes, no, no (C3 late).
    frame = invented_frame()
    row = summarize_prompts(frame).loc["all"]
    assert row["prompts"] == 3
    assert row[["all_occurred", "all_on_time"]].tolist() == pytest.approx(
        [2 / 3, 1 / 3]
    )

    by_count = summarize_prompts(frame, "n_requested")
    assert by_count["prompts"].to_dict() == {1: 1, 2: 2}
    assert by_count["all_occurred"].tolist() == pytest.approx([1, 1 / 2])
    assert by_count["all_on_time"].tolist() == pytest.approx([1, 0])

    by_latent = summarize_prompts(frame, "latent")
    assert by_latent["all_occurred"].tolist() == pytest.approx([1 / 2, 1])
    assert by_latent["all_on_time"].tolist() == pytest.approx([1 / 2, 0])


# The submitted paper's adherence result, in the submitted workspace.
SUBMITTED = os.environ.get("CT_PFLOW_SUBMITTED")
STORED = SUBMITTED and Path(
    SUBMITTED,
    "evaluation_notebooks",
    "adherence_2025-04-24 14:00:48_10-timesteps_zeros_everywhere.pkl",
)


@pytest.mark.skipif(
    not (STORED and STORED.is_file()),
    reason="the submitted workspace ($CT_PFLOW_SUBMITTED) is not available",
)
def test_paper_numbers_from_the_stored_result():
    frame = load_adherence(STORED)
    overall = summarize(frame).loc["all"]
    assert overall[
        ["on_time_occurred", "early_occurred", "late_occurred", "mean_bias"]
    ].tolist() == pytest.approx([0.583, 0.304, 0.113, -0.667], abs=5e-4)
    assert overall["occurrence"] == pytest.approx(0.9849, abs=5e-5)

    by_event = summarize(frame, "event")
    assert by_event["on_time_occurred"].tolist() == pytest.approx(
        [0.899, 0.586, 0.115, 0.449, 0.839], abs=5e-4
    )
    assert by_event["occurrence"].tolist() == pytest.approx(
        [0.9963, 0.9937, 0.9371, 0.9997, 0.9979], abs=5e-5
    )

    by_latent = summarize(frame, "latent")
    assert (by_latent[["q25", "median", "q75"]] == [-1, 0, 0]).all().all()
    assert by_latent["occurrence"].max() == pytest.approx(0.9893, abs=5e-5)

    prompts = summarize_prompts(frame, "n_requested")
    assert prompts.loc[2, "all_occurred"] == pytest.approx(0.7820, abs=5e-5)


def generated_frame():
    """
    Five prompts as `prompt_frame` keeps them (requested step and first
    occurrence of each event):
    0. C1 at 3 (first at 3: on time), C2 at 5 (first at 1: 4 early); C3 occurs
       at 2 unrequested; 3 slots, 1 unwanted;
    1. C1 at 0 (never); C2 occurs at 4 unrequested; 4 slots, 1 unwanted;
    2. all five: C1 +1, C2 -2, C3 at step 12 (pooled as 10) +1, C4 -1, C5 +5;
       no slot;
    3. no event requested; C3 occurs at 7; 5 slots, 1 unwanted;
    4. C1-C4 at 0, all on time; C5 never; 1 slot, none unwanted.
    """
    requested = np.array(
        [
            [3, 5, nan, nan, nan],
            [0, nan, nan, nan, nan],
            [2, 2, 12, 1, 4],
            [nan, nan, nan, nan, nan],
            [0, 0, 0, 0, nan],
        ]
    )
    first = np.array(
        [
            [3, 1, 2, nan, nan],
            [nan, 4, nan, nan, nan],
            [3, 0, 13, 0, 9],
            [nan, nan, 7, nan, nan],
            [0, 0, 0, 0, nan],
        ]
    )
    return prompt_frame(requested, first, np.array([0, 0, 1, 1, 1]))


def test_prompt_frame_keeps_requests_differences_and_first_occurrences():
    frame = generated_frame()
    assert frame.loc[0, ["C1", "C1_Diff", "C1_First"]].tolist() == [3, 0, 3]
    assert frame.loc[0, "C2_Diff"] == -4
    assert np.isnan(frame.loc[0, "C3_Diff"]) and frame.loc[0, "C3_First"] == 2
    assert np.isnan(frame.loc[1, "C1_Diff"])  # requested, never occurs
    assert "prompt" not in frame
    with_prompt = prompt_frame(
        np.full((2, 5), nan), np.full((2, 5), nan), [0, 1], [7, 7]
    )
    assert with_prompt["prompt"].tolist() == [7, 7]


def test_requests_pool_late_steps():
    table = requests(generated_frame())
    assert len(table) == 12
    assert table["n_requested"].value_counts().to_dict() == {5: 5, 4: 4, 2: 2, 1: 1}
    assert table.loc[table["event"] == "C3", "step"].tolist() == [10, 0]


def test_timing_histogram_bins_and_denominators():
    frame = generated_frame()
    row = timing_histogram(frame).loc["all"]
    assert row["requests"] == 12
    # Differences: 0, -4, never, +1, -2, +1, -1, +5, then four on time.
    expected = {"never": 1, "<=-3": 1, "-2": 1, "-1": 1, "0": 5, "+1": 2, "+2": 0}
    expected[">=+3"] = 1
    assert row[list(TIMING_BINS)].tolist() == pytest.approx(
        [expected[b] / 12 for b in TIMING_BINS]
    )
    by_event = timing_histogram(frame, "event")
    assert by_event["requests"].to_dict() == {
        "C1": 4,
        "C2": 3,
        "C3": 2,
        "C4": 2,
        "C5": 1,
    }
    assert by_event.loc["C1", ["never", "0", "+1"]].tolist() == pytest.approx(
        [1 / 4, 2 / 4, 1 / 4]
    )
    assert by_event[list(TIMING_BINS)].sum(axis=1).tolist() == pytest.approx([1] * 5)
    by_step = timing_histogram(frame, "step")
    assert by_step.loc[2, "requests"] == 2  # C1 +1 and C2 -2 of prompt 2
    assert by_step.loc[10, "+1"] == 1


def test_written_tables_label_pooled_steps(tmp_path):
    frame = generated_frame()  # prompt 2 requests C3 at step 12
    ra.write_tables(tmp_path, [ra.tables({"a": frame}, "grid", ra.TABLES)], {})
    timing = pd.read_csv(tmp_path / "timing.csv", dtype={"step": str})
    steps = timing.loc[timing["by"] == "step", "step"].tolist()
    assert steps == ["0", "1", "2", "3", "4", "5", ">=10"]
    assert timing.loc[timing["by"] == "all", "step"].isna().all()


def test_timing_bin_edges():
    """One C1 request per prompt, with differences -4 to +4 and never."""
    errors = [-4, -3, -2, -1, 0, 1, 2, 3, 4, nan]
    requested = np.full((10, 5), nan)
    requested[:, 0] = 5
    first = requested.copy()
    first[:, 0] += errors
    counts = timing_histogram(prompt_frame(requested, first, np.zeros(10)))
    shares = counts.loc["all", list(TIMING_BINS)] * 10
    assert shares.round().astype(int).tolist() == [1, 2, 1, 1, 1, 1, 1, 2]


def test_off_target_error_and_summary_by_step():
    frame = generated_frame()
    row = summarize(frame).loc["all"]
    # Occurred, not on time: -4, +1, -2, +1, -1, +5.
    assert row["off_target"] == 6
    assert row["off_target_abs_error"] == pytest.approx(14 / 6)
    assert row["off_target_within_1"] == pytest.approx(3 / 6)
    by_step = summarize(frame, "step")
    assert by_step.loc[0, "requests"] == 5  # prompt 1's C1, prompt 4's four
    assert by_step.loc[0, "occurrence"] == pytest.approx(4 / 5)
    assert by_step.loc[0, "off_target"] == 0
    assert math.isnan(by_step.loc[0, "off_target_abs_error"])


def test_joint_exact_timing_leaves_out_prompts_without_requests():
    frame = generated_frame()
    row = summarize_prompts(frame).loc["all"]
    assert row["prompts"] == 4  # the no-event prompt has no request
    assert row[["all_occurred", "all_on_time"]].tolist() == pytest.approx(
        [3 / 4, 1 / 4]
    )
    by_count = summarize_prompts(frame, "n_requested")
    assert by_count["all_on_time"].to_dict() == {1: 0, 2: 0, 4: 1, 5: 0}


def test_unwanted_event_denominators():
    frame = generated_frame()
    row = unwanted_events(frame).loc["all"]
    # Prompt 2 requests all five events: no slot, left out.
    assert row[["prompts", "slots"]].tolist() == [4, 13]
    assert row["any_unwanted"] == pytest.approx(3 / 4)
    assert row["unwanted_rate"] == pytest.approx(3 / 13)

    by_count = unwanted_events(frame, "n_requested")
    assert by_count["slots"].to_dict() == {0: 5, 1: 4, 2: 3, 4: 1}
    assert by_count["any_unwanted"].to_dict() == {0: 1, 1: 1, 2: 1, 4: 0}
    assert by_count["unwanted_rate"].tolist() == pytest.approx([1 / 5, 1 / 4, 1 / 3, 0])

    by_event = unwanted_events(frame, "event")
    assert by_event["slots"].to_dict() == {"C1": 1, "C2": 2, "C3": 3, "C4": 3, "C5": 4}
    assert by_event["unwanted_rate"].tolist() == pytest.approx([0, 1 / 2, 2 / 3, 0, 0])

    cross = unwanted_events(frame, ["n_requested", "event"])
    assert cross.loc[(2, "C3"), ["slots", "unwanted_rate"]].tolist() == [1, 1]
    assert 5 not in cross.index.get_level_values("n_requested")


def test_no_event_rates():
    """No-event prompts: every event is a slot, so the rates are P(any event) and
    P(each event)."""
    first = np.full((4, 5), nan)
    first[0, 2] = 3  # C3 in the first patient
    first[1, [2, 3]] = 0  # C3 and C4 in the second
    frame = prompt_frame(np.full((4, 5), nan), first, np.arange(4))
    row = unwanted_events(frame).loc["all"]
    assert row[["prompts", "slots"]].tolist() == [4, 20]
    assert row["any_unwanted"] == pytest.approx(2 / 4)
    by_event = unwanted_events(frame, "event")["unwanted_rate"]
    assert by_event.tolist() == pytest.approx([0, 0, 2 / 4, 1 / 4, 0])
    per_latent = unwanted_events(frame, ["latent", "event"])
    assert per_latent.loc[(1, "C4"), "unwanted_rate"] == 1


def test_patients_count_distinct_prompts():
    frame = generated_frame().assign(prompt=[0, 1, 2, 3, 4])
    two_latents = pd.concat([frame, frame.assign(latent=frame["latent"] + 2)])
    assert summarize(two_latents).loc["all", ["requests", "patients"]].tolist() == [
        24,
        4,
    ]
    assert timing_histogram(two_latents).loc["all", "patients"] == 4
    assert summarize_prompts(two_latents).loc[
        "all", ["prompts", "patients"]
    ].tolist() == [
        8,
        4,
    ]
    assert unwanted_events(two_latents).loc["all", ["slots", "patients"]].tolist() == [
        26,
        4,
    ]


def training_examples():
    """
    Condition tokens of invented training examples, prefixes of a patient
    repeating its earlier tokens: (C1, 0) in patients 0-5 (twice for patient 0),
    (C2, 1) in patients 6-7, (C3, 4) in patients 0-5 and 8-24, (C4, 15) in patients
    8-10
    (a step the grid never requests); no event (5) and padding (6) tokens too.
    """
    rows = [[0, 6], [0, 2]] + [[0, 2]] * 5 + [[1, 6]] * 2 + [[3, 2]] * 3
    steps = [[0, 0], [0, 4]] + [[0, 4]] * 5 + [[1, 0]] * 2 + [[15, 4]] * 3
    patients = [0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    rows += [[2, 6]] * 14 + [[5, 6]]
    steps += [[4, 0]] * 14 + [[20, 0]]
    patients += list(range(11, 25)) + [30]
    return np.array(rows), np.array(steps), patients


def test_pair_support_counts_patients_once():
    pairs = pair_support(*training_examples())
    counts = pairs.groupby(["event", "step"])["patient"].nunique().to_dict()
    assert counts == {("C1", 0): 6, ("C2", 1): 2, ("C3", 4): 23, ("C4", 15): 3}
    assert len(pairs) == len(pairs.drop_duplicates())


def test_support_bins_and_their_patients():
    pairs = pair_support(*training_examples())
    # Requests of C1 at 0 (5-19), C2 at 1 (1-4), C3 at 4 (>= 20), C5 at 3 (0).
    requested = np.array(
        [[0, 1, nan, nan, nan], [nan, nan, 4, nan, 3], [0, nan, nan, nan, nan]]
    )
    first = np.array(
        [[0, 1, nan, nan, nan], [nan, nan, 6, nan, 3], [1, nan, nan, nan, nan]]
    )
    frame = prompt_frame(requested, first, np.zeros(3))
    table = by_support(frame, pairs)
    assert table.index.tolist() == ["0", "1-4", "5-19", ">=20"]
    assert table["requests"].tolist() == [1, 1, 2, 1]
    # Patients over the requested pairs only: C4 at 15 is not requested.
    assert table["support_patients"].tolist() == [0, 2, 6, 23]
    assert table.loc["5-19", "on_time_requested"] == pytest.approx(1 / 2)
    assert table.loc[">=20", "late_requested"] == 1
    within = by_support(frame, pairs, "n_requested")
    assert within.loc[(1, "5-19"), "requests"] == 1
    assert within.loc[(2, "1-4"), "support_patients"] == 2

    # As written: the grid's rates in full, a bin's 1-4 patients as a bound.
    support = ra.tables({"run": frame}, "grid", {}, pairs=pairs)["support"]
    rows = support[support["by"] == "support"].set_index("support")
    assert rows["support_patients"].tolist() == [0, "<5", 6, 23]
    assert rows.loc["1-4", "on_time_requested"] == 1
    assert rows.loc["5-19", "on_time_requested"] == 1 / 2


def test_support_bin_edges():
    patients = pd.Series([0, 1, 4, 5, 19, 20, 300])
    assert support_bin(patients).tolist() == [
        "0",
        "1-4",
        "1-4",
        "5-19",
        "5-19",
        ">=20",
        ">=20",
    ]


def test_disclose_withholds_small_groups_and_their_complements():
    table = pd.DataFrame(
        {"patients": [3, 7, 30, 38], "requests": [6, 14, 60, 76]},
        index=pd.Index(["C1", "C2", "C3", "C4"], name="event"),
    )
    table["rate"] = [0.5, 0.123456, 0.25, 0.9]
    published = disclose(table, population=40)
    assert (published.loc["C1"] == WITHHELD).all()  # 3 patients
    assert (published.loc["C4"] == WITHHELD).all()  # all but 2 of 40
    assert published.loc["C2"].tolist() == [7, 14, 0.123]
    assert published.loc["C3", "rate"] == 0.25


def test_disclose_joins_a_lone_withheld_row_in_a_partition():
    table = pd.DataFrame(
        {"patients": [3, 7, 30, 12, 9, 20]},
        index=pd.MultiIndex.from_product(
            [[1, 2], ["C1", "C2", "C3"]], names=["n_requested", "event"]
        ),
    )
    table["rate"] = 0.5
    # By n_requested, (1, C1) is alone, so (1, C2) joins it; by event, C1 and C2
    # then have one withheld row each, so (2, C1) and (2, C2) join.
    published = disclose(table, partitions=[["n_requested"], ["event"]])
    withheld = published["patients"] == WITHHELD
    assert withheld.to_dict() == {
        (1, "C1"): True,
        (1, "C2"): True,
        (1, "C3"): False,
        (2, "C1"): True,
        (2, "C2"): True,
        (2, "C3"): False,
    }
    whole = disclose(table.droplevel(0).iloc[:3], partitions=[[]])
    assert whole["patients"].tolist() == [WITHHELD, WITHHELD, 30]
    alone = disclose(table.droplevel(0).iloc[:3])
    assert alone["patients"].tolist() == [WITHHELD, 7, 30]


def test_disclose_joins_withheld_rows_all_under_the_minimum():
    """
    Two withheld rows of 1 and 2 patients: their sum would follow from the
    partition's total, so the shown row with the fewest patients joins them. Rows
    of 2 and 3 patients sum to 5 but may share patients (fewer than 5 in all), so
    the next row still joins them; a withheld row of 5 or more ends the joining.
    """
    table = pd.DataFrame(
        {"patients": [1, 2, 9, 6, 40]},
        index=pd.Index(["C1", "C2", "C3", "C4", "C5"], name="event"),
    )
    table["rate"] = 0.5
    published = disclose(table, partitions=[[]])
    assert published["patients"].tolist() == [WITHHELD, WITHHELD, 9, WITHHELD, 40]
    table["patients"] = [2, 3, 9, 6, 40]
    published = disclose(table, partitions=[[]])
    assert published["patients"].tolist() == [WITHHELD, WITHHELD, 9, WITHHELD, 40]


def test_tables_of_real_prompts_are_disclosed_and_pooled():
    """Five invented patients, three of them with C1 at step 0."""
    requested = np.full((5, 5), nan)
    requested[:3, 0] = 0
    requested[3:, 1] = 2
    first = requested.copy()
    prompt = np.tile(np.arange(5), 2)
    latent = np.repeat([0, 1], 5)
    frame = prompt_frame(requested[prompt], first[prompt], latent, prompt)
    named = ra.tables({"a": frame, "b": frame}, "test", ra.TABLES, size=5)
    assert set(named) == set(ra.TABLES)
    timing = named["timing"]
    assert set(timing["run"]) == {"a", "b", "pooled"}
    overall = timing[(timing["by"] == "all") & (timing["run"] == "pooled")]
    assert overall[["requests", "patients"]].values.tolist() == [[20, 5]]
    by_event = timing[timing["by"] == "event"]
    assert (by_event["patients"] == WITHHELD).all()  # 3 and 2 patients
    assert named["unwanted"]["by"].unique().tolist() == [
        "all",
        "event",
        "n_requested",
        "latent",
        "n_requested+event",
        "latent+event",
    ]
    # Over 7 patients, the overall row (5 of them) gives away the other 2.
    timing = ra.tables({"a": frame}, "test", ra.TABLES, size=7)["timing"]
    assert (timing.loc[timing["by"] == "all", "patients"] == WITHHELD).all()


def test_generate_first_keeps_each_prompt_with_its_latent(monkeypatch):
    """
    Stubs: the solver passes the latent number (static latent) and the prompt's
    first requested step on, and the decoder puts C1 at the first and C2 at the
    second, so the first occurrences give each row's latent and prompt back.
    """
    widths = []

    def solve(models, z_static, z_temporal, events, events_idx, *rest):
        widths.append(z_temporal.shape[1])
        return torch.stack([z_static[:, 0], events_idx[:, 0].float()], 1), z_temporal

    class Decoder:
        def decode(self, z_static, z_temporal, transform_and_unify_output, **_):
            x_t = torch.zeros((len(z_static), z_temporal.shape[1], 13))
            rows = torch.arange(len(z_static))
            x_t[rows, z_static[:, 0].long(), P12] = 1  # C1 at the latent number
            x_t[rows, z_static[:, 1].long(), P1] = 1  # C2 at the requested step
            return None, x_t

    monkeypatch.setattr(ra, "solve", solve)
    monkeypatch.setattr(ra, "BATCH_SIZE", 4)
    requested = np.full((3, 5), nan)
    requested[:, 1] = [2, 4, 6]
    lengths = np.array([7, 8, 7])
    latents = (torch.arange(3.0)[:, None].repeat(1, 2), torch.zeros((3, 50, 2)))
    latent = np.repeat(np.arange(3), 3)
    prompt = np.tile(np.arange(3), 3)
    args = argparse.Namespace(gamma=4.0, null="token", detector="event_definition")
    first = ra.generate_first(
        None, Decoder(), requested, lengths, latents, prompt, latent, args
    )
    assert first[:, 0].tolist() == latent.tolist()
    assert first[:, 1].tolist() == requested[prompt, 1].tolist()
    # Batches of 4, 4 and 1 pairs; one latent step more than the longest prompt.
    assert widths == [9, 9, 8]


def test_real_prompts_and_their_conditions():
    frame = visits_frame(
        [
            ({}, [full(4), scores(P3=2), scores(P3=1, P12=3)]),  # C3 at 1, C1 at 2
            ({}, [full(-1), full(-1)]),  # all missing: no prompt
            ({}, [full(4), full(4)]),  # no event
        ]
    )
    frame["REF"] = frame["REF"].map({0: 9, 1: 4, 2: 5})
    requested, lengths = ra.real_prompts(frame)
    np.testing.assert_array_equal(
        requested, [[nan] * 5, [2, nan, 1, nan, nan]]  # REF 5, then REF 9
    )
    assert lengths.tolist() == [2, 3]
    events, steps = ra.conditions(requested, lengths)
    assert events.tolist() == [[ra.NO_EVENT_CLASS, ra.PADDING_CLASS], [0, 2]]
    assert steps.tolist() == [[4, 0], [2, 1]]
    # A grid prompt gives the grid's tokens.
    events, steps = ra.conditions(np.array([[nan, 3, nan, 0, 7.0]]), np.array([10]))
    assert events.tolist() == [[1, 3, 4]] and steps.tolist() == [[3, 0, 7]]


def test_prompt_grid_matches_the_notebook():
    grid = ra.prompt_grid()
    assert sum(len(steps) for _, steps in grid) == 161_050
    assert grid[0] == ((0,), [(s,) for s in range(10)])
    assert grid[5][0] == (0, 1) and grid[5][1][:2] == [(0, 0), (0, 1)]
    assert grid[-1][0] == (0, 1, 2, 3, 4)

    batches = list(ra.prompt_batches(max_prompts=650))
    assert [len(steps) for _, _, steps in batches] == [10] * 5 + [100] * 6
    assert {latent for latent, _, _ in batches} == {0}
    sizes = [len(steps) for latent, _, steps in ra.prompt_batches() if latent == 0]
    assert sizes.count(ra.BATCH_SIZE) == 5 * 9 + 97


def grid_trajectories():
    """
    Decoded features (13, with ``medianDate`` last) of the grid's first 20
    prompts: C1 alone at steps 0-9, then C2 alone at steps 0-9. P12 is at class
    4 (score 3) from step 3 on, which only the event definition counts as C1.
    """
    x = torch.zeros((20, 10, 13))
    x[:, 3:, P12] = 4
    x[:, :, -1] = 1.0  # medianDate, never read
    return x


def test_adherence_frame_follows_the_grid():
    steps = list(range(10))
    for detector, c1_diffs in [
        ("paper", [math.nan] * 10),
        ("event_definition", [3.0 - s for s in steps]),
    ]:
        frame = ra.adherence_frame(grid_trajectories(), 20, detector)
        assert frame["latent"].tolist() == [0] * 20
        assert frame["C1"].tolist()[:10] == steps
        assert frame["C2"].tolist()[10:] == steps
        assert frame[["C1", "C1_Diff"]].iloc[10:].isna().all().all()
        assert frame["C2_Diff"].isna().all()  # requested but never occurs
        np.testing.assert_array_equal(frame["C1_Diff"].iloc[:10], c1_diffs)
        # C1 occurs unrequested in the C2 prompts by the event definition only.
        assert frame["C1_First"].iloc[10:].notna().all() == (detector != "paper")


def test_rescore_writes_next_to_the_run(tmp_path):
    (tmp_path / "config.json").write_text('{"max_prompts": 20, "prompts": 20}')
    torch.save({"x_t": grid_trajectories()}, tmp_path / "trajectories.pt")
    (tmp_path / "adherence.pkl").write_bytes(b"stored")

    frame = ra.rescore(tmp_path, "event_definition")
    assert frame.equals(ra.adherence_frame(grid_trajectories(), 20, "event_definition"))
    assert pd.read_pickle(tmp_path / "adherence_event_definition.pkl").equals(frame)
    record = (tmp_path / "adherence_event_definition.json").read_text()
    assert '"detector": "event_definition"' in record
    assert (tmp_path / "adherence.pkl").read_bytes() == b"stored"


def test_detector_option_and_modes(tmp_path):
    args = ra.parse_args(["--out-dir", str(tmp_path)])
    assert args.detector == "event_definition" and args.version == ["null_p0.1_s42"]
    # The paper's model and sampler.
    assert (args.models_dir, args.vae) == (
        paths.RESULTS_DIR / "models",
        paths.RESULTS_DIR / "models" / "vae_final.pt",
    )
    assert (args.null, args.gamma, args.seed) == ("token", 4.0, 42)
    args = ra.parse_args(["--out-dir", str(tmp_path), "--detector", "paper"])
    assert args.detector == "paper"  # accepted on generation
    args = ra.parse_args(
        ["--prompts", "train", "none", "--version", "a", "b", "--tables-dir", "t"]
        + ["--data-dir", "d"]
    )
    assert args.prompts == ["train", "none"] and args.version == ["a", "b"]
    assert ra.parse_args(["--prompts", "none", "--tables-dir", "t"]).data_dir is None
    for argv in (
        ["--out-dir", "o", "--version", "a", "b"],  # one model per grid run
        ["--runs", "r", "--out-dir", "o", "--data-dir", "d"],
        ["--runs", "r", "--prompts", "test", "--tables-dir", "t", "--data-dir", "d"],
        ["--prompts", "test", "--paired-run", "r", "--tables-dir", "t"],
        ["--runs", "r", "--tables-dir", "t"],  # real patients without --data-dir
        ["--prompts", "none", "test", "--tables-dir", "t"],
    ):
        with pytest.raises(SystemExit):
            ra.parse_args(argv)


def test_run_tables_record_the_detector(tmp_path, monkeypatch):
    run = tmp_path / "run_g4"
    run.mkdir()
    config = {"max_prompts": 20, "prompts": 20, "models_dir": str(tmp_path)}
    config.update(version="v", gamma=4.0, null="token")
    (run / "config.json").write_text(json.dumps(config))
    torch.save({"x_t": grid_trajectories()}, run / "trajectories.pt")
    pairs = pair_support(np.array([[0]]), np.array([[3]]), [1])
    monkeypatch.setattr(ra, "training_pairs", lambda data_dir: pairs)
    tables_dir = tmp_path / "tables"
    argv = ["--runs", str(run), "--tables-dir", str(tables_dir)]
    ra.run_tables(ra.parse_args(argv + ["--data-dir", str(tmp_path)]))

    written = json.loads((tables_dir / "config.json").read_text())
    assert written["detector"] == "event_definition"
    assert written["runs"][0]["version"] == "v"
    timing = pd.read_csv(tables_dir / "timing.csv")
    assert timing.loc[timing["by"] == "all", "occurrence"].tolist() == [0.5]
    support = pd.read_csv(tables_dir / "support.csv")
    assert support.loc[support["by"] == "support", "support"].tolist() == ["0", "1-4"]
    small = support[support["support"] == "1-4"]
    assert small["requests"].tolist() == [1, 1]  # C1 at step 3, all and by count
    assert small["support_patients"].tolist() == ["<5", "<5"]


# run_adherence_timediff.py: the adherence of the TimeDiff baseline.

DATA_DIR = paths.BUILD_DIR
needs_timediff = pytest.mark.skipif(
    not (DATA_DIR.is_dir() and timediff_dir().is_dir()),
    reason="restricted data or TimeDiff clone not found",
)
# An item of each of C1-C5; class 1 (score 0) is the event by both detectors.
EVENT_ITEMS = [P12, P1, P3, P5, P8]


def grid_requests(max_prompts):
    """The requested step of each event (NaN if not requested) of the grid's first
    `max_prompts` prompts, prompt by prompt from `prompt_batches`."""
    rows = []
    for _, events, step_tuples in ra.prompt_batches(max_prompts):
        for steps in step_tuples:
            row = [nan] * len(EVENTS)
            for event, step in zip(events, steps):
                row[event] = step
            rows.append(row)
    return np.array(rows)


def batch_seed(seed, k):
    """The documented noise seed of batch `k` of a run with `--seed` `seed`."""
    return int(np.random.SeedSequence([seed, k]).generate_state(1)[0])


def stub_timediff(monkeypatch, models_dir):
    """
    Stand-ins for the models ``a`` and ``b`` in `models_dir` (trained on the build
    in `models_dir`) and for their sampler, which puts each event at the visit its
    condition channel asks and no other event. Returns the list of the sampler's
    (condition channels, seed) calls.
    """
    calls = []

    def load_trained(models_dir_, name, device="cuda"):
        return SimpleNamespace(
            diffusion=None,
            layout=SimpleNamespace(max_visits=31),
            min=None,
            max=None,
            config={"data_dir": str(models_dir)},
        )

    def sample_patients(diffusion, layout, data_min, data_max, first, lengths, seed):
        condition = condition_channels(first, lengths, layout.max_visits)
        calls.append((condition, seed))
        x_t = torch.zeros((len(condition), layout.max_visits, 13))
        x_t[..., EVENT_ITEMS] = condition[:, : len(EVENTS)].transpose(1, 2)
        return None, x_t[:, : int(max(lengths))], None

    monkeypatch.setattr(rat, "load_trained", load_trained)
    monkeypatch.setattr(rat, "sample_patients", sample_patients)
    for name in ("a", "b"):
        (models_dir / f"timediff_{name}.pt").write_bytes(name.encode())
    return calls


def test_timediff_grid_conditions_follow_the_grid(monkeypatch, tmp_path):
    """
    The condition channels of a grid run: each requested event at its step, visits
    0-9; batches of --batch-size consecutive prompts across the grid's batches (of
    10, 100 and 1,000 here), batch k seeded from (--seed, k).
    """
    calls = stub_timediff(monkeypatch, tmp_path)
    argv = ["--models-dir", str(tmp_path), "--version", "a", "--max-prompts", "2050"]
    argv += ["--batch-size", "512", "--seed", "7", "--out-dir", str(tmp_path / "run")]
    rat.main(argv)
    sizes = [(len(condition), seed) for condition, seed in calls]
    expected = [(n, batch_seed(7, k)) for k, n in enumerate([512] * 4 + [2])]
    assert sizes == expected and len({seed for _, seed in sizes}) == 5
    requested = grid_requests(2050)
    expected = torch.zeros((2050, len(EVENTS) + 1, 31))
    expected[:, -1, :10] = 1  # the visit-exists channel
    prompt, event = np.nonzero(~np.isnan(requested))
    expected[prompt, event, requested[prompt, event].astype(int)] = 1
    assert torch.equal(torch.cat([condition for condition, _ in calls]), expected)


def test_timediff_grid_run_scores_through_run_adherence(monkeypatch, tmp_path):
    """Each patient of a grid run is scored against its own prompt, and the
    unchanged ``run_adherence.py --runs`` reads the run."""
    stub_timediff(monkeypatch, tmp_path)
    run = tmp_path / "run"
    argv = ["--models-dir", str(tmp_path), "--version", "a", "--max-prompts", "2050"]
    rat.main(argv + ["--batch-size", "512", "--out-dir", str(run)])
    saved = torch.load(run / "trajectories.pt", weights_only=True)
    assert saved["x_t"].shape == (2050, 10, 13) and saved["seed"] == 42
    frame = pd.read_pickle(run / "adherence_event_definition.pkl")
    requested = grid_requests(2050)
    np.testing.assert_array_equal(frame[list(EVENTS)].to_numpy(float), requested)
    # The stand-in samples what each condition asks: every request on time.
    assert summarize(frame).loc["all", "on_time_requested"] == 1
    assert unwanted_events(frame).loc["all", "any_unwanted"] == 0
    config = json.loads((run / "config.json").read_text())
    keys = ("prompts", "max_prompts", "version", "gamma", "null")
    assert [config[k] for k in keys] == [2050, 2050, "a", None, None]

    pairs = pair_support(np.array([[0]]), np.array([[3]]), [1])
    monkeypatch.setattr(ra, "training_pairs", lambda data_dir: pairs)
    tables_dir = tmp_path / "tables"
    argv = ["--runs", str(run), "--tables-dir", str(tables_dir)]
    ra.run_tables(ra.parse_args(argv + ["--data-dir", str(tmp_path)]))
    timing = pd.read_csv(tables_dir / "timing.csv")
    overall = timing.loc[timing["by"] == "all", ["requests", "on_time_requested"]]
    assert overall.values.tolist() == [[np.isfinite(requested).sum(), 1]]


def test_timediff_prompt_sets_keep_each_prompt_with_its_draw(monkeypatch, tmp_path):
    """
    Every model samples each prompt --latents times, latent by latent, prompts in
    order, each with its own length, in batches of --batch-size seeded from
    (--seed, k), the same for every set and model; the real prompts' tables are
    disclosed over their patients.
    """
    invented_build(tmp_path)  # 11 train patients with items, of 3 visits each
    train = pd.read_csv(tmp_path / "train.csv")
    third = train.groupby("REF").cumcount() == 2
    # Patients 0, 5 and 7 lose their third visit.
    train[~(third & train["REF"].isin([0, 5, 7]))].to_csv(
        tmp_path / "train.csv", index=False
    )
    calls = stub_timediff(monkeypatch, tmp_path)
    captured = {}
    tables = rat.tables

    def capture(frames, prompt_set, specs, size=None):
        captured[prompt_set] = (frames, size)
        return tables(frames, prompt_set, specs, size=size)

    monkeypatch.setattr(rat, "tables", capture)
    tables_dir = tmp_path / "tables"
    argv = ["--models-dir", str(tmp_path), "--version", "a", "b"]
    argv += ["--prompts", "train", "none", "--latents", "3", "--batch-size", "4"]
    rat.main(argv + ["--seed", "5", "--tables-dir", str(tables_dir)])

    requested, lengths = ra.real_prompts(pd.read_csv(tmp_path / "train.csv"))
    n = len(requested)
    assert sorted(set(lengths)) == [2, 3]
    frames, size = captured["train"]
    assert list(frames) == ["a", "b"] and size == n
    for frame in frames.values():
        assert frame["latent"].tolist() == np.repeat(range(3), n).tolist()
        assert frame["prompt"].tolist() == np.tile(range(n), 3).tolist()
        np.testing.assert_array_equal(
            frame[list(EVENTS)].to_numpy(float), requested[frame["prompt"].to_numpy()]
        )
        assert summarize(frame).loc["all", "on_time_requested"] == 1
        assert unwanted_events(frame).loc["all", "any_unwanted"] == 0
    frames, size = captured["none"]
    assert size is None and "prompt" not in frames["a"]
    assert frames["a"]["latent"].tolist() == [0, 1, 2]
    batches = -(-3 * n // 4)
    seeds = [batch_seed(5, k) for k in range(batches)] + [batch_seed(5, 0)]
    assert [seed for _, seed in calls] == seeds * 2
    exists = torch.cat([condition[:, -1] for condition, _ in calls[:batches]])
    assert exists.sum(dim=1).tolist() == np.tile(lengths, 3).tolist()
    for condition, _ in (calls[batches], calls[-1]):  # the no-event prompt's
        assert condition[:, -1].sum(dim=1).tolist() == [10] * 3
    config = json.loads((tables_dir / "config.json").read_text())
    assert config["versions"] == ["a", "b"] and config["data_dir"] == str(tmp_path)
    assert set(pd.read_csv(tables_dir / "timing.csv")["run"]) == {"a", "b", "pooled"}


def test_timediff_modes():
    rat.parse_args(["--models-dir", "m", "--version", "s42", "--out-dir", "o"])
    for argv in (
        ["--version", "a", "b", "--out-dir", "o"],  # one model per grid run
        ["--version", "a", "--out-dir", "o", "--tables-dir", "t"],
        ["--version", "a", "--prompts", "none", "--out-dir", "o"],
        ["--version", "a", "--prompts", "none"],
    ):
        with pytest.raises(SystemExit):
            rat.parse_args(["--models-dir", "m", *argv])


@pytest.fixture(scope="module")
def timediff_smoke_models(tmp_path_factory):
    """An untrained TimeDiff (hidden 16) of the build's layout, saved as the training
    script saves a model (the EMA weights in their checkpoint dict), named ``smoke``."""
    with warnings.catch_warnings():
        # Raised by `encode_features`; its message holds data values.
        warnings.filterwarnings(
            "ignore", "Setting an item of incompatible dtype", FutureWarning
        )
        layout = ChannelLayout.from_data_module(data_module(DATA_DIR))
    torch.manual_seed(0)
    state = build_diffusion(layout, 16).state_dict()
    models_dir = tmp_path_factory.mktemp("timediff_models")
    ema = {f"ema_model.{key}": value for key, value in state.items()}
    torch.save({"ema": ema}, models_dir / "timediff_smoke.pt")
    channels = len(layout.names)
    config = {
        "hidden": 16,
        "layout": dataclasses.asdict(layout),
        "min": [0.0] * channels,
        "max": [1.0] * channels,
        "data_dir": str(DATA_DIR),
        "timediff_commit": TIMEDIFF_COMMIT,
    }
    (models_dir / "config_smoke.json").write_text(json.dumps(config))
    return models_dir


@needs_timediff
def test_timediff_grid_smoke_on_the_build(timediff_smoke_models, tmp_path):
    """
    An untrained model's grid run of the first 2,050 prompts (up to the grid's first
    batch of 1,000) in batches of 1,024: its outputs, its prompts in grid order, and
    the tables of the unchanged ``run_adherence.py --runs`` on the build.
    """
    run = tmp_path / "smoke"
    argv = ["--models-dir", str(timediff_smoke_models), "--version", "smoke"]
    argv += ["--max-prompts", "2050", "--batch-size", "1024", "--out-dir", str(run)]
    rat.main(argv)
    x_t = torch.load(run / "trajectories.pt", weights_only=True)["x_t"]
    config = json.loads((run / "config.json").read_text())
    frame = pd.read_pickle(run / "adherence_event_definition.pkl")
    requested = grid_requests(2050)
    assert x_t.shape == (2050, 10, 13) and len(frame) == config["prompts"] == 2050
    np.testing.assert_array_equal(frame[list(EVENTS)].to_numpy(float), requested)

    tables_dir = tmp_path / "tables"
    command = [sys.executable, str(SCRIPT), "--runs", str(run)]
    command += ["--data-dir", str(DATA_DIR), "--tables-dir", str(tables_dir)]
    assert subprocess.run(command, capture_output=True).returncode == 0
    written = json.loads((tables_dir / "config.json").read_text())
    runs = [(r["version"], r["gamma"], r["null"]) for r in written["runs"]]
    assert runs == [("smoke", None, None)]
    timing = pd.read_csv(tables_dir / "timing.csv")
    overall = timing.loc[timing["by"] == "all", "requests"].tolist()
    assert overall == [np.isfinite(requested).sum()]
    assert (tables_dir / "support.csv").exists()


@needs_timediff
def test_timediff_prompt_set_smoke_on_the_build(timediff_smoke_models, tmp_path):
    """An untrained model samples the train prompts and the no-event prompt once
    each, and their tables are written."""
    tables_dir = tmp_path / "tables"
    argv = ["--models-dir", str(timediff_smoke_models), "--version", "smoke"]
    argv += ["--prompts", "train", "none", "--latents", "1"]
    rat.main(argv + ["--tables-dir", str(tables_dir)])
    timing = pd.read_csv(tables_dir / "timing.csv")
    unwanted = pd.read_csv(tables_dir / "unwanted.csv")
    config = json.loads((tables_dir / "config.json").read_text())
    assert set(timing["prompt_set"]) == {"train"}
    assert set(unwanted["prompt_set"]) == {"train", "none"}
    keys = ("prompt_sets", "versions", "latents", "gamma", "timediff_commit")
    expected = [["train", "none"], ["smoke"], 1, None, TIMEDIFF_COMMIT]
    assert [config[k] for k in keys] == expected


# run_adherence_healthgym.py: the adherence of the Health Gym baseline.

needs_data = pytest.mark.skipif(
    not DATA_DIR.is_dir(), reason="restricted data not found"
)
NOISE_WIDTHS = {"a": 8, "b": 9}


def stub_healthgym(monkeypatch, models_dir, data_dir):
    """
    Stand-ins for the models ``a`` and ``b`` in `models_dir` (trained on the build in
    `data_dir`, their generators' checkpoints holding their names) and for their
    sampler, which puts each event at the visit its condition channel asks and no
    other event. Returns the list of the sampler's (generator, noise width, condition
    channels, seed) calls.
    """
    calls = []

    def load_trained(models_dir_, name, device="cuda"):
        return SimpleNamespace(
            generator=f"G_{name}",
            noise_width=NOISE_WIDTHS[name],
            layout=SimpleNamespace(max_visits=31),
            config={"data_dir": str(data_dir)},
        )

    def sample_patients(G, noise_width, layout, first, lengths, seed):
        condition = condition_channels(first, lengths, layout.max_visits)
        calls.append((G, noise_width, condition, seed))
        x_t = torch.zeros((len(condition), layout.max_visits, 13))
        x_t[..., EVENT_ITEMS] = condition[:, : len(EVENTS)].transpose(1, 2)
        return None, x_t[:, : int(max(lengths))], None

    monkeypatch.setattr(rah, "load_trained", load_trained)
    monkeypatch.setattr(rah, "sample_patients", sample_patients)
    models_dir.mkdir(exist_ok=True)
    for name in NOISE_WIDTHS:
        generator, critic = checkpoint_paths(models_dir, name)
        generator.write_bytes(name.encode())
        critic.write_bytes(b"critic")
    return calls


def test_healthgym_grid_conditions_follow_the_grid(monkeypatch, tmp_path):
    """
    The condition channels of a grid run: each requested event at its step, visits
    0-9; batches of --batch-size consecutive prompts across the grid's batches (of
    10, 100 and 1,000 here), batch k seeded from (--seed, k), each sampled by the
    model's generator at its noise width.
    """
    models = tmp_path / "models"
    calls = stub_healthgym(monkeypatch, models, tmp_path / "build")
    argv = ["--models-dir", str(models), "--version", "a", "--max-prompts", "2050"]
    argv += ["--batch-size", "512", "--seed", "7", "--out-dir", str(tmp_path / "run")]
    rah.main(argv)
    sizes = [(G, width, len(condition), seed) for G, width, condition, seed in calls]
    expected = [("G_a", 8, n, batch_seed(7, k)) for k, n in enumerate([512] * 4 + [2])]
    assert sizes == expected and len({seed for *_, seed in sizes}) == 5
    requested = grid_requests(2050)
    expected = torch.zeros((2050, len(EVENTS) + 1, 31))
    expected[:, -1, :10] = 1  # the visit-exists channel
    prompt, event = np.nonzero(~np.isnan(requested))
    expected[prompt, event, requested[prompt, event].astype(int)] = 1
    assert torch.equal(torch.cat([condition for _, _, condition, _ in calls]), expected)


def test_healthgym_grid_run_scores_through_run_adherence(monkeypatch, tmp_path):
    """Each patient of a grid run is scored against its own prompt, the run records
    the generator that sampled it and the code, and the unchanged
    ``run_adherence.py --runs`` reads it; a second run into its folder is refused."""
    models, build = tmp_path / "models", tmp_path / "build"
    stub_healthgym(monkeypatch, models, build)
    run = tmp_path / "run"
    argv = ["--models-dir", str(models), "--version", "b", "--max-prompts", "2050"]
    rah.main(argv + ["--batch-size", "512", "--out-dir", str(run)])
    written = {path.name: path.read_bytes() for path in run.iterdir()}
    with pytest.raises(SystemExit):
        rah.main(argv + ["--seed", "1", "--out-dir", str(run)])
    assert {path.name: path.read_bytes() for path in run.iterdir()} == written
    saved = torch.load(run / "trajectories.pt", weights_only=True)
    assert saved["x_t"].shape == (2050, 10, 13) and saved["seed"] == 42
    frame = pd.read_pickle(run / "adherence_event_definition.pkl")
    requested = grid_requests(2050)
    # The stand-in samples what each condition asks, so every request is on time
    # only if each patient is scored against the prompt it was sampled for.
    assert summarize(frame).loc["all", "on_time_requested"] == 1
    assert unwanted_events(frame).loc["all", "any_unwanted"] == 0
    config = json.loads((run / "config.json").read_text())
    keys = ("prompts", "max_prompts", "version", "gamma", "null", "data_dir")
    assert [config[k] for k in keys] == [2050, 2050, "b", None, None, str(build)]
    assert config["healthgym_commit"] == HEALTHGYM_COMMIT
    assert config["checkpoint_sha1"] == hashlib.sha1(b"b").hexdigest()  # generator's
    assert list(config["code_sha1"]) == [
        *ra.HASHED_FILES,
        "ct_patientflow/timediff.py",
        "evaluation_notebooks/run_adherence_timediff.py",
        "ct_patientflow/healthgym.py",
        "ct_patientflow/healthgym_v1.py",
        "evaluation_notebooks/run_adherence_healthgym.py",
    ]

    pairs = pair_support(np.array([[0]]), np.array([[3]]), [1])
    monkeypatch.setattr(ra, "training_pairs", lambda data_dir: pairs)
    tables_dir = tmp_path / "tables"
    argv = ["--runs", str(run), "--tables-dir", str(tables_dir)]
    ra.run_tables(ra.parse_args(argv + ["--data-dir", str(tmp_path)]))
    timing = pd.read_csv(tables_dir / "timing.csv")
    overall = timing.loc[timing["by"] == "all", ["requests", "on_time_requested"]]
    assert overall.values.tolist() == [[np.isfinite(requested).sum(), 1]]


def test_healthgym_prompt_sets_keep_each_prompt_with_its_draw(monkeypatch, tmp_path):
    """
    Every model samples each prompt --latents times, latent by latent, prompts in
    order, each with its own length, in batches of --batch-size seeded from
    (--seed, k), the same for every set and model, by its own generator; the real
    prompts' tables are disclosed over their patients.
    """
    invented_build(tmp_path)  # 11 train patients with items, of 3 visits each
    train = pd.read_csv(tmp_path / "train.csv")
    third = train.groupby("REF").cumcount() == 2
    # Patients 0, 5 and 7 lose their third visit.
    train[~(third & train["REF"].isin([0, 5, 7]))].to_csv(
        tmp_path / "train.csv", index=False
    )
    calls = stub_healthgym(monkeypatch, tmp_path / "models", tmp_path)
    captured = {}
    tables = rah.tables

    def capture(frames, prompt_set, specs, size=None):
        captured[prompt_set] = (frames, size)
        return tables(frames, prompt_set, specs, size=size)

    monkeypatch.setattr(rah, "tables", capture)
    tables_dir = tmp_path / "tables"
    argv = ["--models-dir", str(tmp_path / "models"), "--version", "a", "b"]
    argv += ["--prompts", "train", "none", "--latents", "3", "--batch-size", "4"]
    rah.main(argv + ["--seed", "5", "--tables-dir", str(tables_dir)])

    requested, lengths = ra.real_prompts(pd.read_csv(tmp_path / "train.csv"))
    n = len(requested)
    assert sorted(set(lengths)) == [2, 3]
    frames, size = captured["train"]
    assert list(frames) == ["a", "b"] and size == n
    for frame in frames.values():
        assert frame["latent"].tolist() == np.repeat(range(3), n).tolist()
        assert frame["prompt"].tolist() == np.tile(range(n), 3).tolist()
        np.testing.assert_array_equal(
            frame[list(EVENTS)].to_numpy(float), requested[frame["prompt"].to_numpy()]
        )
        assert summarize(frame).loc["all", "on_time_requested"] == 1
        assert unwanted_events(frame).loc["all", "any_unwanted"] == 0
    frames, size = captured["none"]
    assert size is None and "prompt" not in frames["a"]
    assert frames["a"]["latent"].tolist() == [0, 1, 2]
    batches = -(-3 * n // 4)
    seeds = [batch_seed(5, k) for k in range(batches)] + [batch_seed(5, 0)]
    assert [seed for *_, seed in calls] == seeds * 2
    models = [(G, width) for G, width, _, _ in calls]
    assert models == [("G_a", 8)] * (batches + 1) + [("G_b", 9)] * (batches + 1)
    exists = torch.cat([condition[:, -1] for _, _, condition, _ in calls[:batches]])
    assert exists.sum(dim=1).tolist() == np.tile(lengths, 3).tolist()
    for _, _, condition, _ in (calls[batches], calls[-1]):  # the no-event prompt's
        assert condition[:, -1].sum(dim=1).tolist() == [10] * 3
    config = json.loads((tables_dir / "config.json").read_text())
    assert config["versions"] == ["a", "b"] and config["data_dir"] == str(tmp_path)
    assert config["checkpoint_sha1"] == {
        name: hashlib.sha1(name.encode()).hexdigest() for name in ("a", "b")
    }
    assert config["healthgym_commit"] == HEALTHGYM_COMMIT
    assert set(pd.read_csv(tables_dir / "timing.csv")["run"]) == {"a", "b", "pooled"}
    unwanted = pd.read_csv(tables_dir / "unwanted.csv")
    assert set(unwanted.loc[unwanted["prompt_set"] == "none", "by"]) == {"all", "event"}


def test_healthgym_modes():
    rah.parse_args(["--models-dir", "m", "--version", "s42", "--out-dir", "o"])
    for argv in (
        ["--version", "a", "b", "--out-dir", "o"],  # one model per grid run
        ["--version", "a", "--out-dir", "o", "--tables-dir", "t"],
        ["--version", "a", "--prompts", "none", "--out-dir", "o"],
        ["--version", "a", "--prompts", "none"],
    ):
        with pytest.raises(SystemExit):
            rah.parse_args(["--models-dir", "m", *argv])


@pytest.fixture(scope="module")
def healthgym_smoke_models(tmp_path_factory):
    """An untrained Health Gym (noise 8, hidden 16) of the build's layout, saved as the
    training script saves a model (both networks' state dicts at `checkpoint_paths`
    and the config `load_trained` reads), named ``smoke``."""
    with warnings.catch_warnings():
        # Raised by `encode_features`; its message holds data values.
        warnings.filterwarnings(
            "ignore", "Setting an item of incompatible dtype", FutureWarning
        )
        layout = ChannelLayout.from_data_module(data_module(DATA_DIR))
    small = dict(HYPERPARAMETERS, Hyper006_ID=8, Hyper007_HD=16)
    torch.manual_seed(0)
    model = ConditionedHealthGym(
        Hyper002_Epochs=1,
        **small,
        data_types=data_types(layout),
        correlation_real=torch.zeros(1),
        device="cpu",
    )
    models_dir = tmp_path_factory.mktemp("healthgym_models")
    for network, path in zip((model.G, model.D), checkpoint_paths(models_dir, "smoke")):
        torch.save(network.state_dict(), path)
    config = {
        "layout": dataclasses.asdict(layout),
        "hyperparameters": small,
        "data_dir": str(DATA_DIR),
    }
    (models_dir / "config_smoke.json").write_text(json.dumps(config))
    return models_dir


@needs_data
def test_healthgym_grid_smoke_on_the_build(healthgym_smoke_models, tmp_path):
    """
    An untrained model's grid run of the first 2,048 prompts in batches of 1,024 and
    a permuted copy of it: the run's outputs (one trajectory and one frame row per
    prompt), and the tables of the unchanged ``run_adherence.py --runs`` on the
    build, of both. (Grid order is checked with the stand-in sampler.)
    """
    run = tmp_path / "smoke"
    argv = ["--models-dir", str(healthgym_smoke_models), "--version", "smoke"]
    argv += ["--max-prompts", "2048", "--batch-size", "1024", "--out-dir", str(run)]
    rah.main(argv)
    x_t = torch.load(run / "trajectories.pt", weights_only=True)["x_t"]
    config = json.loads((run / "config.json").read_text())
    frame = pd.read_pickle(run / "adherence_event_definition.pkl")
    requested = grid_requests(2048)
    assert x_t.shape == (2048, 10, 13) and len(frame) == config["prompts"] == 2048

    permuted = tmp_path / "permuted"
    command = [sys.executable, str(PERMUTE_SCRIPT), "--run", str(run)]
    command += ["--out-dir", str(permuted)]
    assert subprocess.run(command, capture_output=True).returncode == 0
    tables_dir = tmp_path / "tables"
    command = [sys.executable, str(SCRIPT), "--runs", str(run), str(permuted)]
    command += ["--data-dir", str(DATA_DIR), "--tables-dir", str(tables_dir)]
    assert subprocess.run(command, capture_output=True).returncode == 0
    written = json.loads((tables_dir / "config.json").read_text())
    runs = [(Path(r["dir"]).name, r["version"], r["gamma"]) for r in written["runs"]]
    assert runs == [("smoke", "smoke", None), ("permuted", "smoke", None)]
    timing = pd.read_csv(tables_dir / "timing.csv")
    overall = timing[timing["by"] == "all"].set_index("run")["requests"].to_dict()
    n = np.isfinite(requested).sum()
    assert overall == {"smoke": n, "permuted": n, "pooled": 2 * n}
    assert (tables_dir / "support.csv").exists()


@needs_data
def test_healthgym_prompt_set_smoke_on_the_build(healthgym_smoke_models, tmp_path):
    """An untrained model samples the train prompts and the no-event prompt once
    each, and their tables are written."""
    tables_dir = tmp_path / "tables"
    argv = ["--models-dir", str(healthgym_smoke_models), "--version", "smoke"]
    argv += ["--prompts", "train", "none", "--latents", "1"]
    rah.main(argv + ["--tables-dir", str(tables_dir)])
    timing = pd.read_csv(tables_dir / "timing.csv")
    unwanted = pd.read_csv(tables_dir / "unwanted.csv")
    config = json.loads((tables_dir / "config.json").read_text())
    assert set(timing["prompt_set"]) == {"train"}
    assert set(unwanted["prompt_set"]) == {"train", "none"}
    keys = ("prompt_sets", "versions", "latents", "gamma", "healthgym_commit")
    expected = [["train", "none"], ["smoke"], 1, None, HEALTHGYM_COMMIT]
    assert [config[k] for k in keys] == expected


# permute_adherence_run.py: the no-control reference, each trajectory scored against
# another prompt's request.


def saved_run(run_dir, model, prompts=20):
    """
    Writes a grid run of the first `prompts` prompts as the generators save one, ours
    (its latents in the trajectories, no detector in the config) or a baseline's
    (TimeDiff's and Health Gym's). Its trajectories are random but for the first
    visit's last feature (``medianDate``, never scored), which numbers the rows.
    Returns its config and trajectories.
    """
    g = torch.Generator().manual_seed(0)
    x_t = torch.rand((prompts, 10, 13), generator=g)
    x_t[:, 0, -1] = torch.arange(prompts)
    saved = {"x_t": x_t, "seed": 42}
    config = {"models_dir": "m", "max_prompts": prompts, "prompts": prompts}
    if model == "ours":
        saved["static_latents"] = torch.randn((5, 4), generator=g)
        saved["temporal_latents"] = torch.randn((5, 10, 3), generator=g)
        config.update(version="null_p0.1_s42", vae="v", null="token", gamma=4.0)
    else:
        config.update(version="s42", gamma=None, null=None, detector="paper")
    run_dir.mkdir(parents=True)
    torch.save(saved, run_dir / "trajectories.pt")
    (run_dir / "config.json").write_text(json.dumps(config))
    return config, saved


def rows(copy):
    """The run's row each row of a copy's ``x_t`` holds (`saved_run`)."""
    return copy["x_t"][:, 0, -1].long().numpy()


def sha1(path):
    return hashlib.sha1(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("model", ["ours", "baseline"])
def test_a_permuted_run_moves_every_trajectory_once(model, monkeypatch, tmp_path):
    """
    Each trajectory of the copy, whole, at another prompt, each once, by the seed's
    derangement; the run's other entries as they are; a config that names the run,
    its files' SHA-1, the seed and the code, and that ``run_adherence.py --runs``
    reads as a run of the run's model.
    """
    run = tmp_path / "run"
    config, saved = saved_run(run, model)
    out = tmp_path / "permuted"
    pa.main(["--run", str(run), "--seed", "3", "--out-dir", str(out)])
    copy = torch.load(out / "trajectories.pt", weights_only=True)
    order = rows(copy)
    assert sorted(order) == list(range(20)) and (order != np.arange(20)).all()
    np.testing.assert_array_equal(order, pa.derangement(20, 3))
    assert torch.equal(copy["x_t"], saved["x_t"][order])
    assert copy.keys() == saved.keys()
    for key in saved.keys() - {"x_t"}:
        assert torch.equal(torch.as_tensor(copy[key]), torch.as_tensor(saved[key]))
    written = json.loads((out / "config.json").read_text())
    for key in ("models_dir", "version", "gamma", "null"):
        assert written[key] == config[key]
    assert written["max_prompts"] == written["prompts"] == 20
    assert written["source_run"] == str(run.resolve())
    assert written["source_config_sha1"] == sha1(run / "config.json")
    assert written["source_trajectories_sha1"] == sha1(run / "trajectories.pt")
    assert written["permutation_seed"] == 3 and written["source_config"] == config
    expected = [*ra.HASHED_FILES, "evaluation_notebooks/permute_adherence_run.py"]
    assert list(written["code_sha1"]) == expected
    # The same seed gives the same copy, another seed another.
    for seed, same in (("3", True), ("4", False)):
        again = tmp_path / f"seed_{seed}"
        pa.main(["--run", str(run), "--seed", seed, "--out-dir", str(again)])
        x_t = torch.load(again / "trajectories.pt", weights_only=True)["x_t"]
        assert torch.equal(x_t, copy["x_t"]) == same

    pairs = pair_support(np.array([[0]]), np.array([[3]]), [1])
    monkeypatch.setattr(ra, "training_pairs", lambda data_dir: pairs)
    tables_dir = tmp_path / "tables"
    argv = ["--runs", str(out), "--tables-dir", str(tables_dir)]
    ra.run_tables(ra.parse_args(argv + ["--data-dir", str(tmp_path)]))
    recorded = json.loads((tables_dir / "config.json").read_text())["runs"]
    keys = ("version", "gamma", "null")
    assert [[r[k] for k in keys] for r in recorded] == [[config[k] for k in keys]]


def test_derangements_move_every_element_uniformly():
    for n in (2, 3, 7, 50):
        for seed in range(40):
            order = pa.derangement(n, seed)
            assert sorted(order) == list(range(n)) and (order != np.arange(n)).all()
    # All 9 derangements of 4 elements, about equally often (100 times each).
    counts = pd.Series([tuple(pa.derangement(4, seed)) for seed in range(900)])
    counts = counts.value_counts()
    assert len(counts) == 9 and counts.min() > 60
    with pytest.raises(ValueError):
        pa.derangement(1, 0)


def test_a_permuted_run_of_the_first_prompts_and_what_is_refused(tmp_path):
    """
    --max-prompts keeps the run's first prompts, permuted among themselves (default
    seed 42), as a run of that many; refused: a --max-prompts outside 2 to the run's
    prompts and an existing folder (left as it was).
    """
    run = tmp_path / "run"
    _, saved = saved_run(run, "baseline", prompts=60)
    out = tmp_path / "permuted"
    pa.main(["--run", str(run), "--max-prompts", "50", "--out-dir", str(out)])
    copy = torch.load(out / "trajectories.pt", weights_only=True)
    order = rows(copy)
    assert sorted(order) == list(range(50)) and (order != np.arange(50)).all()
    np.testing.assert_array_equal(order, pa.derangement(50, 42))
    assert torch.equal(copy["x_t"], saved["x_t"][order])
    written = json.loads((out / "config.json").read_text())
    assert written["max_prompts"] == written["prompts"] == 50
    assert len(ra.adherence_frame(copy["x_t"], written["max_prompts"])) == 50

    # Outside 2..60: more than the run has, too few to move, or counted from the end.
    for max_prompts in ("61", "1", "0", "-5"):
        bad = tmp_path / f"max_{max_prompts}"
        argv = ["--run", str(run), "--max-prompts", max_prompts]
        with pytest.raises(ValueError):
            pa.main(argv + ["--out-dir", str(bad)])
        assert not bad.exists()
    (tmp_path / "empty").mkdir()
    for existing in (out, tmp_path / "empty"):
        with pytest.raises(SystemExit):
            pa.main(["--run", str(run), "--seed", "1", "--out-dir", str(existing)])
    with pytest.raises(FileExistsError):
        pa.permute_run(run, tmp_path / "empty", seed=1)
    assert not any((tmp_path / "empty").iterdir())
    x_t = torch.load(out / "trajectories.pt", weights_only=True)["x_t"]
    assert torch.equal(x_t, copy["x_t"])


def test_the_identity_reproduces_a_runs_tables_and_a_permutation_scores_others(
    monkeypatch, tmp_path
):
    """
    Copied by the identity, a Health Gym grid run gives ``run_adherence.py --runs``
    the run's tables exactly; permuted, each prompt's request is scored against the
    trajectory sampled for the prompt its row came from.
    """
    stub_healthgym(monkeypatch, tmp_path / "models", tmp_path)
    run = tmp_path / "source" / "run"
    argv = ["--models-dir", str(tmp_path / "models"), "--version", "a"]
    rah.main(argv + ["--max-prompts", "2050", "--out-dir", str(run)])
    pairs = pair_support(np.array([[0]]), np.array([[3]]), [1])
    monkeypatch.setattr(ra, "training_pairs", lambda data_dir: pairs)

    def tables_of(run_dir):
        tables_dir = run_dir.parent / "tables"
        argv = ["--runs", str(run_dir), "--tables-dir", str(tables_dir)]
        ra.run_tables(ra.parse_args(argv + ["--data-dir", str(tmp_path)]))
        return {path.name: path.read_bytes() for path in tables_dir.glob("*.csv")}

    derangement = pa.derangement
    # Tables name a run by its folder, so the copies have the run's folder name.
    identity = tmp_path / "identity" / "run"
    monkeypatch.setattr(pa, "derangement", lambda n, seed: np.arange(n))
    pa.main(["--run", str(run), "--out-dir", str(identity)])
    expected = tables_of(run)
    assert len(expected) == 5 and tables_of(identity) == expected

    monkeypatch.setattr(pa, "derangement", derangement)
    permuted = tmp_path / "permuted" / "run"
    pa.main(["--run", str(run), "--out-dir", str(permuted)])
    x_t = torch.load(permuted / "trajectories.pt", weights_only=True)["x_t"]
    frame = ra.adherence_frame(x_t, 2050)
    requested = grid_requests(2050)
    # Each trajectory's events are those the stand-in sampled for its source prompt.
    first = frame[[f"{event}_First" for event in EVENTS]].to_numpy(float)
    np.testing.assert_array_equal(first, requested[derangement(2050, 42)])
    tables_of(permuted)
    timing = pd.read_csv(permuted.parent / "tables" / "timing.csv")
    overall = timing.loc[timing["by"] == "all"]
    assert overall["requests"].tolist() == [np.isfinite(requested).sum()]
    assert overall["on_time_requested"].item() < 0.2
