"""
Tests for patient references and the evaluation switches of the endpoint datasets.

The real-data tests read the restricted data in place and write nothing derived
from it. The toy frames hold invented values; a real module is used only for its
feature metadata.
"""

import importlib.util
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from ct_patientflow import data as new_data
from ct_patientflow import paths

REPO = Path(__file__).resolve().parents[1]
DATA_PATH = paths.DATA_DIR  # the submitted data
BASE_COMMIT = "c7d4e0a"
SEED = 42
K = 180
TASKS = range(1, 6)
SPLITS = ("train", "test")
WITH_EVENTS = "BrainteaserDataModuleWithEvents"
LEGACY = "BrainteaserDataModule"

pytestmark = [
    pytest.mark.skipif(
        not (DATA_PATH / "train_events.csv").is_file(),
        reason=f"restricted data not found at {DATA_PATH}",
    ),
    # Raised once per visit by the existing `encode_features`.
    pytest.mark.filterwarnings(
        "ignore:Setting an item of incompatible dtype:FutureWarning"
    ),
]


def _load_base_data_module(tmp_dir):
    """Imports `ct_patientflow/data.py` as of `BASE_COMMIT` from a temporary file."""
    if subprocess.run(
        ["git", "cat-file", "-e", f"{BASE_COMMIT}^{{commit}}"],
        cwd=REPO,
        capture_output=True,
    ).returncode:
        pytest.skip(f"base commit {BASE_COMMIT} is not available")
    source = subprocess.run(
        ["git", "show", f"{BASE_COMMIT}:ct_patientflow/data.py"],
        cwd=REPO,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    path = tmp_dir / "base_data.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location("base_data", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _setup(data_module, cls_name):
    if cls_name == WITH_EVENTS:
        m = data_module.BrainteaserDataModuleWithEvents(
            SEED, 32, DATA_PATH, include_events=False, split_by_events=False
        )
    else:
        m = data_module.BrainteaserDataModule(SEED, 32, DATA_PATH)
    m.setup("fit")
    return m


def _snapshot_df(m, split):
    """The frame the run scripts pass to `df_to_endpoint_tensor_dataset`."""
    return m.sample_to_df(
        *getattr(m, f"{split}_dataset")[:],
        transform_categorical=False,
        transform_continuous=False,
    )


@pytest.fixture(scope="module", params=[WITH_EVENTS, LEGACY])
def real(request):
    cls_name = request.param
    m = _setup(new_data, cls_name)
    return cls_name, m, {split: _snapshot_df(m, split) for split in SPLITS}


@pytest.fixture(scope="module")
def base_data(tmp_path_factory):
    return _load_base_data_module(tmp_path_factory.mktemp("base"))


# With the switches off, every endpoint dataset equals the submitted version's.
def test_switches_off_match_base(real, base_data):
    cls_name, new, new_dfs = real
    old = _setup(base_data, cls_name)
    for split in SPLITS:
        old_df = _snapshot_df(old, split)
        pd.testing.assert_frame_equal(old_df, new_dfs[split])
        for task in TASKS:
            old_ds = old.df_to_endpoint_tensor_dataset(
                old_df.copy(), K, task, scale_time_delta=True
            )
            new_ds = new.df_to_endpoint_tensor_dataset(
                new_dfs[split].copy(), K, task, scale_time_delta=True
            )
            assert len(old_ds.tensors) == len(new_ds.tensors) == 4
            for i, (a, b) in enumerate(zip(old_ds.tensors, new_ds.tensors)):
                assert a.dtype == b.dtype and torch.equal(
                    a, b
                ), f"{cls_name} {split} task {task}: tensor {i} differs"


# C2: the original REF of every tensor row survives `encode_features`.
def test_train_and_test_refs(real):
    cls_name, m, _ = real
    suffix = "_events" if cls_name == WITH_EVENTS else ""
    for split in SPLITS:
        refs = getattr(m, f"{split}_refs")
        ds = getattr(m, f"{split}_dataset")
        assert all(isinstance(r, int) for r in refs)
        assert len(refs) == len(ds)
        assert all(a < b for a, b in zip(refs, refs[1:]))
        csv_refs = pd.read_csv(DATA_PATH / f"{split}{suffix}.csv", usecols=["REF"])
        visits = csv_refs["REF"].astype(np.int64).value_counts()
        assert [int(visits[r]) for r in refs] == ds[:][2].tolist()


def _toy_frame(m, patients):
    """
    One row per visit with the columns `sample_to_df` produces. `patients` holds
    one `(p12_codes, median_date_deltas)` pair per patient; static column j is
    filled with j so that each static column is distinguishable.
    """
    static = m.features.static_features().feature_names()
    temporal = m.features.temporal_features().feature_names()
    rows = []
    for ref, (p12_codes, deltas) in enumerate(patients):
        for code, delta in zip(p12_codes, deltas):
            row = {"REF": ref}
            row.update({name: float(j) for j, name in enumerate(static)})
            row.update({name: 5.0 for name in temporal})
            row.update({"P12": float(code), "medianDate": float(delta)})
            rows.append(row)
    return pd.DataFrame(rows)


# Endpoint 1 (NIV): P12 codes 1-4 reach the endpoint; 5 does not.
TOY_PATIENTS = [
    # no endpoint, 270 days of follow-up: elapsed 0, 90, 270
    ([5, 5, 5], [0, 90, 180]),
    # endpoint at the 4th visit (day 90): windows at elapsed 0, 30, 60
    ([5, 5, 5, 2], [0, 30, 30, 30]),
    # no endpoint, 50 days of follow-up: elapsed 0, 50
    ([5, 5], [0, 50]),
]


def test_exclude_censored(real):
    _, m, _ = real
    toy = _toy_frame(m, TOY_PATIENTS)
    full, full_idx = m.df_to_endpoint_tensor_dataset(
        toy, K, 1, scale_time_delta=False, return_index=True
    )
    cut, cut_idx = m.df_to_endpoint_tensor_dataset(
        toy, K, 1, scale_time_delta=False, exclude_censored=True, return_index=True
    )
    assert full_idx.tolist() == [0, 0, 0, 1, 1, 1, 2, 2]
    assert full.tensors[2].tolist() == [1, 2, 3, 1, 2, 3, 1, 2]
    assert full.tensors[3].tolist() == [0, 0, 0, 1, 1, 1, 0, 0]
    # Patient 0 keeps the windows with >= 180 days of follow-up (day 90 is
    # exactly 180 days before day 270); patient 1 keeps every window; patient 2
    # has no window with 180 days of follow-up.
    kept = [0, 1, 3, 4, 5]
    assert cut_idx.tolist() == full_idx[kept].tolist()
    for a, b in zip(cut.tensors, full.tensors):
        assert torch.equal(a, b[kept])


# With `scale_time_delta`, follow-up is compared on whole days after the
# inverse transform.
def test_exclude_censored_scaled(real):
    _, m, _ = real
    toy = _toy_frame(
        m,
        [
            # no endpoint; the window at day 90 has exactly 180 days of follow-up
            ([5, 5, 5], [0, 90, 180]),
            # no endpoint; the window at day 90 is 1 day short
            ([5, 5, 5], [0, 90, 179]),
        ],
    )
    # Scale as stored in the tensors (float32), so the inverse transform inside
    # the function sees the same round-off as on real data.
    scaler = m.features.temporal_features()[-1].scaler
    toy["medianDate"] = (
        scaler.transform(toy["medianDate"].values.reshape(-1, 1))
        .astype(np.float32)
        .astype(np.float64)
        .ravel()
    )
    ds, idx = m.df_to_endpoint_tensor_dataset(
        toy, K, 1, scale_time_delta=True, exclude_censored=True, return_index=True
    )
    assert idx.tolist() == [0, 0, 1]
    assert ds.tensors[2].tolist() == [1, 2, 1]


def test_exclude_static_features(real):
    _, m, _ = real
    toy = _toy_frame(m, TOY_PATIENTS)
    full = m.df_to_endpoint_tensor_dataset(toy, K, 1, scale_time_delta=False)
    cut = m.df_to_endpoint_tensor_dataset(
        toy, K, 1, scale_time_delta=False, exclude_static_features=["NIV"]
    )
    j = m.features.static_features().feature_names().index("NIV")
    assert torch.equal(
        cut.tensors[0],
        torch.cat([full.tensors[0][:, :j], full.tensors[0][:, j + 1 :]], 1),
    )
    for a, b in zip(cut.tensors[1:], full.tensors[1:]):
        assert torch.equal(a, b)

    with pytest.raises(ValueError):
        m.df_to_endpoint_tensor_dataset(
            toy, K, 1, scale_time_delta=False, exclude_static_features=["NIV", "P12"]
        )


def test_return_index(real):
    _, m, dfs = real
    for task in TASKS:
        default = m.df_to_endpoint_tensor_dataset(dfs["test"], K, task)
        ds, idx = m.df_to_endpoint_tensor_dataset(
            dfs["test"], K, task, return_index=True
        )
        assert idx.dtype == np.int64
        assert len(idx) == len(ds) == len(default)
        assert np.all(np.diff(idx) >= 0)
        assert idx.min() >= 0 and idx.max() < len(m.test_refs)
        # Each patient's windows are contiguous, with prefix lengths 1, 2, ...
        seq_lengths = ds.tensors[2].numpy()
        new_patient = np.r_[True, np.diff(idx) > 0]
        assert np.all(seq_lengths[new_patient] == 1)
        assert np.all(np.diff(seq_lengths)[~new_patient[1:]] == 1)
        for a, b in zip(default.tensors, ds.tensors):
            assert torch.equal(a, b)
