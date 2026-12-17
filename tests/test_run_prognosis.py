"""
Tests for evaluation_notebooks/run_prognosis.py.

The real-data tests read the restricted data in place and write nothing derived
from it.
"""

import hashlib
import importlib.util
import json
import os
import pickle
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import TensorDataset

from ct_patientflow import paths
from ct_patientflow.augmentation import (
    JITTER_MAGNITUDES,
    concatenate,
    jitter_snapshots,
    oversample_positives,
    snapshot_indices,
)
from ct_patientflow.data import (
    CategoricalFeature,
    ContinuousFeature,
    FeatureList,
    FeatureTemporality,
)
from ct_patientflow.metrics import PrognosticNetwork

SCRIPT = (
    Path(__file__).resolve().parents[1] / "evaluation_notebooks" / "run_prognosis.py"
)
_spec = importlib.util.spec_from_file_location("run_prognosis", SCRIPT)
rp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rp)

TASKS = (1, 2, 3, 4, 5)

needs_data = pytest.mark.skipif(
    not (paths.DATA_DIR / "train_events.csv").is_file(),
    reason=f"restricted data not found at {paths.DATA_DIR}",
)
# Raised once per visit by `encode_features`; its message holds data values.
pytestmark = pytest.mark.filterwarnings(
    "ignore:Setting an item of incompatible dtype:FutureWarning"
)


@pytest.fixture(scope="module")
def modules():
    return rp.load_data_modules(paths.DATA_DIR)


# The in_unified rows of the legacy test set are the WithEvents test set, on the
# submitted data (the split in $CT_PFLOW_DATA).
@needs_data
@pytest.mark.parametrize("task", TASKS)
def test_build_test_set(modules, task):
    legacy, with_events = modules
    # Also asserts that these rows equal the WithEvents test set.
    ds, columns = rp.build_test_set(task, legacy, with_events)
    legacy_ds, idx, frame = rp.endpoint_dataset(legacy, *legacy.test_dataset[:], task)
    unified_ds = rp.endpoint_dataset(with_events, *with_events.test_dataset[:], task)[0]

    assert len(ds) == len(columns) == len(legacy_ds)
    in_unified = columns["in_unified"].to_numpy()
    assert in_unified.sum() == len(unified_ds)
    assert columns["prefix_len"].tolist() == ds.tensors[2].tolist()
    assert columns["label"].tolist() == ds.tensors[3].int().tolist()

    # The rows left out are whole patients whose endpoint item is missing
    # throughout, and they include no positive.
    assert columns.groupby("patient_ref")["in_unified"].nunique().eq(1).all()
    n_missing = rp.count_all_missing_item_snapshots(frame, idx, task)
    assert n_missing == len(legacy_ds) - len(unified_ds)
    assert columns.loc[~in_unified, "label"].sum() == 0


def test_count_all_missing_item_snapshots():
    # Patient 0: P5 missing throughout, P6 observed; patient 1: both missing
    # throughout; patient 2: P12 missing throughout.
    frame = pd.DataFrame(
        {
            "REF": [0, 0, 1, 1, 1, 2],
            "P5": [0.0, 0.0, 0.0, 0.0, 0.0, 3.0],
            "P6": [0.0, 2.0, 0.0, 0.0, 0.0, 3.0],
            "P12": [1.0, 0.0, 5.0, 5.0, 5.0, 0.0],
        }
    )
    patient_idx = np.array([0, 0, 1, 1, 2])
    assert rp.count_all_missing_item_snapshots(frame, patient_idx, 4) == 2
    assert rp.count_all_missing_item_snapshots(frame, patient_idx, 1) == 1


def test_parse_args(tmp_path):
    args = rp.parse_args(["--arm", "real", "--tasks", "3", "1", "3"])
    assert args.tasks == [3, 1]
    # Switches other than the paper's need an --out-dir other than the default.
    for switches in (["--no-exclude-censored"], ["--exclude-static-features"]):
        with pytest.raises(SystemExit):
            rp.parse_args(["--arm", "real", *switches])
    args = rp.parse_args(
        ["--arm", "real", "--no-exclude-censored", "--out-dir", str(tmp_path)]
    )
    assert not args.exclude_censored and args.out_dir == tmp_path
    args = rp.parse_args(
        ["--arm", "real", "--exclude-static-features", "--out-dir", str(tmp_path)]
    )
    assert args.exclude_static_features == [] and args.exclude_censored


@pytest.fixture
def toy_run(tmp_path, monkeypatch):
    """
    Runs from `tmp_path`, with a toy dataset and model in place of the data, the
    training and the GPU. Returns the model.
    """
    monkeypatch.chdir(tmp_path)
    n = 6
    ds = TensorDataset(
        torch.rand(n, 2),
        torch.rand(n, 3, 4),
        torch.full((n,), 3),
        (torch.arange(n) % 2).float(),
    )
    columns = pd.DataFrame(
        {"patient_ref": range(n), "prefix_len": 3, "label": 1, "in_unified": True}
    )
    model = PrognosticNetwork(4, num_static_features=2)
    monkeypatch.setattr(rp, "provenance", lambda: {})
    module = SimpleNamespace(
        train_dataset=ds,
        encode_features=lambda df, **_: df,
        patient_dfs_to_tensors=lambda _: ds.tensors[:3],
    )
    monkeypatch.setattr(rp, "load_data_modules", lambda _: (module, module))
    monkeypatch.setattr(rp, "build_test_set", lambda *a, **k: (ds, columns))
    monkeypatch.setattr(rp, "endpoint_dataset", lambda *a, **k: (ds, None, None))
    monkeypatch.setattr(rp, "train_prognostic_model", lambda *a, **k: model)
    monkeypatch.setattr(rp, "predict_proba", lambda *a, **k: np.full(n, 0.5))
    for task in rp.STEP_BUDGET:  # 1,024 epochs of 6 // 64 batches
        monkeypatch.setitem(rp.STEP_BUDGET, task, 0)
    return model


# run.json names the data, and classifier.pt is written before run.json.
@pytest.mark.parametrize(
    "build", [b'{"name": "backfill"}\n', None], ids=["build.json", "no build.json"]
)
def test_run_outputs(toy_run, tmp_path, monkeypatch, build):
    # A relative --data-dir, which run.json must record resolved.
    Path("data").mkdir()
    if build is not None:
        Path("data", "build.json").write_bytes(build)

    replace, replaced = os.replace, []

    def checked_replace(src, dst):
        assert (Path(dst).parent / "classifier.pt").is_file()
        replaced.append(dst)
        replace(src, dst)

    monkeypatch.setattr(rp.os, "replace", checked_replace)
    rp.main("--arm real --tasks 1 --data-dir data --out-dir out --n-jobs 1".split())

    path = Path("out", "real", "task=1", "size=real", "ds=0", "seed=42")
    assert replaced == [path / "run.json"]
    meta = json.loads((path / "run.json").read_text())
    assert meta["data_dir"] == str(tmp_path.resolve() / "data")
    assert meta["data_build_sha1"] == (
        None if build is None else hashlib.sha1(build).hexdigest()
    )
    state = torch.load(path / "classifier.pt", weights_only=True)
    assert state.keys() == toy_run.state_dict().keys()
    for name, tensor in toy_run.state_dict().items():
        assert torch.equal(state[name], tensor)


# The train counts of every run, with no training.
def test_counts_only(toy_run, tmp_path, monkeypatch):
    monkeypatch.setattr(rp, "train_prognostic_model", None)  # must not be called
    argv = (
        "--arm real --tasks 2 1 --data-dir data --out-dir out --n-jobs 1 --counts-only"
        " --exclude-censored --exclude-static-features NIV PEG"
    ).split()
    rp.main(argv)

    counts = pd.read_csv("out/real/train_counts.csv")
    assert counts[["task", "train_n", "train_pos"]].values.tolist() == [
        [2, 6, 3],
        [1, 6, 3],
    ]
    assert counts["n_train_all_missing_item"].isna().all()
    assert counts["data_dir"].eq(str(tmp_path.resolve() / "data")).all()
    assert counts["gens_file"].isna().all()
    assert counts["exclude_static_features"].eq("NIV PEG").all()
    assert counts["exclude_censored"].all()
    assert [p.name for p in Path("out").rglob("*") if p.is_file()] == [
        "train_counts.csv"
    ]
    # A second call into the same --out-dir would replace the first counts.
    with pytest.raises(SystemExit):
        rp.main(argv)


# A generated pickle must hold every requested dataset, not necessarily 20.
def test_counts_only_fewer_datasets(toy_run, monkeypatch):
    gens = Path("gens", rp.GENS_FILES["conditioned_random"].format(n=1000))
    gens.parent.mkdir(parents=True)
    with open(gens, "wb") as f:
        pickle.dump([pd.DataFrame({"REF": range(1000)})] * 2, f)
    monkeypatch.setattr(rp, "count_all_missing_item_snapshots", lambda *_: 0)
    argv = (
        "--arm conditioned_random --tasks 1 --sizes 1000 --gens-dir gens --n-jobs 1"
        " --counts-only"
    ).split()

    rp.main(argv + ["--datasets", "0", "1", "--out-dir", "ok"])
    counts = pd.read_csv("ok/conditioned_random/train_counts.csv")
    assert counts["dataset"].tolist() == [0, 1]
    assert counts["gens_file"].eq(str(gens.resolve())).all()
    with pytest.raises(AssertionError):
        rp.main(argv + ["--datasets", "0", "2", "--out-dir", "bad"])


# The real arm trains for the step budget of the synthetic arms: max_steps reaches
# the trainer and run.json.
def test_real_step_budget(toy_run, monkeypatch):
    calls = []
    monkeypatch.setattr(
        rp, "train_prognostic_model", lambda *a, **k: calls.append(k) or toy_run
    )
    rp.main("--arm real --tasks 1 --out-dir out --n-jobs 1".split())

    assert [k["max_steps"] for k in calls] == [0]
    path = Path("out", "real", "task=1", "size=real", "ds=0", "seed=42", "run.json")
    meta = json.loads(path.read_text())
    assert meta["max_steps"] == 0 and meta["epochs"] is None


# --real-epochs trains the real arm for epochs, as the submitted version did, into
# another --out-dir.
def test_real_epochs(toy_run, monkeypatch):
    calls = []
    monkeypatch.setattr(
        rp, "train_prognostic_model", lambda *a, **k: calls.append(k) or toy_run
    )
    rp.main("--arm real --tasks 1 --out-dir out --n-jobs 1 --real-epochs 7".split())

    assert [(k["epochs"], k["max_steps"]) for k in calls] == [(7, None)]
    path = Path("out", "real", "task=1", "size=real", "ds=0", "seed=42", "run.json")
    meta = json.loads(path.read_text())
    assert meta["epochs"] == 7 and meta["max_steps"] is None
    for argv in (
        "--arm real --real-epochs 7",
        "--arm unconditioned --real-epochs 7 --out-dir out",
        "--arm real --real-epochs 0 --out-dir out",
    ):
        with pytest.raises(SystemExit):
            rp.parse_args(argv.split())


def test_parse_args_defaults():
    # The paper's settings; the further arms widen the --arm choices.
    assert vars(rp.parse_args(["--arm", "real"])) == {
        "arm": "real",
        "tasks": [1, 2, 3, 4, 5],
        "sizes": [1000, 2000, 5000, 10000, 25000, 50000, 75000, 100000],
        "datasets": list(range(20)),
        "seeds": [42],
        "data_dir": paths.BUILD_DIR,
        "gens_dir": None,
        "out_dir": paths.RESULTS_DIR / "runs",
        "n_jobs": 3,
        "exclude_static_features": ["NIV", "PEG", "Tracheostomy"],
        "exclude_censored": True,
        "counts_only": False,
        "real_epochs": None,
    }
    # Each arm reads the paper's datasets of its generator by default.
    gens = paths.RESULTS_DIR / "gens" / "20_datasets"
    for arm, expected in (
        ("unconditioned", gens / "uncond_g1"),
        ("conditioned_random", gens / "g4"),
        ("real_plus_conditioned_stratified", gens / "g4"),
        ("conditioned_random_g1", gens / "g1"),
        ("timediff_conditioned", gens / "timediff"),
        ("healthgym_conditioned", gens / "healthgym"),
        ("conditioned_random_full", paths.RESULTS_DIR / "ablation/gens/full_g4"),
        ("bootstrap", None),
    ):
        assert rp.parse_args(["--arm", arm]).gens_dir == expected
    assert rp.ARM_GENS_DIRS.keys() == rp.GENS_FILES.keys()
    assert rp.ARMS == (
        "real",
        "unconditioned",
        "conditioned_random",
        "conditioned_stratified",
    )


# Every generated arm keeps its files; the conditioned TimeDiff and Health Gym
# baselines are re-encoded as every generated arm but the unconditioned one is. New
# arms go last: compare_prognosis.py seeds an arm with its index in
# summarize_prognosis.ALL_ARMS, whose further arms are these.
def test_arm_registry():
    assert rp.FURTHER_ARMS == (
        "real_plus_unconditioned",
        "real_plus_conditioned_random",
        "real_plus_conditioned_stratified",
        "bootstrap",
        "jitter",
        "oversample",
        "conditioned_random_full",
        "conditioned_stratified_full",
        "timediff_conditioned",
        "healthgym_conditioned",
        "conditioned_random_g1",
    )
    random = "conditioned_oversample/CONDITIONED_UNBIASED_NUM_EXAMPLES={n}.pkl"
    stratified = (
        "conditioned_strat_oversample/CONDITIONED_UNBIASED_NUM_EXAMPLES={n}.pkl"
    )
    assert rp.GENS_FILES == {
        "unconditioned": "UNCONDITIONED_NUM_EXAMPLES={n}.pkl",
        "conditioned_random": random,
        "conditioned_stratified": stratified,
        "conditioned_random_full": random,
        "conditioned_stratified_full": stratified,
        "timediff_conditioned": "timediff_conditioned/TIMEDIFF_NUM_EXAMPLES={n}.pkl",
        "healthgym_conditioned": "healthgym_conditioned/HEALTHGYM_NUM_EXAMPLES={n}.pkl",
        "conditioned_random_g1": random,
    }
    assert rp.REASSIGN_SEQ_LENGTHS_WEIGHTS == {
        arm: arm != "unconditioned" for arm in rp.GENS_FILES
    }


N_PATIENTS = 60  # real training patients of `toy_arms`
_STATIC = FeatureTemporality.STATIC
TOY_STATIC = FeatureList(
    [
        ContinuousFeature("Age_onset", _STATIC),
        CategoricalFeature("NIV", _STATIC, ["no", "yes"]),
        ContinuousFeature("Height (m)", _STATIC),
        CategoricalFeature("Gender", _STATIC, ["F", "M"]),
        ContinuousFeature("Weight", _STATIC),
    ]
)
KEPT = [0, 2, 3, 4]  # static columns of the snapshots: all but NIV
# Of every `toy_arms` run: NIV excluded, as from its snapshots.
TOY_ARGS = " --n-jobs 1 --exclude-static-features NIV"


def toy_visits(n: int, width: int, g: torch.Generator):
    """Item codes 0-5 and gaps (0 at the first visit) at every visit; lengths."""
    lengths = torch.randint(1, width + 1, (n,), generator=g)
    items = torch.randint(0, 6, (n, width, 12), generator=g).float()
    gaps = torch.randint(20, 400, (n, width, 1), generator=g).float()
    gaps[:, 0] = 0.0
    return torch.cat([items, gaps], dim=-1), lengths


def equal(a: TensorDataset, b: TensorDataset) -> bool:
    return all(torch.equal(x, y) for x, y in zip(a.tensors, b.tensors))


@pytest.fixture
def toy_arms(toy_run, monkeypatch):
    """
    `toy_run` with toy sets in the layout of the real ones, for the further
    arms: the real training set of N_PATIENTS patients (prefixes of every visit
    but the last, so single-visit patients give none), its static features kept
    as with `--exclude-static-features NIV`, and a synthetic set of longer
    sequences (fewer than 64 snapshots, for the toy step budget of 0). Every task
    gets the same sets. Records each training call and each `encode_features`
    call.
    """
    g = torch.Generator().manual_seed(0)
    n = N_PATIENTS
    patient_static = torch.stack(
        [
            torch.rand(n, generator=g),
            torch.randint(0, 2, (n,), generator=g).float(),
            torch.rand(n, generator=g),
            torch.randint(0, 2, (n,), generator=g).float(),
            torch.rand(n, generator=g),
        ],
        dim=1,
    )
    trajectories, lengths = toy_visits(n, 6, g)
    rows = [(p, k) for p in range(n) for k in range(1, int(lengths[p]))]
    real_idx = np.array([p for p, _ in rows])
    prefix = torch.tensor([k for _, k in rows])
    patients = torch.from_numpy(real_idx)
    real = TensorDataset(
        patient_static[patients][:, KEPT],
        trajectories[patients],
        prefix,
        (torch.rand(len(rows), generator=g) < 0.25).float(),
    )
    temporal, syn_lengths = toy_visits(40, 9, g)
    synthetic = TensorDataset(
        torch.rand(40, len(KEPT), generator=g),
        temporal,
        syn_lengths,
        (torch.rand(40, generator=g) < 0.3).float(),
    )

    toy = SimpleNamespace(
        real=real,
        real_idx=real_idx,
        synthetic=synthetic,
        patient_static=patient_static,
        calls=[],
        encode=[],
    )
    legacy = SimpleNamespace(
        train_dataset=synthetic,
        encode_features=lambda df, **kwargs: toy.encode.append(kwargs) or df,
        patient_dfs_to_tensors=lambda _: [t.clone() for t in synthetic.tensors[:3]],
    )
    with_events = SimpleNamespace(
        train_dataset=TensorDataset(patient_static, trajectories, lengths),
        features=TOY_STATIC,
    )
    monkeypatch.setattr(rp, "load_data_modules", lambda _: (legacy, with_events))
    monkeypatch.setattr(
        rp,
        "endpoint_dataset",
        lambda module, *a, **k: (
            (real, real_idx, None) if module is with_events else (synthetic, None, None)
        ),
    )
    monkeypatch.setattr(rp, "count_all_missing_item_snapshots", lambda *_: 7)
    monkeypatch.setattr(
        rp,
        "train_prognostic_model",
        lambda ds, **kwargs: toy.calls.append((ds, kwargs)) or toy_run,
    )
    return toy


def write_gens(arm: str, size: int, n_datasets: int = 1) -> Path:
    gens = Path("gens", rp.GENS_FILES[arm].format(n=size))
    gens.parent.mkdir(parents=True, exist_ok=True)
    with open(gens, "wb") as f:
        pickle.dump([pd.DataFrame({"REF": range(size)})] * n_datasets, f)
    return gens


def run_json(out: str, arm: str, task: int, size, j: int, seed: int = 42) -> dict:
    path = Path(out, arm, f"task={task}", f"size={size}", f"ds={j}", f"seed={seed}")
    return json.loads((path / "run.json").read_text())


def bootstrap_rows(toy, size: int, j: int) -> np.ndarray:
    drawn = np.random.default_rng([rp.BOOTSTRAP_KEY, size, j]).integers(
        N_PATIENTS, size=size
    )
    return snapshot_indices(toy.real_idx, drawn)


@pytest.mark.parametrize("synthetic_arm", rp.ARMS[1:])
def test_real_plus_synthetic(toy_arms, synthetic_arm):
    arm = f"real_plus_{synthetic_arm}"
    gens = write_gens(synthetic_arm, 10000)
    rp.main(
        (
            f"--arm {arm} --tasks 1 --sizes 10000 --datasets 0 --gens-dir gens"
            " --out-dir out" + TOY_ARGS
        ).split()
    )

    [(ds, kwargs)] = toy_arms.calls
    real, synthetic = toy_arms.real, toy_arms.synthetic
    # The real arm's set, then the synthetic arm's.
    assert equal(ds, concatenate(real, synthetic))
    # (60 real + 10,000 synthetic patients) // 50; the synthetic arm alone has 200.
    assert kwargs["batch_size"] == 201
    assert toy_arms.encode == [
        {
            "reassign_seq_lengths_weights": rp.REASSIGN_SEQ_LENGTHS_WEIGHTS[
                synthetic_arm
            ],
            "requires_median_delta_calc": False,
        }
    ]

    meta = run_json("out", arm, 1, 10000, 0)
    assert meta["gens_file"] == str(gens.resolve())
    assert meta["n_real_patients"] == N_PATIENTS
    assert meta["train_n_real"] == len(real)
    assert meta["train_n_synthetic"] == len(synthetic)
    assert meta["train_n"] == len(ds)
    assert meta["n_train_all_missing_item"] == 7  # the synthetic part's


def test_bootstrap_cohorts(toy_arms):
    rp.main(
        (
            "--arm bootstrap --tasks 1 2 --sizes 1000 10000 --datasets 0 1"
            " --out-dir out" + TOY_ARGS
        ).split()
    )

    cells = list(product((1, 2), (1000, 10000), (0, 1)))
    sets = {cell: ds for cell, (ds, _) in zip(cells, toy_arms.calls, strict=True)}
    for (task, size, j), (ds, kwargs) in zip(cells, toy_arms.calls):
        # Real snapshots of the patients drawn for (size, j), with multiplicity.
        assert equal(ds, rp.take(toy_arms.real, bootstrap_rows(toy_arms, size, j)))
        # The same cohort in every task (worker).
        assert equal(ds, sets[1, size, j])
        assert kwargs["batch_size"] == {1000: 64, 10000: 200}[size]
        meta = run_json("out", "bootstrap", task, size, j)
        assert meta["bootstrap_key"] == [rp.BOOTSTRAP_KEY, size, j]
        assert meta["n_real_patients"] == N_PATIENTS
        assert meta["n_train_all_missing_item"] is None
    assert not equal(sets[1, 1000, 0], sets[1, 1000, 1])


def test_bootstrap_resume(toy_arms):
    argv = (
        "--arm bootstrap --tasks 1 --sizes 1000 --out-dir {} --datasets {}" + TOY_ARGS
    )
    rp.main(argv.format("full", "0 1").split())
    full = [ds for ds, _ in toy_arms.calls]
    toy_arms.calls.clear()

    rp.main(argv.format("part", "1").split())
    rp.main(argv.format("part", "0 1").split())  # trains dataset 0 only
    resumed = [ds for ds, _ in toy_arms.calls]
    assert len(resumed) == 2
    assert equal(resumed[0], full[1]) and equal(resumed[1], full[0])


def test_jitter(toy_arms):
    argv = "--tasks 1 2 --sizes 1000 --datasets 0 1 --out-dir out" + TOY_ARGS
    rp.main(("--arm bootstrap " + argv).split())
    rp.main(("--arm jitter " + argv).split())

    cells = list(product((1, 2), (0, 1)))  # (task, dataset), in run order
    sets = [ds for ds, _ in toy_arms.calls]
    boots = dict(zip(cells, sets[:4], strict=True))
    jitters = dict(zip(cells, sets[4:], strict=True))
    # The static SD and range come from the training patients, not the snapshots.
    reference = toy_arms.patient_static[:, KEPT]
    for task, j in cells:
        static0, temporal0, seq_lengths, labels = boots[task, j].tensors
        static, temporal = jitter_snapshots(
            static0,
            temporal0,
            seq_lengths,
            [0, 1, 3],  # Age_onset, Height (m), Weight
            reference,
            np.random.default_rng([rp.JITTER_KEY, 1000, j, task]),
            **JITTER_MAGNITUDES,
        )
        assert equal(
            jitters[task, j], TensorDataset(static, temporal, seq_lengths, labels)
        )
        meta = run_json("out", "jitter", task, 1000, j)
        assert meta["jitter_key"] == [rp.JITTER_KEY, 1000, j, task]
        assert meta["bootstrap_key"] == [rp.BOOTSTRAP_KEY, 1000, j]
        assert meta["jitter_magnitudes"] == JITTER_MAGNITUDES
        assert meta["batch_size"] == 64


def test_oversample(toy_arms):
    rp.main(
        (
            "--arm oversample --tasks 1 2 --seeds 42 1 --sizes 1000 --datasets 3"
            " --out-dir out" + TOY_ARGS
        ).split()
    )

    real = toy_arms.real
    labels = real.tensors[3].numpy()
    cells = list(product((1, 2), (42, 1)))  # (task, seed), in run order
    for (task, seed), (ds, kwargs) in zip(cells, toy_arms.calls, strict=True):
        # One draw per (task, seed).
        rng = np.random.default_rng([rp.OVERSAMPLE_KEY, task, seed])
        assert equal(ds, rp.take(real, oversample_positives(labels, rng)))
        assert kwargs["batch_size"] == 64 and kwargs["seed"] == seed
        meta = run_json("out", "oversample", task, "real", 0, seed)
        assert meta["oversample_key"] == [rp.OVERSAMPLE_KEY, task, seed]
        assert meta["train_n_real"] == len(real)
        assert meta["train_prevalence"] == 0.5


@pytest.mark.parametrize("arm", rp.FURTHER_ARMS)
def test_counts_only_further_arms(toy_arms, monkeypatch, arm):
    monkeypatch.setattr(rp, "train_prognostic_model", None)  # must not be called
    gens_arm = arm.removeprefix("real_plus_")
    gens = write_gens(gens_arm, 1000, 2) if gens_arm in rp.GENS_FILES else None
    rp.main(
        (
            f"--arm {arm} --tasks 2 1 --sizes 1000 --datasets 0 1 --seeds 42 1"
            " --gens-dir gens --out-dir out --counts-only" + TOY_ARGS
        ).split()
    )

    counts = pd.read_csv(f"out/{arm}/train_counts.csv")
    real, synthetic = len(toy_arms.real), len(toy_arms.synthetic)
    n_neg = real - int(toy_arms.real.tensors[3].sum())
    if arm == "oversample":
        # Real-sized: one row per task, whatever the sizes, datasets and seeds.
        assert counts[["task", "size", "dataset"]].values.tolist() == [
            [2, "real", 0],
            [1, "real", 0],
        ]
        assert counts["train_n"].eq(2 * n_neg).all()
        assert counts["train_pos"].eq(n_neg).all()
        assert counts["train_n_real"].eq(real).all()
        return
    assert counts[["task", "size", "dataset"]].values.tolist() == [
        [2, 1000, 0],
        [2, 1000, 1],
        [1, 1000, 0],
        [1, 1000, 1],
    ]
    if arm.startswith("real_plus_"):
        assert counts["train_n"].eq(real + synthetic).all()
        assert counts["train_n_real"].eq(real).all()
        assert counts["train_n_synthetic"].eq(synthetic).all()
    elif gens is None:  # bootstrap, jitter: the same snapshot sets
        expected = [len(bootstrap_rows(toy_arms, 1000, j)) for j in (0, 1)]
        assert counts["train_n"].tolist() == expected * 2
    else:
        assert counts["train_n"].eq(synthetic).all()
    if gens is None:
        assert counts["gens_file"].isna().all()
        assert counts["n_train_all_missing_item"].isna().all()
    else:
        assert counts["gens_file"].eq(str(gens.resolve())).all()
        assert counts["n_train_all_missing_item"].eq(7).all()
        assert toy_arms.encode[0]["reassign_seq_lengths_weights"] == (
            rp.REASSIGN_SEQ_LENGTHS_WEIGHTS[gens_arm]
        )
    assert [p.name for p in Path("out").rglob("*") if p.is_file()] == [
        "train_counts.csv"
    ]


# Drawing each real training patient once gives the real training set.
@needs_data
def test_bootstrap_identity_real(modules):
    _, with_events = modules
    ds, idx, _ = rp.endpoint_dataset(with_events, *with_events.train_dataset[:], 1)
    rows = snapshot_indices(idx, np.arange(len(with_events.train_dataset)))
    assert np.array_equal(rows, np.arange(len(ds)))
