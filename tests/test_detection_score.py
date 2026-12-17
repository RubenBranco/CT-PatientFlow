"""
Tests for evaluation_notebooks/detection_score.py.

Every patient here is invented; no test reads the restricted data. The detectors
train on the CPU in seconds.
"""

import importlib.util
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import roc_auc_score

SCRIPT = (
    Path(__file__).resolve().parents[1] / "evaluation_notebooks" / "detection_score.py"
)
_spec = importlib.util.spec_from_file_location("detection_score", SCRIPT)
ds = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ds)


def patients(n, generator, shift=0.0):
    """`n` invented patients: 4 static features in [0, 1), the first shifted by
    `shift`; 1-5 visits of 3 item codes in 0..5."""
    static = torch.rand(n, 4, generator=generator)
    static[:, 0] += shift
    visits = torch.randint(0, 6, (n, 5, 3), generator=generator).float()
    lengths = torch.randint(1, 6, (n,), generator=generator)
    return static, visits, lengths


def mean_fold_auroc(real, other, epochs):
    """The mean held-out AUROC over 5 folds, trained on the CPU."""
    data = ds.detection_dataset(real, other)
    folds = ds.fold_ids(data.tensors[3].numpy(), 5, [0, 0, 1])
    results = [ds.fold_auroc(data, folds, f, 0, epochs, 32, "cpu") for f in range(5)]
    return np.mean([r["auroc"] for r in results])


def test_folds_partition_the_patients_and_balance_the_labels():
    labels = np.repeat([0.0, 1.0], 23)
    folds = ds.fold_ids(labels, 5, [42, 0, 1])
    held_out = [set(np.flatnonzero(folds == f)) for f in range(5)]
    assert sum(map(len, held_out)) == len(set().union(*held_out)) == 46
    counts = np.array(
        [[np.sum(labels[folds == f] == y) for y in (0, 1)] for f in range(5)]
    )
    assert (counts[:, 0] == counts[:, 1]).all()
    assert counts.max() - counts.min() <= 1
    np.testing.assert_array_equal(folds, ds.fold_ids(labels, 5, [42, 0, 1]))
    assert not np.array_equal(folds, ds.fold_ids(labels, 5, [42, 1, 1]))


def test_detection_dataset_labels_the_other_side_and_pads_the_visits():
    g = torch.Generator().manual_seed(0)
    real = patients(3, g)
    other = patients(2, g)
    other = (other[0], torch.ones(2, 7, 3), torch.tensor([7, 2]))
    static, visits, lengths, labels = ds.detection_dataset(real, other).tensors
    assert labels.tolist() == [0, 0, 0, 1, 1]
    assert visits.shape == (5, 7, 3)
    assert visits[:3, 5:].abs().sum() == 0
    torch.testing.assert_close(static[3:], other[0])
    assert lengths.tolist() == real[2].tolist() + [7, 2]


def test_planted_signal_is_detected():
    g = torch.Generator().manual_seed(0)
    assert mean_fold_auroc(patients(100, g), patients(100, g, shift=1.0), 20) > 0.95


def test_identical_distributions_are_not_detected():
    g = torch.Generator().manual_seed(1)
    assert abs(mean_fold_auroc(patients(200, g), patients(200, g), 10) - 0.5) < 0.1


def test_fold_auroc_trains_on_the_other_folds_and_scores_the_held_out_fold(
    monkeypatch,
):
    seen = {}

    def fake_train(train, **_):
        seen["train"] = train.tensors[0][:, 0].tolist()
        return "model"

    def fake_predict(model, test, *_):
        seen["test"] = test.tensors[0][:, 0].tolist()
        scores = np.random.default_rng(0).random(len(test))
        seen["auroc"] = roc_auc_score(test.tensors[3].numpy(), scores)
        return scores

    monkeypatch.setattr(ds, "train_prognostic_model", fake_train)
    monkeypatch.setattr(ds, "predict_proba", fake_predict)
    g = torch.Generator().manual_seed(0)
    real, other = patients(12, g), patients(12, g)
    data = ds.detection_dataset(real, other)
    data.tensors[0][:, 0] = torch.arange(24.0)  # patient ids
    folds = ds.fold_ids(data.tensors[3].numpy(), 4, [0, 0, 1])
    result = ds.fold_auroc(data, folds, 2, 0, device="cpu")
    assert seen["train"] == np.flatnonzero(folds != 2).tolist()
    assert seen["test"] == np.flatnonzero(folds == 2).tolist()
    assert result["auroc"] == seen["auroc"]
    assert (result["n_train"], result["n_test"]) == (18, 6)


def test_run_dataset_skips_folds_on_disk(tmp_path, monkeypatch):
    trained = []

    def fake(dataset, folds, fold, *_):
        trained.append(fold)
        return {"n_train": int((folds != fold).sum()), "n_test": 0, "auroc": 0.5}

    monkeypatch.setattr(ds, "fold_auroc", fake)
    args = Namespace(
        folds=3, seed=0, epochs=1, batch_size=8, device="cpu", out_dir=tmp_path
    )
    path = ds.fold_path(tmp_path, "real", "matched", 2, 1)
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    g = torch.Generator().manual_seed(0)
    data = ds.detection_dataset(patients(6, g), patients(6, g))
    ds.run_dataset("real", "matched", 2, data, args)
    assert trained == [0, 2]
    row = json.loads(ds.fold_path(tmp_path, "real", "matched", 2, 2).read_text())
    keys = ("arm", "comparison", "dataset", "fold", "n_train")
    assert [row[k] for k in keys] == ["real", "matched", 2, 2, 8]


def test_summary_over_datasets_with_every_fold(tmp_path):
    aurocs = {
        ("unconditioned", "full", 0): [0.6, 0.8],
        ("unconditioned", "full", 1): [0.8, 0.8],
        ("unconditioned", "matched", 0): [0.7, 0.7],
        ("unconditioned", "matched", 1): [0.9, 0.9],
        ("unconditioned", "matched", 2): [0.5, 0.5],  # no reference at j = 2
        ("conditioned_random", "full", 0): [0.7, 0.7],
        ("conditioned_random", "full", 1): [0.9],  # incomplete: left out
        ("conditioned_random", "matched", 1): [0.6, 0.6],
        ("real", "matched", 0): [0.5, 0.5],
        ("real", "matched", 1): [0.6, 0.6],
    }
    for (arm, comparison, j), values in aurocs.items():
        for fold, auroc in enumerate(values):
            path = ds.fold_path(tmp_path, arm, comparison, j, fold)
            path.parent.mkdir(parents=True, exist_ok=True)
            row = dict(arm=arm, comparison=comparison, dataset=j, fold=fold)
            path.write_text(json.dumps({**row, "auroc": auroc}))
    folds, summary = ds.summarise(tmp_path, 2)
    assert len(folds) == 19 and list(folds.columns) == ds.FOLD_COLUMNS
    summary = summary.set_index("arm")
    assert summary.index.tolist() == ["real", "unconditioned", "conditioned_random"]
    assert summary["full_n_datasets"].tolist() == [0, 2, 1]
    assert summary["matched_n_datasets"].tolist() == [2, 3, 1]
    np.testing.assert_allclose(summary["full_auroc_mean"], [np.nan, 0.75, 0.7])
    np.testing.assert_allclose(summary["matched_auroc_mean"], [0.55, 0.7, 0.6])
    sd = np.std([0.7, 0.8], ddof=1)
    assert summary.loc["unconditioned", "full_auroc_sd"] == pytest.approx(sd)
    # Deltas over the dataset indices complete on both sides only, none for an
    # arm against itself (empty in the CSV).
    np.testing.assert_allclose(
        summary["full_delta_vs_unconditioned"], [np.nan, np.nan, 0.0]
    )
    assert summary["full_delta_n"].tolist() == [0, pd.NA, 1]
    np.testing.assert_allclose(
        summary["matched_delta_vs_reference"], [np.nan, 0.25, 0.0]
    )
    np.testing.assert_allclose(
        summary["matched_delta_sd"], [np.nan, np.std([0.2, 0.3], ddof=1), np.nan]
    )
    assert summary["matched_delta_n"].tolist() == [pd.NA, 2, 1]
    csv = summary.reset_index().to_csv(index=False).splitlines()
    assert csv[1].endswith(",,,") and csv[2].split(",")[-6:-3] == ["", "", ""]
    table = ds.format_summary(summary.reset_index(), 2)
    assert "| real | – | – | 0.550 ± 0.071 (2) | – |" in table
    assert (
        "| unconditioned | 0.750 ± 0.071 (2) | – | 0.700 ± 0.200 (3)"
        " | +0.250 ± 0.071 (2) |"
    ) in table


def test_the_paper_arms_stay_the_default_and_the_baselines_are_taken():
    assert ds.parse_args([]).arms == [
        "real",
        "unconditioned",
        "conditioned_random",
        "conditioned_stratified",
    ]
    baselines = ["timediff_conditioned", "healthgym_conditioned"]
    assert ds.parse_args(["--arms", *baselines]).arms == baselines
    with pytest.raises(SystemExit):  # a prognosis arm without generated files
        ds.parse_args(["--arms", "bootstrap"])


class Stop(Exception):
    pass


def test_main_reads_timediff_conditioned_from_its_file_in_both_comparisons(
    tmp_path, monkeypatch
):
    """Its 10K file under --gens-dir, and per dataset j both comparisons drawn from
    its dataset j, as many as the real train and test patients."""
    seen, runs = {}, []
    real = Namespace(
        module="module",
        sentinels="sentinels",
        train=pd.DataFrame({"REF": [0, 0, 1, 2]}),
        test=pd.DataFrame({"REF": [5, 6]}),
    )

    def load_generated(path, sentinels):
        seen["loaded"] = path
        return [f"dataset {j}" for j in range(20)]

    def stop(*args):
        raise Stop

    monkeypatch.setattr(ds, "write_provenance", lambda a, gens: seen.update(gens))
    monkeypatch.setattr(ds.pf, "load_real", lambda data_dir: real)
    monkeypatch.setattr(ds.pf, "load_generated", load_generated)
    monkeypatch.setattr(ds.pf, "to_tensors", lambda module, frame: frame)
    monkeypatch.setattr(ds.pf, "subsample_patients", lambda f, n, s: (f, n, tuple(s)))
    monkeypatch.setattr(ds, "detection_dataset", lambda real_side, drawn: drawn)
    monkeypatch.setattr(ds, "run_dataset", lambda *a: runs.append(a[:4]))
    monkeypatch.setattr(ds, "summarise", stop)
    gens = tmp_path / "gens"
    with pytest.raises(Stop):
        ds.main(
            ["--arms", "timediff_conditioned", "--datasets", "3"]
            + ["--gens-dir", str(gens), "--out-dir", str(tmp_path / "out")]
        )
    path = gens / "timediff/timediff_conditioned/TIMEDIFF_NUM_EXAMPLES=10000.pkl"
    assert seen == {"timediff_conditioned": path.resolve(), "loaded": path.resolve()}
    seed = (ds.pf.SEED, 3)
    assert runs == [
        ("timediff_conditioned", "full", 3, ("dataset 3", 3, seed)),
        ("timediff_conditioned", "matched", 3, ("dataset 3", 2, seed)),
    ]


def test_summary_keeps_a_further_arm_after_the_paper_arms(tmp_path):
    aurocs = {
        ("timediff_conditioned", "full"): 0.9,
        ("timediff_conditioned", "matched"): 0.8,
        ("unconditioned", "full"): 0.7,
        ("real", "matched"): 0.5,
    }
    for (arm, comparison), auroc in aurocs.items():
        for fold in range(2):
            path = ds.fold_path(tmp_path, arm, comparison, 0, fold)
            path.parent.mkdir(parents=True, exist_ok=True)
            row = dict(arm=arm, comparison=comparison, dataset=0, fold=fold)
            path.write_text(json.dumps({**row, "auroc": auroc}))
    summary = ds.summarise(tmp_path, 2)[1].set_index("arm")
    assert summary.index.tolist() == ["real", "unconditioned", "timediff_conditioned"]
    row = summary.loc["timediff_conditioned"]
    assert row["full_delta_vs_unconditioned"] == pytest.approx(0.2)
    assert row["matched_delta_vs_reference"] == pytest.approx(0.3)


def test_provenance_refuses_a_changed_generated_file_or_code(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    gens = {
        "unconditioned": tmp_path / "a.pkl",
        "conditioned_random": tmp_path / "b.pkl",
    }
    for path in gens.values():
        path.write_bytes(b"datasets")
    args = Namespace(
        out_dir=tmp_path / "out",
        data_dir=tmp_path / "data",
        seed=42,
        folds=5,
        epochs=200,
        batch_size=128,
    )
    ds.write_provenance(args, {"unconditioned": gens["unconditioned"]})
    ds.write_provenance(args, gens)  # the same run resumed with another arm
    record = json.loads((args.out_dir / "provenance.json").read_text())
    assert sorted(record["gens_files"]) == ["conditioned_random", "unconditioned"]

    gens["unconditioned"].write_bytes(b"other datasets")
    with pytest.raises(SystemExit, match="generated file of unconditioned"):
        ds.write_provenance(args, {"unconditioned": gens["unconditioned"]})
    ds.write_provenance(args, {"conditioned_random": gens["conditioned_random"]})

    git_state = ds.git_state
    monkeypatch.setattr(
        ds, "git_state", lambda files: {**git_state(files), "code_sha1": {}}
    )
    with pytest.raises(SystemExit, match="code_sha1"):
        ds.write_provenance(args, {})
    monkeypatch.undo()
    args.epochs = 100
    with pytest.raises(SystemExit, match="settings"):
        ds.write_provenance(args, {})
