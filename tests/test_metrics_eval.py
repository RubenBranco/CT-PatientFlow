import importlib.util
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from lightning.pytorch import Trainer
from torch.utils.data import DataLoader, TensorDataset
from torchmetrics import AUROC

from ct_patientflow.metrics import (
    PrognosisMetric,
    binary_metrics,
    predict_proba,
    train_prognostic_model,
)

REPO = Path(__file__).resolve().parents[1]
BASE_COMMIT = "c7d4e0a"

TRAIN_KWARGS = dict(
    batch_size=16,
    accelerator="cpu",
    max_steps=5,
    data_loader_num_workers=1,
    data_loader_context="fork",
)


def thresholded_torchmetrics_auroc(labels, probs, threshold=0.5):
    """The "AUROC" that PrognosticNetwork.test_step computed up to c7d4e0a."""
    metric = AUROC(task="binary")
    probs = torch.as_tensor(probs, dtype=torch.float32).unsqueeze(-1)
    metric.update((probs >= threshold).float(), torch.as_tensor(labels).float())
    return metric.compute().item()


def test_auroc_differs_from_thresholded_auroc():
    labels = np.array([0, 0, 1, 1])
    probs = np.array([0.1, 0.2, 0.3, 0.4])  # perfect ranking, all below 0.5

    metrics = binary_metrics(labels, probs)

    assert metrics["auroc"] == 1.0
    assert metrics["balanced_accuracy"] == 0.5
    assert thresholded_torchmetrics_auroc(labels, probs) == pytest.approx(0.5)


def test_thresholded_auroc_is_balanced_accuracy():
    rng = np.random.default_rng(0)
    for _ in range(250):
        n = int(rng.integers(10, 500))
        labels = rng.random(n) < rng.uniform(0.05, 0.95)
        if labels.all() or not labels.any():
            labels[0] = not labels[0]
        scores = rng.normal(size=n) + rng.uniform(0, 3) * labels + rng.normal()
        probs = (1 / (1 + np.exp(-scores))).astype(np.float32)

        assert thresholded_torchmetrics_auroc(labels, probs) == pytest.approx(
            binary_metrics(labels, probs)["balanced_accuracy"], abs=1e-6
        )


@pytest.fixture(scope="module")
def datasets():
    g = torch.Generator().manual_seed(0)

    def make(n):
        x_s = torch.randn(n, 5, generator=g)
        x_t = torch.randn(n, 8, 13, generator=g)
        seq_lengths = torch.randint(1, 9, (n,), generator=g)
        y = (torch.arange(n) % 2).float()[torch.randperm(n, generator=g)]
        return TensorDataset(x_s, x_t, seq_lengths, y)

    return make(64), make(64)


@pytest.fixture(scope="module")
def model(datasets):
    return train_prognostic_model(datasets[0], **TRAIN_KWARGS)


def test_train_and_predict(datasets, model):
    _, test_ds = datasets

    probs = predict_proba(model, test_ds, batch_size=16, device="cpu")

    assert probs.shape == (len(test_ds),)
    assert probs.dtype == np.float64

    # Dataset order: same as one forward pass over the whole set.
    x_s, x_t, seq_lengths, labels = test_ds.tensors
    with torch.no_grad():
        expected = torch.sigmoid(model.prog_net(x_t, seq_lengths, x_s)).flatten()
    np.testing.assert_allclose(probs, expected.numpy(), rtol=0, atol=1e-6)

    metrics = binary_metrics(labels, probs)
    for key in ("auroc", "balanced_accuracy", "auprc", "brier", "accuracy"):
        assert 0.0 <= metrics[key] <= 1.0
    assert metrics["n"] == 64
    assert metrics["n_pos"] == 32

    # trainer.test logs the same AUROC, computed from probabilities.
    result = Trainer(
        accelerator="cpu",
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    ).test(model, DataLoader(test_ds, batch_size=16), verbose=False)[0]
    assert result["auroc"] == pytest.approx(metrics["auroc"], abs=1e-6)


@pytest.mark.parametrize("eval_metric", ["auroc", "balanced_accuracy", "acc"])
def test_compute_returns_float(datasets, eval_metric):
    train_ds, test_ds = datasets

    value = PrognosisMetric.compute(
        train_ds, test_ds, eval_metric=eval_metric, **TRAIN_KWARGS
    )

    assert isinstance(value, float)
    assert 0.0 <= value <= 1.0


def test_trainer_test_uses_only_current_set(datasets, model):
    train_ds, _ = datasets
    trainer = Trainer(
        accelerator="cpu",
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )

    # Leftovers from an interrupted run must not reach the next one.
    model._test_probs.append(torch.ones(8))
    model._test_labels.append(torch.zeros(8))
    result = trainer.test(model, DataLoader(train_ds, batch_size=16), verbose=False)

    expected = binary_metrics(
        train_ds.tensors[-1], predict_proba(model, train_ds, 16, device="cpu")
    )
    assert result[0]["auroc"] == pytest.approx(expected["auroc"], abs=1e-6)


def test_matches_base_commit(datasets, tmp_path, monkeypatch):
    """Old "auroc" is the new balanced accuracy; predictions are bit-identical."""
    if subprocess.run(
        ["git", "cat-file", "-e", f"{BASE_COMMIT}^{{commit}}"],
        cwd=REPO,
        capture_output=True,
    ).returncode:
        pytest.skip(f"base commit {BASE_COMMIT} is not available")
    path = tmp_path / "base_metrics.py"
    path.write_text(
        subprocess.run(
            ["git", "show", f"{BASE_COMMIT}:ct_patientflow/metrics.py"],
            cwd=REPO,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    spec = importlib.util.spec_from_file_location("base_metrics", path)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)

    seen = []

    class SpyNetwork(base.PrognosticNetwork):
        def test_step(self, batch, batch_idx):
            x_s, x_t, seq_lengths, _ = batch
            logits = self.prog_net(x_t, seq_lengths, x_s)
            seen.append(torch.sigmoid(logits).flatten())
            return super().test_step(batch, batch_idx)

    monkeypatch.setattr(base, "PrognosticNetwork", SpyNetwork)
    train_ds, test_ds = datasets

    old_value = base.PrognosisMetric.compute(
        train_ds, test_ds, eval_metric="auroc", **TRAIN_KWARGS
    )
    new_value = PrognosisMetric.compute(
        train_ds, test_ds, eval_metric="balanced_accuracy", **TRAIN_KWARGS
    )
    assert new_value == pytest.approx(old_value, abs=1e-6)

    model = train_prognostic_model(train_ds, **TRAIN_KWARGS)
    probs = predict_proba(model, test_ds, TRAIN_KWARGS["batch_size"], device="cpu")
    np.testing.assert_array_equal(probs, torch.cat(seen).numpy())
