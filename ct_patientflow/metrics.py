import logging
from multiprocessing import cpu_count
from typing import Literal, Optional, Tuple, Union

import numpy as np
import torch
from lightning.pytorch import (
    LightningModule,
    Trainer,
    seed_everything,
)
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    roc_auc_score,
)
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader, TensorDataset

# eval_metric name -> key of the dict returned by binary_metrics
_EVAL_METRIC_KEYS = {
    "auroc": "auroc",
    "balanced_accuracy": "balanced_accuracy",
    "acc": "accuracy",
}


class DetectorModule(nn.Module):
    def __init__(
        self,
        num_temporal_features: int,
        temporal_hidden_size: int,
        pack_input: bool = True,
        rnn_type: Literal["gru", "lstm"] = "gru",
        num_static_features: Optional[int] = None,
        static_hidden_size: Optional[int] = None,
    ):
        super().__init__()
        self.num_temporal_features = num_temporal_features
        self.temporal_hidden_size = temporal_hidden_size
        self.pack_input = pack_input
        self.rnn_type = rnn_type
        self.num_static_features = num_static_features
        self.static_hidden_size = static_hidden_size

        if num_static_features is not None:
            self.static_encoder = nn.Sequential(
                nn.Linear(num_static_features, static_hidden_size),
                nn.LeakyReLU(),
            )

        rnn_cls = nn.LSTM if self.rnn_type == "lstm" else nn.GRU

        self.rnn = rnn_cls(
            input_size=num_temporal_features,
            hidden_size=temporal_hidden_size,
            batch_first=True,
        )
        self.fc = nn.Linear(
            (
                temporal_hidden_size + static_hidden_size
                if num_static_features is not None
                else temporal_hidden_size
            ),
            1,
        )

    def forward(
        self,
        x_t: Tensor,
        seq_lengths: Optional[Tensor] = None,
        x_s: Optional[Tensor] = None,
    ) -> Tensor:
        if self.pack_input and seq_lengths is not None:
            x_t = nn.utils.rnn.pack_padded_sequence(  # type: ignore
                x_t,
                lengths=seq_lengths.cpu(),
                batch_first=True,
                enforce_sorted=False,
            )

        _, h_n = self.rnn(x_t)

        if self.rnn_type == "lstm":
            h_n = h_n[0]

        h_n = nn.functional.relu(h_n[-1])

        if self.num_static_features is not None:
            h_n = torch.cat([h_n, self.static_encoder(x_s)], dim=1)

        return self.fc(h_n)


class PrognosticNetwork(LightningModule):
    def __init__(
        self,
        num_temporal_features: int,
        temporal_hidden_size: int = 256,
        pack_input: bool = True,
        rnn_type: Literal["gru", "lstm"] = "gru",
        static_hidden_size: int = 256,
        num_static_features: Optional[int] = None,
        eval_metric: Literal["auroc", "balanced_accuracy", "acc"] = "auroc",
        threshold: float = 0.5,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.prog_net = DetectorModule(
            num_temporal_features,
            temporal_hidden_size,
            pack_input,
            rnn_type,
            num_static_features,
            static_hidden_size,
        )
        self._has_static_data = self.hparams["num_static_features"] is not None

        if eval_metric not in _EVAL_METRIC_KEYS:
            raise ValueError(f"Invalid eval_metric: {eval_metric}")
        self._test_probs: list = []
        self._test_labels: list = []

    def forward(
        self,
        x_t: Tensor,
        seq_lengths: Optional[Tensor] = None,
        x_s: Optional[Tensor] = None,
        argmax: bool = False,
    ) -> Tensor:
        y_pred = self.prog_net(x_t, seq_lengths, x_s)

        if argmax:
            y_pred = y_pred.argmax(dim=1)

        return y_pred

    def training_step(
        self,
        batch: Union[
            Tuple[Tensor, Tensor, Tensor], Tuple[Tensor, Tensor, Tensor, Tensor]
        ],
    ) -> Tensor:
        if self._has_static_data:
            x_s, x_t, seq_lengths, y = batch
        else:
            x_t, seq_lengths, y = batch
            x_s = None

        y_pred = self.prog_net(x_t, seq_lengths, x_s)
        loss = nn.functional.binary_cross_entropy_with_logits(y_pred, y.unsqueeze(-1))

        return loss

    def test_step(
        self,
        batch: Union[
            Tuple[Tensor, Tensor, Tensor], Tuple[Tensor, Tensor, Tensor, Tensor]
        ],
        _,
    ) -> None:
        if self._has_static_data:
            x_s, x_t, seq_lengths, y = batch
        else:
            x_t, seq_lengths, y = batch
            x_s = None

        y_pred = self.prog_net(x_t, seq_lengths, x_s)

        self._test_probs.append(torch.sigmoid(y_pred).flatten().cpu())
        self._test_labels.append(y.flatten().cpu())

    def on_test_epoch_start(self) -> None:
        self._test_probs.clear()
        self._test_labels.clear()

    def on_test_epoch_end(self) -> None:
        metrics = binary_metrics(
            torch.cat(self._test_labels),
            torch.cat(self._test_probs),
            self.hparams["threshold"],
        )
        eval_metric = self.hparams["eval_metric"]
        self.log_dict({eval_metric: metrics[_EVAL_METRIC_KEYS[eval_metric]]})

    def configure_optimizers(self) -> Optimizer:
        return torch.optim.Adam(self.parameters(), lr=1e-4)


def train_prognostic_model(
    train_ds: TensorDataset,
    seed: int = 42,
    batch_size: int = 64,
    accelerator: Literal["cpu", "gpu"] = "gpu",
    rnn_type: Literal["gru", "lstm"] = "gru",
    static_hidden_size: int = 256,
    temporal_hidden_size: int = 256,
    enable_progress_bar: bool = False,
    epochs: int = 1024,
    max_steps: Optional[int] = None,
    data_loader_num_workers: Optional[int] = None,
    data_loader_context: Optional[str] = None,
) -> PrognosticNetwork:
    logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
    logging.getLogger("lightning.fabric.utilities.seed").setLevel(logging.ERROR)
    logging.getLogger("lightning.pytorch.accelerators.cuda").setLevel(logging.ERROR)
    logging.getLogger("lightning.pytorch.utilities.rank_zero").setLevel(logging.ERROR)
    logging.getLogger("lightning.pytorch.accelerators.cuda").setLevel(logging.ERROR)

    seed_everything(seed)

    train_dl = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=(
            cpu_count() if data_loader_num_workers is None else data_loader_num_workers
        ),
        persistent_workers=True,
        multiprocessing_context=(
            "spawn" if data_loader_context is None else data_loader_context
        ),
    )

    model = PrognosticNetwork(
        train_ds[0][1].size(-1),
        num_static_features=train_ds[0][0].size(-1),
        static_hidden_size=static_hidden_size,
        temporal_hidden_size=temporal_hidden_size,
        rnn_type=rnn_type,
    )
    trainer_kwargs = dict(
        enable_checkpointing=False,
        logger=False,
        accelerator=accelerator,
        enable_progress_bar=enable_progress_bar,
        enable_model_summary=False,
    )
    if max_steps is not None:
        trainer_kwargs["max_steps"] = max_steps
    else:
        trainer_kwargs["max_epochs"] = epochs

    trainer = Trainer(**trainer_kwargs)
    trainer.fit(model, train_dl)
    logging.getLogger("pytorch_lightning").setLevel(logging.INFO)
    logging.getLogger("lightning.fabric.utilities.seed").setLevel(logging.INFO)
    logging.getLogger("lightning.pytorch.accelerators.cuda").setLevel(logging.INFO)
    logging.getLogger("lightning.pytorch.utilities.rank_zero").setLevel(logging.INFO)
    logging.getLogger("lightning.pytorch.accelerators.cuda").setLevel(logging.INFO)

    return model


def predict_proba(
    model: PrognosticNetwork,
    ds: TensorDataset,
    batch_size: int,
    device: str,
) -> np.ndarray:
    # Lightning moves the model back to the CPU when fit() ends.
    model.to(device)
    model.eval()

    probs = []
    with torch.no_grad():
        for x_s, x_t, seq_lengths, _ in DataLoader(
            ds, batch_size=batch_size, shuffle=False, num_workers=0
        ):
            y_pred = model.prog_net(
                x_t.to(device), seq_lengths.to(device), x_s.to(device)
            )
            probs.append(torch.sigmoid(y_pred).flatten().cpu())

    return torch.cat(probs).numpy().astype(np.float64)


def binary_metrics(labels, probs, threshold: float = 0.5) -> dict:
    labels = np.asarray(labels).astype(np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    preds = (probs >= threshold).astype(np.int64)
    # AUROC and AUPRC are undefined unless both classes are present.
    both_classes = len(np.unique(labels)) == 2

    return {
        "auroc": float(roc_auc_score(labels, probs)) if both_classes else np.nan,
        "balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
        "auprc": (
            float(average_precision_score(labels, probs)) if both_classes else np.nan
        ),
        "brier": float(brier_score_loss(labels, probs)),
        "accuracy": float(accuracy_score(labels, preds)),
        "n": int(labels.size),
        "n_pos": int(labels.sum()),
    }


class PrognosisMetric:
    """
    Based on SDV Metric API and DetectionMetric
    """

    name = "Detection Metric"
    min_value = 0.0
    max_value = 1.0

    @staticmethod
    def compute(
        train_ds: TensorDataset,
        test_ds: TensorDataset,
        seed: int = 42,
        batch_size: int = 64,
        accelerator: Literal["cpu", "gpu"] = "gpu",
        rnn_type: Literal["gru", "lstm"] = "gru",
        static_hidden_size: int = 256,
        temporal_hidden_size: int = 256,
        eval_metric: Literal["auroc", "balanced_accuracy", "acc"] = "auroc",
        enable_progress_bar: bool = False,
        epochs: int = 1024,
        max_steps: Optional[int] = None,
        data_loader_num_workers: Optional[int] = None,
        data_loader_context: Optional[str] = None,
    ) -> float:
        if eval_metric not in _EVAL_METRIC_KEYS:
            raise ValueError(f"Invalid eval_metric: {eval_metric}")

        model = train_prognostic_model(
            train_ds,
            seed=seed,
            batch_size=batch_size,
            accelerator=accelerator,
            rnn_type=rnn_type,
            static_hidden_size=static_hidden_size,
            temporal_hidden_size=temporal_hidden_size,
            enable_progress_bar=enable_progress_bar,
            epochs=epochs,
            max_steps=max_steps,
            data_loader_num_workers=data_loader_num_workers,
            data_loader_context=data_loader_context,
        )
        # Inference runs on the training device, as trainer.test did before.
        probs = predict_proba(
            model, test_ds, batch_size, device="cuda" if accelerator == "gpu" else "cpu"
        )

        return binary_metrics(test_ds.tensors[-1], probs)[
            _EVAL_METRIC_KEYS[eval_metric]
        ]
