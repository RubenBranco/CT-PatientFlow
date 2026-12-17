"""
Train TimeDiff (Tian et al., JAMIA 2024) as a conditioned baseline: their mixed
diffusion model over their ``RNN`` denoiser reading the condition channels of
`ct_patientflow.timediff`, trained by their ``ETDiff`` trainer, unchanged.

The model is built as their ``etdiff_train.py`` builds the mixed one, with the model
hyperparameters of `ct_patientflow.timediff` (their paper's, A.4.2, where it and their
script differ). Training has the paper's settings, which are also their script's:
batch 32, gradient accumulation 2, Adam with lr 8e-5 and betas (0.9, 0.99), EMA decay
0.995 updated every 10 steps, no mixed precision; seeded as their script is. The
hidden size is their script's expression, ``(channels + categoricals) * 4``. A step is
one optimiser step over 2 batches of 32 patients.

The training patients are all those of the data module's training split, one full
trajectory each with the condition channels of its events (`data_module`), TimeDiff's
way of training.

Writes to ``--out-dir``, and refuses to start if one of these exists:
``timediff_{name}.pt`` (their trainer's checkpoint dict, saved every
`CHECKPOINT_EVERY` steps and at the end, each save overwriting the last;
`ct_patientflow.timediff.load_trained` reads its EMA weights), ``config_{name}.json``
(the settings as the trainer used them, the channel layout, the training data's ``min``
and ``max``, the data dir and the SHA-1 of its ``build.json``, the TimeDiff commit) and
``losses_{name}.csv`` (``step,total_loss``, logged by their trainer at most once a
minute; the step is the 0-based index of the optimiser step).

Example::

    python train_notebooks/train_timediff.py --data-dir data/builds/backfill \\
        --out-dir results/timediff/models --name s42
"""

import argparse
import csv
import dataclasses
import json
import sys
import time
import warnings
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from typing import Dict, TextIO, Tuple

import torch
from lightning.pytorch import seed_everything

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ct_patientflow.provenance import build_sha1, git_state  # noqa: E402
from ct_patientflow.timediff import (  # noqa: E402
    CONDITION_CHANNELS,
    CORE_SHA256,
    DATA_SEED,
    DIFFUSION_HYPERPARAMETERS,
    RNN_HYPERPARAMETERS,
    TIMEDIFF_COMMIT,
    ChannelLayout,
    TimeDiffDataset,
    build_diffusion,
    data_module,
    default_hidden,
    load_timediff,
    training_dataset,
)

BATCH_SIZE = 32
GRADIENT_ACCUMULATE_EVERY = 2
LR = 8e-5
ADAM_BETAS = (0.9, 0.99)
EMA_DECAY = 0.995
EMA_UPDATE_EVERY = 10
# Our conditioned model's budget: 3,000 epochs of 44 batches of 64 (its 2,764 prefix
# examples). A step here is 2 batches of 32 patients, as one of ours is 64 examples:
# 264,000 batches, about 6,140 passes over the 1,370 training patients (43 batches,
# 42 of 32 and one of 26).
STEPS = 132_000
# Their trainer saves every `sample_every` steps; their script's 10 would write 13,200
# times.
CHECKPOINT_EVERY = 10_000
HASHED_FILES = (
    "ct_patientflow/timediff.py",
    "ct_patientflow/data.py",
    "train_notebooks/train_timediff.py",
)


class LossLog:
    """
    Stands in for ``wandb`` in their trainer, which logs ``{"total_loss": ...}`` at
    most once a minute: writes each as a row ``step,total_loss`` to `f`, with the step
    of ``trainer`` (to be set once the trainer exists).
    """

    def __init__(self, f: TextIO):
        self.f = f
        self.writer = csv.writer(f)
        self.writer.writerow(("step", "total_loss"))
        self.trainer = None

    def log(self, metrics: Dict[str, float]) -> None:
        self.writer.writerow((self.trainer.step, metrics["total_loss"]))
        self.f.flush()


def output_paths(out_dir: Path, name: str) -> Dict[str, Path]:
    """The checkpoint, config and loss log of the model `name` in `out_dir`."""
    files = {"timediff": "pt", "config": "json", "losses": "csv"}
    return {kind: out_dir / f"{kind}_{name}.{ext}" for kind, ext in files.items()}


def training_data(data_dir: Path) -> Tuple[ChannelLayout, TimeDiffDataset]:
    """The channel layout and the training patients of the data in `data_dir`."""
    ds = data_module(data_dir)
    layout = ChannelLayout.from_data_module(ds)
    return layout, training_dataset(ds, layout)


def train(args: argparse.Namespace) -> None:
    t_start = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    paths = output_paths(args.out_dir, args.name)
    # Taken before training: the code and data the model is trained from.
    provenance = {
        "data_dir": str(args.data_dir.resolve()),
        "data_build_sha1": build_sha1(args.data_dir),
        **git_state(HASHED_FILES),
    }

    seed_everything(args.seed)
    # As their `helpers/utils.py` `seed_everything`, which also sets these.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    layout, dataset = training_data(args.data_dir)
    hidden = default_hidden(layout)
    diffusion = build_diffusion(layout, hidden)
    parameters = sum(p.numel() for p in diffusion.parameters())
    print(f"Number of parameters: {parameters}", flush=True)

    with open(paths["losses"], "w", newline="") as f:
        loss_log = LossLog(f)
        trainer = load_timediff().ETDiff(
            diffusion,
            dataset,
            train_batch_size=BATCH_SIZE,
            gradient_accumulate_every=GRADIENT_ACCUMULATE_EVERY,
            diff_lr=LR,
            diff_num_steps=args.steps,
            ema_update_every=EMA_UPDATE_EVERY,
            ema_decay=EMA_DECAY,
            adam_betas=ADAM_BETAS,
            sample_every=CHECKPOINT_EVERY,
            amp=False,
            wandb=loss_log,
            check_point_path=str(paths["timediff"]),
        )
        loss_log.trainer = trainer
        t_train = time.perf_counter()
        trainer.train()
        train_time = time.perf_counter() - t_train

    optimiser = trainer.opt.param_groups[0]
    config = {
        "name": args.name,
        "seed": args.seed,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "steps": args.steps,
        "steps_done": trainer.step,
        "batch_size": trainer.batch_size,
        "gradient_accumulate_every": trainer.gradient_accumulate_every,
        "lr": optimiser["lr"],
        "adam_betas": optimiser["betas"],
        "ema_decay": trainer.ema.beta,
        "ema_update_every": trainer.ema.update_every,
        "mixed_precision": trainer.accelerator.mixed_precision,
        "checkpoint_every": CHECKPOINT_EVERY,
        "hidden": hidden,
        "rnn": RNN_HYPERPARAMETERS,
        "diffusion": DIFFUSION_HYPERPARAMETERS,
        "condition_channels": CONDITION_CHANNELS,
        "parameters": parameters,
        "patients": len(dataset),
        "layout": dataclasses.asdict(layout),
        "min": dataset.min.flatten().tolist(),
        "max": dataset.max.flatten().tolist(),
        "data_seed": DATA_SEED,
        "timediff_commit": TIMEDIFF_COMMIT,
        "timediff_core_sha256": CORE_SHA256,
        "torch_version": torch.__version__,
        "ema_pytorch_version": version("ema-pytorch"),
        "accelerate_version": version("accelerate"),
        "train_time_s": round(train_time, 1),
        "wall_time_s": round(time.perf_counter() - t_start, 1),
        **provenance,
    }
    paths["config"].write_text(json.dumps(config, indent=2) + "\n")
    print(f"Saved {args.name} to {args.out_dir}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--name",
        default=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        help="version string in the file names (default: the start time)",
    )
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    paths = output_paths(args.out_dir, args.name).values()
    existing = [path.name for path in paths if path.exists()]
    if existing:
        parser.error(f"{', '.join(existing)} exist in {args.out_dir}")
    return args


if __name__ == "__main__":
    # Raised by `encode_features`; its message holds data values.
    warnings.filterwarnings(
        "ignore", "Setting an item of incompatible dtype", FutureWarning
    )
    train(parse_args())
