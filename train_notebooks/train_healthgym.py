"""
Train Health Gym v1 (Kuo et al., Scientific Data 2022) as a conditioned baseline:
their WGAN-GP (`ct_patientflow.healthgym_v1`, pinned) reading the condition channels
of `ct_patientflow.timediff` (`ct_patientflow.healthgym.ConditionedHealthGym`),
trained by their ``train``, unchanged.

Their notebook's hyperparameters (`HYPERPARAMETERS`, untuned) and schedule: two
stages, the second built through their ``LoadPreTrain`` from the first's checkpoint,
so with new Adam optimisers, as their notebook's 100 + 100 epochs. A step is one
generator update, after its ``Hyper003_G_iter`` (5) critic updates on the same real
batch. Each stage has half of ``--generator-steps``: by default our conditioned
model's 132,000 steps, 66,000 per stage, 2,200 epochs of 30 updates (5 batches of 256
per rung of `LADDER`). Seeded once, before anything is built, with their ``seed_all``
settings (`seed_all`).

The training patients are all those of the data module's training split, one full
trajectory each, as TimeDiff's (`training_tensors`), in their curriculum loaders
(`curriculum_loaders`); their ``correlation_real`` is that of the full-length
patients' design matrices.

Writes to ``--out-dir`` the models ``{name}_stage1`` (after stage 1) and ``{name}``
(after stage 2), each as four files (`output_paths`): ``healthgym_{model}_G.pt`` and
``healthgym_{model}_D.pt`` (their generator and critic state dicts, as their notebook
saves them and their ``LoadPreTrain`` reads them), ``config_{model}.json`` (the
settings, the layout and loaders, the Health Gym commit and the vendored file's
SHA-256, the data build's SHA-1, the code's git state, the device, the times; the
final one holds stage 1's) and ``losses_{model}.csv`` (one row per generator update,
flushed as written: ``stage``, ``step`` over both stages, then `LOSS_COLUMNS`; the
final model's starts with stage 1's rows). `ct_patientflow.healthgym.load_trained`
reads either model. Refuses to start if one of the eight files exists.

Run straight after stage 1, stage 2 continues stage 1's loaders, as their notebook's
second stage does. With ``--resume-stage1``, stage 1's four files must exist, trained
with the same settings, and stage 2 starts from them in a new process: seeded and
built as stage 1 was, it replays stage 1's random draws (noise, gradient-penalty
interpolation, correlation-loss draws) and, through its rebuilt loaders, stage 1's
batch order (the config's ``stage2_loaders`` says which). Their ``LoadPreTrain``
calls ``torch.load`` without ``map_location``: a stage-1 checkpoint saved from CUDA
reloads only where CUDA is available.

Their ``train`` prints its losses at every update here (5 batches per rung); of those,
the lines of every ``--report-every``-th update are kept (`TheirReports`). A progress
line every ``--progress-every`` updates gives the step and the seconds per update. A
non-finite loss stops training, after its row is written.

Example::

    python train_notebooks/train_healthgym.py --data-dir data/builds/backfill \\
        --out-dir results/healthgym/models --name s42
"""

import argparse
import contextlib
import csv
import dataclasses
import hashlib
import io
import json
import math
import os
import random
import shutil
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, TextIO, Tuple

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ct_patientflow import healthgym_v1 as hg  # noqa: E402
from ct_patientflow.healthgym import (  # noqa: E402
    HEALTHGYM_COMMIT,
    HYPERPARAMETERS,
    LADDER,
    LOADER_SEED,
    LOSS_COLUMNS,
    NOTEBOOK,
    NOTEBOOK_SHA256,
    ConditionedHealthGym,
    checkpoint_paths,
    curriculum_loaders,
    data_types,
    training_tensors,
)
from ct_patientflow.provenance import build_sha1, git_state, write_atomic  # noqa: E402
from ct_patientflow.timediff import (  # noqa: E402
    CONDITION_CHANNELS,
    ChannelLayout,
    data_module,
)

# Our conditioned model's budget (as TimeDiff's): 66,000 generator updates per stage.
STEPS = 132_000
STAGE1 = "{name}_stage1"
# A resumed stage 2's loaders and random draws (the config's ``stage2_loaders``).
REPLAYED = "rebuilt: replays stage 1's batch order and random draws (seeded as stage 1)"
HASHED_FILES = (
    "ct_patientflow/healthgym_v1.py",
    "ct_patientflow/healthgym.py",
    "ct_patientflow/timediff.py",
    "ct_patientflow/adherence.py",
    "ct_patientflow/data.py",
    "train_notebooks/train_healthgym.py",
)


def seed_all(seed: int) -> None:
    """Their notebook's ``seed_all`` (cell 2), deterministic: seeds Python, NumPy and
    torch, sets cuDNN deterministic and, with CUDA, turns TF32 off."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def output_paths(out_dir: Path, model: str) -> Dict[str, Path]:
    """The checkpoints (`checkpoint_paths`), config and loss log of `model`."""
    G, D = checkpoint_paths(out_dir, model)
    config, losses = out_dir / f"config_{model}.json", out_dir / f"losses_{model}.csv"
    return {"G": G, "D": D, "config": config, "losses": losses}


class LossLog:
    """
    Stands in for `ConditionedHealthGym.losses`, the list each generator update
    appends its row (`LOSS_COLUMNS`) to: writes ``stage, step, *row`` to `f`, the
    step counted over both stages from `step` + 1, and flushes it. Every `every`
    steps, prints the step of `total` and the seconds per update since the last print
    to the standard output it was made with.

    Raises:
        FloatingPointError: once a row is written with a non-finite loss, which
        stops training (no WGAN-GP recovers from one).
    """

    def __init__(self, f: TextIO, stage: int, step: int, total: int, every: int):
        self.f, self.writer = f, csv.writer(f)
        self.stage, self.step, self.total, self.every = stage, step, total, every
        self.since = (step, time.perf_counter())
        self.out = sys.stdout

    def append(self, row: Tuple) -> None:
        self.step += 1
        self.writer.writerow((self.stage, self.step, *row))
        self.f.flush()
        if not all(map(math.isfinite, row)):
            raise FloatingPointError(f"a non-finite loss at step {self.step}")
        if self.step % self.every == 0:
            step, clock = self.since
            self.since = (self.step, time.perf_counter())
            per_update = (self.since[1] - clock) / (self.step - step)
            print(
                f"progress: step {self.step}/{self.total} stage {self.stage} "
                f"{per_update:.3f} s/update",
                file=self.out,
                flush=True,
            )


class TheirReports(io.TextIOBase):
    """
    The standard output while their ``train`` runs, which prints a line of losses
    after each generator update (their ``report_every`` is 1 at 5 batches per rung):
    passes what is written to `out` after the steps of `log` that are multiples of
    `every`, and drops the rest. Changes what is printed only.
    """

    def __init__(self, out: TextIO, log: LossLog, every: int):
        self.out, self.log, self.every = out, log, every

    def write(self, s: str) -> int:
        if self.log.step % self.every == 0:
            self.out.write(s)
        return len(s)


def training_data(data_dir: Path) -> Tuple[ChannelLayout, Tensor, Tensor]:
    """The channel layout of the data in `data_dir` and its training patients'
    design matrices and condition channels (`training_tensors`)."""
    ds = data_module(data_dir)
    layout = ChannelLayout.from_data_module(ds)
    return (layout, *training_tensors(ds, layout))


def train_stage(
    model: ConditionedHealthGym,
    loaders: Dict[int, DataLoader],
    steps: int,
    paths: Dict[str, Path],
    log: LossLog,
    report_every: int,
) -> float:
    """Trains `model` for `steps` generator updates by their ``train``, logging each
    to `log` and printing their losses every `report_every` updates, and saves its
    state dicts to `paths`. Returns the training seconds."""
    model.losses = log
    t_train = time.perf_counter()
    with contextlib.redirect_stdout(TheirReports(sys.stdout, log, report_every)):
        model.train(loaders, max_generator_steps=steps)
    train_time = time.perf_counter() - t_train
    for net in ("G", "D"):
        state = getattr(model, net).state_dict()
        write_atomic(paths[net], lambda f: torch.save(state, f))
    return train_time


def stage_config(
    model: ConditionedHealthGym, stage: int, steps: int, train_time: float
) -> Dict:
    """What a config records of `model` after `stage` of `steps` generator updates,
    trained for `train_time` seconds."""
    return {
        "stage": stage,
        "steps_done": stage * steps,
        "epochs": model.epochs,
        "previous_epoch": model.PreviousEpoch,
        "device": str(model.device),
        "parameters": {
            net: sum(p.numel() for p in getattr(model, net).parameters())
            for net in ("G", "D")
        },
        "train_time_s": round(train_time, 1),
        "seconds_per_update": round(train_time / steps, 4),
    }


def train(args: argparse.Namespace) -> None:
    t_start = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stage1 = STAGE1.format(name=args.name)
    paths1 = output_paths(args.out_dir, stage1)
    paths2 = output_paths(args.out_dir, args.name)
    steps = args.generator_steps // 2
    # The settings both stages must share, and the code and data trained from, taken
    # before training.
    settings = {
        "seed": args.seed,
        "generator_steps": args.generator_steps,
        "stage_steps": [steps, steps],
        "hyperparameters": HYPERPARAMETERS,
        "ladder": LADDER,
        "loader_seed": LOADER_SEED,
        "condition_channels": CONDITION_CHANNELS,
        "loss_columns": ("stage", "step", *LOSS_COLUMNS),
        "healthgym_commit": HEALTHGYM_COMMIT,
        "notebook": NOTEBOOK,
        "notebook_sha256": NOTEBOOK_SHA256,
        "healthgym_v1_sha256": hashlib.sha256(
            Path(hg.__file__).read_bytes()
        ).hexdigest(),
        "data_dir": str(args.data_dir.resolve()),
        "data_build_sha1": build_sha1(args.data_dir),
    }
    settings = json.loads(json.dumps(settings))
    provenance = git_state(HASHED_FILES)
    if args.resume_stage1:
        config1 = json.loads(paths1["config"].read_text())
        differing = [k for k in settings if config1.get(k) != settings[k]]
        if differing:
            raise ValueError(f"{stage1} was trained with other {', '.join(differing)}")

    seed_all(args.seed)
    layout, design, condition = training_data(args.data_dir)
    loaders = curriculum_loaders(
        torch.cat([design, condition], dim=-1),
        LADDER,
        batch_size=HYPERPARAMETERS["Hyper001_BatchSize"],
    )
    correlation_real = hg.correlation(design)
    batches = {length: len(loader) for length, loader in loaders.items()}
    updates_per_epoch = sum(batches.values())
    # Their `train` stops at the budget, inside the last epoch.
    epochs = math.ceil(steps / updates_per_epoch)
    common = {
        "name": args.name,
        **settings,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "patients": len(design),
        "layout": dataclasses.asdict(layout),
        "batches_per_rung": batches,
        "updates_per_epoch": updates_per_epoch,
        "report_every": args.report_every,
        "torch_version": torch.__version__,
        **provenance,
    }

    def build(previous_epochs: int = 0, **kwargs) -> ConditionedHealthGym:
        return ConditionedHealthGym(
            Hyper002_Epochs=previous_epochs + epochs,
            **HYPERPARAMETERS,
            data_types=data_types(layout),
            correlation_real=correlation_real,
            device=args.device,
            **kwargs,
        )

    def write_config(path: Path, config: Dict) -> None:
        config["wall_time_s"] = round(time.perf_counter() - t_start, 1)
        path.write_text(json.dumps(config, indent=2) + "\n")

    if not args.resume_stage1:
        model = build()
        with open(paths1["losses"], "w", newline="") as f:
            log = LossLog(f, 1, 0, args.generator_steps, args.progress_every)
            log.writer.writerow(settings["loss_columns"])
            train_time = train_stage(
                model, loaders, steps, paths1, log, args.report_every
            )
        config1 = {**common, **stage_config(model, 1, steps, train_time)}
        config1["name"] = stage1
        write_config(paths1["config"], config1)
        print(f"Saved {stage1} to {args.out_dir}", flush=True)
        del model

    # Their notebook's second stage: their `LoadPreTrain` gives back both networks,
    # and the optimisers are new.
    model = build(
        config1["epochs"],
        continue_info=[True, paths1["G"], paths1["D"], config1["epochs"]],
    )
    shutil.copyfile(paths1["losses"], paths2["losses"])
    with open(paths2["losses"], "a", newline="") as f:
        log = LossLog(f, 2, steps, args.generator_steps, args.progress_every)
        train_time = train_stage(model, loaders, steps, paths2, log, args.report_every)
    config = {**common, **stage_config(model, 2, steps, train_time)}
    config.update(
        resumed=args.resume_stage1,
        stage2_loaders=REPLAYED if args.resume_stage1 else "continued",
        stage1=config1,
    )
    write_config(paths2["config"], config)
    print(f"Saved {args.name} to {args.out_dir}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--generator-steps",
        type=int,
        default=STEPS,
        help="generator updates over both stages, half each (default: %(default)s)",
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--name",
        default=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        help="version string in the file names (default: the start time)",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--progress-every",
        type=int,
        default=100,
        help="generator updates between progress lines (default: %(default)s)",
    )
    parser.add_argument(
        "--report-every",
        type=int,
        default=1000,
        help="keep their loss lines of every this many generator updates "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--resume-stage1",
        action="store_true",
        help="train stage 2 from the saved model {name}_stage1",
    )
    args = parser.parse_args()
    if args.generator_steps < 2 or args.generator_steps % 2:
        parser.error("--generator-steps must be even and positive")
    if min(args.progress_every, args.report_every) < 1:
        parser.error("--progress-every and --report-every must be positive")
    stage1 = list(output_paths(args.out_dir, STAGE1.format(name=args.name)).values())
    final = list(output_paths(args.out_dir, args.name).values())
    if args.resume_stage1:
        missing = [path.name for path in stage1 if not path.exists()]
        if missing:
            parser.error(f"{', '.join(missing)} missing in {args.out_dir}")
        stage1 = []
    existing = [path.name for path in final + stage1 if path.exists()]
    if existing:
        again = (
            f": remove them to train {args.name} again" if args.resume_stage1 else ""
        )
        parser.error(f"{', '.join(existing)} exist in {args.out_dir}{again}")
    return args


if __name__ == "__main__":
    # Their `train` prints its losses; a log read while training should hold them.
    sys.stdout.reconfigure(line_buffering=True)
    # Raised by `encode_features`; its message holds data values.
    warnings.filterwarnings(
        "ignore", "Setting an item of incompatible dtype", FutureWarning
    )
    train(parse_args())
