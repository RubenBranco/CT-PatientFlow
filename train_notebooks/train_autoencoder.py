"""
Train the variational autoencoder (VAE) in whose latent space the flow-matching fields
are trained, with the submitted recipe.

The recipe is `train_autoencoder.ipynb` of the submitted version (commit c7d4e0a), as
run for the submitted VAE (``vae_2025-04-24 13:20:19.pt``): the data module without
events (one full trajectory per patient), the same hyperparameters, seed and Lightning
trainer, 150 epochs. The data default to the paper's build
(``$CT_PFLOW_DATA/builds/backfill``).

Writes to ``--out-dir``: ``vae_{name}.pt`` (the whole pickled module, in eval mode on
the CPU as the notebook saved it; give it to `train_flow_matching.py`, the generators
and `run_adherence.py` as ``--vae``), ``config_{name}.json`` (with the data dir and
the SHA-1 of its ``build.json``) and the logged losses in ``logs_{name}/metrics.csv``.

Example (the paper's VAE, ``vae_final.pt``)::

    python train_notebooks/train_autoencoder.py --out-dir results/models --name final
"""

import argparse
import json
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import torch
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.loggers import CSVLogger

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ct_patientflow.data import BrainteaserDataModuleWithEvents  # noqa: E402
from ct_patientflow.models.ae import PatientEmbeddedAE  # noqa: E402
from ct_patientflow.paths import BUILD_DIR  # noqa: E402
from ct_patientflow.provenance import build_sha1, git_state  # noqa: E402

DEFAULT_DATA_DIR = BUILD_DIR
SEED = 42  # of the global random state and of the data module
BATCH_SIZE = 32
HYPERPARAMS = dict(
    embedding_dim=128,
    hidden_size=128,
    continuous_encoding_freq_length=8,
    transformer_encoder_n_heads=2,
    transformer_encoder_dim_forward=64,
    num_transformer_encoder_layers=4,
    num_channels=64,
    static_pooling="attn",
    variational=True,
    variational_beta_weight=1.0,
    variational_beta_schedule="decreasing",
)
HASHED_FILES = (
    "ct_patientflow/data.py",
    "ct_patientflow/models/ae.py",
    "train_notebooks/train_autoencoder.py",
)


def train(args: argparse.Namespace) -> None:
    t_start = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(SEED)
    ds = BrainteaserDataModuleWithEvents(
        SEED, BATCH_SIZE, args.data_dir, include_events=False
    )
    ds.setup("fit")

    loggers = [CSVLogger(args.out_dir, name="", version=f"logs_{args.name}")]
    if args.wandb:
        from lightning.pytorch.loggers import WandbLogger

        loggers.append(WandbLogger(project="ct-patientflow", name=f"VAE {args.name}"))
    trainer = Trainer(
        accelerator="gpu",
        max_epochs=args.epochs,
        logger=loggers,
        enable_checkpointing=False,
        log_every_n_steps=42,
    )
    ae = PatientEmbeddedAE(ds.features, **HYPERPARAMS)
    trainer.fit(ae, datamodule=ds)

    vae_path = args.out_dir / f"vae_{args.name}.pt"
    torch.save(ae.eval().cpu(), vae_path)
    config = {
        "name": args.name,
        "seed": SEED,
        "epochs": args.epochs,
        "batch_size": BATCH_SIZE,
        # As logged to W&B: the model's arguments, the defaults included.
        "hparams": {k: v for k, v in ae.hparams.items() if k != "features"},
        "data_dir": str(args.data_dir.resolve()),
        "data_build_sha1": build_sha1(args.data_dir),
        "vae": str(vae_path.resolve()),
        "torch_version": torch.__version__,
        **git_state(HASHED_FILES),
        "last_logged_losses": {
            k: v.item() for k, v in trainer.callback_metrics.items()
        },
        "wall_time_s": round(time.perf_counter() - t_start, 1),
    }
    config_path = args.out_dir / f"config_{args.name}.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    print(f"Saved {vae_path}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--name",
        default=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        help="version string in the file names (default: the start time)",
    )
    parser.add_argument("--wandb", action="store_true", help="also log to W&B")
    args = parser.parse_args()
    if (args.out_dir / f"config_{args.name}.json").exists():
        parser.error(f"a model named {args.name!r} exists in {args.out_dir}")
    return args


if __name__ == "__main__":
    # Raised by `encode_features`; its message holds data values.
    warnings.filterwarnings(
        "ignore", "Setting an item of incompatible dtype", FutureWarning
    )
    train(parse_args())
