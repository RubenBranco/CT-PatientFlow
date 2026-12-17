"""
Train the conditioned flow-matching fields with the submitted recipe, optionally with
condition dropout so that classifier-free guidance has a trained null branch, or the
unconditioned fields (``--unconditioned``).

The recipe is `train_flow_matching.ipynb` of the submitted version (commit c7d4e0a), as
run for the submitted model (``2025-04-24 14:00:48``): same data module, VAE latents,
hyperparameters, seed and loop. That run used a causal attention mask, although the
notebook says ``causal=False``; ``--causal`` is the default here.

With ``--p-uncond p`` each step replaces a patient's events by the null row with
probability p (`ct_patientflow.guidance.drop_events`, with its own random generator)
and gives the result to both fields; the temporal field keeps the real static latent.
The event table always has the null row, so runs that differ only in p start from the
same weights and see the same batches and noise. The default is the paper's 0.1 for
the conditioned fields (``--p-uncond 0`` trains as the submitted model did).

The recipe's training examples are prefixes (``--examples prefixes``): a patient gives
one prefix per change of events, with the events up to it, and a patient with one
visit gives none. With ``--examples full`` each patient gives one example instead, its
full trajectory with all its events: the unconditioned model's examples, with events.

With ``--unconditioned`` it trains the unconditioned fields instead, with the recipe of
`train_unconditioned_flow_matching.ipynb` of the submitted version, as run for the
submitted unconditioned model (``2025-07-24 15:07:41``): the data module without
events, which gives one full trajectory per patient, and fields that read no events.
The loop, optimisers, schedule, seed and causal mask are the same.

The data and the VAE default to the paper's (``$CT_PFLOW_DATA/builds/backfill`` and
``$CT_PFLOW_RESULTS/models/vae_final.pt``).

Writes to ``--out-dir``, named as the notebooks do: ``net_static_{name}.pt``,
``net_temporal_{name}.pt`` and ``events_embeddings_{name}.pt``, or
``unconditioned_net_static_{name}.pt`` and ``unconditioned_net_temporal_{name}.pt``
(whole pickled modules), ``config_{name}.json`` (with the data dir, the SHA-1 of its
``build.json``, the VAE and, for the conditioned fields, ``examples``) and
``losses_{name}.csv`` (per-epoch mean losses).

Examples (the paper's conditioned model at seed 42, the full-trajectory model of the
supplement and the unconditioned model)::

    python train_notebooks/train_flow_matching.py --seed 42 \\
        --out-dir results/models --name null_p0.1_s42
    python train_notebooks/train_flow_matching.py --examples full \\
        --out-dir results/ablation/models --name null_p0.1_full_s42
    python train_notebooks/train_flow_matching.py --unconditioned \\
        --out-dir results/models --name uncond_s42
"""

import argparse
import csv
import json
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Tuple

import torch
from lightning.pytorch import seed_everything
from torch import Tensor
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset
from torchcfm.conditional_flow_matching import ConditionalFlowMatcher

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ct_patientflow.data import BrainteaserDataModuleWithEvents  # noqa: E402
from ct_patientflow.guidance import (  # noqa: E402
    PAPER_VAE,
    drop_events,
    null_class,
    null_events,
)
from ct_patientflow.models.vec_fields import (  # noqa: E402
    MLP,
    TransformerVecField,
    UnconditionedMLP,
    UnconditionedTransformerVecField,
)
from ct_patientflow.paths import BUILD_DIR  # noqa: E402
from ct_patientflow.provenance import build_sha1, git_state  # noqa: E402

DEFAULT_DATA_DIR = BUILD_DIR
PAPER_P_UNCOND = 0.1  # condition dropout of the paper's conditioned model
DATA_SEED = 42  # data-module seed of the notebook and of every producer script
BATCH_SIZE = 64
LR = 1e-3
ETA_MIN = 1e-5
STATIC_HYPERPARAMS = dict(
    hidden_dim=1024,
    num_hidden_layers=3,
    time_varying=True,
    dropout_rate=0.1,
)
# The conditioned static field also pools the event tokens.
EVENTS_POOLING = dict(pooling="attn", mha_pooling_layers=2, project_after_pooling=True)
TEMPORAL_HYPERPARAMS = dict(
    transformer_encoder_n_heads=8,
    transformer_encoder_dim_forward=1024,
    transformer_encoding_n_layers=4,
    learned_pe=False,
    learned_time_embedding=False,
)
HASHED_FILES = (
    "ct_patientflow/data.py",
    "ct_patientflow/guidance.py",
    "ct_patientflow/models/transformer.py",
    "ct_patientflow/models/vec_fields.py",
    "train_notebooks/train_flow_matching.py",
)
LOSSES = ("train_static_loss", "train_temporal_loss", "train_loss")
# Where the trained null branch is compared with the conditional one.
NULL_GAP_PATIENTS = 128
NULL_GAP_TIMES = (0.25, 0.5, 0.75)


def training_tensors(
    data_dir: Path, vae: Path, events: bool, prefixes: bool = True
) -> Tuple[BrainteaserDataModuleWithEvents, Tuple[Tensor, ...]]:
    """
    Returns the data module and the tensors the fields train on: the static and
    temporal VAE latents and the sequence lengths, then, with `events`, the events
    and their positions. Without events each patient is one full trajectory; with
    them, a patient gives one prefix per change of events (`prefixes`) or one full
    trajectory with all its events.

    The latents are one draw of the variational encoder, as in the notebooks, so they
    depend on the global random state: seed it first.
    """
    ds = BrainteaserDataModuleWithEvents(
        DATA_SEED, 32, data_dir, include_events=events, split_by_events=prefixes
    )
    ds.setup("fit")
    x_s, x_t, *rest = ds.train_dataset[:]

    ae = torch.load(vae, map_location="cpu", weights_only=False).eval()
    with torch.no_grad():
        # The variational encoder returns (sample, mean, log-variance) per part.
        (z_static, _, _), (z_temporal, _, _) = ae.encode(x_s, x_t)
    return ds, (z_static, z_temporal, *rest)


@torch.no_grad()
def null_gap(
    net_static: MLP,
    net_temporal: TransformerVecField,
    tensors: Tuple[Tensor, ...],
    null_cls: int,
    padding_cls: int,
    seed: int,
) -> dict:
    """
    Returns mean ||v_cond - v_null|| / mean ||v_cond|| of each field (in eval mode) on
    the first `NULL_GAP_PATIENTS` training patients at the flow times
    `NULL_GAP_TIMES`. The null branch has the null token in place of the events and
    keeps the real static latent; 0 would mean it ignores the events.
    """
    device = next(net_static.parameters()).device
    z_static, z_temporal, seq_sizes, events, events_idx = (
        t[:NULL_GAP_PATIENTS].to(device) for t in tensors
    )
    n = z_static.size(0)
    null, null_idx = null_events(n, events.size(1), null_cls, padding_cls, device)
    visits = torch.arange(z_temporal.size(1), device=device)
    valid = (visits < seq_sizes.unsqueeze(1)).unsqueeze(-1)
    generator = torch.Generator(device=device).manual_seed(seed)
    pairs = {"static": [], "temporal": []}
    for value in NULL_GAP_TIMES:
        t = torch.full((n,), value, device=device)
        # The flow-matching path with sigma = 0: x_t = t * x_1 + (1 - t) * x_0.
        x0 = torch.randn(z_static.shape, generator=generator, device=device)
        x_t = torch.concat(
            (t[:, None] * z_static + (1 - t[:, None]) * x0, t[:, None]), 1
        )
        pairs["static"].append(
            [
                net_static(x_t, events=e, events_idx=i)
                for e, i in ((events, events_idx), (null, null_idx))
            ]
        )
        x0 = torch.randn(z_temporal.shape, generator=generator, device=device)
        x_t = t[:, None, None] * z_temporal + (1 - t[:, None, None]) * x0
        pairs["temporal"].append(
            [
                net_temporal(t, x_t, z_static, e, i, seq_sizes=seq_sizes) * valid
                for e, i in ((events, events_idx), (null, null_idx))
            ]
        )
    gap = {}
    for field, field_pairs in pairs.items():
        diff = torch.cat([(c - u).flatten(1).norm(dim=1) for c, u in field_pairs])
        cond = torch.cat([c.flatten(1).norm(dim=1) for c, _ in field_pairs])
        gap[field] = (diff.mean() / cond.mean()).item()
    return gap


def train(args: argparse.Namespace) -> None:
    t_start = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    seed_everything(args.seed)
    ds, tensors = training_tensors(
        args.data_dir, args.vae, not args.unconditioned, args.examples == "prefixes"
    )
    z_static, z_temporal = tensors[:2]
    data_loader = DataLoader(
        TensorDataset(*tensors), batch_size=BATCH_SIZE, shuffle=True
    )

    # Built in the notebooks' order, which their initial weights depend on.
    dim = z_static.size(1)
    static_hparams = dict(STATIC_HYPERPARAMS)
    temporal_hparams = dict(
        TEMPORAL_HYPERPARAMS, time_embedding_size=dim, causal=args.causal
    )
    if args.unconditioned:
        event_classes = {}
        net_static = UnconditionedMLP(dim, out_dim=dim, **static_hparams).to(device)
        net_temporal = UnconditionedTransformerVecField(
            input_dim=z_temporal.size(2), **temporal_hparams
        ).to(device)
        modules = {
            "unconditioned_net_static": net_static,
            "unconditioned_net_temporal": net_temporal,
        }
    else:
        padding_cls = ds.PADDING_EVENT_CLASS
        null_cls = null_class(padding_cls)
        event_classes = {
            "null_cls": null_cls,
            "no_event_cls": ds.NO_EVENT_CLASS,
            "padding_cls": padding_cls,
        }
        events_embeddings = torch.nn.Embedding(
            null_cls + 1, dim, padding_idx=padding_cls
        ).to(device)
        static_hparams.update(EVENTS_POOLING, event_padding_cls=padding_cls)
        net_static = MLP(
            dim,
            embedding_layer=events_embeddings,
            events_dim=dim,
            out_dim=dim,
            **static_hparams,
        ).to(device)
        temporal_hparams.update(events_dim=dim, events_padding_cls=padding_cls)
        net_temporal = TransformerVecField(
            input_dim=z_temporal.size(2),
            **temporal_hparams,
            embedding_layer=events_embeddings,
        ).to(device)
        modules = {
            "net_static": net_static,
            "net_temporal": net_temporal,
            "events_embeddings": events_embeddings,
        }
    optimizer_static = torch.optim.AdamW(net_static.parameters(), lr=LR)
    scheduler_static = CosineAnnealingLR(
        optimizer_static, T_max=args.epochs, eta_min=ETA_MIN
    )
    optimizer_temporal = torch.optim.AdamW(net_temporal.parameters(), lr=LR)
    scheduler_temporal = CosineAnnealingLR(
        optimizer_temporal, T_max=args.epochs, eta_min=ETA_MIN
    )
    fm = ConditionalFlowMatcher(sigma=0.0)

    config = {
        "name": args.name,
        "unconditioned": args.unconditioned,
        **({} if args.unconditioned else {"examples": args.examples}),
        "p_uncond": args.p_uncond,
        "causal": args.causal,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": BATCH_SIZE,
        "lr": LR,
        "eta_min": ETA_MIN,
        "grad_clip": 0.0,
        "fm_sigma": 0.0,
        "static": static_hparams,
        "temporal": temporal_hparams,
        **event_classes,
        "data_seed": DATA_SEED,
        "data_dir": str(args.data_dir.resolve()),
        "data_build_sha1": build_sha1(args.data_dir),
        "vae": str(args.vae.resolve()),
        "torch_version": torch.__version__,
        **git_state(HASHED_FILES),
    }
    run = None
    if args.wandb:
        import wandb

        run = wandb.init(
            project="ct-patientflow", name=f"FlowMatching {args.name}", config=config
        )

    drop_generator = torch.Generator().manual_seed(args.seed)
    with open(args.out_dir / f"losses_{args.name}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("epoch",) + LOSSES)
        for epoch in range(args.epochs):
            sums = [0.0, 0.0, 0.0]
            for i, data in enumerate(data_loader):
                b_static, b_temporal, b_seq_sizes, *b_events = data
                events = {}
                if not args.unconditioned:
                    b_events, b_events_idx = drop_events(
                        *b_events,
                        args.p_uncond,
                        null_cls,
                        padding_cls,
                        drop_generator,
                    )
                    events = dict(
                        events=b_events.to(device), events_idx=b_events_idx.to(device)
                    )
                b_seq_sizes = b_seq_sizes.to(device)
                optimizer_static.zero_grad()
                optimizer_temporal.zero_grad()

                x1_static = b_static.to(device)
                x0 = torch.randn_like(x1_static)
                t, xt, ut = fm.sample_location_and_conditional_flow(x0, x1_static)
                vt_static = net_static(
                    torch.concat((xt, t.unsqueeze(1)), dim=1), **events
                )
                loss_static = torch.mean((vt_static - ut) ** 2)

                x1_temporal = b_temporal.to(device)
                x0 = torch.randn_like(x1_temporal)
                t, xt, ut = fm.sample_location_and_conditional_flow(
                    x0, x1_temporal, t=t
                )
                vt_temporal = net_temporal(
                    t, xt, x1_static, seq_sizes=b_seq_sizes, **events
                )
                # Only the visits within each sequence length count.
                seq_indices = torch.arange(vt_temporal.size(1), device=device)
                mask = (seq_indices.unsqueeze(0) < b_seq_sizes.unsqueeze(1)).unsqueeze(
                    -1
                )
                ut = ut * mask
                vt_temporal = vt_temporal * mask
                loss_temporal = torch.mean((vt_temporal - ut) ** 2)
                loss = loss_static + loss_temporal

                step_losses = (loss_static.item(), loss_temporal.item(), loss.item())
                sums = [s + v for s, v in zip(sums, step_losses)]
                if run is not None:
                    run.log(
                        dict(zip(LOSSES, step_losses)),
                        step=epoch * len(data_loader) + i,
                    )
                loss.backward()
                optimizer_static.step()
                optimizer_temporal.step()
            scheduler_static.step()
            scheduler_temporal.step()

            means = [s / len(data_loader) for s in sums]
            writer.writerow([epoch] + means)
            f.flush()
            print(
                f"epoch {epoch + 1}/{args.epochs}: loss {means[2]:.4f}"
                f" (static {means[0]:.4f}, temporal {means[1]:.4f})",
                flush=True,
            )
    if run is not None:
        run.finish()

    if args.p_uncond > 0:
        net_static.eval()
        net_temporal.eval()
        config["null_gap"] = null_gap(
            net_static, net_temporal, tensors, null_cls, padding_cls, args.seed
        )
        print(f"null gap: {config['null_gap']}", flush=True)

    for prefix, module in modules.items():
        torch.save(module, args.out_dir / f"{prefix}_{args.name}.pt")
    config["last_epoch_mean_losses"] = dict(zip(LOSSES, means))
    config["wall_time_s"] = round(time.perf_counter() - t_start, 1)
    config_path = args.out_dir / f"config_{args.name}.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    print(f"Saved {args.name} to {args.out_dir}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--unconditioned",
        action="store_true",
        help="train the unconditioned fields, which read no events",
    )
    parser.add_argument(
        "--p-uncond",
        type=float,
        default=None,
        help="probability of training a patient on the null events (default:"
        f" {PAPER_P_UNCOND}, the paper's; 0 for the unconditioned fields)",
    )
    parser.add_argument(
        "--examples",
        choices=("prefixes", "full"),
        help="training examples: one prefix per change of a patient's events, or one"
        " full trajectory per patient (default: prefixes; the unconditioned fields"
        " train on full trajectories only)",
    )
    parser.add_argument(
        "--causal",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="causal attention mask in the temporal field (default: causal)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="also draws the VAE latents (one encoder sample); 42 reproduces the"
        " submitted latents (default: 42)",
    )
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--vae", type=Path, default=PAPER_VAE)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--name",
        default=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        help="version string in the file names (default: the start time)",
    )
    parser.add_argument(
        "--wandb", action="store_true", help="also log every step to W&B"
    )
    args = parser.parse_args()
    if args.p_uncond is None:
        args.p_uncond = 0.0 if args.unconditioned else PAPER_P_UNCOND
    if not 0.0 <= args.p_uncond <= 1.0:
        parser.error("--p-uncond must be in [0, 1]")
    if args.unconditioned and args.p_uncond > 0:
        parser.error("--p-uncond drops events, which the unconditioned fields lack")
    if args.unconditioned and args.examples == "prefixes":
        parser.error("the unconditioned fields train on full trajectories only")
    args.examples = args.examples or ("full" if args.unconditioned else "prefixes")
    if (args.out_dir / f"config_{args.name}.json").exists():
        parser.error(f"a model named {args.name!r} exists in {args.out_dir}")
    return args


if __name__ == "__main__":
    # Raised by `encode_features`; its message holds data values.
    warnings.filterwarnings(
        "ignore", "Setting an item of incompatible dtype", FutureWarning
    )
    train(parse_args())
