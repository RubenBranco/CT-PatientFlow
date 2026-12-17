# %%
import argparse
import json
import pickle
import sys
import warnings
from pathlib import Path
from typing import Tuple

import pandas as pd
import torch
import torchdiffeq
from lightning.pytorch import (
    seed_everything,
)
from torch import Tensor

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from run_prognosis import DEFAULT_DATA_DIR, GENS_FILES, N_DATASETS, SIZES

from ct_patientflow.data import BrainteaserDataModule, BrainteaserDataModuleWithEvents
from ct_patientflow.guidance import (
    PAPER_MODELS_DIR,
    PAPER_UNCONDITIONED_GAMMA,
    PAPER_UNCONDITIONED_VERSION,
    PAPER_VAE,
    guided,
)
from ct_patientflow.models.ae import PatientEmbeddedAE
from ct_patientflow.models.vec_fields import (
    UnconditionedMLP,
    UnconditionedTransformerVecField,
)
from ct_patientflow.provenance import build_sha1, git_state, write_atomic

# Hashed into each generation_unconditioned_{n}.json.
HASHED_FILES = (
    "ct_patientflow/data.py",
    "ct_patientflow/guidance.py",
    "ct_patientflow/models/transformer.py",
    "ct_patientflow/models/vec_fields.py",
    "evaluation_notebooks/generate_datasets_unconditioned.py",
)
ARM = "unconditioned"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate the unconditioned datasets; the defaults are the"
        " paper's model and sampler."
    )
    parser.add_argument("--models-dir", type=Path, default=PAPER_MODELS_DIR)
    parser.add_argument("--version", default=PAPER_UNCONDITIONED_VERSION)
    parser.add_argument("--vae", type=Path, default=PAPER_VAE)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--gamma",
        type=float,
        default=PAPER_UNCONDITIONED_GAMMA,
        help="guidance strength on the static latent: the temporal velocity is"
        " gamma * v(z_static) + (1 - gamma) * v(zeros), and the model never saw"
        " zeros in training; 1 samples the model as it was trained",
    )
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=list(SIZES),
        choices=SIZES,
        help="the datasets of a size depend on the sizes listed before it (one seed,"
        " then a loop): one size per call gives that size the same noise across"
        " guidance strengths",
    )
    parser.add_argument(
        "--num-datasets",
        type=int,
        default=N_DATASETS,
        help="datasets per size",
    )
    parser.add_argument(
        "--gens-dir",
        type=Path,
        required=True,
        help=f"root of the generated datasets; each size goes to {GENS_FILES[ARM]}",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    # Raised by `encode_features`; its message holds data values.
    warnings.filterwarnings(
        "ignore", "Setting an item of incompatible dtype", FutureWarning
    )
    outputs = [args.gens_dir / GENS_FILES[ARM].format(n=n) for n in args.sizes]
    existing = [str(path) for path in outputs if path.exists()]
    if existing:
        sys.exit(f"Choose another --gens-dir; these files exist: {existing}")

    # %%
    SEED = 42
    seed_everything(SEED)

    # %%
    real_ds_with_events = BrainteaserDataModuleWithEvents(
        SEED,
        32,
        args.data_dir,
        include_events=True,
        split_by_events=True,
    )
    real_ds_with_events.setup("fit")

    # %%
    real_ds_legacy = BrainteaserDataModule(SEED, 32, args.data_dir)
    real_ds_legacy.setup("fit")

    # %%
    real_ds_unconditioned = BrainteaserDataModuleWithEvents(
        SEED,
        32,
        args.data_dir,
        include_events=False,
        split_by_events=True,
    )
    real_ds_unconditioned.setup("fit")

    # %%
    def load_vae() -> PatientEmbeddedAE:
        ae: PatientEmbeddedAE = torch.load(args.vae, weights_only=False).eval()
        return ae

    # %%
    def load_unconditioned_models() -> (
        Tuple[UnconditionedMLP, UnconditionedTransformerVecField]
    ):
        """
        Load the unconditioned models for static and temporal data.
        """

        def load(name: str):
            path = args.models_dir / f"{name}_{args.version}.pt"
            return torch.load(path, weights_only=False).eval().cuda()

        return load("unconditioned_net_static"), load("unconditioned_net_temporal")

    # %%
    real_df = pd.read_csv(args.data_dir / "train.csv")
    real_df.head()

    # %%
    # filter out patients with no temporal data (all unknowns)

    dfs = []

    for _, pdf in real_df.groupby(by="REF"):
        if (pdf[[f"P{j}" for j in range(1, 13)]] == -1.0).all().all():
            continue
        dfs.append(pdf)

    real_df = pd.concat(dfs, ignore_index=True)

    # %%
    def generate_dataset_unconditioned(
        num_ode_steps: int,
        sample_size: int,
        ds: BrainteaserDataModule,
        net_static: UnconditionedMLP,
        net_temporal: UnconditionedTransformerVecField,
        ae: PatientEmbeddedAE,
        batch_size: int = 32,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        device = next(net_static.parameters()).device

        all_x_s_hat = []
        all_x_t_hat = []
        all_seq_sizes = []

        # First pass: determine global maximum sequence length
        global_max_seq = 0
        all_seq_sizes_list = []

        # Sample all sequence sizes first to know the global maximum
        for batch_idx in range((sample_size + batch_size - 1) // batch_size):
            start_idx = batch_idx * batch_size
            end_idx = min((batch_idx + 1) * batch_size, sample_size)
            current_batch_size = end_idx - start_idx

            seq_sizes = torch.multinomial(
                ds.seq_lengths_weights, current_batch_size, replacement=True
            )
            all_seq_sizes_list.append(seq_sizes)
            global_max_seq = max(global_max_seq, seq_sizes.max().item())

        # Calculate number of batches
        num_batches = len(all_seq_sizes_list)

        with torch.no_grad():
            for batch_idx in range(num_batches):
                seq_sizes = all_seq_sizes_list[batch_idx].to(device)
                current_batch_size = seq_sizes.shape[0]

                # Generate batch-specific data
                ode_times = torch.linspace(0, 1, num_ode_steps).to(device)
                static_latents = torch.randn(
                    current_batch_size, net_static.dim, device=device
                )
                temporal_latents = torch.randn(
                    current_batch_size,
                    seq_sizes.max() + 1,
                    net_temporal.input_dim,
                    device=device,
                )

                traj_static = torchdiffeq.odeint(
                    lambda t, x: net_static(
                        torch.concat((x, t.repeat(x.size(0), 1)), dim=1),
                    ),
                    static_latents,
                    ode_times,
                    atol=1e-4,
                    rtol=1e-4,
                    method="dopri5",
                )

                # ODE solve for temporal features
                def temporal_velocity(t: Tensor, x: Tensor) -> Tensor:
                    v_cond = net_temporal(t, x, traj_static[-1], seq_sizes=seq_sizes)
                    if args.gamma == 1:
                        return v_cond
                    v_null = net_temporal(
                        t, x, conditional_static=None, seq_sizes=seq_sizes
                    )
                    return guided(v_cond, v_null, args.gamma)

                traj_temporal = torchdiffeq.odeint(
                    temporal_velocity,
                    temporal_latents,
                    ode_times,
                    atol=1e-4,
                    rtol=1e-4,
                    method="dopri5",
                )

                # Decode and move to CPU immediately to free GPU memory
                x_s_hat, x_t_hat = ae.decode(
                    traj_static[-1].cpu(),
                    traj_temporal[-1].squeeze(1)[:, : seq_sizes.max(), :].cpu(),
                    transform_and_unify_output=True,
                    adjust_to_seq_lengths=seq_sizes.cpu(),
                )

                # Pad x_t_hat to global maximum if needed
                if x_t_hat.shape[1] < global_max_seq:
                    pad_size = global_max_seq - x_t_hat.shape[1]
                    x_t_hat = torch.nn.functional.pad(
                        x_t_hat,
                        (0, 0, 0, pad_size),  # pad only the sequence dimension
                        value=0.0,  # or use a specific padding value if needed
                    )

                # Store results
                all_x_s_hat.append(x_s_hat)
                all_x_t_hat.append(x_t_hat)
                all_seq_sizes.append(seq_sizes.cpu())

                # Optional: Clear GPU cache after each batch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # Concatenate all results
            final_x_s_hat = torch.cat(all_x_s_hat, dim=0)
            final_x_t_hat = torch.cat(all_x_t_hat, dim=0)
            final_seq_sizes = torch.cat(all_seq_sizes, dim=0)

        return final_x_s_hat, final_x_t_hat, final_seq_sizes

    # %%
    GENERATE_DATASETS = True

    # %%
    if GENERATE_DATASETS:
        ae: PatientEmbeddedAE = load_vae()
        net_static, net_temporal = load_unconditioned_models()
        generation_info = {
            **vars(args),
            # Resolved, so the final run's provenance check compares exact paths.
            "data_dir": str(args.data_dir.resolve()),
            "data_build_sha1": build_sha1(args.data_dir),
            "models_dir": str(args.models_dir.resolve()),
            "vae": str(args.vae.resolve()),
            "arm": ARM,
            **git_state(HASHED_FILES),
        }
        for num_examples, filename in zip(args.sizes, outputs):
            datasets = []
            for j in range(args.num_datasets):
                successful_generation = False
                while not successful_generation:
                    try:
                        x_s_hat, x_t_hat, seq_sizes = generate_dataset_unconditioned(
                            100,
                            num_examples,
                            real_ds_legacy,
                            net_static,
                            net_temporal,
                            ae,
                            4096,
                        )
                        # just making sure that there is no problems going to and from dataframe
                        gen_df = real_ds_unconditioned.sample_to_df(
                            x_s_hat.cpu(), x_t_hat.cpu(), seq_sizes
                        )
                        (
                            synthetic_static_tensor,
                            synthetic_temporal_tensor,
                            synthetic_seq_lengths_tensor,
                        ) = real_ds_legacy.patient_dfs_to_tensors(
                            real_ds_legacy.encode_features(
                                gen_df.copy(),
                                reassign_seq_lengths_weights=True,
                                requires_median_delta_calc=False,
                            ),
                        )
                        successful_generation = True
                        datasets.append(gen_df)
                    except:
                        continue
                print(
                    f"size {num_examples}: dataset {j + 1}/{args.num_datasets} done",
                    flush=True,
                )

            filename.parent.mkdir(parents=True, exist_ok=True)
            info = json.dumps(generation_info, indent=2, default=str) + "\n"
            write_atomic(
                filename.with_name(f"generation_{ARM}_{num_examples}.json"),
                lambda f: f.write(info.encode()),
            )
            write_atomic(filename, lambda f: pickle.dump(datasets, f))
