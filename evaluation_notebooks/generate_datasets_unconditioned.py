# %%
import pickle
from pathlib import Path
from typing import Tuple

from torch import Tensor
import pandas as pd
import torch
from lightning.pytorch import (
    seed_everything,
)
import torchdiffeq
from ct_patientflow.data import BrainteaserDataModuleWithEvents, BrainteaserDataModule
from ct_patientflow.models.vec_fields import (
    UnconditionedTransformerVecField,
    UnconditionedMLP,
)
from ct_patientflow.models.ae import PatientEmbeddedAE


if __name__ == "__main__":
    # %%
    SEED = 42
    seed_everything(SEED)

    # %%
    real_ds_with_events = BrainteaserDataModuleWithEvents(
        SEED,
        32,
        Path().resolve().parent / "data",
        include_events=True,
        split_by_events=True,
    )
    real_ds_with_events.setup("fit")

    # %%
    real_ds_legacy = BrainteaserDataModule(SEED, 32, Path().resolve().parent / "data")
    real_ds_legacy.setup("fit")

    # %%
    real_ds_unconditioned = BrainteaserDataModuleWithEvents(
        SEED,
        32,
        Path().resolve().parent / "data",
        include_events=False,
        split_by_events=True,
    )
    real_ds_unconditioned.setup("fit")

    # %%
    def load_vae() -> PatientEmbeddedAE:
        ae: PatientEmbeddedAE = torch.load(
            "../train_notebooks/vae_2025-04-24 13:20:19.pt"
        ).eval()
        return ae

    # %%
    def load_unconditioned_models() -> Tuple[
        UnconditionedMLP, UnconditionedTransformerVecField
    ]:
        """
        Load the unconditioned models for static and temporal data.
        """
        version = "2025-07-24 15:07:41"
        net_unconditioned_static: UnconditionedMLP = (
            torch.load(f"../train_notebooks/unconditioned_net_static_{version}.pt")
            .eval()
            .cuda()
        )
        net_unconditioned_temporal: UnconditionedTransformerVecField = (
            torch.load(f"../train_notebooks/unconditioned_net_temporal_{version}.pt")
            .eval()
            .cuda()
        )
        return net_unconditioned_static, net_unconditioned_temporal

    # %%
    real_df = pd.read_csv(Path().resolve().parent / "data" / "train.csv")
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
    SAMPLING_GAMMA = 2.0
    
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
                traj_temporal = torchdiffeq.odeint(
                    lambda t, x: SAMPLING_GAMMA
                    * net_temporal(t, x, traj_static[-1], seq_sizes=seq_sizes)
                    + (1 - SAMPLING_GAMMA)
                    * net_temporal(
                        t,
                        x,
                        conditional_static=None,
                        seq_sizes=seq_sizes,
                    ),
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
    NUM_SAMPLES_PROGRESSION = torch.LongTensor(
        [1000, 2000, 5000, 10000, 25000, 50000, 75000, 100000]
    )

    # %%
    NUM_RUNS_PER_EXAMPLE_SIZE = 20

    # %%
    GENERATE_DATASETS = True

    # %%
    if GENERATE_DATASETS:
        ae: PatientEmbeddedAE = load_vae()
        net_static, net_temporal = load_unconditioned_models()
        for num_examples in NUM_SAMPLES_PROGRESSION:
            datasets = []
            for _ in range(NUM_RUNS_PER_EXAMPLE_SIZE):
                successful_generation = False
                while not successful_generation:
                    try:
                        (x_s_hat, x_t_hat, seq_sizes) = generate_dataset_unconditioned(
                            100,
                            num_examples.item(),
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
            with open(
                f"UNCONDITIONED_NUM_EXAMPLES={num_examples.item()}.pkl",
                "wb",
            ) as f:
                pickle.dump(datasets, f)