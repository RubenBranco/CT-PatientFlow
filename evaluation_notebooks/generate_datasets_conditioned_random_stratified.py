# %%
import pickle
from pathlib import Path
from typing import List, Tuple
import random
from collections import Counter


from torch import nn
from torch import Tensor
import pandas as pd
import torch
from lightning.pytorch import (
    seed_everything,
)
import torchdiffeq
from ct_patientflow.data import BrainteaserDataModuleWithEvents, BrainteaserDataModule
from ct_patientflow.models.vec_fields import (
    TransformerVecField,
    MLP,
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
    def load_vae() -> PatientEmbeddedAE:
        ae: PatientEmbeddedAE = torch.load(
            "../train_notebooks/vae_2025-04-24 13:20:19.pt"
        ).eval()
        return ae

    # %%
    def load_conditioned_models() -> Tuple[nn.Embedding, MLP, TransformerVecField]:
        version = "2025-04-24 14:00:48"

        events_embeddings: nn.Embedding = (
            torch.load(f"../train_notebooks/events_embeddings_{version}.pt").eval().cuda()
        )
        net_static: MLP = (
            torch.load(f"../train_notebooks/net_static_{version}.pt").eval().cuda()
        )
        net_temporal: TransformerVecField = (
            torch.load(f"../train_notebooks/net_temporal_{version}.pt").eval().cuda()
        )
        return events_embeddings, net_static, net_temporal

    # %%
    SAMPLING_GAMMA = 2.0

    # %%
    def get_event_idxs_and_times_from_real_data():
        real_df = pd.read_csv(Path().resolve().parent / "data" / "train.csv")
        dfs = []

        for _, pdf in real_df.groupby(by="REF"):
            if (pdf[[f"P{j}" for j in range(1, 13)]] == -1.0).all().all():
                continue
            dfs.append(pdf)

        real_df = pd.concat(dfs, ignore_index=True)
        events = []

        for _, pdf in real_df.groupby(by="REF"):
            pdf = pdf.reset_index(drop=True)
            p_events = []
            
            event_1_mask = ((pdf["P12"] >= 0) & (pdf["P12"] <= 3))         
            if event_1_mask.any():
                p_events.append((1, int(event_1_mask.idxmax())))

            event_2_mask = ((pdf["P1"] >= 0) & (pdf["P1"] <= 1))
            if event_2_mask.any():
                p_events.append((2, int(event_2_mask.idxmax())))

            event_3_mask = ((pdf["P3"] >= 0) & (pdf["P3"] <= 2))
            if event_3_mask.any():
                p_events.append((3, int(event_3_mask.idxmax())))

            event_4_mask = (
                ((pdf["P5"] >= 0) & (pdf["P5"] <= 1)) |
                ((pdf["P6"] >= 0) & (pdf["P6"] <= 1))
            )
            if event_4_mask.any():
                p_events.append((4, int(event_4_mask.idxmax())))
            
            event_5_mask = ((pdf["P8"] >= 0) & (pdf["P8"] <= 1))
            if event_5_mask.any():
                p_events.append((5, int(event_5_mask.idxmax())))

            events.append({
                "events": p_events,
                "size": len(pdf),
            })
        
        return events

    # %%
    real_events = get_event_idxs_and_times_from_real_data()

    # %%
    def get_event_idxs_and_times(
        events: List[List[Tuple]], pad_value: int = -1
    ) -> Tuple[Tensor, Tensor]:
        max_events = max(len(e) for e in events)

        times_tensor = torch.full((len(events), max_events), 0.0, dtype=torch.double)
        events_tensor = torch.full((len(events), max_events), pad_value, dtype=torch.double)

        for i, e in enumerate(events):
            for j, (event_type, event_time) in enumerate(e):
                events_tensor[i, j] = event_type - 1
                times_tensor[i, j] = event_time
        
        return events_tensor, times_tensor

    # %%
    def len_bin(x, edges):
        # edges: like [0, 8, 16, 24, 32, float("inf")]
        for i in range(len(edges)-1):
            if edges[i] <= x < edges[i+1]:
                return f"len_bin_{i}"
        return f"len_bin_{len(edges)-2}"


    def to_labels(obs, time_bins=None, include_len_bins=True, len_edges=None, include_count=True):
        """
        Convert an observation to a set of labels you want to preserve.
        By default uses exact times (0..28) as 'time bins'; you can coarsen if desired.
        """
        labels = set()
        events = obs["events"]
        if not events:
            labels.add("no_event")
        else:
            for (etype, t) in events:
                if time_bins is None:   # exact times
                    labels.add(f"type{etype}@t{t}")
                else:                   # coarsen time
                    tb = int(t // time_bins)  # e.g., 5-step bins if time_bins=5
                    labels.add(f"type{etype}@tb{tb}")
        if include_len_bins:
            lb = len_bin(obs["size"], len_edges or [0,8,16,24,32,float("inf")])
            labels.add(lb)
        if include_count:
            labels.add(f"num_events_{len(events)}")
        return labels


    def multistratified_oversample(dataset, target_size,
                                time_bin_size=None,
                                include_len_bins=True,
                                len_edges=None,
                                include_count=True,
                                rng=None):
        """
        Oversample by duplicating existing observations to hit per-label targets.
        """
        rng = rng or random.Random(0)
        label_sets = [to_labels(d, time_bin_size, include_len_bins, len_edges, include_count) for d in dataset]
        all_labels = Counter(l for ls in label_sets for l in ls)

        # Current counts and target counts
        current_size = len(dataset)
        if target_size <= current_size:
            return dataset[:target_size]

        # Empirical label frequencies in the original dataset
        label_freq = {l: c / current_size for l, c in all_labels.items()}
        # Target counts in the enlarged dataset
        target_label_counts = {l: int(round(freq * target_size)) for l, freq in label_freq.items()}

        # Start from a copy of the original dataset
        oversampled = list(dataset)
        running_counts = Counter(all_labels)

        # gain (how much a candidate reduces deficits)
        def gain(idx):
            g = 0
            for l in label_sets[idx]:
                deficit = target_label_counts.get(l, 0) - running_counts.get(l, 0)
                if deficit > 0:
                    g += deficit
            return g

        # Precompute candidate indices; allow reuse
        indices = list(range(len(dataset)))

        while len(oversampled) < target_size:
            # Evaluate gains
            best_gain = -1
            best_idxs = []
            for i in indices:
                g = gain(i)
                if g > best_gain:
                    best_gain = g
                    best_idxs = [i]
                elif g == best_gain:
                    best_idxs.append(i)

            # If all gains are 0 (we’ve hit label targets), just fill randomly
            if best_gain <= 0:
                i = rng.choice(indices)
            else:
                i = rng.choice(best_idxs)

            oversampled.append(dataset[i])
            running_counts.update(label_sets[i])

        return oversampled


    # %%
    def generate_dataset_conditioned(
        num_ode_steps: int,
        sample_size: int,
        real_events_list: List[Tuple],
        ds: BrainteaserDataModuleWithEvents,
        net_static: MLP,
        net_temporal: TransformerVecField,
        ae: PatientEmbeddedAE,
        batch_size: int = 32,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        device = next(net_static.parameters()).device

        # Pre-allocate lists to store results
        all_x_s_hat = []
        all_x_t_hat = []
        all_seq_sizes = []

        # First pass: determine global maximum sequence length
        global_max_seq = 0
        all_seq_sizes_list = []
        all_events_list = []

        oversample_events = multistratified_oversample(
            real_events_list, 
            sample_size,
            time_bin_size=None,              # exact times 0..28
            include_len_bins=True,
            len_edges=[0, 1, 2, 4, 7, 11, 16, 23, float("inf")],
            include_count=True,
            rng=random.Random(SEED),
        )

        # Sample all sequence sizes first to know the global maximum
        for batch_idx in range((sample_size + batch_size - 1) // batch_size):
            start_idx = batch_idx * batch_size
            end_idx = min((batch_idx + 1) * batch_size, sample_size)
            current_batch_size = end_idx - start_idx

            e_sample = oversample_events[start_idx:end_idx]
            seq_sizes = torch.LongTensor([e["size"] for e in e_sample])
            all_seq_sizes_list.append(seq_sizes)
            all_events_list.append([*get_event_idxs_and_times([e["events"] for e in e_sample], ds.PADDING_EVENT_CLASS)])
            global_max_seq = max(global_max_seq, seq_sizes.max().item())

        # Calculate number of batches
        num_batches = len(all_seq_sizes_list)

        with torch.no_grad():
            for batch_idx in range(num_batches):
                # Use pre-sampled sequence sizes
                seq_sizes = all_seq_sizes_list[batch_idx]
                current_batch_size = seq_sizes.shape[0]
                events, events_idx = all_events_list[batch_idx]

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

                # Handle all padding cases
                all_pad_mask = (events == ds.PADDING_EVENT_CLASS).all(dim=1)
                if all_pad_mask.any():
                    events[all_pad_mask, 0] = ds.NO_EVENT_CLASS
                    events_idx[all_pad_mask, 0] = (seq_sizes[all_pad_mask] * 2).double()

                events = events.to(device).long()
                events_idx = events_idx.to(device).long()
                seq_sizes = seq_sizes.to(device)

                # ODE solve for static features
                traj_static = torchdiffeq.odeint(
                    lambda t, x: SAMPLING_GAMMA
                    * net_static(
                        torch.concat((x, t.repeat(x.size(0), 1)), dim=1),
                        events=events,
                        events_idx=events_idx,
                    )
                    + (1 - SAMPLING_GAMMA)
                    * net_static(
                        torch.concat((x, t.repeat(x.size(0), 1)), dim=1),
                        events=None,
                        events_idx=None,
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
                    * net_temporal(
                        t, x, traj_static[-1], events, events_idx, seq_sizes=seq_sizes
                    )
                    + (1 - SAMPLING_GAMMA)
                    * net_temporal(
                        t,
                        x,
                        conditional_static=None,
                        events=None,
                        events_idx=torch.zeros((x.size(0), events.size(1)), device=device),
                        null_vector_event_size=events.size(1),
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

    def generate_and_save_datasets(num_examples, filename):
        """Helper function to generate datasets and save them."""
        datasets = []
        for _ in range(NUM_RUNS_PER_EXAMPLE_SIZE):
            successful_generation = False
            while not successful_generation:
                try:
                    (x_s_hat, x_t_hat, seq_sizes) = generate_dataset_conditioned(
                        100,
                        num_examples.item(),
                        real_events,
                        real_ds_with_events,
                        net_static,
                        net_temporal,
                        ae,
                        batch_size=4096,
                    )
                    # just making sure that there is no problems going to and from dataframe
                    gen_df = real_ds_with_events.sample_to_df(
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
        
        with open(filename, "wb") as f:
            pickle.dump(datasets, f)

    if GENERATE_DATASETS:
        ae: PatientEmbeddedAE = load_vae()
        _, net_static, net_temporal = load_conditioned_models()
        
        # Unbiased case
        for num_examples in NUM_SAMPLES_PROGRESSION:
            filename = f"CONDITIONED_NUM_EXAMPLES={num_examples.item()}.pkl"
            generate_and_save_datasets(num_examples, filename)