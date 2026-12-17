# %%
import argparse
import json
import pickle
import sys
import warnings
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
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
    NULL_MODES,
    PAPER_GAMMA,
    PAPER_MODELS_DIR,
    PAPER_NULL,
    PAPER_VAE,
    PAPER_VERSION,
    load_conditioned,
    solve,
    trained_examples,
)
from ct_patientflow.models.ae import PatientEmbeddedAE
from ct_patientflow.models.vec_fields import (
    MLP,
    TransformerVecField,
)
from ct_patientflow.provenance import build_sha1, git_state, write_atomic

# Hashed into each generation_{n}.json.
HASHED_FILES = (
    "ct_patientflow/data.py",
    "ct_patientflow/guidance.py",
    "ct_patientflow/models/transformer.py",
    "ct_patientflow/models/vec_fields.py",
    "evaluation_notebooks/generate_datasets_conditioned_random.py",
)
ARM = "conditioned_random"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate the conditioned datasets of one arm; the defaults"
        " are the paper's model and sampler."
    )
    parser.add_argument("--models-dir", type=Path, default=PAPER_MODELS_DIR)
    parser.add_argument("--version", default=PAPER_VERSION)
    parser.add_argument("--vae", type=Path, default=PAPER_VAE)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--null",
        choices=NULL_MODES,
        default=PAPER_NULL,
        help="null condition of the guidance: zeros (the submitted sampler) or the"
        " learned token of a model trained with condition dropout",
    )
    parser.add_argument(
        "--gamma", type=float, default=PAPER_GAMMA, help="guidance strength"
    )
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=list(SIZES),
        choices=SIZES,
        help="the datasets of a size depend on the sizes listed before it (one seed,"
        " then a loop): one size per call gives that size the same prompts and"
        " noise across models and guidance strengths",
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
    # Decodes with the gap scaler of the examples the model trained on.
    examples = trained_examples(args.models_dir, args.version)
    real_ds_with_events = BrainteaserDataModuleWithEvents(
        SEED,
        32,
        args.data_dir,
        include_events=True,
        split_by_events=examples == "prefixes",
    )
    real_ds_with_events.setup("fit")

    # %%
    real_ds_legacy = BrainteaserDataModule(SEED, 32, args.data_dir)
    real_ds_legacy.setup("fit")

    # %%
    def load_vae() -> PatientEmbeddedAE:
        ae: PatientEmbeddedAE = torch.load(args.vae, weights_only=False).eval()
        return ae

    # %%
    def get_event_idxs_and_times_from_real_data():
        real_df = pd.read_csv(args.data_dir / "train.csv")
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

            event_1_mask = (pdf["P12"] >= 0) & (pdf["P12"] <= 3)
            if event_1_mask.any():
                p_events.append((1, int(event_1_mask.idxmax())))

            event_2_mask = (pdf["P1"] >= 0) & (pdf["P1"] <= 1)
            if event_2_mask.any():
                p_events.append((2, int(event_2_mask.idxmax())))

            event_3_mask = (pdf["P3"] >= 0) & (pdf["P3"] <= 2)
            if event_3_mask.any():
                p_events.append((3, int(event_3_mask.idxmax())))

            event_4_mask = ((pdf["P5"] >= 0) & (pdf["P5"] <= 1)) | (
                (pdf["P6"] >= 0) & (pdf["P6"] <= 1)
            )
            if event_4_mask.any():
                p_events.append((4, int(event_4_mask.idxmax())))

            event_5_mask = (pdf["P8"] >= 0) & (pdf["P8"] <= 1)
            if event_5_mask.any():
                p_events.append((5, int(event_5_mask.idxmax())))

            events.append(
                {
                    "events": p_events,
                    "size": len(pdf),
                }
            )

        return events

    # %%
    real_events = get_event_idxs_and_times_from_real_data()

    # %%
    def get_event_idxs_and_times(
        events: List[List[Tuple]], pad_value: int = -1
    ) -> Tuple[Tensor, Tensor]:
        max_events = max(len(e) for e in events)

        times_tensor = torch.full((len(events), max_events), 0.0, dtype=torch.double)
        events_tensor = torch.full(
            (len(events), max_events), pad_value, dtype=torch.double
        )

        for i, e in enumerate(events):
            for j, (event_type, event_time) in enumerate(e):
                events_tensor[i, j] = event_type - 1
                times_tensor[i, j] = event_time

        return events_tensor, times_tensor

    # %%
    def generate_dataset_conditioned(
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

        # Sample all sequence sizes first to know the global maximum
        for batch_idx in range((sample_size + batch_size - 1) // batch_size):
            start_idx = batch_idx * batch_size
            end_idx = min((batch_idx + 1) * batch_size, sample_size)
            current_batch_size = end_idx - start_idx

            e_sample = np.random.choice(
                real_events_list, size=current_batch_size, replace=True
            )
            seq_sizes = torch.LongTensor([e["size"] for e in e_sample])
            all_seq_sizes_list.append(seq_sizes)
            all_events_list.append(
                [
                    *get_event_idxs_and_times(
                        [e["events"] for e in e_sample], ds.PADDING_EVENT_CLASS
                    )
                ]
            )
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

                # ODE solve for static, then temporal features
                z_static, z_temporal = solve(
                    models,
                    static_latents,
                    temporal_latents,
                    events,
                    events_idx,
                    seq_sizes,
                    args.gamma,
                    args.null,
                )

                # Decode and move to CPU immediately to free GPU memory
                x_s_hat, x_t_hat = ae.decode(
                    z_static.cpu(),
                    z_temporal.squeeze(1)[:, : seq_sizes.max(), :].cpu(),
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

    def generate_and_save_datasets(num_examples, filename):
        """Helper function to generate datasets and save them."""
        datasets = []
        for j in range(args.num_datasets):
            successful_generation = False
            while not successful_generation:
                try:
                    x_s_hat, x_t_hat, seq_sizes = generate_dataset_conditioned(
                        num_examples,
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
                    raise

            print(
                f"size {num_examples}: dataset {j + 1}/{args.num_datasets} done",
                flush=True,
            )

        filename.parent.mkdir(parents=True, exist_ok=True)
        info = json.dumps(generation_info, indent=2, default=str) + "\n"
        write_atomic(
            filename.with_name(f"generation_{num_examples}.json"),
            lambda f: f.write(info.encode()),
        )
        write_atomic(filename, lambda f: pickle.dump(datasets, f))

    if GENERATE_DATASETS:
        ae: PatientEmbeddedAE = load_vae()
        models = load_conditioned(args.models_dir, args.version, "cuda", args.null)
        net_static, net_temporal = models.net_static, models.net_temporal
        generation_info = {
            **vars(args),
            # Resolved, so the final run's provenance check compares exact paths.
            "data_dir": str(args.data_dir.resolve()),
            "data_build_sha1": build_sha1(args.data_dir),
            "models_dir": str(args.models_dir.resolve()),
            "vae": str(args.vae.resolve()),
            "arm": ARM,
            "examples": examples,
            "null_cls": models.null_cls,
            "p_uncond": models.config.get("p_uncond"),
            **git_state(HASHED_FILES),
        }

        for num_examples, filename in zip(args.sizes, outputs):
            generate_and_save_datasets(num_examples, filename)
