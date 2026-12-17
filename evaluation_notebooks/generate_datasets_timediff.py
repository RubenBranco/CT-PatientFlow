"""Generate the datasets of the conditioned TimeDiff baseline (arm
``timediff_conditioned``).

Prompts: those of ``conditioned_random``, so dataset j of size n holds the same
prompts as that arm's dataset (a paired comparison). Its generator seeded numpy with
`PROMPT_SEED` once per call, made each paper file in a call of its own, and drew each
dataset's prompts with ``np.random.choice`` over the train patients whose items are
not all missing, in chunks of 4,096; `prompt_draws` repeats those draws for each
size over ``run_adherence.real_prompts``, the same patients in the same order.

Noise: TimeDiff's sampler (``timediff.sample_patients``) runs on batches of
``--batch-size`` prompts in order; batch b of dataset j of size n is seeded with
``numpy.random.SeedSequence([--seed, n, j, b]).generate_state(1)[0]``
(`noise_seeds`), so a dataset's noise depends on neither the other datasets nor the
sizes of the call.

Each patient is read back and decoded by the data module of the build the model
trained on, re-encoded by the legacy module as ``run_prognosis.py`` does (a check),
and written as the other generators write: a pickled list of ``--num-datasets``
frames per size, ``<gens-dir>/`` + ``run_prognosis.GENS_FILES[ARM]``, with
``generation_{n}.json`` next to it (provenance, the noise seeds and the per-dataset
drift of the static features over the visits).

Example (the paper's 10K datasets)::

    python evaluation_notebooks/generate_datasets_timediff.py --version s42 \\
        --models-dir results/timediff/models --sizes 10000 \\
        --gens-dir results/gens/20_datasets/timediff
"""

import argparse
import json
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
for path in (SCRIPT_DIR.parent, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from run_adherence import real_prompts  # noqa: E402
from run_prognosis import GENS_FILES, N_DATASETS, SIZES  # noqa: E402

from ct_patientflow.data import (  # noqa: E402
    BrainteaserDataModule,
    BrainteaserDataModuleWithEvents,
)
from ct_patientflow.patient_frames import build_dataset  # noqa: E402
from ct_patientflow.provenance import build_sha1, git_state, write_atomic  # noqa: E402
from ct_patientflow.timediff import (  # noqa: E402
    DATA_SEED,
    TIMEDIFF_COMMIT,
    ChannelLayout,
    TrainedTimeDiff,
    data_module,
    load_trained,
    sample_patients,
)

# Hashed into each generation_{n}.json.
HASHED_FILES = (
    "ct_patientflow/data.py",
    "ct_patientflow/patient_frames.py",
    "ct_patientflow/timediff.py",
    "evaluation_notebooks/run_adherence.py",
    "evaluation_notebooks/generate_datasets_timediff.py",
    "preprocessing_notebooks/build_dataset.py",  # the prompts' events
)
ARM = "timediff_conditioned"
PROMPT_SEED = 42  # conditioned_random's seed_everything, once per size


def prompt_draws(n_patients: int, size: int, num_datasets: int) -> List[np.ndarray]:
    """The prompts of each dataset of `size`, as indices into `n_patients` prompts,
    drawn as conditioned_random draws them in a call for this size alone."""
    rng = np.random.RandomState(PROMPT_SEED)
    # It draws in chunks of 4,096; the legacy stream does not depend on chunking.
    return [rng.choice(n_patients, size=size) for _ in range(num_datasets)]


def noise_seeds(seed: int, size: int, dataset: int, batches: int) -> List[int]:
    """The noise seed of each sampling batch of dataset `dataset` of `size`."""
    return [
        int(np.random.SeedSequence([seed, size, dataset, b]).generate_state(1)[0])
        for b in range(batches)
    ]


def generate_dataset(
    model: TrainedTimeDiff,
    ds: BrainteaserDataModuleWithEvents,
    first: np.ndarray,
    lengths: np.ndarray,
    seeds: List[int],
    batch_size: int,
) -> Tuple[pd.DataFrame, torch.Tensor]:
    """
    One patient per prompt (`first`, `lengths` as ``real_prompts`` gives them),
    sampled in batches of `batch_size`, batch b with noise seed `seeds[b]`, read back
    and decoded by `ds`. Returns the frame and the patient tensors.
    """
    # Read back once over the dataset: each batch's read-back is cut to its own
    # longest length.
    data = torch.cat(
        [
            sample_patients(
                model.diffusion,
                model.layout,
                model.min,
                model.max,
                first[start : start + batch_size],
                lengths[start : start + batch_size],
                seed,
            )[2]
            for seed, start in zip(
                seeds, range(0, len(lengths), batch_size), strict=True
            )
        ]
    )
    lengths = torch.from_numpy(lengths)
    return ds.sample_to_df(*model.layout.read_back(data, lengths), lengths), data


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--models-dir", type=Path, required=True, help="the training script's output"
    )
    parser.add_argument(
        "--version", required=True, help="the model (timediff_<version>.pt)"
    )
    parser.add_argument("--sizes", type=int, nargs="+", required=True, choices=SIZES)
    parser.add_argument("--num-datasets", type=int, default=N_DATASETS)
    parser.add_argument("--seed", type=int, default=42, help="of the noise")
    parser.add_argument(
        "--batch-size", type=int, default=4096, help="prompts per sampling batch"
    )
    parser.add_argument(
        "--gens-dir",
        type=Path,
        required=True,
        help=f"each size goes to {GENS_FILES[ARM]} under it, as run_prognosis.py"
        " reads it (the paper's: <paper gens>/timediff)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    # Raised by `encode_features`; its message holds data values.
    warnings.filterwarnings(
        "ignore", "Setting an item of incompatible dtype", FutureWarning
    )
    outputs = {n: args.gens_dir / GENS_FILES[ARM].format(n=n) for n in args.sizes}
    existing = [str(path) for path in outputs.values() if path.exists()]
    if existing:
        sys.exit(f"Choose another --gens-dir; these files exist: {existing}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_trained(args.models_dir, args.version, device)
    # Decodes with the data module of the build the model trained on.
    data_dir = Path(model.config["data_dir"])
    ds = data_module(data_dir)
    if ChannelLayout.from_data_module(ds) != model.layout:
        sys.exit(f"The model's channel layout is not that of {data_dir}")
    legacy = BrainteaserDataModule(DATA_SEED, 32, data_dir)
    legacy.setup("fit")
    first, lengths = real_prompts(pd.read_csv(data_dir / "train.csv"))
    checkpoint = args.models_dir / f"timediff_{args.version}.pt"
    config = args.models_dir / f"config_{args.version}.json"
    provenance = {
        **vars(args),
        "models_dir": str(args.models_dir.resolve()),
        "arm": ARM,
        # The noise draws depend on the device.
        "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "checkpoint_sha1": build_dataset.sha1(checkpoint),
        "config_sha1": build_dataset.sha1(config),
        "model_config": {
            k: v for k, v in model.config.items() if k not in ("min", "max", "layout")
        },
        "data_dir": str(data_dir.resolve()),
        "data_build_sha1": build_sha1(data_dir),
        "prompt_seed": PROMPT_SEED,
        "timediff_commit": TIMEDIFF_COMMIT,
        **git_state(HASHED_FILES),
    }

    for n, path in outputs.items():
        started = time.perf_counter()
        datasets, seeds, drift = [], [], []
        for j, idx in enumerate(prompt_draws(len(lengths), n, args.num_datasets)):
            seeds.append(noise_seeds(args.seed, n, j, -(-n // args.batch_size)))
            frame, data = generate_dataset(
                model, ds, first[idx], lengths[idx], seeds[-1], args.batch_size
            )
            # As conditioned_random: the frame must survive the legacy re-encoding.
            legacy.patient_dfs_to_tensors(
                legacy.encode_features(
                    frame.copy(),
                    reassign_seq_lengths_weights=True,
                    requires_median_delta_calc=False,
                )
            )
            datasets.append(frame)
            drift.append(model.layout.drift_report(data))
            print(f"size {n}: dataset {j + 1}/{args.num_datasets} done", flush=True)

        info = {
            **provenance,
            "noise_seeds": seeds,
            "drift": drift,
            "wall_time_s": time.perf_counter() - started,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(info, indent=2, default=str) + "\n"
        write_atomic(
            path.with_name(f"generation_{n}.json"), lambda f: f.write(text.encode())
        )
        write_atomic(path, lambda f: pickle.dump(datasets, f))


if __name__ == "__main__":
    main()
