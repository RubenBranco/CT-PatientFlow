"""Generate the datasets of the conditioned Health Gym baseline (arm
``healthgym_conditioned``).

As ``generate_datasets_timediff.py`` generates TimeDiff's, with Health Gym's sampler in
place of TimeDiff's. Prompts: that script's `prompt_draws` over
``run_adherence.real_prompts``, so dataset j of size n holds the same prompts as
``conditioned_random``'s and ``timediff_conditioned``'s dataset j (a paired
comparison).

Noise: the generator samples each prompt directly from its condition channels, without
guidance (``healthgym.sample_patients``), on batches of ``--batch-size`` prompts in
order, each batch seeded as that script seeds TimeDiff's (`noise_seeds`).

Each patient is generated at 31 visits and read back over its first ``length`` visits
(each categorical block by argmax, the statics by ``ChannelLayout.read_back``'s rules,
as TimeDiff's), decoded by the data module of the build the model trained on,
re-encoded by the legacy module as ``run_prognosis.py`` does (a check), and written as
the other generators write: a pickled list of ``--num-datasets`` frames per size,
``<gens-dir>/`` + `GENS_FILE`, with ``generation_{n}.json`` next to it: provenance, the
noise seeds, the per-dataset drift of the static features over the visits (as
TimeDiff's) and a collapse report. The report gives, per dataset and for the real
training patients, the share of duplicate patients, bit for bit and on the categorical
features alone, and the classes seen of each categorical feature (`collapse_report`);
per dataset, the categorical duplicate share of its first patients, as many as the
real training patients (a size-matched comparison), and its number of distinct prompts
(`distinct_prompts`): a generator that ignores its noise repeats a patient for every
repeated prompt, so its duplicate share is at least 1 - distinct prompts / patients.
Last, over 1,000 prompts, how often 10 draws of a prompt give the same patient, bit
for bit and on the categorical features (`noise_use`; a conditional GAN can learn to
ignore its noise, Isola et al. 2017).

Example (the paper's 10K datasets, from the stage-1 model)::

    python evaluation_notebooks/generate_datasets_healthgym.py --version s42_stage1 \\
        --models-dir results/healthgym/models --sizes 10000 \\
        --gens-dir results/gens/20_datasets/healthgym
"""

import argparse
import json
import pickle
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch import Tensor

SCRIPT_DIR = Path(__file__).resolve().parent
for path in (SCRIPT_DIR.parent, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from generate_datasets_timediff import HASHED_FILES as TD_HASHED_FILES  # noqa: E402
from generate_datasets_timediff import (  # noqa: E402
    PROMPT_SEED,
    noise_seeds,
    prompt_draws,
)
from run_adherence import real_prompts  # noqa: E402
from run_prognosis import N_DATASETS, SIZES  # noqa: E402

from ct_patientflow.data import (  # noqa: E402
    BrainteaserDataModule,
    BrainteaserDataModuleWithEvents,
)
from ct_patientflow.healthgym import (  # noqa: E402
    HEALTHGYM_COMMIT,
    TrainedHealthGym,
    checkpoint_paths,
    load_trained,
    sample_patients,
)
from ct_patientflow.patient_frames import build_dataset  # noqa: E402
from ct_patientflow.provenance import build_sha1, git_state, write_atomic  # noqa: E402
from ct_patientflow.timediff import DATA_SEED, ChannelLayout, data_module  # noqa: E402

# Hashed into each generation_{n}.json.
HASHED_FILES = (
    *TD_HASHED_FILES,
    "ct_patientflow/healthgym.py",
    "ct_patientflow/healthgym_v1.py",
    "evaluation_notebooks/generate_datasets_healthgym.py",
)
ARM = "healthgym_conditioned"
# Each size's datasets, relative to --gens-dir (the paper's: <paper gens>/healthgym).
GENS_FILE = "healthgym_conditioned/HEALTHGYM_NUM_EXAMPLES={n}.pkl"
# The noise-use check: conditioned_random's prompts of its first dataset of 1,000,
# each sampled NOISE_USE_DRAWS times.
NOISE_USE_PROMPTS = 1000
NOISE_USE_DRAWS = 10


def sample_dataset(
    model: TrainedHealthGym,
    first: np.ndarray,
    lengths: np.ndarray,
    seeds: List[int],
    batch_size: int,
) -> Tensor:
    """
    The patient tensors (prompts, channels, visits) of one patient per prompt
    (`first`, `lengths` as ``real_prompts`` gives them), generated at the layout's
    ``max_visits`` visits in batches of `batch_size`, batch b with noise seed
    `seeds[b]`.
    """
    return torch.cat(
        [
            sample_patients(
                model.generator,
                model.noise_width,
                model.layout,
                first[start : start + batch_size],
                lengths[start : start + batch_size],
                seed,
            )[2]
            for seed, start in zip(
                seeds, range(0, len(lengths), batch_size), strict=True
            )
        ]
    )


def generate_dataset(
    model: TrainedHealthGym,
    ds: BrainteaserDataModuleWithEvents,
    first: np.ndarray,
    lengths: np.ndarray,
    seeds: List[int],
    batch_size: int,
) -> Tuple[pd.DataFrame, Tensor]:
    """
    One patient per prompt, sampled as `sample_dataset` samples them, read back over
    its first `lengths` visits and decoded by `ds`. Returns the frame and the patient
    tensors.
    """
    data = sample_dataset(model, first, lengths, seeds, batch_size)
    lengths = torch.from_numpy(lengths)
    return ds.sample_to_df(*model.layout.read_back(data, lengths), lengths), data


def patient_rows(
    x_s: Tensor,
    x_t: Tensor,
    lengths: Tensor,
    layout: Optional[ChannelLayout] = None,
) -> np.ndarray:
    """
    One row per patient (static (patients, statics), temporal (patients, visits,
    temporals) and length tensors, as the data module or ``read_back`` gives them,
    zero past each length): its length, statics and temporal features; with `layout`,
    its categorical features alone (class codes). Two patients are the same patient if
    their rows are equal bit for bit.
    """
    if layout is not None:
        s = layout.n_static
        x_s = x_s[:, [i for i in layout.categorical if i < s]]
        x_t = x_t[..., [i - s for i in layout.categorical if i >= s]]
    rows = torch.cat([lengths.view(-1, 1).to(x_s), x_s, x_t.flatten(1)], dim=1)
    return np.ascontiguousarray(rows.numpy())


def duplicate_share(
    x_s: Tensor,
    x_t: Tensor,
    lengths: Tensor,
    layout: Optional[ChannelLayout] = None,
) -> float:
    """The share of patients (as `patient_rows` reads them, with `layout`) that repeat
    an earlier one: 1 - distinct patients / patients."""
    rows = patient_rows(x_s, x_t, lengths, layout)
    whole = rows.view(np.dtype((np.void, rows.dtype.itemsize * rows.shape[1])))
    return 1 - len(np.unique(whole)) / len(rows)


def classes_seen(
    x_s: Tensor, x_t: Tensor, lengths: Tensor, layout: ChannelLayout
) -> Dict[str, int]:
    """How many classes of each categorical feature of `layout` occur: over the
    patients for a static, over the visits before each length for a temporal."""
    within = torch.arange(x_t.size(1)) < lengths.view(-1, 1)
    s = layout.n_static
    return {
        layout.names[i]: (x_s[:, i] if i < s else x_t[..., i - s][within])
        .unique()
        .numel()
        for i in layout.categorical
    }


def collapse_report(
    x_s: Tensor,
    x_t: Tensor,
    lengths: Tensor,
    layout: ChannelLayout,
    matched: Optional[int] = None,
) -> Dict:
    """
    Of patients as `patient_rows` takes them: their number, `duplicate_share` bit for
    bit and on `layout`'s categorical features, and `classes_seen`. With `matched`,
    also the categorical duplicate share of the first `matched` patients (all if
    fewer), to compare with a set of `matched` patients.
    """
    report = {
        "patients": len(lengths),
        "duplicate_share": duplicate_share(x_s, x_t, lengths),
        "categorical_duplicate_share": duplicate_share(x_s, x_t, lengths, layout),
        "classes_seen": classes_seen(x_s, x_t, lengths, layout),
    }
    if matched is not None:
        m = min(matched, len(lengths))
        report["matched_patients"] = m
        report["matched_categorical_duplicate_share"] = duplicate_share(
            x_s[:m], x_t[:m], lengths[:m], layout
        )
    return report


def distinct_prompts(first: np.ndarray, lengths: np.ndarray) -> int:
    """How many distinct prompts (each event's first visit, NaN if never, and the
    length) `first`, `lengths` hold."""
    prompts = np.column_stack([np.nan_to_num(first, nan=-1.0), lengths])
    return len(np.unique(prompts, axis=0))


def noise_use(
    model: TrainedHealthGym,
    first: np.ndarray,
    lengths: np.ndarray,
    seed: int,
    batch_size: int,
) -> Dict:
    """
    Whether the generator uses its noise: each prompt (`first`, `lengths`) sampled
    `NOISE_USE_DRAWS` times, draw r as `sample_dataset` samples dataset r of size 0
    (`noise_seeds` with `seed`; no dataset has size 0, so no seed is a dataset's).
    Returns the share of prompts whose draws, read back, are all the same patient (as
    `patient_rows` reads them), bit for bit and on the categorical features alone, and
    the seeds.
    """
    seeds = [
        noise_seeds(seed, 0, r, -(-len(lengths) // batch_size))
        for r in range(NOISE_USE_DRAWS)
    ]
    lengths_t = torch.from_numpy(lengths)
    draws = [
        model.layout.read_back(
            sample_dataset(model, first, lengths, draw_seeds, batch_size), lengths_t
        )
        for draw_seeds in seeds
    ]

    def identical_share(layout: Optional[ChannelLayout]) -> float:
        rows = np.stack([patient_rows(*d, lengths_t, layout) for d in draws])
        rows = rows.view(np.uint32)
        return float((rows == rows[0]).all(axis=(0, 2)).mean())

    return {
        "prompts": len(lengths),
        "draws": NOISE_USE_DRAWS,
        "identical_share": identical_share(None),
        "categorical_identical_share": identical_share(model.layout),
        "noise_seeds": seeds,
    }


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--models-dir", type=Path, required=True, help="the training script's output"
    )
    parser.add_argument(
        "--version", required=True, help="the model (healthgym_<version>_G.pt)"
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
        help=f"each size goes to {GENS_FILE} under it (the paper's: <paper"
        " gens>/healthgym)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    # Raised by `encode_features`; its message holds data values.
    warnings.filterwarnings(
        "ignore", "Setting an item of incompatible dtype", FutureWarning
    )
    outputs = {n: args.gens_dir / GENS_FILE.format(n=n) for n in args.sizes}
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
    checkpoint, _ = checkpoint_paths(args.models_dir, args.version)
    config = args.models_dir / f"config_{args.version}.json"
    provenance = {
        **vars(args),
        "models_dir": str(args.models_dir.resolve()),
        "arm": ARM,
        # The generator runs there (the noise is drawn on the CPU).
        "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "checkpoint_sha1": build_dataset.sha1(checkpoint),  # the generator's
        "config_sha1": build_dataset.sha1(config),
        "model_config": {k: v for k, v in model.config.items() if k != "layout"},
        "data_dir": str(data_dir.resolve()),
        "data_build_sha1": build_sha1(data_dir),
        "prompt_seed": PROMPT_SEED,
        "healthgym_commit": HEALTHGYM_COMMIT,
        **git_state(HASHED_FILES),
    }
    # The collapse report's parts that every size shares.
    x_s, x_t, train_lengths, *_ = ds.train_dataset[:]
    real_train = collapse_report(x_s, x_t, train_lengths, model.layout)
    idx = prompt_draws(len(lengths), NOISE_USE_PROMPTS, 1)[0]
    noise = noise_use(model, first[idx], lengths[idx], args.seed, args.batch_size)

    for n, path in outputs.items():
        started = time.perf_counter()
        datasets, seeds, drift, collapse = [], [], [], []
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
            dataset_lengths = torch.from_numpy(lengths[idx])
            collapse.append(
                {
                    **collapse_report(
                        *model.layout.read_back(data, dataset_lengths),
                        dataset_lengths,
                        model.layout,
                        matched=real_train["patients"],
                    ),
                    "distinct_prompts": distinct_prompts(first[idx], lengths[idx]),
                }
            )
            print(f"size {n}: dataset {j + 1}/{args.num_datasets} done", flush=True)

        info = {
            **provenance,
            "noise_seeds": seeds,
            "drift": drift,
            "collapse": {
                "real_train": real_train,
                "datasets": collapse,
                "noise_use": noise,
            },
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
