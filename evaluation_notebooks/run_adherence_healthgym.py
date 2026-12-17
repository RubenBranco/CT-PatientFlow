"""Measure the adherence of the conditioned Health Gym baseline as run_adherence.py does.

Only the generation step differs from ``run_adherence.py``, whose prompts, frames,
tables and summaries are used unchanged, and from ``run_adherence_timediff.py``,
whose batches, seeds and outputs are used unchanged: each prompt is a condition of
the Health Gym model `--version` that the training script wrote to `--models-dir`
(``ct_patientflow.healthgym``), TimeDiff's condition channels, sampled directly by
its generator (Health Gym has no guidance), and the read-back temporal features
(class codes, the scaled ``medianDate`` last) are scored by `--detector`.

Patients are sampled `--batch-size` at a time, consecutive prompts together: batch
k of a run (or of a prompt set) draws its noise with the seed `batch_seed` (`--seed`,
k), the first word of numpy's ``SeedSequence([--seed, k])``, so runs of neighbouring
`--seed` share no batch seed. A run is reproduced by the same `--seed`,
`--batch-size` and `--max-prompts` on the same device.

Grid run (default): the grid's 805,250 trajectories (161,050 prompts, 5 each) in ``run_adherence.prompt_batches``
order, each a patient of 10 visits with the requested events at their steps, its
batches grouped across the grid's. For our model the grid's 5 latents are latent
pairs shared by all the prompts; Health Gym has no such latent, so here ``latent``
only numbers the 5 independent noise draws of each prompt. Writes to `--out-dir`,
in ``run_adherence.py``'s format:
- ``trajectories.pt``: ``x_t``, the read-back temporal features (prompts, 10
  visits, 13 features), and the seed;
- ``adherence_{detector}.pkl``: the per-prompt frame (``adherence_frame``);
- ``config.json``: the keys ``run_adherence.py --runs`` reads (``gamma`` and
  ``null`` null), the settings, the Health Gym commit, the SHA-1 of the generator's
  checkpoint, the model's data dir, the git commit and the SHA-1 of the code.
Then prints the adherence summaries. Its tables come from ``run_adherence.py
--runs``, whose support bins count our conditioned model's training examples, not
Health Gym's (full trajectories).

With `--prompts`, as ``run_adherence.py --prompts`` but without ``none_paired``
(there is no shared latent): the real train or test patients of the build the
models were trained on (their ``data_dir``) or the no-event prompt of 10 visits,
each prompt sampled `--latents` times, latent by latent, prompts in order (batch
seeds as above, the same for every set and model); every model of `--version`
samples them, and only tables are written, to `--tables-dir`.

Example (the paper's stage-1 model)::

    python evaluation_notebooks/run_adherence_healthgym.py \\
        --models-dir results/healthgym/models --version s42_stage1 \\
        --out-dir results/healthgym/adherence/grid_s42_stage1
    python evaluation_notebooks/run_adherence.py \\
        --runs results/healthgym/adherence/grid_s42_stage1 \\
        --data-dir data/builds/backfill \\
        --tables-dir results/healthgym/adherence/tables_s42_stage1
    python evaluation_notebooks/run_adherence_healthgym.py --prompts train test \\
        --models-dir results/healthgym/models \\
        --version s42_stage1 --latents 50 --seed 20261124 \\
        --tables-dir results/healthgym/adherence/real_prompts_s42_stage1
    python evaluation_notebooks/run_adherence_healthgym.py --prompts none \\
        --models-dir results/healthgym/models \\
        --version s42_stage1 --latents 10000 --seed 20261124 \\
        --tables-dir results/healthgym/adherence/no_event_s42_stage1
"""

import argparse
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Iterator, List, Optional

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

SCRIPT_DIR = Path(__file__).resolve().parent
for path in (SCRIPT_DIR.parent, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from run_adherence import HASHED_FILES as ADHERENCE_FILES  # noqa: E402
from run_adherence import (  # noqa: E402
    NO_EVENT_TABLES,
    NUM_STEPS,
    PROMPT_SETS,
    TABLES,
    adherence_frame,
    print_summaries,
    real_prompts,
    tables,
    write_tables,
)
from run_adherence_timediff import (  # noqa: E402
    BATCH_SIZE,
    batch_seed,
    device_name,
    grid_prompts,
)

from ct_patientflow.adherence import (  # noqa: E402
    DEFAULT_DETECTOR,
    DETECTORS,
    EVENTS,
    first_occurrences,
    prompt_frame,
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

# Hashed into config.json.
HASHED_FILES = (
    *ADHERENCE_FILES,
    "ct_patientflow/timediff.py",
    "evaluation_notebooks/run_adherence_timediff.py",
    "ct_patientflow/healthgym.py",
    "ct_patientflow/healthgym_v1.py",
    "evaluation_notebooks/run_adherence_healthgym.py",
)


def sample_x_t(
    trained: TrainedHealthGym,
    requested: np.ndarray,
    lengths: np.ndarray,
    args: argparse.Namespace,
) -> Iterator[torch.Tensor]:
    """
    Samples one patient per prompt (the requested steps `requested` as in
    `grid_prompts` and the `lengths`), in order, in batches of `args.batch_size`,
    batch k with the seed ``batch_seed(args.seed, k)``. Yields the read-back
    temporal features of each batch (patients, its longest length, features), on
    the CPU.
    """
    starts = range(0, len(requested), args.batch_size)
    for k, start in enumerate(tqdm(starts, unit="batch")):
        end = start + args.batch_size
        _, x_t, _ = sample_patients(
            trained.generator,
            trained.noise_width,
            trained.layout,
            requested[start:end],
            lengths[start:end],
            seed=batch_seed(args.seed, k),
        )
        yield x_t


def checkpoint_sha1(models_dir: Path, version: str) -> str:
    """The SHA-1 of the generator's checkpoint, the network that samples."""
    generator, _ = checkpoint_paths(models_dir, version)
    return build_dataset.sha1(generator)


def run_grid(args: argparse.Namespace) -> None:
    """The grid run of `args.version` into `args.out_dir`."""
    provenance = git_state(HASHED_FILES)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    version = args.version[0]
    trained = load_trained(args.models_dir, version, device)
    requested = grid_prompts(args.max_prompts)
    start = time.time()
    # Every prompt has the grid's 10 visits, the length each batch is read back to.
    lengths = np.full(len(requested), NUM_STEPS)
    x_t = torch.cat(list(sample_x_t(trained, requested, lengths, args)))
    elapsed = time.time() - start

    frame = adherence_frame(x_t, args.max_prompts, args.detector)
    saved = {"x_t": x_t, "seed": args.seed}
    write_atomic(args.out_dir / "trajectories.pt", lambda f: torch.save(saved, f))
    config = {
        "models_dir": str(args.models_dir.resolve()),
        "version": version,
        "checkpoint_sha1": checkpoint_sha1(args.models_dir, version),
        "healthgym_commit": HEALTHGYM_COMMIT,
        "data_dir": trained.config["data_dir"],
        # Direct conditional sampling: no guidance, no null condition.
        "gamma": None,
        "null": None,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "max_prompts": args.max_prompts,
        "detector": args.detector,
        "out_dir": str(args.out_dir),
        "prompts": len(frame),
        "device": device_name(device),
        "torch": torch.__version__,
        "elapsed_s": round(elapsed, 1),
        **provenance,
    }
    text = json.dumps(config, indent=2, default=str) + "\n"
    write_atomic(args.out_dir / "config.json", lambda f: f.write(text.encode()))
    name = f"adherence_{args.detector}.pkl"
    write_atomic(args.out_dir / name, lambda f: pickle.dump(frame, f))

    print(f"{len(frame):,} prompts in {elapsed / 60:.1f} min -> {args.out_dir}")
    print_summaries(frame)


def run_prompt_sets(args: argparse.Namespace) -> None:
    """The tables of the prompt sets `args.prompts` (`--prompts`)."""
    provenance = git_state(HASHED_FILES)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = {v: load_trained(args.models_dir, v, device) for v in args.version}
    data_dirs = {trained.config["data_dir"] for trained in models.values()}
    if len(data_dirs) > 1:
        sys.exit("the models were trained on different builds")
    data_dir = Path(data_dirs.pop())
    real_sets = [s for s in args.prompts if s != "none"]
    sets = {}  # name: (requested steps, lengths)
    for split in real_sets:
        sets[split] = real_prompts(pd.read_csv(data_dir / f"{split}.csv"))
    if "none" in args.prompts:
        sets["none"] = (np.full((1, len(EVENTS)), np.nan), np.array([NUM_STEPS]))

    frames = {}
    start = time.time()
    for version, trained in models.items():
        for name, (requested, lengths) in sets.items():
            # Latent by latent, prompts in order.
            latent = np.repeat(np.arange(args.latents), len(requested))
            prompt = np.tile(np.arange(len(requested)), args.latents)
            batches = sample_x_t(trained, requested[prompt], lengths[prompt], args)
            # The detector reads every feature but the last.
            first = [
                first_occurrences(x_t[:, :, :-1], args.detector) for x_t in batches
            ]
            frames.setdefault(name, {})[version] = prompt_frame(
                requested[prompt],
                torch.cat(first).numpy(),
                latent,
                prompt if name in real_sets else None,
            )
            print(f"{version} {name}: done ({time.time() - start:.0f} s)", flush=True)
    elapsed = time.time() - start

    named = [
        tables(
            runs,
            name,
            NO_EVENT_TABLES if name == "none" else TABLES,
            size=len(sets[name][1]) if name in real_sets else None,
        )
        for name, runs in frames.items()
    ]
    config = {
        "mode": "prompts",
        "prompt_sets": list(frames),
        "versions": args.version,
        "models_dir": str(args.models_dir.resolve()),
        "checkpoint_sha1": {v: checkpoint_sha1(args.models_dir, v) for v in models},
        "healthgym_commit": HEALTHGYM_COMMIT,
        "gamma": None,
        "null": None,
        "detector": args.detector,
        "seed": args.seed,
        "latents": args.latents,
        "batch_size": args.batch_size,
        "data_dir": str(data_dir),
        "data_build_sha1": build_sha1(data_dir),
        "device": device_name(device),
        "torch": torch.__version__,
        "elapsed_s": round(elapsed, 1),
        **provenance,
    }
    write_tables(args.tables_dir, named, config)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--models-dir", type=Path, required=True, help="the training script's output"
    )
    parser.add_argument(
        "--version",
        nargs="+",
        required=True,
        help="the model (config_<version>.json and its checkpoints); several only"
        " with --prompts",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="seeds the noise of each batch (batch_seed)",
    )
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument(
        "--max-prompts",
        type=int,
        default=None,
        help="keep only the first prompts of the grid (smoke runs)",
    )
    parser.add_argument(
        "--detector",
        choices=DETECTORS,
        default=DEFAULT_DETECTOR,
        help="event thresholds: those of the event definition, or the paper's",
    )
    parser.add_argument(
        "--prompts",
        nargs="+",
        choices=PROMPT_SETS,
        help="sample these prompt sets instead of the grid; tables to --tables-dir",
    )
    parser.add_argument(
        "--latents", type=int, default=50, help="noise draws per prompt (--prompts)"
    )
    parser.add_argument("--out-dir", type=Path, help="output folder of a grid run")
    parser.add_argument("--tables-dir", type=Path, help="output folder of tables")
    args = parser.parse_args(argv)
    if args.prompts is not None and (args.tables_dir is None or args.out_dir):
        parser.error("--prompts writes to --tables-dir only")
    if args.prompts is None and (args.out_dir is None or args.tables_dir):
        parser.error("a grid run writes to --out-dir only")
    if args.prompts is None and len(args.version) > 1:
        parser.error("several --version only with --prompts")
    return args


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    if args.prompts is not None:
        if (args.tables_dir / "config.json").exists():
            sys.exit(f"{args.tables_dir} holds tables; choose another --tables-dir")
        run_prompt_sets(args)
        print(f"tables -> {args.tables_dir}")
        return
    if (args.out_dir / "config.json").exists():
        sys.exit(f"{args.out_dir} holds a run; choose another --out-dir")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    run_grid(args)


if __name__ == "__main__":
    main()
