"""Copy a saved grid run with its trajectories moved to other prompts: the no-control
reference of adherence.

The run is a grid run of ``run_adherence.py``, ``run_adherence_timediff.py`` or
``run_adherence_healthgym.py`` (`--run`). Row i of the copy's ``x_t`` is the
trajectory that the run generated for prompt ``order[i]``, where ``order`` is a
derangement of its prompts (a permutation that moves every one) drawn from `--seed`
(`derangement`). Scored by the unchanged ``run_adherence.py --runs``, which reads row
i against grid prompt i, each trajectory is then scored against another prompt's
request: the adherence of a model that generates as the run's model does but ignores
its prompts. With `--max-prompts`, only the run's first prompts are kept, permuted
among themselves, as a run of that many prompts.

Writes to `--out-dir`, which must not exist:
- ``trajectories.pt``: the run's, with ``x_t`` permuted, its other entries (our
  model's latents, the seed) as they are;
- ``config.json``: the keys ``run_adherence.py --runs`` reads (the run's
  ``models_dir``, ``version``, ``gamma`` and ``null``, the copy's ``max_prompts`` and
  ``prompts``), the run, the SHA-1 of its ``config.json`` and ``trajectories.pt``, the
  seed, the run's config as it is (``source_config``), the git commit and the SHA-1
  of the code.
In the copy's tables, ``latent`` is that of the prompt, not of the trajectory scored
against it.

Example (the no-control reference of the paper's Health Gym sanity run, on its
first 10,240 grid prompts)::

    python evaluation_notebooks/permute_adherence_run.py \\
        --run results/healthgym/adherence/sanity_s42_stage1 \\
        --max-prompts 10240 --seed 42 \\
        --out-dir results/healthgym/adherence/sanity_permuted_s42_stage1
    python evaluation_notebooks/run_adherence.py \\
        --runs results/healthgym/adherence/sanity_permuted_s42_stage1 \\
        --data-dir data/builds/backfill \\
        --tables-dir results/healthgym/adherence/sanity_permuted_tables_s42_stage1
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
for path in (SCRIPT_DIR.parent, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from run_adherence import HASHED_FILES as ADHERENCE_FILES  # noqa: E402

from ct_patientflow.patient_frames import build_dataset  # noqa: E402
from ct_patientflow.provenance import git_state, write_atomic  # noqa: E402

# Hashed into config.json.
HASHED_FILES = (*ADHERENCE_FILES, "evaluation_notebooks/permute_adherence_run.py")
# The keys of a run's config that ``run_adherence.py --runs`` reads, but the counts.
RUN_KEYS = ("models_dir", "version", "gamma", "null")


def derangement(n: int, seed: int) -> np.ndarray:
    """
    A permutation of ``range(n)`` that moves every element, uniformly among those:
    the first of numpy's ``default_rng(seed).permutation(n)`` draws that moves every
    element (about e draws).
    """
    if n < 2:
        raise ValueError("a derangement needs at least 2 elements")
    rng = np.random.default_rng(seed)
    while True:
        order = rng.permutation(n)
        if (order != np.arange(n)).all():
            return order


def permute_run(
    run_dir: Path, out_dir: Path, seed: int, max_prompts: Optional[int] = None
) -> dict:
    """
    Writes the copy of the grid run in `run_dir` to the new folder `out_dir`: its
    first `max_prompts` prompts (all if None), the trajectories permuted by
    ``derangement(prompts, seed)``. Returns the copy's config.
    """
    provenance = git_state(HASHED_FILES)
    source = json.loads((run_dir / "config.json").read_text())
    trajectories = run_dir / "trajectories.pt"
    saved = torch.load(trajectories, weights_only=True, mmap=True)
    x_t = saved["x_t"]
    if max_prompts is None:
        max_prompts = source["max_prompts"]
    elif not 2 <= max_prompts <= len(x_t):
        raise ValueError(f"max_prompts must be 2 to {len(x_t):,}, the run's prompts")
    else:
        x_t = x_t[:max_prompts]
    order = derangement(len(x_t), seed)
    copy = {**saved, "x_t": x_t[torch.from_numpy(order)]}
    out_dir.mkdir(parents=True)
    write_atomic(out_dir / "trajectories.pt", lambda f: torch.save(copy, f))
    config = {
        **{key: source[key] for key in RUN_KEYS},
        "max_prompts": max_prompts,
        "prompts": len(order),
        "source_run": str(run_dir.resolve()),
        "source_config_sha1": build_dataset.sha1(run_dir / "config.json"),
        "source_trajectories_sha1": build_dataset.sha1(trajectories),
        "permutation_seed": seed,
        "out_dir": str(out_dir),
        "source_config": source,
        **provenance,
    }
    text = json.dumps(config, indent=2, default=str) + "\n"
    write_atomic(out_dir / "config.json", lambda f: f.write(text.encode()))
    return config


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--run", type=Path, required=True, help="a saved grid run")
    parser.add_argument(
        "--seed", type=int, default=42, help="seeds the permutation (derangement)"
    )
    parser.add_argument(
        "--max-prompts",
        type=int,
        default=None,
        help="keep only the run's first prompts (all if not given)",
    )
    parser.add_argument(
        "--out-dir", type=Path, required=True, help="output folder, must not exist"
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    if args.out_dir.exists():
        sys.exit(f"{args.out_dir} exists; choose another --out-dir")
    config = permute_run(args.run, args.out_dir, args.seed, args.max_prompts)
    print(
        f"{config['prompts']:,} prompts of {args.run}, permuted (seed {args.seed})"
        f" -> {args.out_dir}"
    )


if __name__ == "__main__":
    main()
