"""Generate the event-prompt grid of the paper's RQ1 and measure adherence.

Each prompt requests a set of 1-5 distinct events (C1-C5) at steps 0-9 of a
10-step patient: every event set with every tuple of steps, 161,050 prompts,
each generated from the same 5 latent pairs drawn once from `--seed`
(805,250 trajectories). This is the grid and sampler of the submitted paper's adherence
results (``ConditioningTest`` in ``events_eval.ipynb`` of the submitted version,
commit c7d4e0a): prompts go latent by latent, then event set by event set (in
``itertools.combinations`` order), in batches of up to 1,024 step tuples of one
event set (in ``itertools.product`` order).

The defaults are the paper's model and setting: the conditioned model of
``$CT_PFLOW_RESULTS/models`` with ``--null token --gamma 4 --seed 42`` and the
event-definition detector. The submitted paper's setting is the submitted model with
``--null zeros --gamma 2 --seed 42 --detector paper``. The adaptive solver's steps
depend on the whole batch, so a run reproduces stored prompts only when their
batches are complete:
`--max-prompts` (for smoke runs) keeps the first prompts of the grid and should
end on a batch boundary.

Writes to `--out-dir`:
- ``adherence_{detector}.pkl``: the per-prompt frame scored by `--detector`, read
  by ``ct_patientflow.adherence.load_adherence``;
- ``trajectories.pt``: ``x_t``, the decoded temporal features of every prompt
  (frame rows, steps, features), plus the latents and the seed, so other
  detectors can be applied without generating again;
- ``config.json``: the settings (the detector among them), the null class, the
  git commit and the SHA-1 of the code.
Then prints the adherence summaries. (The paper's grid runs, made before the
detector was an option, hold the paper detector's frame in ``adherence.pkl``, and
their ``adherence_event_definition.pkl`` comes from ``--rescore``.)

With `--rescore`, nothing is generated: the run already in `--out-dir` is
scored again from its ``trajectories.pt`` with `--detector`, on the CPU, into
``adherence_{detector}.pkl`` and ``adherence_{detector}.json`` (the detector,
the git commit and the SHA-1 of the code).

With `--runs`, nothing is generated: the grid runs listed are scored with
`--detector` from their ``trajectories.pt``, and their adherence tables (each
run, and pooled when there are several) go to `--tables-dir`, with the support
of each request in the training examples that `--data-dir` gives the model
(``support.csv``; a bin's patient count of 1-4 is written as ``<5``).

With `--prompts`, the prompts are not the grid's, and only tables are written
to `--tables-dir` (no per-prompt file):
- ``train``, ``test``: the conditioned generators' prompts from the real train
  or test patients of `--data-dir` (the events' first visits, at the patient's
  length), each generated from `--latents` latent pairs drawn from `--seed`;
  their tables count patients and go through
  ``ct_patientflow.adherence.disclose``. As in the conditioned arms, the train
  prompts are all the train patients (1,370 in the final build), the
  single-visit ones (336) among them, although these gave the conditioned model
  no training example;
- ``none``: the no-event prompt of length 10 (no-event class at step 20), from
  `--latents` latent pairs drawn from `--seed`, and, with `--paired-run`, from
  the grid latents of that run, paired with its prompts (``none_paired``).
Every model of `--version` generates the prompts. As the conditioned generators
do, the temporal latents have one step more than the longest prompt of a batch
(11 for the fresh no-event prompts); the grid runs and ``none_paired`` have the
grid's 10.

Each table file has one row per prompt set (``prompt_set``), run (``run``, or
``pooled``) and group: ``by`` names the columns that define the group, others
being empty. Requested steps from 10 on are one group, ``>=10``.

Examples (the paper's grid run and its tables; its prompts from real patients and
the no-event prompt; the submitted model at the submitted paper's setting, its
workspace in ``$CT_PFLOW_SUBMITTED``)::

    python evaluation_notebooks/run_adherence.py \\
        --out-dir results/adherence/null_p0.1_s42_g4
    python evaluation_notebooks/run_adherence.py \\
        --runs results/adherence/null_p0.1_s{42,1,2}_g4 \\
        --data-dir data/builds/backfill --tables-dir results/adherence/detail/final_g4
    python evaluation_notebooks/run_adherence.py --prompts train test \\
        --version null_p0.1_s42 null_p0.1_s1 null_p0.1_s2 \\
        --latents 50 --seed 20261124 --data-dir data/builds/backfill \\
        --tables-dir results/adherence/real_prompts_g4
    python evaluation_notebooks/run_adherence.py --prompts none \\
        --version null_p0.1_s42 null_p0.1_s1 null_p0.1_s2 \\
        --latents 10000 --seed 20261124 \\
        --paired-run results/adherence/null_p0.1_s42_g4 \\
        --tables-dir results/adherence/no_event_g4
    python evaluation_notebooks/run_adherence.py \\
        --models-dir "$CT_PFLOW_SUBMITTED/train_notebooks" \\
        --version "2025-04-24 14:00:48" \\
        --vae "$CT_PFLOW_SUBMITTED/train_notebooks/vae_2025-04-24 13:20:19.pt" \\
        --null zeros --gamma 2 --detector paper \\
        --out-dir results/adherence/submitted_zeros_g2
"""

import argparse
import json
import pickle
import sys
import time
import warnings
from itertools import combinations, product
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ct_patientflow.adherence import (  # noqa: E402
    DEFAULT_DETECTOR,
    DETECTORS,
    EVENTS,
    STEP_CAP,
    by_support,
    disclose,
    first_occurrences,
    pair_support,
    prompt_frame,
    summarize,
    summarize_prompts,
    timing_histogram,
    unwanted_events,
)
from ct_patientflow.data import BrainteaserDataModuleWithEvents  # noqa: E402
from ct_patientflow.disclosure import small_count  # noqa: E402
from ct_patientflow.guidance import (  # noqa: E402
    NULL_MODES,
    PAPER_GAMMA,
    PAPER_MODELS_DIR,
    PAPER_NULL,
    PAPER_VAE,
    PAPER_VERSION,
    load_conditioned,
    solve,
)
from ct_patientflow.patient_frames import (  # noqa: E402
    SEED,
    build_dataset,
    drop_all_missing,
    event_visits,
)
from ct_patientflow.provenance import build_sha1, git_state, write_atomic  # noqa: E402

NUM_LATENTS = 5
NUM_STEPS = 10
BATCH_SIZE = 1024
# Condition classes of the data module: the events, then no event, then padding.
NO_EVENT_CLASS = len(EVENTS)
PADDING_CLASS = NO_EVENT_CLASS + 1
# Steps of the temporal latents of `--prompts`, past any patient's length.
LATENT_STEPS = 50
PROMPT_SETS = ("train", "test", "none")
# Hashed into config.json.
HASHED_FILES = (
    "ct_patientflow/adherence.py",
    "ct_patientflow/data.py",
    "ct_patientflow/disclosure.py",
    "ct_patientflow/guidance.py",
    "ct_patientflow/models/transformer.py",
    "ct_patientflow/models/vec_fields.py",
    "ct_patientflow/patient_frames.py",
    "evaluation_notebooks/run_adherence.py",
    "preprocessing_notebooks/build_dataset.py",
)
# Table files and the groupings each is written for.
TABLES = {
    "timing": (summarize, (None, "event", "latent", "n_requested", "step")),
    "timing_histogram": (
        timing_histogram,
        (None, "event", "latent", "n_requested", "step"),
    ),
    "prompts": (summarize_prompts, (None, "latent", "n_requested")),
    "unwanted": (
        unwanted_events,
        (
            None,
            "event",
            "n_requested",
            "latent",
            ("n_requested", "event"),
            ("latent", "event"),
        ),
    ),
}
# No-event prompts request nothing: unwanted events only, per latent when paired.
NO_EVENT_TABLES = {"unwanted": (unwanted_events, (None, "event"))}
PAIRED_TABLES = {
    "unwanted": (unwanted_events, (None, "event", "latent", ("latent", "event")))
}
KEYS = ("group", "event", "latent", "n_requested", "step", "support")


def prompt_grid() -> List[Tuple[Tuple[int, ...], List[Tuple[int, ...]]]]:
    """
    Every event set (classes 0-4) with all the tuples of requested steps, in the
    notebook's order. 161,050 prompts in total.
    """
    steps = range(NUM_STEPS)
    return [
        (events, list(product(steps, repeat=r)))
        for r in range(1, len(EVENTS) + 1)
        for events in combinations(range(len(EVENTS)), r)
    ]


def prompt_batches(
    max_prompts: Optional[int] = None,
) -> Iterator[Tuple[int, Tuple[int, ...], List[Tuple[int, ...]]]]:
    """
    Yields (latent, event set, step tuples) batches in the notebook's order,
    stopping after `max_prompts` prompts.
    """
    grid = prompt_grid()
    left = sys.maxsize if max_prompts is None else max_prompts
    for latent in range(NUM_LATENTS):
        for events, step_tuples in grid:
            for start in range(0, len(step_tuples), BATCH_SIZE):
                batch = step_tuples[start : start + BATCH_SIZE][:left]
                if not batch:
                    return
                left -= len(batch)
                yield latent, events, batch


def adherence_frame(
    x_t: torch.Tensor,
    max_prompts: Optional[int] = None,
    detector: str = DEFAULT_DETECTOR,
) -> pd.DataFrame:
    """
    Per-prompt frame (`prompt_frame`) of the grid's first `max_prompts` prompts
    (all if None), from their decoded temporal features `x_t` (prompts in grid
    order, steps, features) and `detector`.
    """
    latents, requested = [], []
    for latent, events, step_tuples in prompt_batches(max_prompts):
        batch_requested = np.full((len(step_tuples), len(EVENTS)), np.nan)
        batch_requested[:, list(events)] = step_tuples
        latents.append(np.full(len(step_tuples), latent))
        requested.append(batch_requested)
    # The detector reads every feature but the last.
    first = first_occurrences(x_t[:, :, :-1], detector).numpy()
    return prompt_frame(np.concatenate(requested), first, np.concatenate(latents))


def rescore(run_dir: Path, detector: str) -> pd.DataFrame:
    """
    Scores the finished run in `run_dir` again from its saved trajectories with
    `detector`, and writes ``adherence_{detector}.pkl`` and
    ``adherence_{detector}.json`` there. Returns the per-prompt frame.
    """
    config = json.loads((run_dir / "config.json").read_text())
    x_t = torch.load(run_dir / "trajectories.pt", weights_only=True)["x_t"]
    frame = adherence_frame(x_t, config["max_prompts"], detector)
    assert len(frame) == len(x_t) == config["prompts"], "trajectories do not match"
    record = {"detector": detector, **git_state(HASHED_FILES)}
    text = json.dumps(record, indent=2) + "\n"
    name = f"adherence_{detector}"
    write_atomic(run_dir / f"{name}.json", lambda f: f.write(text.encode()))
    write_atomic(run_dir / f"{name}.pkl", lambda f: pickle.dump(frame, f))
    return frame


def draw_latents(n: int, steps: int, models, seed: int, device):
    """`n` static and temporal latents (`steps` steps) drawn from `seed`, in the
    grid's order."""
    torch.manual_seed(seed)
    static = torch.randn(n, models.net_static.dim, device=device)
    temporal = torch.randn(n, steps, models.net_temporal.input_dim, device=device)
    return static, temporal


def real_prompts(frame: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """
    The conditioned generators' prompts from the real visit frame `frame` (rows
    of a patient in visit order), as ``generate_datasets_conditioned_random.py``
    builds them from train: for each patient whose items are not all missing,
    the visit at which each event first occurs (NaN if never) and the number of
    visits. Returns them as arrays (patients, 5) and (patients,), patients in
    ``REF`` order. Never write or print them.
    """
    frame = drop_all_missing(frame)
    visits = event_visits(frame).sort_index()
    lengths = frame.groupby("REF").size().reindex(visits.index)
    return visits.to_numpy(dtype=float), lengths.to_numpy()


def conditions(
    requested: np.ndarray, lengths: np.ndarray
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Condition tokens of prompts, as the conditioned generators make them: the
    requested events (`requested` as in `real_prompts`) in class order at their
    steps, then `PADDING_CLASS` at step 0; a prompt without events has
    `NO_EVENT_CLASS` at twice its length (`lengths`). Returns the classes and the
    steps, long tensors (prompts, tokens).
    """
    asked = ~np.isnan(requested)
    width = max(1, int(asked.sum(axis=1).max()))
    events = np.full((len(requested), width), PADDING_CLASS)
    steps = np.zeros((len(requested), width), dtype=int)
    for i, row in enumerate(asked):
        classes = np.flatnonzero(row)
        events[i, : len(classes)] = classes
        steps[i, : len(classes)] = requested[i, classes]
        if not len(classes):
            events[i, 0] = NO_EVENT_CLASS
            steps[i, 0] = 2 * lengths[i]
    return torch.from_numpy(events), torch.from_numpy(steps)


def generate_first(
    models,
    ae,
    requested: np.ndarray,
    lengths: np.ndarray,
    latents: Tuple[torch.Tensor, torch.Tensor],
    prompt: np.ndarray,
    latent: np.ndarray,
    args: argparse.Namespace,
) -> np.ndarray:
    """
    Generates one patient per (`prompt`, `latent`) pair, in order and in batches
    of `BATCH_SIZE`, and returns the first step of each event in each patient
    (`first_occurrences` by `args.detector`), shape (pairs, 5). As in the
    conditioned generators, a batch's temporal latents have one step more than
    its longest prompt, which is cut off before decoding.
    """
    static_latents, temporal_latents = latents
    device = static_latents.device
    first = []
    with torch.no_grad():
        for start in tqdm(range(0, len(prompt), BATCH_SIZE), unit="batch"):
            p = prompt[start : start + BATCH_SIZE]
            z = torch.as_tensor(latent[start : start + BATCH_SIZE], device=device)
            seq_sizes = torch.as_tensor(lengths[p])
            longest = int(seq_sizes.max())
            events, events_idx = conditions(requested[p], lengths[p])
            z_static, z_temporal = solve(
                models,
                static_latents[z],
                temporal_latents[z, : longest + 1],
                events.to(device),
                events_idx.to(device),
                seq_sizes.to(device),
                args.gamma,
                args.null,
            )
            # The VAE decodes on the CPU, and zeroes the steps past each length.
            _, x_t = ae.decode(
                z_static.cpu(),
                z_temporal[:, :longest].cpu(),
                transform_and_unify_output=True,
                adjust_to_seq_lengths=seq_sizes,
            )
            first.append(first_occurrences(x_t[:, :, :-1], args.detector))
    return torch.cat(first).numpy()


def training_pairs(data_dir: Path) -> pd.DataFrame:
    """`pair_support` of the conditioned model's training examples from the
    build in `data_dir`, as ``train_flow_matching.py`` makes them."""
    with warnings.catch_warnings():
        # Raised by `encode_features`; its message holds data values.
        warnings.filterwarnings(
            "ignore", "Setting an item of incompatible dtype", FutureWarning
        )
        module = BrainteaserDataModuleWithEvents(
            SEED, 32, data_dir, include_events=True, split_by_events=True
        )
        module.setup("fit")
    _, _, _, events, steps = module.train_dataset[:]
    assert len(module.train_refs) == len(events), "one patient per example"
    return pair_support(events.numpy(), steps.numpy(), module.train_refs)


def table_rows(
    func, frame: pd.DataFrame, by, size: Optional[int] = None
) -> pd.DataFrame:
    """
    `func(frame, by)` as published, its groups as columns and ``by`` naming
    them. Over prompts from `size` real patients (None: no real patient),
    through `disclose`: each row against its population, the patients of its
    group by all its columns but the last (`size` for the overall row), and the
    rows of such a group, or of the whole table, as a partition; a table by two
    columns is also a partition by the last.
    """
    table = func(frame, by)
    keys = [by] if isinstance(by, str) else list(by or ())
    if size is not None:
        coarser = keys[:-1]
        if not keys:
            population = size
        elif coarser:
            totals = func(frame, coarser)["patients"]
            groups = table.index.get_level_values(coarser[0])
            population = totals.reindex(groups).to_numpy()
        else:
            population = int(func(frame, None)["patients"].iloc[0])
        partitions = [coarser] + ([keys[1:]] if len(keys) == 2 else [])
        table = disclose(table, population=population, partitions=partitions)
    return table.reset_index().assign(by="+".join(keys) or "all")


def tables(
    frames: Dict[str, pd.DataFrame],
    prompt_set: str,
    specs: Dict,
    size: Optional[int] = None,
    pairs: Optional[pd.DataFrame] = None,
) -> Dict[str, pd.DataFrame]:
    """
    The tables of `specs` (as `TABLES`) of each run's frame in `frames`, and of
    them pooled when there are several (`table_rows`, over prompts from `size`
    real patients), plus ``support`` of the grid's requests from the training
    examples `pairs`, a bin's 1-4 patients written as a bound.
    """
    if len(frames) > 1:
        frames = {**frames, "pooled": pd.concat(frames.values(), ignore_index=True)}
    out = {name: [] for name in [*specs, *(["support"] if pairs is not None else [])]}
    for run, frame in frames.items():
        labels = dict(prompt_set=prompt_set, run=run)
        for name, (func, groupings) in specs.items():
            for by in groupings:
                out[name].append(table_rows(func, frame, by, size).assign(**labels))
        if pairs is not None:
            for by in (None, "n_requested"):
                table = by_support(frame, pairs, by)
                table["support_patients"] = table["support_patients"].map(small_count)
                label = "support" if by is None else f"{by}+support"
                out["support"].append(table.reset_index().assign(by=label, **labels))
    return {name: pd.concat(rows, ignore_index=True) for name, rows in out.items()}


def write_tables(
    tables_dir: Path, named: List[Dict[str, pd.DataFrame]], config: dict
) -> None:
    """Writes each table of `named` (concatenated over its items) as CSV, labels
    and groups first, and `config` as ``config.json``, to `tables_dir`."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    for name in sorted({name for item in named for name in item}):
        table = pd.concat([item[name] for item in named if name in item])
        keys = [k for k in KEYS if k in table]
        for key in ("latent", "n_requested", "step"):
            if key in table:
                table[key] = table[key].astype("Int64")
        if "step" in table:
            pooled = (table["step"] == STEP_CAP).fillna(False).to_numpy()
            table["step"] = table["step"].astype(object).mask(pooled, f">={STEP_CAP}")
        first = ["prompt_set", "run", "by", *keys]
        table = table[first + [c for c in table if c not in first]]
        write_atomic(
            tables_dir / f"{name}.csv",
            lambda f: f.write(table.to_csv(index=False).encode()),
        )
    text = json.dumps(config, indent=2, default=str) + "\n"
    write_atomic(tables_dir / "config.json", lambda f: f.write(text.encode()))


def run_tables(args: argparse.Namespace) -> None:
    """The tables of the grid runs `args.runs` (`--runs`)."""
    provenance = git_state(HASHED_FILES)
    frames, runs = {}, []
    for run_dir in args.runs:
        config = json.loads((run_dir / "config.json").read_text())
        trajectories = run_dir / "trajectories.pt"
        x_t = torch.load(trajectories, weights_only=True, mmap=True)["x_t"]
        frames[run_dir.name] = adherence_frame(
            x_t, config["max_prompts"], args.detector
        )
        assert len(frames[run_dir.name]) == config["prompts"], "trajectories mismatch"
        runs.append(
            {
                "dir": str(run_dir.resolve()),
                "config_sha1": build_dataset.sha1(run_dir / "config.json"),
                "trajectories_sha1": build_dataset.sha1(trajectories),
                **{k: config[k] for k in ("models_dir", "version", "gamma", "null")},
            }
        )
        print(f"{run_dir.name}: scored", flush=True)
    named = tables(frames, "grid", TABLES, pairs=training_pairs(args.data_dir))
    config = {
        "mode": "runs",
        "detector": args.detector,
        "runs": runs,
        "data_dir": str(args.data_dir.resolve()),
        "data_build_sha1": build_sha1(args.data_dir),
        **provenance,
    }
    write_tables(args.tables_dir, [named], config)


def run_prompt_sets(args: argparse.Namespace) -> None:
    """The tables of the prompt sets `args.prompts` (`--prompts`)."""
    provenance = git_state(HASHED_FILES)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    real_sets = [s for s in args.prompts if s != "none"]
    data_dir = args.data_dir if real_sets else None
    sets = {}  # name: (requested steps, lengths)
    for split in real_sets:
        sets[split] = real_prompts(pd.read_csv(data_dir / f"{split}.csv"))
    if "none" in args.prompts:
        sets["none"] = (np.full((1, len(EVENTS)), np.nan), np.array([NUM_STEPS]))
    paired = None
    if args.paired_run is not None:
        saved = torch.load(
            args.paired_run / "trajectories.pt", weights_only=True, mmap=True
        )
        paired = (saved["static_latents"], saved["temporal_latents"])

    ae = torch.load(args.vae, map_location="cpu", weights_only=False).eval()
    frames = {}
    start = time.time()
    for version in args.version:
        models = load_conditioned(args.models_dir, version, device, args.null)
        assert models.net_temporal.events_padding_cls == PADDING_CLASS
        fresh = draw_latents(args.latents, LATENT_STEPS, models, args.seed, device)
        jobs = {name: (sets[name], fresh) for name in sets}
        if paired is not None:
            jobs["none_paired"] = (sets["none"], tuple(t.to(device) for t in paired))
        for name, ((requested, lengths), latents) in jobs.items():
            n_latents = len(latents[0])
            # Latent by latent, prompts in order.
            latent = np.repeat(np.arange(n_latents), len(requested))
            prompt = np.tile(np.arange(len(requested)), n_latents)
            first = generate_first(
                models, ae, requested, lengths, latents, prompt, latent, args
            )
            frames.setdefault(name, {})[version] = prompt_frame(
                requested[prompt], first, latent, prompt if name in real_sets else None
            )
            print(f"{version} {name}: done ({time.time() - start:.0f} s)", flush=True)
        del models
        torch.cuda.empty_cache()
    elapsed = time.time() - start

    specs = {"none": NO_EVENT_TABLES, "none_paired": PAIRED_TABLES}
    named = [
        tables(
            runs,
            name,
            specs.get(name, TABLES),
            size=len(sets[name][1]) if name in real_sets else None,
        )
        for name, runs in frames.items()
    ]
    config = {
        "mode": "prompts",
        "prompt_sets": list(frames),
        "versions": args.version,
        "models_dir": str(args.models_dir.resolve()),
        "vae": str(args.vae.resolve()),
        "null": args.null,
        "gamma": args.gamma,
        "detector": args.detector,
        "seed": args.seed,
        "latents": args.latents,
        "latent_steps": LATENT_STEPS,
        "paired_run": None if paired is None else str(args.paired_run.resolve()),
        "paired_trajectories_sha1": (
            None
            if paired is None
            else build_dataset.sha1(args.paired_run / "trajectories.pt")
        ),
        "data_dir": None if data_dir is None else str(data_dir.resolve()),
        "data_build_sha1": None if data_dir is None else build_sha1(data_dir),
        "batch_size": BATCH_SIZE,
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "elapsed_s": round(elapsed, 1),
        **provenance,
    }
    write_tables(args.tables_dir, named, config)


def print_summaries(frame: pd.DataFrame) -> None:
    fmt = "{:.4f}".format
    for by in (None, "latent", "event", "n_requested"):
        print()
        print(summarize(frame, by).to_string(float_format=fmt))
    for by in (None, "latent", "n_requested"):
        print()
        print(summarize_prompts(frame, by).to_string(float_format=fmt))


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--models-dir", type=Path, default=PAPER_MODELS_DIR)
    parser.add_argument(
        "--version",
        nargs="+",
        default=[PAPER_VERSION],
        help="the model; several only with --prompts",
    )
    parser.add_argument("--vae", type=Path, default=PAPER_VAE)
    parser.add_argument("--null", choices=NULL_MODES, default=PAPER_NULL)
    parser.add_argument("--gamma", type=float, default=PAPER_GAMMA)
    parser.add_argument("--seed", type=int, default=42, help="seed of the latents")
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
        "--rescore",
        action="store_true",
        help="score the run in --out-dir again from its trajectories, no generation;"
        " --models-dir, --version, --vae, --gamma, --null and --seed are ignored",
    )
    parser.add_argument(
        "--runs",
        type=Path,
        nargs="+",
        help="grid runs to write the tables of to --tables-dir, no generation",
    )
    parser.add_argument(
        "--prompts",
        nargs="+",
        choices=PROMPT_SETS,
        help="generate these prompt sets instead of the grid; tables to --tables-dir",
    )
    parser.add_argument(
        "--latents", type=int, default=50, help="latent pairs per prompt (--prompts)"
    )
    parser.add_argument(
        "--paired-run",
        type=Path,
        default=None,
        help="grid run whose latents also generate the no-event prompt",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="the build the models trained on, whose real patients --runs and"
        " --prompts train/test read",
    )
    parser.add_argument("--out-dir", type=Path, help="output folder of a grid run")
    parser.add_argument("--tables-dir", type=Path, help="output folder of tables")
    args = parser.parse_args(argv)
    tabled = args.runs is not None or args.prompts is not None
    if args.runs is not None and args.prompts is not None:
        parser.error("--runs and --prompts are exclusive")
    if tabled and (args.tables_dir is None or args.out_dir is not None):
        parser.error("--runs and --prompts write to --tables-dir only")
    if not tabled and (args.out_dir is None or args.tables_dir is not None):
        parser.error("a grid run writes to --out-dir only")
    if args.prompts is None and len(args.version) > 1:
        parser.error("several --version only with --prompts")
    if args.paired_run is not None and "none" not in (args.prompts or ()):
        parser.error("--paired-run applies to --prompts none")
    reads_real = args.runs is not None or set(args.prompts or ()) - {"none"}
    if reads_real and args.data_dir is None:
        parser.error("--runs and --prompts train/test need --data-dir")
    return args


def main() -> None:
    args = parse_args()
    if args.rescore:
        frame = rescore(args.out_dir, args.detector)
        print(f"{len(frame):,} prompts, {args.detector} detector -> {args.out_dir}")
        print_summaries(frame)
        return
    if args.tables_dir is not None and (args.tables_dir / "config.json").exists():
        sys.exit(f"{args.tables_dir} holds tables; choose another --tables-dir")
    if args.runs is not None:
        run_tables(args)
        print(f"tables -> {args.tables_dir}")
        return
    if args.prompts is not None:
        run_prompt_sets(args)
        print(f"tables -> {args.tables_dir}")
        return
    if (args.out_dir / "config.json").exists():
        sys.exit(f"{args.out_dir} holds a run; choose another --out-dir")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    provenance = git_state(HASHED_FILES)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print(
            "WARNING: CUDA is unavailable. The latents are drawn on the CPU and will"
            " not match the paper's, which were drawn on the GPU.",
            file=sys.stderr,
            flush=True,
        )

    version = args.version[0]
    models = load_conditioned(args.models_dir, version, device, args.null)
    ae = torch.load(args.vae, map_location="cpu", weights_only=False).eval()
    static_latents, temporal_latents = draw_latents(
        NUM_LATENTS, NUM_STEPS, models, args.seed, device
    )

    total = NUM_LATENTS * sum(len(steps) for _, steps in prompt_grid())
    if args.max_prompts is not None:
        total = min(total, args.max_prompts)
    trajectories = []
    start = time.time()
    with tqdm(total=total, unit="prompt") as progress, torch.no_grad():
        for latent, events, step_tuples in prompt_batches(args.max_prompts):
            n = len(step_tuples)
            events_idx = torch.tensor(step_tuples, dtype=torch.long, device=device)
            events_t = torch.tensor(events, device=device).expand(n, -1)
            seq_sizes = torch.full((n,), NUM_STEPS, device=device)
            z_static, z_temporal = solve(
                models,
                static_latents[latent].expand(n, -1),
                temporal_latents[latent].expand(n, -1, -1),
                events_t,
                events_idx,
                seq_sizes,
                args.gamma,
                args.null,
            )
            # The VAE decodes on the CPU.
            _, x_t = ae.decode(
                z_static.cpu(),
                z_temporal.cpu(),
                transform_and_unify_output=True,
                adjust_to_seq_lengths=seq_sizes.cpu(),
            )
            trajectories.append(x_t)
            progress.update(n)
    elapsed = time.time() - start

    x_t = torch.cat(trajectories)
    frame = adherence_frame(x_t, args.max_prompts, args.detector)
    saved = {
        "x_t": x_t,
        "static_latents": static_latents.cpu(),
        "temporal_latents": temporal_latents.cpu(),
        "seed": args.seed,
    }
    write_atomic(args.out_dir / "trajectories.pt", lambda f: torch.save(saved, f))
    config = {
        "models_dir": str(args.models_dir.resolve()),
        "version": version,
        # Resolved, so the final run's provenance check compares exact paths.
        "vae": str(args.vae.resolve()),
        "null": args.null,
        "gamma": args.gamma,
        "seed": args.seed,
        "max_prompts": args.max_prompts,
        "detector": args.detector,
        "out_dir": str(args.out_dir),
        "null_cls": models.null_cls,
        "prompts": len(frame),
        "batch_size": BATCH_SIZE,
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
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


if __name__ == "__main__":
    main()
