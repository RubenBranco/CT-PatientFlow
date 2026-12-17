"""
Tests for evaluation_notebooks/generate_datasets_timediff.py (checks V5 and V9 of
docs/timediff_baseline.md).

The real-data tests read the restricted data and the paper's generated files in place
and assert aggregates only: whether prompts or lengths are equal, or a count of
datasets that differ. V9 samples an untrained model on the GPU and writes its
datasets under pytest's temporary directory.
"""

import dataclasses
import hashlib
import importlib.util
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from lightning.pytorch import seed_everything

from ct_patientflow import paths
from ct_patientflow import patient_frames as pf
from ct_patientflow.timediff import (
    FETCH_COMMAND,
    TIMEDIFF_COMMIT,
    ChannelLayout,
    build_diffusion,
    data_module,
    load_trained,
    timediff_dir,
    training_dataset,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "evaluation_notebooks" / "generate_datasets_timediff.py"
_spec = importlib.util.spec_from_file_location("generate_datasets_timediff", SCRIPT)
gt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gt)
import run_prognosis as rp  # noqa: E402 (on sys.path through the script)

DATA_DIR = paths.BUILD_DIR
FINAL = paths.RESULTS_DIR
PAPER_GENS = FINAL / "gens" / "20_datasets"
PAPER_RUNS = FINAL / "runs" / "conditioned_random" / "task=1"
TIMEDIFF_FILES = str(PAPER_GENS / "timediff" / rp.GENS_FILES["timediff_conditioned"])
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
HIDDEN = 16

needs_data = pytest.mark.skipif(
    not DATA_DIR.is_dir(), reason="restricted data not found"
)
needs_paper_gens = pytest.mark.skipif(
    not PAPER_RUNS.is_dir(), reason="the paper's generated datasets and runs not found"
)
needs_clone = pytest.mark.skipif(
    not timediff_dir().is_dir(), reason=f"TimeDiff not fetched (`{FETCH_COMMAND}`)"
)
pytestmark = [
    # Raised by `encode_features`; its message holds data values.
    pytest.mark.filterwarnings(
        "ignore:Setting an item of incompatible dtype:FutureWarning"
    ),
    # Their `normalize_data` divides by zero on a constant categorical channel.
    pytest.mark.filterwarnings("ignore:invalid value encountered in divide"),
]


def generator_draws(population: list, size: int, num_datasets: int) -> list:
    """The draws of generate_datasets_conditioned_random.py in a call for one size:
    seed 42, then per dataset ``np.random.choice`` in chunks of 4,096."""
    seed_everything(42)
    return [
        [
            e
            for start in range(0, size, 4096)
            for e in np.random.choice(
                population, size=min(4096, size - start), replace=True
            )
        ]
        for _ in range(num_datasets)
    ]


def generator_events(frame: pd.DataFrame) -> list:
    """``get_event_idxs_and_times_from_real_data`` of
    generate_datasets_conditioned_random.py: per patient whose items are not all
    missing, in REF order, (event 1-5, first visit) and the number of visits."""
    rules = {
        1: [("P12", 3)],
        2: [("P1", 1)],
        3: [("P3", 2)],
        4: [("P5", 1), ("P6", 1)],
        5: [("P8", 1)],
    }
    events = []
    for _, pdf in frame.groupby(by="REF"):
        if (pdf[[f"P{j}" for j in range(1, 13)]] == -1.0).all().all():
            continue
        pdf = pdf.reset_index(drop=True)
        p_events = []
        for k, rule in rules.items():
            mask = False
            for item, top in rule:
                mask = mask | ((pdf[item] >= 0) & (pdf[item] <= top))
            if mask.any():
                p_events.append((k, int(mask.idxmax())))
        events.append({"events": p_events, "size": len(pdf)})
    return events


def frame_lengths(frame: pd.DataFrame) -> np.ndarray:
    """Visits per patient of a generated frame, in tensor (``REF``) order."""
    return frame.groupby("REF").size().to_numpy()


def file_lengths(path) -> list:
    with open(path, "rb") as f:
        return [frame_lengths(frame) for frame in pickle.load(f)]


def paper_file(n: int, j: int) -> str:
    """The generated file that the paper's conditioned_random run of size `n`,
    dataset `j` read."""
    run = sorted(PAPER_RUNS.glob(f"size={n}/ds={j}/seed=*/run.json"))[0]
    return json.loads(run.read_text())["gens_file"]


# V5: the prompts are those of conditioned_random.


def test_prompt_draws_are_those_of_conditioned_random():
    population = [{"index": i} for i in range(1000)]
    for size in (1000, 10000):  # one chunk; two and a part
        theirs = [[e["index"] for e in d] for d in generator_draws(population, size, 3)]
        ours = [d.tolist() for d in gt.prompt_draws(len(population), size, 3)]
        assert ours == theirs


@needs_data
def test_prompt_draws_give_conditioned_randoms_prompts_on_the_real_patients():
    frame = pd.read_csv(DATA_DIR / "train.csv")
    population = generator_events(frame)
    first, lengths = gt.real_prompts(frame)
    differ = 0
    for size in (1000, 10000):
        theirs = generator_draws(population, size, 2)
        ours = gt.prompt_draws(len(lengths), size, 2)
        for drawn, idx in zip(theirs, ours, strict=True):
            visits = np.full((size, 5), np.nan)
            for i, e in enumerate(drawn):
                for k, visit in e["events"]:
                    visits[i, k - 1] = visit
            sizes = np.array([e["size"] for e in drawn])
            differ += not (
                np.array_equal(visits, first[idx], equal_nan=True)
                and np.array_equal(sizes, lengths[idx])
            )
    assert [len(population) == len(lengths), differ] == [True, 0]


# At 10K, the runs of datasets 0-4 read a file of 5 datasets.
@needs_data
@needs_paper_gens
def test_prompt_draws_give_the_lengths_of_the_paper_runs_datasets():
    _, lengths = gt.real_prompts(pd.read_csv(DATA_DIR / "train.csv"))
    paper, differ = {}, 0
    for n in (1000, 10000):
        for j, idx in enumerate(gt.prompt_draws(len(lengths), n, 20)):
            path = paper_file(n, j)
            if path not in paper:
                paper[path] = file_lengths(path)
            differ += not np.array_equal(paper[path][j], lengths[idx])
    assert [len(paper), differ] == [3, 0]


@needs_paper_gens
def test_timediff_datasets_have_the_lengths_of_the_paper_runs_datasets():
    sizes = [n for n in rp.SIZES if Path(TIMEDIFF_FILES.format(n=n)).is_file()]
    if not sizes:
        pytest.skip("no TimeDiff datasets generated yet")
    differ = {}
    for n in sizes:
        timediff = file_lengths(TIMEDIFF_FILES.format(n=n))
        paper, differ[n] = {}, 0
        for j, ours in enumerate(timediff):
            path = paper_file(n, j)
            if path not in paper:
                paper[path] = file_lengths(path)
            differ[n] += not np.array_equal(ours, paper[path][j])
        print(f"size {n}: {differ[n]} of {len(timediff)} datasets differ")
    assert sum(differ.values()) == 0


def test_noise_seeds_differ_by_size_dataset_and_batch():
    seeds = [gt.noise_seeds(42, n, j, 2) for n in (1000, 10000) for j in (0, 1)]
    assert len(set(sum(seeds, []))) == 8
    assert gt.noise_seeds(1, 1000, 0, 2) != seeds[0]


# V9: the output contract.


def test_existing_files_are_refused(tmp_path):
    path = tmp_path / rp.GENS_FILES["timediff_conditioned"].format(n=1000)
    path.parent.mkdir(parents=True)
    path.touch()
    argv = ["--version", "none", "--models-dir", str(tmp_path), "--sizes", "1000"]
    with pytest.raises(SystemExit, match="exist"):
        gt.main(argv + ["--gens-dir", str(tmp_path)])


@needs_data
@needs_clone
def test_an_untrained_models_datasets_pass_the_checks_and_run_prognosis_reads_them(
    tmp_path,
):
    ds = data_module(DATA_DIR)
    layout = ChannelLayout.from_data_module(ds)
    dataset = training_dataset(ds, layout)
    torch.manual_seed(0)
    state = build_diffusion(layout, HIDDEN).state_dict()
    models = tmp_path / "models"
    models.mkdir()
    checkpoint = models / "timediff_untrained.pt"
    torch.save({"ema": {f"ema_model.{k}": v for k, v in state.items()}}, checkpoint)
    config = {
        "hidden": HIDDEN,
        "layout": dataclasses.asdict(layout),
        "min": dataset.min.flatten().tolist(),
        "max": dataset.max.flatten().tolist(),
        "data_dir": str(DATA_DIR),
        "timediff_commit": TIMEDIFF_COMMIT,
    }
    (models / "config_untrained.json").write_text(json.dumps(config))
    gens = tmp_path / "gens"
    gt.main(
        [
            *("--models-dir", str(models), "--version", "untrained"),
            *("--sizes", "1000", "--num-datasets", "2", "--batch-size", "400"),
            *("--gens-dir", str(gens)),
        ]
    )

    path = gens / rp.GENS_FILES["timediff_conditioned"].format(n=1000)
    with open(path, "rb") as f:
        datasets = pickle.load(f)
    info = json.loads(path.with_name("generation_1000.json").read_text())
    first, lengths = gt.real_prompts(pd.read_csv(DATA_DIR / "train.csv"))
    draws = gt.prompt_draws(len(lengths), 1000, 2)
    paired = all(
        np.array_equal(frame_lengths(frame), lengths[idx])
        for frame, idx in zip(datasets, draws, strict=True)
    )
    # The recorded noise seeds give the datasets again.
    model = load_trained(models, "untrained", DEVICE)
    again, _ = gt.generate_dataset(
        model, ds, first[draws[0]], lengths[draws[0]], info["noise_seeds"][0], 400
    )
    recorded = [
        info["noise_seeds"] == [gt.noise_seeds(42, 1000, j, 3) for j in (0, 1)],
        info["checkpoint_sha1"] == hashlib.sha1(checkpoint.read_bytes()).hexdigest(),
        info["data_dir"] == str(DATA_DIR.resolve()),
        info["timediff_commit"] == TIMEDIFF_COMMIT,
        [d["patients"] for d in info["drift"]] == [1000, 1000],
        {
            "evaluation_notebooks/generate_datasets_timediff.py",
            "preprocessing_notebooks/build_dataset.py",
        }
        <= set(info["code_sha1"]),
    ]
    assert [
        paired,
        again.equals(datasets[0]),
        recorded,
        set(datasets[0].columns) == pf.COLUMNS,  # what evaluate_fidelity reads
    ] == [True, True, [True] * 6, True]

    out = tmp_path / "out"
    rp.main(
        [
            *("--arm", "timediff_conditioned", "--tasks", "1", "--sizes", "1000"),
            *("--datasets", "0", "1", "--data-dir", str(DATA_DIR), "--counts-only"),
            *("--gens-dir", str(gens), "--out-dir", str(out)),
            *("--n-jobs", "1", "--exclude-static-features", "NIV", "PEG"),
            *("Tracheostomy", "--exclude-censored"),
        ]
    )
    counts = pd.read_csv(out / "timediff_conditioned" / "train_counts.csv")
    assert counts["dataset"].tolist() == [0, 1]
    assert counts["gens_file"].eq(str(path.resolve())).all()
    assert (counts["train_n"] > 0).all()
