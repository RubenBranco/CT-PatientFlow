"""
Tests for evaluation_notebooks/generate_datasets_healthgym.py (checks V5, V9 and V14
of docs/healthgym_baseline.md).

Most run on invented patients, on the CPU. The real-data ones read the restricted data
and the paper's generated files in place, train a generator of small widths on the
data for a few updates, write its datasets under pytest's temporary directory and
assert aggregates only: whether prompts, seeds, lengths, datasets or reports are equal,
or a count of datasets that differ.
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
from torch import nn

from ct_patientflow import healthgym_v1 as hg
from ct_patientflow import paths
from ct_patientflow import patient_frames as pf
from ct_patientflow.healthgym import (
    HEALTHGYM_COMMIT,
    HYPERPARAMETERS,
    ConditionedHealthGym,
    TrainedHealthGym,
    checkpoint_paths,
    curriculum_loaders,
    data_types,
    load_trained,
    sample_patients,
    training_tensors,
)
from ct_patientflow.timediff import ChannelLayout, data_module

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "evaluation_notebooks" / "generate_datasets_healthgym.py"
_spec = importlib.util.spec_from_file_location("generate_datasets_healthgym", SCRIPT)
gh = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gh)
# On sys.path through the script: the module it imports.
import generate_datasets_timediff as gt  # noqa: E402
import run_prognosis as rp  # noqa: E402

DATA_DIR = paths.BUILD_DIR
FINAL = paths.RESULTS_DIR
PAPER_GENS = FINAL / "gens" / "20_datasets"
PAPER_RUNS = FINAL / "runs" / "conditioned_random" / "task=1"
HEALTHGYM_FILES = str(PAPER_GENS / "healthgym" / gh.GENS_FILE)
# Their hyperparameters at small widths, for the CPU.
SMALL = dict(HYPERPARAMETERS, Hyper006_ID=8, Hyper007_HD=16)

needs_data = pytest.mark.skipif(
    not DATA_DIR.is_dir(), reason="restricted data not found"
)
needs_paper_gens = pytest.mark.skipif(
    not PAPER_RUNS.is_dir(), reason="the paper's generated datasets and runs not found"
)
pytestmark = [
    # Raised by `encode_features`; its message holds data values.
    pytest.mark.filterwarnings(
        "ignore:Setting an item of incompatible dtype:FutureWarning"
    ),
    # Their `normalize_data` divides by zero on a constant categorical channel.
    pytest.mark.filterwarnings("ignore:invalid value encountered in divide"),
]

# Invented patients: 3 statics (continuous, 2 and 3 classes), 2 temporals (an item of
# 4 classes, the visit delay), up to 6 visits.
LAYOUT = ChannelLayout(
    names=("age", "sex", "site", "P1", "delay"),
    classes=(0, 2, 3, 4, 0),
    n_static=3,
    max_visits=6,
)


def invented_prompts(n: int, seed: int = 0):
    """Invented prompts: first event visits (n, 5), NaN if never, and lengths (n,)."""
    rng = np.random.RandomState(seed)
    lengths = rng.randint(1, LAYOUT.max_visits + 1, n)
    first = np.floor(rng.rand(n, 5) * lengths[:, None])
    first[rng.rand(n, 5) < 0.5] = np.nan
    return first, lengths


class NoiseGate(nn.Module):
    """Their generator `G`, whose noise is multiplied, per patient, by `gate` of its
    condition channels (patients, visits, 6), shaped (patients, 1, 1)."""

    def __init__(self, G: nn.Module, noise_width: int, gate):
        super().__init__()
        self.G, self.noise_width, self.gate = G, noise_width, gate

    def forward(self, x):
        noise, condition = x[..., : self.noise_width], x[..., self.noise_width :]
        return self.G(torch.cat([noise * self.gate(condition), condition], dim=-1))


def invented_model(gate=None) -> TrainedHealthGym:
    """An untrained generator of `LAYOUT` at small widths, its noise gated by `gate`
    (`NoiseGate`) if given."""
    noise = SMALL["Hyper006_ID"]
    torch.manual_seed(0)
    G = hg.Generator(noise + 6, SMALL["Hyper007_HD"], data_types(LAYOUT))
    if gate is not None:
        G = NoiseGate(G, noise, gate)
    return TrainedHealthGym(G.eval(), noise, LAYOUT, {})


class CodesUnlessAsked(nn.Module):
    """A generator of `LAYOUT`'s design matrices (2 continuous columns, then blocks of
    2, 3 and 4 classes) from 16 noise channels and the condition: the continuous
    columns are noise; the blocks are noise for the patients that ask for event 1,
    zero (class 0) for the others."""

    def __init__(self):
        super().__init__()
        self.unused = nn.Parameter(torch.zeros(1))  # `generate` reads its device

    def forward(self, x):
        noise, condition = x[..., :16], x[..., 16:]
        asked = condition[..., :1].amax(dim=1, keepdim=True)
        return torch.cat([noise[..., :2], noise[..., 2:11] * asked], dim=-1)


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


def test_the_outputs_and_hashed_files_are_the_planned_ones():
    # A literal, not imported from run_prognosis.py (an edit would change the script's
    # SHA-1 between sizes), so pinned here to the file that run_prognosis.py reads.
    assert gh.GENS_FILE == rp.GENS_FILES[gh.ARM]
    assert gh.GENS_FILE == "healthgym_conditioned/HEALTHGYM_NUM_EXAMPLES={n}.pkl"
    assert gh.HASHED_FILES == (
        *gt.HASHED_FILES,
        "ct_patientflow/healthgym.py",
        "ct_patientflow/healthgym_v1.py",
        "evaluation_notebooks/generate_datasets_healthgym.py",
    )
    assert all((REPO_ROOT / name).is_file() for name in gh.HASHED_FILES)


# V5a: the prompts are those of conditioned_random and timediff_conditioned.


def test_the_prompts_and_noise_seeds_are_timediffs_own():
    # Imported, not copied: test_generate_timediff.py checks them against
    # conditioned_random's draws.
    assert gh.prompt_draws is gt.prompt_draws
    assert gh.noise_seeds is gt.noise_seeds
    assert gh.real_prompts is gt.real_prompts
    assert gh.PROMPT_SEED == gt.PROMPT_SEED


def test_sampling_takes_the_prompts_in_order_a_seed_per_batch():
    model = invented_model()
    first, lengths = invented_prompts(8)
    seeds = [11, 12, 13]
    torch.manual_seed(5)
    np.random.seed(5)
    states = torch.get_rng_state(), np.random.get_state()[1].copy()
    data = gh.sample_dataset(model, first, lengths, seeds, 3)
    # The caller's random state is left as it was.
    assert torch.equal(states[0], torch.get_rng_state())
    assert np.array_equal(states[1], np.random.get_state()[1])
    batches = [
        sample_patients(
            model.generator, 8, LAYOUT, first[start:end], lengths[start:end], seed
        )[2]
        for start, end, seed in ((0, 3, 11), (3, 6, 12), (6, 8, 13))
    ]
    assert data.shape == (8, 5, LAYOUT.max_visits)
    assert torch.equal(data, torch.cat(batches))
    for wrong in (seeds[:2], seeds + [14]):
        with pytest.raises(ValueError):
            gh.sample_dataset(model, first, lengths, wrong, 3)


@needs_paper_gens
def test_healthgym_datasets_have_the_lengths_of_the_paper_runs_datasets():
    sizes = [n for n in rp.SIZES if Path(HEALTHGYM_FILES.format(n=n)).is_file()]
    if not sizes:
        pytest.skip("no Health Gym datasets generated yet")
    differ = {}
    for n in sizes:
        healthgym = file_lengths(HEALTHGYM_FILES.format(n=n))
        paper, differ[n] = {}, 0
        for j, ours in enumerate(healthgym):
            path = paper_file(n, j)
            if path not in paper:
                paper[path] = file_lengths(path)
            differ[n] += not np.array_equal(ours, paper[path][j])
        print(f"size {n}: {differ[n]} of {len(healthgym)} datasets differ")
    assert sum(differ.values()) == 0


# V14: the collapse report.


def test_duplicates_are_patients_that_repeat_an_earlier_one_bit_for_bit():
    x_s = torch.tensor([[0.5, 1.0, 2.0]]).repeat(6, 1)
    x_t = torch.zeros(6, 4, 2)
    x_t[:, :2] = torch.tensor([[1.0, 0.25], [3.0, 0.5]])
    # Visit 2 of the first is zero; the third is the first one visit shorter; the
    # fifth is one bit off the first.
    lengths = torch.tensor([3, 3, 2, 2, 3, 3])
    x_t[4:, 0, 1] = float(np.nextafter(np.float32(0.25), np.float32(1.0)))
    # Repeats: the second of the first, the fourth of the third, the sixth of the
    # fifth.
    assert gh.duplicate_share(x_s, x_t, lengths) == 0.5
    assert gh.duplicate_share(x_s[:1], x_t[:1], lengths[:1]) == 0.0
    # On the categorical features (sex, site, P1) and the length, the fifth and
    # sixth repeat the first, even with another age: 2 distinct patients of 6.
    x_s[4:, 0] = 0.75
    assert gh.duplicate_share(x_s, x_t, lengths, LAYOUT) == 1 - 2 / 6
    # Each categorical static counts: with another site for the fifth and another
    # sex for the sixth, 4 distinct patients of 6.
    x_s[4, 2] = 0.0
    x_s[5, 1] = 0.0
    assert gh.duplicate_share(x_s, x_t, lengths, LAYOUT) == 1 - 4 / 6
    # The first 2 patients repeat; the last 2 do not.
    report = gh.collapse_report(x_s, x_t, lengths, LAYOUT, matched=2)
    assert [
        report["duplicate_share"],
        report["categorical_duplicate_share"],
        report["matched_patients"],
        report["matched_categorical_duplicate_share"],
    ] == [1 - 4 / 6, 1 - 4 / 6, 2, 0.5]
    assert (
        gh.collapse_report(x_s, x_t, lengths, LAYOUT, matched=10)["matched_patients"]
        == 6
    )


def test_classes_seen_count_statics_over_patients_and_items_within_the_lengths():
    x_s = torch.tensor([[0.1, 1, 0], [0.2, 1, 2], [0.3, 1, 2]])
    # P1: classes 1 and 3 within the lengths; class 0 only past them.
    x_t = torch.zeros(3, 6, 2)
    x_t[0, :2, 0] = torch.tensor([1.0, 3.0])
    x_t[1, :1, 0] = 3.0
    x_t[2, :3, 0] = torch.tensor([1.0, 1.0, 3.0])
    lengths = torch.tensor([2, 1, 3])
    seen = {"sex": 1, "site": 2, "P1": 2}
    assert gh.classes_seen(x_s, x_t, lengths, LAYOUT) == seen
    assert gh.collapse_report(x_s, x_t, lengths, LAYOUT) == {
        "patients": 3,
        "duplicate_share": 0.0,
        "categorical_duplicate_share": 0.0,
        "classes_seen": seen,
    }


def test_distinct_prompts_count_first_visits_never_as_one_and_lengths():
    first = np.full((7, 5), np.nan)
    first[[0, 1, 2, 3], 1] = 0.0
    first[4, 2] = 1.0
    first[6, 0] = 0.0  # the sixth asks for no event; the seventh, event 1 at visit 0
    lengths = np.array([3, 3, 4, 3, 3, 3, 3])
    # The second and fourth repeat the first; the third is the first a visit longer.
    assert gh.distinct_prompts(first, lengths) == 5
    assert gh.distinct_prompts(first[:3], lengths[:3]) == 2


def test_noise_use_is_the_share_of_prompts_whose_draws_are_all_one_patient():
    first, lengths = invented_prompts(12)
    seeds = [gt.noise_seeds(3, 0, r, 3) for r in range(10)]

    def report(gate):
        return gh.noise_use(invented_model(gate), first, lengths, seed=3, batch_size=5)

    def deaf(condition):
        return torch.zeros(len(condition), 1, 1)

    def deaf_unless_event_1(condition):
        return condition[..., :1].amax(dim=1, keepdim=True)

    hearing = report(None)
    assert set(hearing) == {
        "prompts",
        "draws",
        "identical_share",
        "categorical_identical_share",
        "noise_seeds",
    }
    assert [hearing[k] for k in ("prompts", "draws", "noise_seeds")] == [12, 10, seeds]
    assert hearing["identical_share"] == 0.0
    deaf_report = report(deaf)
    assert [
        deaf_report["identical_share"],
        deaf_report["categorical_identical_share"],
    ] == [1.0, 1.0]
    unasked = np.isnan(first[:, 0])
    assert 0 < unasked.sum() < 12
    assert report(deaf_unless_event_1)["identical_share"] == unasked.mean()
    # Codes that ignore the noise unless event 1 is asked, continuous values that
    # never do.
    codes = gh.noise_use(
        TrainedHealthGym(CodesUnlessAsked(), 16, LAYOUT, {}),
        first,
        lengths,
        seed=3,
        batch_size=5,
    )
    assert [codes["identical_share"], codes["categorical_identical_share"]] == [
        0.0,
        unasked.mean(),
    ]


def test_noise_use_compares_every_draw():
    first, lengths = invented_prompts(12)
    calls = []

    def deaf_but_in_the_last_call(condition):
        calls.append(len(condition))
        return torch.full((len(condition), 1, 1), float(len(calls) == 30))

    model = invented_model(deaf_but_in_the_last_call)
    report = gh.noise_use(model, first, lengths, seed=3, batch_size=5)
    # 10 draws of 3 batches; the last batch of the last draw holds the last 2
    # prompts, the only ones whose draws differ.
    assert calls == [5, 5, 2] * 10
    assert report["identical_share"] == 10 / 12


# V9a: the output contract.


def test_existing_files_are_refused(tmp_path):
    path = tmp_path / gh.GENS_FILE.format(n=1000)
    path.parent.mkdir(parents=True)
    path.touch()
    argv = ["--version", "none", "--models-dir", str(tmp_path), "--sizes", "1000"]
    with pytest.raises(SystemExit, match="exist"):
        gh.main(argv + ["--gens-dir", str(tmp_path)])


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """A generator of small widths after 3 updates on the real training patients,
    saved as the training script saves it, with a config `load_trained` and the
    script read; and the data module."""
    ds = data_module(DATA_DIR)
    layout = ChannelLayout.from_data_module(ds)
    design, condition = training_tensors(ds, layout)
    torch.manual_seed(0)
    model = ConditionedHealthGym(
        Hyper002_Epochs=10**6,
        **SMALL,
        data_types=data_types(layout),
        correlation_real=hg.correlation(design),
        device="cpu",
    )
    loaders = curriculum_loaders(torch.cat([design, condition], dim=-1), lengths=(31,))
    model.train(loaders, max_generator_steps=3)
    models = tmp_path_factory.mktemp("models")
    for net, path in zip((model.G, model.D), checkpoint_paths(models, "tiny")):
        torch.save(net.state_dict(), path)
    config = {
        "layout": dataclasses.asdict(layout),
        "hyperparameters": SMALL,
        "data_dir": str(DATA_DIR),
    }
    (models / "config_tiny.json").write_text(json.dumps(config))
    return models, ds


def run_args(models: Path, gens: Path, num_datasets: int) -> list:
    return [
        *("--models-dir", str(models), "--version", "tiny", "--sizes", "1000"),
        *("--num-datasets", str(num_datasets), "--batch-size", "400"),
        *("--gens-dir", str(gens)),
    ]


@needs_data
def test_datasets_have_the_paired_prompts_reproduce_and_report_collapse(
    tiny, tmp_path, monkeypatch
):
    models, ds = tiny
    # What main passes to the sampler, the collapse report and the legacy module.
    calls, reported, re_encoded, to_tensors = [], [], [], []
    sample, report = gh.sample_dataset, gh.collapse_report

    def sample_spy(model, first, lengths, seeds, batch_size):
        calls.append((first.copy(), lengths.copy(), list(seeds)))
        return sample(model, first, lengths, seeds, batch_size)

    def report_spy(x_s, x_t, lengths, layout, matched=None):
        reported.append((x_s, x_t, lengths, matched))
        return report(x_s, x_t, lengths, layout, matched)

    class Legacy(gh.BrainteaserDataModule):
        # Calls after the first sampling are the generated frames' (the module's
        # own set-up comes before).
        def encode_features(self, df, **kwargs):
            frame = df.copy()
            dfs = super().encode_features(df, **kwargs)
            if calls:
                re_encoded.append((frame, kwargs, dfs))
            return dfs

        def patient_dfs_to_tensors(self, dfs):
            if any(dfs is encoded for *_, encoded in re_encoded):
                to_tensors.append(dfs)
            return super().patient_dfs_to_tensors(dfs)

    monkeypatch.setattr(gh, "sample_dataset", sample_spy)
    monkeypatch.setattr(gh, "collapse_report", report_spy)
    monkeypatch.setattr(gh, "BrainteaserDataModule", Legacy)
    # The script samples on the GPU when there is one; the checks below sample
    # again on the CPU, so the run is kept on the CPU too.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    gens = tmp_path / "gens"
    gh.main(run_args(models, gens, 2))
    monkeypatch.undo()

    path = gens / gh.GENS_FILE.format(n=1000)
    with open(path, "rb") as f:
        datasets = pickle.load(f)
    info = json.loads(path.with_name("generation_1000.json").read_text())
    first, lengths = gt.real_prompts(pd.read_csv(DATA_DIR / "train.csv"))
    draws = gt.prompt_draws(len(lengths), 1000, 2)
    noise_prompts = gt.prompt_draws(len(lengths), gh.NOISE_USE_PROMPTS, 1)[0]

    def asked(call, idx, seeds):
        f, n, s = call
        return [
            np.array_equal(f, first[idx], equal_nan=True),
            np.array_equal(n, lengths[idx]),
            s == seeds,
        ] == [True] * 3

    # V5a: the 10 draws of the noise-use check, then dataset j sampled from dataset
    # j's prompts (conditioned_random's and timediff_conditioned's), batch b of it
    # seeded as TimeDiff's.
    prompts = [
        len(calls) == 12,
        all(
            asked(calls[r], noise_prompts, gt.noise_seeds(42, 0, r, 3))
            for r in range(10)
        ),
        all(
            asked(calls[10 + j], idx, gt.noise_seeds(42, 1000, j, 3))
            for j, idx in enumerate(draws)
        ),
        all(
            np.array_equal(frame_lengths(frame), lengths[idx])
            for frame, idx in zip(datasets, draws, strict=True)
        ),
    ]

    # V9a: each dataset survives the legacy re-encoding, as run_prognosis.py reads it;
    # the recorded noise seeds give the datasets again.
    legacy = [
        len(re_encoded) == len(to_tensors) == 2,
        all(
            frame.equals(dataset)
            for (frame, *_), dataset in zip(re_encoded, datasets, strict=True)
        ),
        all(
            kwargs
            == {
                "reassign_seq_lengths_weights": True,
                "requires_median_delta_calc": False,
            }
            for _, kwargs, _ in re_encoded
        ),
    ]
    model = load_trained(models, "tiny", "cpu")
    again, data = gh.generate_dataset(
        model, ds, first[draws[0]], lengths[draws[0]], info["noise_seeds"][0], 400
    )
    G_path, _ = checkpoint_paths(models, "tiny")
    recorded = [
        info["noise_seeds"] == [gt.noise_seeds(42, 1000, j, 3) for j in (0, 1)],
        info["checkpoint_sha1"] == hashlib.sha1(G_path.read_bytes()).hexdigest(),
        info["data_dir"] == str(DATA_DIR.resolve()),
        info["healthgym_commit"] == HEALTHGYM_COMMIT,
        info["arm"] == "healthgym_conditioned",
        [d["patients"] for d in info["drift"]] == [1000, 1000],
        info["drift"][0] == model.layout.drift_report(data),
        set(info["code_sha1"]) == set(gh.HASHED_FILES),
    ]

    # V14: the collapse report, of the real training patients, of each dataset as
    # read back, and of the 1,000 prompts drawn 10 times.
    collapse = info["collapse"]
    n0 = torch.from_numpy(lengths[draws[0]])
    real = ds.train_dataset[:][:3]
    dataset_0 = (*model.layout.read_back(data, n0), n0)
    noise = gh.noise_use(model, first[noise_prompts], lengths[noise_prompts], 42, 400)
    reports = [
        len(reported) == 3,
        all(torch.equal(a, b) for a, b in zip(reported[0][:3], real, strict=True)),
        all(torch.equal(a, b) for a, b in zip(reported[1][:3], dataset_0, strict=True)),
        [r[3] for r in reported] == [None, len(real[2]), len(real[2])],
        collapse["real_train"] == gh.collapse_report(*real, model.layout),
        collapse["datasets"][0]
        == {
            **gh.collapse_report(*dataset_0, model.layout, matched=len(real[2])),
            "distinct_prompts": gh.distinct_prompts(first[draws[0]], lengths[draws[0]]),
        },
        [d["patients"] for d in collapse["datasets"]] == [1000, 1000],
        collapse["noise_use"] == noise,
        [noise["prompts"], noise["draws"]] == [1000, 10],
        len(collapse["real_train"]["classes_seen"]) == 37,
    ]
    assert [
        prompts,
        legacy,
        # Decoded from the read-back, as `ChannelLayout.read_back` gives it.
        again.equals(datasets[0]) and again.equals(ds.sample_to_df(*dataset_0)),
        recorded,
        reports,
        set(datasets[0].columns) == pf.COLUMNS,  # what evaluate_fidelity reads
    ] == [[True] * 4, [True] * 3, True, [True] * 8, [True] * 10, True]

    # V9b: run_prognosis.py reads the datasets, with the paper's switches.
    out = tmp_path / "out"
    rp.main(
        [
            *("--arm", "healthgym_conditioned", "--tasks", "1", "--sizes", "1000"),
            *("--datasets", "0", "1", "--data-dir", str(DATA_DIR), "--counts-only"),
            *("--gens-dir", str(gens), "--out-dir", str(out)),
            *("--n-jobs", "1", "--exclude-static-features", "NIV", "PEG"),
            *("Tracheostomy", "--exclude-censored"),
        ]
    )
    counts = pd.read_csv(out / "healthgym_conditioned" / "train_counts.csv")
    assert counts["dataset"].tolist() == [0, 1]
    assert counts["gens_file"].eq(str(path.resolve())).all()
    assert (counts["train_n"] > 0).all()


@needs_data
def test_a_frame_the_legacy_module_cannot_re_encode_stops_the_run(
    tiny, tmp_path, monkeypatch
):
    models, _ = tiny
    generate = gh.generate_dataset

    def without_an_item(*args):
        frame, data = generate(*args)
        return frame.drop(columns="P1"), data

    monkeypatch.setattr(gh, "generate_dataset", without_an_item)
    gens = tmp_path / "gens"
    with pytest.raises(KeyError, match="P1"):
        gh.main(run_args(models, gens, 1))
    assert not gens.exists()
