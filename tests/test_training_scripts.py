"""
Tests for train_notebooks/train_flow_matching.py and train_autoencoder.py. Training
itself is checked against the submitted version's notebooks on the GPU; these pin the
pieces around it. Also train_timediff.py (check V11 of docs/timediff_baseline.md) and
train_healthgym.py (check V11 of docs/healthgym_baseline.md, and V13's finite losses;
its gradient-penalty and critic-score thresholds are checked on the GPU runs).

The real-data tests read the restricted data and the submitted VAE (in the submitted
workspace, ``$CT_PFLOW_SUBMITTED``) in place and write nothing derived from them.
"""

import copy
import csv
import dataclasses
import hashlib
import importlib.util
import inspect
import itertools
import json
import math
import os
import sys
import timeit
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ct_patientflow import healthgym as hgm
from ct_patientflow import healthgym_v1 as hg
from ct_patientflow import paths
from ct_patientflow.data import BrainteaserDataModuleWithEvents
from ct_patientflow.models.ae import PatientEmbeddedAE
from ct_patientflow.provenance import build_sha1, git_state
from ct_patientflow.timediff import (
    ChannelLayout,
    TimeDiffDataset,
    build_diffusion,
    condition_channels,
    load_trained,
    timediff_dir,
)

TRAIN_DIR = Path(__file__).resolve().parents[1] / "train_notebooks"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, TRAIN_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tfm = _load("train_flow_matching")
tae = _load("train_autoencoder")
ttd = _load("train_timediff")
thg = _load("train_healthgym")

# Training patients of the submitted data with any ALSFRS-R item.
N_PATIENTS = 1370
# The submitted data and the submitted VAE.
SUBMITTED_DATA = paths.DATA_DIR
SUBMITTED = os.environ.get("CT_PFLOW_SUBMITTED")
SUBMITTED_VAE = SUBMITTED and Path(
    SUBMITTED, "train_notebooks", "vae_2025-04-24 13:20:19.pt"
)
has_submitted_vae = bool(SUBMITTED_VAE and SUBMITTED_VAE.is_file())

needs_data = pytest.mark.skipif(
    not ((SUBMITTED_DATA / "train_events.csv").is_file() and has_submitted_vae),
    reason="restricted data or submitted VAE ($CT_PFLOW_SUBMITTED) not found",
)
# Raised by `encode_features`; its message holds data values.
pytestmark = pytest.mark.filterwarnings(
    "ignore:Setting an item of incompatible dtype:FutureWarning"
)


def test_unconditioned_refuses_p_uncond(tmp_path, monkeypatch):
    argv = ["train_flow_matching.py", "--unconditioned", "--out-dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    assert tfm.parse_args().p_uncond == 0.0
    monkeypatch.setattr(sys, "argv", argv + ["--p-uncond", "0.1"])
    with pytest.raises(SystemExit):
        tfm.parse_args()


def test_defaults_are_the_papers(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train_flow_matching.py", "--out-dir", "m"])
    args = tfm.parse_args()
    assert (args.p_uncond, args.seed, args.epochs) == (0.1, 42, 3000)
    assert args.data_dir == paths.BUILD_DIR
    assert args.vae == paths.RESULTS_DIR / "models" / "vae_final.pt"
    monkeypatch.setattr(sys, "argv", ["train_autoencoder.py", "--out-dir", "m"])
    assert tae.parse_args().data_dir == paths.BUILD_DIR


@pytest.mark.skipif(
    not has_submitted_vae, reason="submitted VAE ($CT_PFLOW_SUBMITTED) not found"
)
def test_autoencoder_hyperparameters_are_the_submitted_ones():
    defaults = {
        name: p.default
        for name, p in inspect.signature(PatientEmbeddedAE).parameters.items()
        if p.default is not inspect.Parameter.empty
    }
    submitted = torch.load(SUBMITTED_VAE, map_location="cpu", weights_only=False)
    expected = {k: v for k, v in submitted.hparams.items() if k != "features"}
    assert dict(defaults, **tae.HYPERPARAMS) == expected


def test_examples_are_prefixes_by_default_and_full_for_the_unconditioned(
    tmp_path, monkeypatch
):
    argv = ["train_flow_matching.py", "--out-dir", str(tmp_path)]
    for flags, examples in (
        ([], "prefixes"),
        (["--examples", "full"], "full"),
        (["--unconditioned"], "full"),
        (["--unconditioned", "--examples", "full"], "full"),
    ):
        monkeypatch.setattr(sys, "argv", argv + flags)
        assert tfm.parse_args().examples == examples, flags
    monkeypatch.setattr(
        sys, "argv", argv + ["--unconditioned", "--examples", "prefixes"]
    )
    with pytest.raises(SystemExit):
        tfm.parse_args()


class _CPUTorch:
    """`torch` as `train` sees it, with the CPU for the CUDA device it asks for."""

    def __getattr__(self, name):
        return getattr(torch, name)

    @staticmethod
    def device(_):
        return torch.device("cpu")


class _TemporalField(torch.nn.Module):
    """Stands in for both temporal fields, whose attention runs on CUDA only."""

    def __init__(self, input_dim, **_):
        super().__init__()
        self.linear = torch.nn.Linear(input_dim, input_dim)

    def forward(self, t, x, *_, **__):
        return self.linear(x)


@pytest.mark.parametrize(
    "flags, prefixes",
    [
        (["--p-uncond", "0.1"], True),
        (["--p-uncond", "0.1", "--examples", "full"], False),
        (["--unconditioned"], False),
    ],
)
def test_examples_reach_the_data_module_and_the_config(
    tmp_path, monkeypatch, flags, prefixes
):
    # One epoch on the CPU on invented latents; each patient's first event token is
    # no event (class 5, padding 6) at twice its length, as the data module has it.
    calls = []

    def invented_tensors(data_dir, vae, events, prefixes):
        calls.append((events, prefixes))
        n, visits, dim = 8, 3, 16
        tensors = (torch.randn(n, dim), torch.randn(n, visits, dim))
        tensors += (torch.full((n,), visits),)
        if events:
            no_event = torch.full((n, 2), 6)
            no_event[:, 0] = 5
            positions = torch.zeros((n, 2), dtype=torch.long)
            positions[:, 0] = 2 * visits
            tensors += (no_event, positions)
        return SimpleNamespace(NO_EVENT_CLASS=5, PADDING_EVENT_CLASS=6), tensors

    monkeypatch.setattr(tfm, "training_tensors", invented_tensors)
    monkeypatch.setattr(tfm, "torch", _CPUTorch())
    monkeypatch.setattr(tfm, "TransformerVecField", _TemporalField)
    monkeypatch.setattr(tfm, "UnconditionedTransformerVecField", _TemporalField)
    argv = ["train_flow_matching.py", "--epochs", "1", "--name", "invented"]
    argv += ["--data-dir", str(tmp_path), "--vae", str(tmp_path / "vae.pt")]
    argv += ["--p-uncond", "0"]
    monkeypatch.setattr(sys, "argv", argv + ["--out-dir", str(tmp_path), *flags])
    args = tfm.parse_args()
    tfm.train(args)
    assert calls == [(not args.unconditioned, prefixes)]
    config = json.loads((tmp_path / "config_invented.json").read_text())
    if args.unconditioned:
        assert "examples" not in config
    else:
        assert config["examples"] == args.examples


def reference_training_tensors(data_dir, vae):
    """`training_tensors` as it was before `--examples`: prefixes with events."""
    ds = BrainteaserDataModuleWithEvents(
        tfm.DATA_SEED, 32, data_dir, include_events=True, split_by_events=True
    )
    ds.setup("fit")
    x_s, x_t, *rest = ds.train_dataset[:]

    ae = torch.load(vae, map_location="cpu", weights_only=False).eval()
    with torch.no_grad():
        (z_static, _, _), (z_temporal, _, _) = ae.encode(x_s, x_t)
    return ds, (z_static, z_temporal, *rest)


@pytest.fixture(scope="module")
def real_tensors():
    """`training_tensors` of the submitted data by (events, prefixes), built once
    each after seeding torch with 0."""
    built = {}

    def get(events, prefixes):
        if (events, prefixes) not in built:
            torch.manual_seed(0)
            built[events, prefixes] = tfm.training_tensors(
                SUBMITTED_DATA, SUBMITTED_VAE, events, prefixes
            )
        return built[events, prefixes]

    return get


@needs_data
def test_training_tensors_are_those_before_examples(real_tensors):
    # As `train` builds them for the conditioned fields by default: prefixes.
    _, tensors = real_tensors(True, True)
    torch.manual_seed(0)
    _, expected = reference_training_tensors(SUBMITTED_DATA, SUBMITTED_VAE)
    assert len(tensors) == len(expected) == 5
    # Compared first, so that a failure prints no data.
    equal = [torch.equal(t, e) for t, e in zip(tensors, expected)]
    assert equal == [True] * len(expected)


@needs_data
def test_training_tensors_full_trajectories_without_events(real_tensors):
    _, tensors = real_tensors(False, False)
    z_static, z_temporal, seq_sizes = tensors
    assert len(seq_sizes) == z_static.size(0) == z_temporal.size(0) == N_PATIENTS


@needs_data
def test_full_examples_are_the_unconditioned_ones_with_the_last_prefix_events(
    real_tensors,
):
    # Counts and flags only are asserted, so that a failure prints no data.
    ds_full, (_, _, lengths, events, positions) = real_tensors(True, False)
    ds_uncond, _ = real_tensors(False, False)
    same_patients = ds_full.train_refs == ds_uncond.train_refs
    same_inputs = [
        torch.equal(full, uncond)
        for full, uncond in zip(ds_full.train_dataset[:], ds_uncond.train_dataset[:])
    ]
    assert len(lengths) == N_PATIENTS and same_patients
    assert same_inputs == [True] * 3
    ds_prefix, (_, _, prefix_lengths, prefix_events, prefix_positions) = real_tensors(
        True, True
    )
    assert (ds_full.NO_EVENT_CLASS, ds_full.PADDING_EVENT_CLASS) == (
        ds_prefix.NO_EVENT_CLASS,
        ds_prefix.PADDING_EVENT_CLASS,
    )
    last_prefix = {ref: i for i, ref in enumerate(ds_prefix.train_refs)}
    multi_visit = {ref for ref, n in zip(ds_full.train_refs, lengths) if n > 1}
    # A patient with one visit gives no prefix.
    unmatched = len(set(last_prefix) ^ multi_visit)
    assert unmatched == 0
    mismatches = sum(
        not (
            torch.equal(prefix_lengths[last_prefix[ref]], lengths[i])
            and torch.equal(prefix_events[last_prefix[ref]], events[i])
            and torch.equal(prefix_positions[last_prefix[ref]], positions[i])
        )
        for i, ref in enumerate(ds_full.train_refs)
        if ref in multi_visit
    )
    assert mismatches == 0 and len(multi_visit) < N_PATIENTS


# train_timediff.py (check V11).

BACKFILL_DIR = paths.BUILD_DIR
needs_timediff = pytest.mark.skipif(
    not timediff_dir().is_dir(), reason="TimeDiff not fetched"
)
needs_backfill = pytest.mark.skipif(
    not BACKFILL_DIR.is_dir(), reason="restricted data not found"
)
# Invented patients: a continuous and a 2-class static, a 6-class item and a
# continuous temporal, up to 4 visits.
INVENTED_LAYOUT = ChannelLayout(
    names=("age", "sex", "P1", "delay"), classes=(0, 2, 6, 0), n_static=2, max_visits=4
)


def invented_training_data(n: int):
    """`train_timediff.training_data` of `n` invented patients without events."""
    g = torch.Generator().manual_seed(0)
    lengths = torch.randint(1, 5, (n,), generator=g)
    x_s = torch.stack(
        [torch.rand(n, generator=g), torch.randint(0, 2, (n,), generator=g).float()],
        dim=1,
    )
    x_t = torch.stack(
        [
            torch.randint(0, 6, (n, 4), generator=g).float(),
            torch.rand(n, 4, generator=g),
        ],
        dim=-1,
    )
    x_t[torch.arange(4) >= lengths.view(-1, 1)] = 0.0
    condition = condition_channels(torch.full((n, 5), torch.nan), lengths, 4)
    data = INVENTED_LAYOUT.encode(x_s, x_t, lengths)
    return INVENTED_LAYOUT, TimeDiffDataset(data, condition, INVENTED_LAYOUT)


@pytest.fixture
def cudnn_flags(monkeypatch):
    """cuDNN's flags, which `train_timediff.train` sets, as they were after the test."""
    for flag in ("deterministic", "benchmark"):
        monkeypatch.setattr(
            torch.backends.cudnn, flag, getattr(torch.backends.cudnn, flag)
        )


@pytest.mark.parametrize("kind", ["timediff", "config", "losses"])
def test_timediff_refuses_an_existing_output(tmp_path, monkeypatch, kind):
    argv = ["train_timediff.py", "--name", "taken", "--data-dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv + ["--out-dir", str(tmp_path)])
    assert ttd.parse_args().name == "taken"
    ttd.output_paths(tmp_path, "taken")[kind].touch()
    with pytest.raises(SystemExit):
        ttd.parse_args()


def test_timediff_loss_log_writes_the_trainers_step(tmp_path):
    trainer = SimpleNamespace(step=0)
    with open(tmp_path / "losses.csv", "w", newline="") as f:
        log = ttd.LossLog(f)
        log.trainer = trainer
        for step, loss in ((0, 1.5), (7, 0.25)):
            trainer.step = step
            log.log({"total_loss": loss})
        # Read while open: each row is flushed, so a running job's file is current.
        rows = (tmp_path / "losses.csv").read_text().splitlines()
    assert rows == ["step,total_loss", "0,1.5", "7,0.25"]


@needs_timediff
def test_timediff_trains_the_requested_steps_in_batches_of_32(
    tmp_path, monkeypatch, cudnn_flags
):
    # 70 invented patients: a step is 2 batches of 32, or of the 6 left at the end of
    # a pass, and the trainer stops at the requested step.
    layout, dataset = invented_training_data(70)
    monkeypatch.setattr(ttd, "training_data", lambda _: (layout, dataset))
    monkeypatch.setattr(ttd, "CHECKPOINT_EVERY", 2)
    batches, order = [], []

    def build(layout, hidden):
        model = build_diffusion(layout, hidden)
        model.register_forward_pre_hook(lambda _, args: batches.append(len(args[0])))
        model.register_forward_pre_hook(lambda *_: order.append("step"))
        return model

    monkeypatch.setattr(ttd, "build_diffusion", build)
    # The provenance is taken before training.
    monkeypatch.setattr(
        ttd, "git_state", lambda f: order.append("code") or git_state(f)
    )
    monkeypatch.setattr(
        ttd, "build_sha1", lambda d: order.append("data") or build_sha1(d)
    )
    # Their trainer logs the loss when more than 60 s have passed: here at every step.
    clock = itertools.count(step=61)
    monkeypatch.setattr(timeit, "default_timer", lambda: next(clock))
    argv = ["train_timediff.py", "--steps", "3", "--name", "invented"]
    argv += ["--data-dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv + ["--out-dir", str(tmp_path)])
    ttd.train(ttd.parse_args())
    assert batches == [32, 32, 6, 32, 32, 6]
    config = json.loads((tmp_path / "config_invented.json").read_text())
    assert (config["steps_done"], config["steps"]) == (3, 3)
    assert order.index("step") > max(order.index("code"), order.index("data"))
    assert (config["batch_size"], config["gradient_accumulate_every"]) == (32, 2)
    assert (config["lr"], config["adam_betas"]) == (8e-05, [0.9, 0.99])
    assert (config["ema_decay"], config["ema_update_every"]) == (0.995, 10)
    assert (config["mixed_precision"], config["cudnn_deterministic"]) == ("no", True)
    assert config["min"] == dataset.min.flatten().tolist()
    assert config["max"] == dataset.max.flatten().tolist()
    rows = (tmp_path / "losses_invented.csv").read_text().splitlines()
    assert rows[0] == "step,total_loss"
    assert [row.split(",")[0] for row in rows[1:]] == ["0", "1", "2"]


@needs_backfill
@needs_timediff
def test_timediff_smoke_writes_what_load_trained_reads(
    tmp_path, monkeypatch, cudnn_flags
):
    # Counts, keys and flags only are asserted, so that a failure prints no data.
    argv = ["train_timediff.py", "--steps", "5", "--name", "smoke"]
    argv += ["--data-dir", str(BACKFILL_DIR)]
    monkeypatch.setattr(sys, "argv", argv + ["--out-dir", str(tmp_path)])
    ttd.train(ttd.parse_args())
    checkpoint = torch.load(
        tmp_path / "timediff_smoke.pt", map_location="cpu", weights_only=True
    )
    assert set(checkpoint) == {"diff_step", "diff_model", "opt", "ema", "scaler"}
    assert checkpoint["diff_step"] == 5
    config = json.loads((tmp_path / "config_smoke.json").read_text())
    contract = {"hidden", "layout", "min", "max", "data_dir", "data_build_sha1"}
    contract |= {"timediff_commit", "timediff_core_sha256", "steps_done", "code_sha1"}
    assert contract <= set(config)
    assert (config["hidden"], config["steps_done"], config["patients"]) == (
        312,
        5,
        N_PATIENTS,
    )
    assert (len(config["min"]), len(config["max"])) == (41, 41)
    assert config["data_build_sha1"] is not None
    assert (tmp_path / "losses_smoke.csv").read_text().splitlines()[:1] == [
        "step,total_loss"
    ]
    loaded = load_trained(tmp_path, "smoke", device="cpu")
    layout = json.loads(json.dumps(dataclasses.asdict(loaded.layout)))
    same = layout == config["layout"]
    assert same and loaded.config["name"] == "smoke"
    with pytest.raises(SystemExit):  # a second run of the same name
        ttd.parse_args()


# train_healthgym.py (check V11, and V13's finite losses).

# Their `LoadPreTrain` calls `torch.load` without `weights_only`.
TORCH_LOAD_WARNING = "ignore:You are using `torch.load`:FutureWarning"
# Their hyperparameters at small widths and batches, for the CPU.
HG_SMALL = dict(
    hgm.HYPERPARAMETERS, Hyper001_BatchSize=16, Hyper006_ID=8, Hyper007_HD=16
)
HG_KINDS = ("G", "D", "config", "losses")


def invented_healthgym_data(n: int):
    """`train_healthgym.training_data` of `n` invented patients of `INVENTED_LAYOUT`
    (up to 4 visits) without events."""
    g = torch.Generator().manual_seed(0)
    lengths = torch.randint(1, 5, (n,), generator=g)
    x_s = torch.stack(
        [torch.rand(n, generator=g), torch.randint(0, 2, (n,), generator=g).float()],
        dim=1,
    )
    x_t = torch.stack(
        [
            torch.randint(0, 6, (n, 4), generator=g).float(),
            torch.rand(n, 4, generator=g),
        ],
        dim=-1,
    )
    x_t[torch.arange(4) >= lengths.view(-1, 1)] = 0.0
    design = hgm.to_design(INVENTED_LAYOUT.encode(x_s, x_t, lengths), INVENTED_LAYOUT)
    condition = condition_channels(torch.full((n, 5), torch.nan), lengths, 4)
    return INVENTED_LAYOUT, design, condition.transpose(1, 2)


@pytest.fixture
def seeded(monkeypatch, cudnn_flags):
    """The settings `train_healthgym.seed_all` changes, as they were after the test."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    flags = (torch.backends.cuda.matmul, torch.backends.cudnn)
    tf32 = [f.allow_tf32 for f in flags]
    yield
    for f, allow in zip(flags, tf32):
        f.allow_tf32 = allow


@pytest.fixture
def recorded(monkeypatch):
    """Patches `train_healthgym` to build models that record their weights when
    built, their updates in order, their real batches and torch's random state at
    their first update, and their `LoadPreTrain` to record its calls; gives the
    models, the calls and the order of the steps before training."""
    models, calls, order = [], [], []

    class Recording(hgm.ConditionedHealthGym):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.built = {
                net: copy.deepcopy(getattr(self, net).state_dict()) for net in "GD"
            }
            self.updates, self.batches = [], []
            models.append(self)
            order.append("build")

        def _critic_train_iteration(self, data_real):
            if not self.updates:
                self.random_state = torch.get_rng_state()
            self.updates.append(("D", data_real.size(1)))
            self.batches.append(data_real.clone())
            return super()._critic_train_iteration(data_real)

        def _generator_train_iteration(self, seq_len):
            self.updates.append(("G", seq_len))
            return super()._generator_train_iteration(seq_len)

    load = hg.LoadPreTrain

    def spy_load(content):
        calls.append(list(content))
        return load(content)

    monkeypatch.setattr(thg, "ConditionedHealthGym", Recording)
    monkeypatch.setattr(hg, "LoadPreTrain", spy_load)
    seed_all, git, sha1 = thg.seed_all, thg.git_state, thg.build_sha1
    monkeypatch.setattr(thg, "seed_all", lambda s: order.append("seed") or seed_all(s))
    monkeypatch.setattr(thg, "git_state", lambda f: order.append("code") or git(f))
    monkeypatch.setattr(thg, "build_sha1", lambda d: order.append("data") or sha1(d))
    return models, calls, order


def run_healthgym(monkeypatch, tmp_path, *flags, data_dir=None):
    """`train_healthgym.py` on the CPU, writing to `tmp_path`."""
    argv = ["train_healthgym.py", "--data-dir", str(data_dir or tmp_path)]
    argv += ["--device", "cpu", "--out-dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv + list(flags))
    thg.train(thg.parse_args())


def read_csv(path: Path):
    with open(path, newline="") as f:
        return list(csv.reader(f))


def same_state(a, b) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_healthgym_budget_is_two_stages_of_2200_epochs_of_30_updates(
    tmp_path, monkeypatch
):
    # 1,370 patients of 31 visits, as the build's, at their batch size and the ladder:
    # 5 batches per rung, 30 generator updates per epoch.
    loaders = hgm.curriculum_loaders(torch.zeros(N_PATIENTS, 31, 178))
    updates_per_epoch = sum(len(loader) for loader in loaders.values())
    argv = ["train_healthgym.py", "--data-dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv + ["--out-dir", str(tmp_path)])
    args = thg.parse_args()
    assert (args.generator_steps, args.device) == (132_000, "cuda")
    assert updates_per_epoch == 30
    assert args.generator_steps // 2 / updates_per_epoch == 2_200
    for flag, value in [("--generator-steps", n) for n in ("0", "7", "-2")] + [
        ("--progress-every", "0"),
        ("--report-every", "0"),
    ]:
        monkeypatch.setattr(sys, "argv", argv + [flag, value])
        with pytest.raises(SystemExit):
            thg.parse_args()


@pytest.mark.parametrize("model", ["taken_stage1", "taken"])
@pytest.mark.parametrize("kind", HG_KINDS)
def test_healthgym_refuses_an_existing_output(tmp_path, monkeypatch, model, kind):
    argv = ["train_healthgym.py", "--name", "taken", "--data-dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv + ["--out-dir", str(tmp_path)])
    assert thg.parse_args().name == "taken"
    thg.output_paths(tmp_path, model)[kind].touch()
    with pytest.raises(SystemExit):
        thg.parse_args()


@pytest.mark.parametrize("kind", HG_KINDS)
def test_healthgym_resumes_only_from_all_of_stage_1_and_no_final_output(
    tmp_path, monkeypatch, capsys, kind
):
    argv = ["train_healthgym.py", "--name", "taken", "--resume-stage1"]
    argv += ["--data-dir", str(tmp_path), "--out-dir", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    stage1 = thg.output_paths(tmp_path, "taken_stage1")
    for other in HG_KINDS:
        if other != kind:
            stage1[other].touch()
    with pytest.raises(SystemExit):  # one of stage 1's files missing
        thg.parse_args()
    stage1[kind].touch()
    assert thg.parse_args().resume_stage1
    # A crashed stage 2's file: the error names it, to be removed.
    left = thg.output_paths(tmp_path, "taken")[kind]
    left.touch()
    capsys.readouterr()
    with pytest.raises(SystemExit):
        thg.parse_args()
    error = capsys.readouterr().err
    assert f"{left.name} exist" in error and "remove them" in error


def test_healthgym_loss_log_writes_each_update_and_stops_at_a_non_finite_loss(
    tmp_path, capsys
):
    row = (4, 0.5, 1.5, 2.0, -1.0, 3.0, 0.25)
    with open(tmp_path / "losses.csv", "w", newline="") as f:
        log = thg.LossLog(f, stage=2, step=7, total=20, every=4)
        for _ in range(3):
            log.append(row)
        # Read while open: each row is flushed, so a running job's file is current.
        rows = read_csv(tmp_path / "losses.csv")
        with pytest.raises(FloatingPointError):
            log.append((4, math.nan, *row[2:]))
    assert rows == [["2", str(step), *map(str, row)] for step in (8, 9, 10)]
    assert read_csv(tmp_path / "losses.csv")[-1][:4] == ["2", "11", "4", "nan"]
    progress = capsys.readouterr().out.splitlines()
    assert len(progress) == 1 and progress[0].startswith("progress: step 8/20 stage 2 ")
    assert progress[0].endswith(" s/update")


@pytest.mark.filterwarnings(TORCH_LOAD_WARNING)
def test_healthgym_trains_the_requested_updates_in_two_stages(
    tmp_path, monkeypatch, capsys, seeded, recorded
):
    # 80 invented patients, batches of 16, a ladder of 2 and 4 visits: 5 batches per
    # rung, 10 updates per epoch. 26 updates: 13 per stage, so 2 epochs each, the
    # second stopped after 3 batches of its first rung.
    models, calls, order = recorded
    monkeypatch.setattr(
        thg,
        "training_data",
        lambda _: order.append("tensors") or invented_healthgym_data(80),
    )
    monkeypatch.setattr(thg, "HYPERPARAMETERS", HG_SMALL)
    monkeypatch.setattr(thg, "LADDER", (2, 4))
    run_healthgym(
        monkeypatch,
        tmp_path,
        *("--generator-steps", "26", "--name", "invented"),
        *("--progress-every", "5", "--report-every", "4"),
    )
    lengths = [2] * 5 + [4] * 5 + [2] * 3
    # Each batch row is a patient's first visits: their design columns, then the
    # condition's; their correlation target is that of the design matrices.
    _, design, condition = invented_healthgym_data(80)
    samples = torch.cat([design, condition], dim=-1).float()
    patients = {n: {p.numpy().tobytes() for p in samples[:, :n]} for n in (2, 4)}
    rows_whole = all(
        len(batch) == 16
        and all(row.numpy().tobytes() in patients[batch.size(1)] for row in batch)
        for model in models
        for batch in model.batches
    )
    assert rows_whole and len(models[0].batches) == 13 * 5
    for model in models:
        assert torch.equal(model.correlation_real, hg.correlation(design))
    # Seeded once, after the provenance, before anything is built; one model per
    # stage.
    assert order == ["data", "code", "seed", "tensors", "build", "build"]
    for model in models:
        assert model.updates == [
            update for n in lengths for update in [("D", n)] * 5 + [("G", n)]
        ]
    stage1 = thg.output_paths(tmp_path, "invented_stage1")
    final = thg.output_paths(tmp_path, "invented")
    # Stage 2 is built through their `LoadPreTrain` from stage 1's checkpoint, with
    # stage 1's 2 epochs as the previous ones, and new optimisers.
    assert calls == [[False, "G_SD", "D_SD", 0], [True, stage1["G"], stage1["D"], 2]]
    first, second = models
    for net in "GD":
        saved = torch.load(stage1[net], weights_only=True)
        assert same_state(saved, getattr(first, net).state_dict())
        assert same_state(saved, second.built[net])
        final_saved = torch.load(final[net], weights_only=True)
        assert same_state(final_saved, getattr(second, net).state_dict())
    for model in models:
        G_steps = {s["step"].item() for s in model.G_opt.state.values()}
        D_steps = {s["step"].item() for s in model.D_opt.state.values()}
        assert (G_steps, D_steps) == ({13}, {65})
    assert (first.epochs, second.PreviousEpoch, second.epochs) == (2, 2, 4)
    # One loss row per generator update, numbered over both stages.
    rows = read_csv(final["losses"])
    assert rows[0] == ["stage", "step", *hgm.LOSS_COLUMNS]
    assert [row[:3] for row in rows[1:]] == [
        [str(stage), str(step), str(n)]
        for stage, step, n in zip([1] * 13 + [2] * 13, range(1, 27), lengths * 2)
    ]
    assert read_csv(stage1["losses"]) == rows[:14]
    out = capsys.readouterr().out.splitlines()
    progress = [line.split()[2:5] for line in out if line.startswith("progress:")]
    # Their loss lines of updates 4, 8, ..., 24 only.
    assert sum(line.startswith("[Epoch ") for line in out) == 6
    assert progress == [
        [f"{step}/26", "stage", str(stage)]
        for step, stage in zip((5, 10, 15, 20, 25), (1, 1, 2, 2, 2))
    ]
    config1 = json.loads(stage1["config"].read_text())
    config = json.loads(final["config"].read_text())
    assert config["stage1"] == config1 and not config["resumed"]
    assert (config["stage2_loaders"], config["report_every"]) == ("continued", 4)
    # The build each model was trained on, which the adherence script reads.
    assert config["data_dir"] == config1["data_dir"] == str(tmp_path.resolve())
    assert [(c["name"], c["stage"], c["steps_done"]) for c in (config1, config)] == [
        ("invented_stage1", 1, 13),
        ("invented", 2, 26),
    ]
    assert (config["batches_per_rung"], config["updates_per_epoch"]) == (
        {"2": 5, "4": 5},
        10,
    )
    assert (config["generator_steps"], config["stage_steps"]) == (26, [13, 13])
    assert config["hyperparameters"] == json.loads(json.dumps(HG_SMALL))
    assert (config["ladder"], config["loader_seed"], config["seed"]) == ([2, 4], 42, 42)
    assert (
        config["healthgym_v1_sha256"]
        == hashlib.sha256(Path(hg.__file__).read_bytes()).hexdigest()
    )
    assert set(config["code_sha1"]) == set(thg.HASHED_FILES)
    assert (config["cudnn_deterministic"], config["cudnn_benchmark"]) == (True, False)
    assert config["device"] == "cpu" and config["seconds_per_update"] > 0
    # `load_trained` reads both models as they were trained.
    for name, model in (("invented_stage1", first), ("invented", second)):
        loaded = hgm.load_trained(tmp_path, name, device="cpu")
        assert same_state(loaded.generator.state_dict(), model.G.state_dict())
        assert loaded.layout == INVENTED_LAYOUT


@pytest.mark.filterwarnings(TORCH_LOAD_WARNING)
def test_healthgym_resumes_stage_2_from_the_stage_1_checkpoint(
    tmp_path, monkeypatch, seeded, recorded
):
    models, calls, _ = recorded
    monkeypatch.setattr(thg, "training_data", lambda _: invented_healthgym_data(80))
    monkeypatch.setattr(thg, "HYPERPARAMETERS", HG_SMALL)
    monkeypatch.setattr(thg, "LADDER", (2, 4))
    flags = ("--generator-steps", "26", "--name", "invented")
    run_healthgym(monkeypatch, tmp_path, *flags)
    stage1 = thg.output_paths(tmp_path, "invented_stage1")
    final = thg.output_paths(tmp_path, "invented")
    config1 = stage1["config"].read_text()
    for path in final.values():
        path.unlink()
    first = models[0]
    models.clear(), calls.clear()
    run_healthgym(monkeypatch, tmp_path, "--resume-stage1", *flags)
    (model,) = models
    # Seeded and built as stage 1 was, it replays stage 1's random draws and, through
    # rebuilt loaders, its batches.
    assert torch.equal(model.random_state, first.random_state)
    assert all(torch.equal(a, b) for a, b in zip(model.batches, first.batches))
    assert calls == [[True, stage1["G"], stage1["D"], 2]]
    for net in "GD":
        saved = torch.load(stage1[net], weights_only=True)
        assert same_state(saved, model.built[net])
    assert len(model.updates) == 13 * 6 and stage1["config"].read_text() == config1
    rows = read_csv(final["losses"])
    assert rows[:14] == read_csv(stage1["losses"]) and len(rows) == 27
    assert [row[1] for row in rows[14:]] == [str(step) for step in range(14, 27)]
    config = json.loads(final["config"].read_text())
    assert config["resumed"] and config["stage1"] == json.loads(config1)
    assert config["stage2_loaders"] == thg.REPLAYED
    assert (config["steps_done"], config["epochs"]) == (26, 4)


@needs_backfill
@pytest.mark.filterwarnings(TORCH_LOAD_WARNING)
def test_healthgym_smoke_writes_what_load_trained_reads(tmp_path, monkeypatch, seeded):
    # 20 updates on the build, two stages of 10, on the CPU. Counts, keys and flags
    # only are asserted, so that a failure prints no data.
    flags = ("--generator-steps", "20", "--name", "smoke")
    run_healthgym(monkeypatch, tmp_path, *flags, data_dir=BACKFILL_DIR)
    paths = [
        thg.output_paths(tmp_path, name)[kind]
        for name in ("smoke_stage1", "smoke")
        for kind in HG_KINDS
    ]
    assert all(path.is_file() for path in paths)
    config = json.loads((tmp_path / "config_smoke.json").read_text())
    contract = {"layout", "hyperparameters", "healthgym_commit", "healthgym_v1_sha256"}
    contract |= {"data_dir", "data_build_sha1", "code_sha1", "seconds_per_update"}
    contract |= {"device", "wall_time_s", "ladder", "loader_seed", "notebook_sha256"}
    assert contract <= set(config) and contract <= set(config["stage1"])
    assert (config["patients"], config["updates_per_epoch"]) == (N_PATIENTS, 30)
    assert config["batches_per_rung"] == {str(n): 5 for n in hgm.LADDER}
    assert (config["stage1"]["steps_done"], config["steps_done"]) == (10, 20)
    assert (config["parameters"]["G"], config["parameters"]["D"]) == (
        341_932,
        301_985,
    )
    assert config["data_build_sha1"] is not None
    config1 = json.loads((tmp_path / "config_smoke_stage1.json").read_text())
    assert config["data_dir"] == config1["data_dir"] == str(BACKFILL_DIR.resolve())
    rows = read_csv(tmp_path / "losses_smoke.csv")[1:]
    lengths = [int(row[2]) for row in rows]
    finite = all(math.isfinite(float(v)) for row in rows for v in row[3:])
    assert lengths == ([5] * 5 + [10] * 5) * 2 and finite
    for name in ("smoke_stage1", "smoke"):
        loaded = hgm.load_trained(tmp_path, name, device="cpu")
        saved = torch.load(
            thg.output_paths(tmp_path, name)["G"], map_location="cpu", weights_only=True
        )
        same = same_state(loaded.generator.state_dict(), saved)
        assert same and loaded.config["name"] == name
    with pytest.raises(SystemExit):  # a second run of the same name
        thg.parse_args()


@pytest.mark.parametrize(
    "setting", ["generator_steps", "seed", "hyperparameters", "data_build_sha1"]
)
@pytest.mark.filterwarnings(TORCH_LOAD_WARNING)
def test_healthgym_resume_refuses_a_stage_1_of_other_settings(
    tmp_path, monkeypatch, seeded, recorded, setting
):
    models, _, _ = recorded
    monkeypatch.setattr(thg, "training_data", lambda _: invented_healthgym_data(80))
    monkeypatch.setattr(thg, "HYPERPARAMETERS", HG_SMALL)
    monkeypatch.setattr(thg, "LADDER", (2, 4))
    flags = ("--generator-steps", "26", "--name", "invented")
    run_healthgym(monkeypatch, tmp_path, *flags)
    final = thg.output_paths(tmp_path, "invented")
    for path in final.values():
        path.unlink()
    other = []
    if setting == "generator_steps":
        other = ["--generator-steps", "28"]
    elif setting == "seed":
        other = ["--seed", "7"]
    elif setting == "hyperparameters":
        monkeypatch.setattr(thg, "HYPERPARAMETERS", dict(HG_SMALL, Hyper005_C_Lambda=5))
    else:
        monkeypatch.setattr(thg, "build_sha1", lambda _: "0" * 40)
    # Refused before anything is built or written.
    with pytest.raises(ValueError, match=setting):
        run_healthgym(monkeypatch, tmp_path, "--resume-stage1", *flags, *other)
    assert len(models) == 2 and not any(path.exists() for path in final.values())
