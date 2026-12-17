"""
Tests for ct_patientflow/timediff.py, the TimeDiff adapter (checks V1-V4, V6-V8, V10
and V12 of docs/timediff_baseline.md; V5 is in test_generate_timediff.py).

Most run on invented patients. The real-data ones read the restricted data in place,
assert aggregates only and write nothing derived from them. V7 trains on the GPU for
about half a minute.
"""

import dataclasses
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from ct_patientflow import paths
from ct_patientflow import timediff as tdm
from ct_patientflow.adherence import first_occurrences
from ct_patientflow.timediff import (
    CONDITION_CHANNELS,
    CORE_SHA256,
    DIFFUSION_HYPERPARAMETERS,
    FETCH_COMMAND,
    RNN_HYPERPARAMETERS,
    TIMEDIFF_COMMIT,
    ChannelLayout,
    TimeDiffDataset,
    TimeDiffSourceError,
    build_diffusion,
    condition_channels,
    default_hidden,
    denormalise,
    first_visits,
    load_ema_weights,
    load_timediff,
    load_trained,
    sample_patients,
    timediff_dir,
    training_dataset,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = paths.BUILD_DIR
CLONE = timediff_dir()

needs_clone = pytest.mark.skipif(
    not CLONE.is_dir(), reason=f"TimeDiff not fetched (`{FETCH_COMMAND}`)"
)
needs_data = pytest.mark.skipif(
    not DATA_DIR.is_dir(), reason="restricted data not found"
)
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
pytestmark = [
    # Raised by `encode_features`; its message holds data values.
    pytest.mark.filterwarnings(
        "ignore:Setting an item of incompatible dtype:FutureWarning"
    ),
    # Their `normalize_data` divides by zero on a constant categorical channel, whose
    # values it then restores.
    pytest.mark.filterwarnings("ignore:invalid value encountered in divide"),
]

# Invented patients: 3 statics (continuous, 2 and 3 classes), 3 temporals (two items
# of 6 classes, the visit delay), up to 8 visits.
LAYOUT = ChannelLayout(
    names=("age", "sex", "site", "P1", "P2", "delay"),
    classes=(0, 2, 3, 6, 6, 0),
    n_static=3,
    max_visits=8,
)
HIDDEN = 16


def invented(n: int, seed: int = 0, layout: ChannelLayout = LAYOUT):
    """Invented data-module tensors (x_s, x_t, lengths) and first event visits."""
    g = torch.Generator().manual_seed(seed)

    def column(classes, *shape):
        if classes == 0:
            return torch.rand(*shape, generator=g)
        return torch.randint(0, classes, shape, generator=g).float()

    lengths = torch.randint(1, layout.max_visits + 1, (n,), generator=g)
    s, steps = layout.n_static, layout.max_visits
    x_s = torch.stack([column(k, n) for k in layout.classes[:s]], dim=1)
    x_t = torch.stack([column(k, n, steps) for k in layout.classes[s:]], dim=-1)
    x_t[torch.arange(steps) >= lengths.view(-1, 1)] = 0.0
    first = (torch.rand(n, 5, generator=g) * lengths.view(-1, 1)).floor()
    first[torch.rand(n, 5, generator=g) < 0.5] = torch.nan
    return x_s, x_t, lengths, first


def dataset_of(x_s, x_t, lengths, first, layout=LAYOUT) -> TimeDiffDataset:
    """Patients as the trainer reads them, with their condition channels."""
    return TimeDiffDataset(
        layout.encode(x_s, x_t, lengths),
        condition_channels(first, lengths, layout.max_visits),
        layout,
    )


def batch_of(dataset) -> torch.Tensor:
    return torch.stack([dataset[i] for i in range(len(dataset))])


def plain_timediff(td, layout: ChannelLayout, input_width: int, hidden: int):
    """Their `MixedDiffusion` over their `RNN`, as `etdiff_train.py` builds them."""
    rnn = td.RNN(
        input_channels=input_width,
        hidden_channels=hidden,
        output_channels=layout.denoiser_width,
        **RNN_HYPERPARAMETERS,
    )
    return td.MixedDiffusion(
        model=rnn,
        seq_length=layout.max_visits,
        channels=layout.diffusion_channels,
        numerical_features_indices=layout.numerical,
        categorical_features_indices=layout.categorical,
        categorical_num_classes=layout.num_classes,
        **DIFFUSION_HYPERPARAMETERS,
    )


@pytest.fixture
def fresh_load():
    """Each `load_timediff` in the test imports again; the cache is cleared after."""
    tdm._load.cache_clear()
    yield
    tdm._load.cache_clear()


# V1: pinned source.


@needs_clone
def test_the_pinned_clone_is_accepted(monkeypatch, fresh_load):
    commit = subprocess.run(
        ["git", "-C", str(CLONE), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert commit == TIMEDIFF_COMMIT
    # Appended to the search path, never first.
    monkeypatch.setattr(sys, "path", [p for p in sys.path if p != str(CLONE)])
    td = load_timediff()
    assert td.directory == CLONE and sys.path[-1] == str(CLONE)
    for obj in (td.MixedDiffusion, td.RNN, td.ETDiff, td.normalize_data):
        module = sys.modules[obj.__module__]
        assert Path(module.__file__).resolve().is_relative_to(CLONE)


def test_a_missing_clone_is_refused(monkeypatch, tmp_path):
    # Also where TIMEDIFF_DIR points.
    monkeypatch.setenv("TIMEDIFF_DIR", str(tmp_path / "TimeDiff"))
    for directory in (tmp_path / "elsewhere", None):
        with pytest.raises(TimeDiffSourceError, match=FETCH_COMMAND):
            load_timediff(directory)


@needs_clone
@pytest.mark.parametrize("changed", sorted(CORE_SHA256))
def test_a_changed_core_file_is_refused(tmp_path, changed):
    for name in CORE_SHA256:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(CLONE / name, tmp_path / name)
    source = bytearray((tmp_path / changed).read_bytes())
    source[len(source) // 2] ^= 1
    (tmp_path / changed).write_bytes(bytes(source))
    with pytest.raises(TimeDiffSourceError, match=FETCH_COMMAND):
        load_timediff(tmp_path)


@needs_clone
def test_modules_imported_from_elsewhere_are_refused(tmp_path, fresh_load):
    # A `models` package earlier on the search path shadows the clone's.
    for name in CORE_SHA256:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("")
    saved = {k: m for k, m in sys.modules.items() if k.split(".")[0] == "models"}
    for key in saved:
        del sys.modules[key]
    sys.path.insert(0, str(tmp_path))
    try:
        with pytest.raises(TimeDiffSourceError, match="imported from"):
            load_timediff(CLONE)
    finally:
        sys.path.remove(str(tmp_path))
        for key in [k for k in sys.modules if k.split(".")[0] == "models"]:
            del sys.modules[key]
        sys.modules.update(saved)


# V2: their computation is untouched.


@needs_clone
def test_without_condition_channels_it_is_timediff_bit_for_bit(monkeypatch):
    td = load_timediff()
    # The adapter's model with no condition channel, which only this test builds.
    monkeypatch.setattr(tdm, "CONDITION_CHANNELS", 0)
    torch.manual_seed(0)
    ours = build_diffusion(LAYOUT, HIDDEN)
    theirs = plain_timediff(td, LAYOUT, LAYOUT.denoiser_width, HIDDEN)
    theirs.model.load_state_dict(ours.model.rnn.state_dict())
    x_s, x_t, lengths, _ = invented(16)
    data = TimeDiffDataset(
        LAYOUT.encode(x_s, x_t, lengths), torch.zeros(16, 0, 8), LAYOUT
    )
    batch = batch_of(data)
    losses, grads = [], []
    for model in (theirs, ours):
        torch.manual_seed(1)
        # Cloned: their `forward` normalises its input in place.
        loss = model(batch.clone())
        loss.backward()
        losses.append(loss.detach())
        grads.append([p.grad for p in model.parameters()])
    torch.manual_seed(2)
    their_samples = theirs.sample(4)
    torch.manual_seed(2)
    our_samples = ours.sample(torch.zeros(4, 0, 8))
    assert torch.equal(*losses)
    assert all(torch.equal(a, b) for a, b in zip(*grads))
    assert torch.equal(their_samples, our_samples)


# V3: layout round trip on the real data.


@pytest.fixture(scope="module")
def real():
    """The data module of the build and its layout."""
    ds = tdm.data_module(DATA_DIR)
    return ds, ChannelLayout.from_data_module(ds)


@needs_data
@needs_clone
def test_the_layout_round_trip_gives_the_real_tensors(real):
    ds, layout = real
    x_s, x_t, lengths, *_ = ds.train_dataset[:]
    widths = (len(layout.names), layout.diffusion_channels, layout.denoiser_width)
    assert widths == (41, 78, 172) and default_hidden(layout) == 312
    dataset = training_dataset(ds, layout)
    back = denormalise(dataset.data, dataset.min, dataset.max, layout)
    x_s_back, x_t_back = layout.read_back(back, lengths)
    steps = x_t_back.size(1)
    s = layout.n_static
    static_codes = [i for i in layout.categorical if i < s]
    temporal_codes = [i - s for i in layout.categorical if i >= s]
    static_values = [i for i in layout.numerical if i < s]
    temporal_values = [i - s for i in layout.numerical if i >= s]
    codes_exact = torch.equal(
        x_s_back[:, static_codes], x_s[:, static_codes]
    ) and torch.equal(x_t_back[..., temporal_codes], x_t[:, :steps, temporal_codes])
    error = max(
        (x_s_back[:, static_values] - x_s[:, static_values]).abs().max().item(),
        (x_t_back[..., temporal_values] - x_t[:, :steps, temporal_values])
        .abs()
        .max()
        .item(),
    )
    nothing_cut = not x_t[:, steps:].any()
    real_frame = ds.sample_to_df(x_s, x_t, lengths)
    back_frame = ds.sample_to_df(x_s_back, x_t_back, lengths)
    continuous = [layout.names[i] for i in layout.numerical]
    rest = [c for c in real_frame if c not in continuous]
    frames_equal = (
        real_frame.shape == back_frame.shape
        and real_frame[rest].equals(back_frame[rest])
        and np.allclose(real_frame[continuous], back_frame[continuous], rtol=1e-5)
    )
    assert [codes_exact, error <= 1e-6, nothing_cut, frames_equal] == [True] * 4


@needs_clone
def test_the_layout_round_trip_gives_invented_tensors():
    # Unlike the real build's, these continuous channels are not on [0, 1] already,
    # so their normalisation moves them.
    x_s, x_t, lengths, first = invented(64)
    dataset = dataset_of(x_s, x_t, lengths, first)
    assert not torch.allclose(dataset.data, LAYOUT.encode(x_s, x_t, lengths))
    back = denormalise(dataset.data, dataset.min, dataset.max, LAYOUT)
    x_s_back, x_t_back = LAYOUT.read_back(back, lengths)
    steps = x_t_back.size(1)
    assert torch.equal(x_s_back[:, 1:], x_s[:, 1:])  # codes
    assert torch.equal(x_t_back[..., :2], x_t[:, :steps, :2])
    assert torch.allclose(x_s_back[:, 0], x_s[:, 0], atol=1e-6)
    assert torch.allclose(x_t_back[..., 2], x_t[:, :steps, 2], atol=1e-6)


@needs_data
@needs_clone
def test_an_untrained_model_samples_the_layout(real):
    ds, layout = real
    dataset = training_dataset(ds, layout)
    _, _, lengths, events, events_idx = ds.train_dataset[:4]
    model = build_diffusion(layout, default_hidden(layout))
    x_s, x_t, data = sample_patients(
        model,
        layout,
        dataset.min,
        dataset.max,
        first_visits(events, events_idx),
        lengths,
        seed=0,
    )
    shapes = (tuple(x_s.shape), tuple(x_t.shape[::2]), tuple(data.shape))
    visits_read = x_t.size(1) == int(lengths.max())
    assert [shapes == ((4, 28), (4, 13), (4, 41, 31)), visits_read] == [True] * 2


# V4: conditions and codes agree on the real data.


@needs_data
def test_conditions_from_the_events_are_those_of_the_prompts(real):
    spec = importlib.util.spec_from_file_location(
        "run_adherence", REPO_ROOT / "evaluation_notebooks" / "run_adherence.py"
    )
    ra = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ra)
    ds, layout = real
    _, x_t, lengths, events, events_idx = ds.train_dataset[:]
    first = first_visits(events, events_idx)
    frame = pd.read_csv(DATA_DIR / "train.csv")
    requested, prompt_lengths = ra.real_prompts(frame)
    # The prompts are in REF order.
    order = np.argsort(ds.train_refs)
    prompt_refs = np.sort(ra.drop_all_missing(frame)["REF"].unique())
    same_patients = np.array_equal(np.asarray(ds.train_refs)[order], prompt_refs)
    ours = condition_channels(first[order], lengths[order], layout.max_visits)
    theirs = condition_channels(
        torch.from_numpy(requested),
        torch.from_numpy(prompt_lengths),
        layout.max_visits,
    )
    conditions_equal = torch.equal(ours, theirs)
    detected = first_occurrences(x_t[:, :, :-1])
    detector_agrees = bool(
        ((detected == first) | (detected.isnan() & first.isnan())).all()
    )
    assert [same_patients, conditions_equal, detector_agrees] == [True] * 3


def test_first_visits_and_condition_channels():
    # Classes 5 (no event) and 6 (padding) are ignored.
    events = torch.tensor([[2, 0, 6], [5, 6, 6]])
    events_idx = torch.tensor([[1, 3, 0], [8, 0, 0]])
    first = first_visits(events, events_idx)
    nan = torch.nan
    expected = torch.tensor([[3, nan, 1, nan, nan], [nan] * 5])
    assert torch.equal(first.isnan(), expected.isnan())
    assert torch.equal(first.nan_to_num(-1), expected.nan_to_num(-1))
    condition = condition_channels(first, torch.tensor([4, 2]), 5)
    assert condition.shape == (2, 6, 5)
    assert condition[0, 0].tolist() == [0, 0, 0, 1, 0]
    assert condition[0, 2].tolist() == [0, 1, 0, 0, 0]
    assert not condition[1, :5].any() and not condition[0, [1, 3, 4]].any()
    assert condition[:, 5].tolist() == [[1, 1, 1, 1, 0], [1, 1, 0, 0, 0]]
    with pytest.raises(ValueError):  # an event at a visit past the length
        condition_channels(first[:1], torch.tensor([3]), 5)
    with pytest.raises(ValueError):  # between visits
        condition_channels(first[:1] + 0.5, torch.tensor([5]), 5)
    with pytest.raises(ValueError):
        condition_channels(first[1:], torch.tensor([6]), 5)


# V6: the condition reaches the denoiser and nothing else.


@needs_clone
def test_the_condition_reaches_the_denoiser_and_nothing_else(monkeypatch):
    torch.manual_seed(0)
    model = build_diffusion(LAYOUT, HIDDEN)
    x_s, x_t, lengths, first = invented(32)
    other_first = invented(32, seed=1)[3].clamp(max=lengths.view(-1, 1) - 1)
    seen = {}

    def capture(name, index, method=None):
        def hook(*args):
            seen[name] = args[index].detach().clone()
            return method(*args) if method else None

        return hook

    wrapper = model.model
    wrapper.register_forward_pre_hook(lambda m, args: capture("noised", 0)(*args))
    wrapper.rnn.register_forward_pre_hook(lambda m, args: capture("input", 0)(*args))
    wrapper.rnn.register_forward_hook(lambda m, args, out: capture("output", 0)(out))
    monkeypatch.setattr(model, "gauss_loss", capture("noise", 4, model.gauss_loss))
    monkeypatch.setattr(model, "cat_loss", capture("log_x_start", 1, model.cat_loss))
    runs = []
    for f in (first, other_first):
        dataset = dataset_of(x_s, x_t, lengths, f)
        seen.clear()
        torch.manual_seed(1)
        model(batch_of(dataset))
        runs.append(dict(seen, condition=dataset.condition))
    a, b = runs
    assert not torch.equal(a["condition"], b["condition"])
    assert a["noised"].size(1) == LAYOUT.denoiser_width
    for run in runs:
        assert torch.equal(
            run["input"], torch.cat([run["noised"], run["condition"]], 1)
        )
    for name in ("noised", "noise", "log_x_start"):
        assert torch.equal(a[name], b[name]), name
    assert not torch.equal(a["output"], b["output"])


# V7: it can learn a condition.


@needs_clone
@needs_cuda
def test_it_learns_to_put_an_event_where_the_condition_asks(tmp_path):
    # One event; a two-class channel equal to the event channel and a continuous one
    # raised at the event visit. Their trainer, at a learning rate raised to keep it
    # short.
    steps = 8
    layout = ChannelLayout(("level", "flag"), (0, 2), n_static=0, max_visits=steps)

    def patients(n, seed):
        g = torch.Generator().manual_seed(seed)
        visit = torch.randint(0, steps, (n,), generator=g)
        at = (torch.arange(steps) == visit.view(-1, 1)).float()
        first = torch.full((n, 5), torch.nan)
        first[:, 0] = visit.float()
        x_t = torch.stack([0.1 + 0.8 * at, at], dim=-1)
        return torch.zeros(n, 0), x_t, torch.full((n,), steps), first

    x_s, x_t, lengths, first = patients(2048, 0)
    dataset = dataset_of(x_s, x_t, lengths, first, layout)
    torch.manual_seed(0)
    model = build_diffusion(layout, 64)
    trainer = load_timediff().ETDiff(
        model,
        dataset,
        train_batch_size=64,
        diff_lr=2e-3,
        diff_num_steps=3000,
        sample_every=10**9,
        check_point_path=str(tmp_path / "checkpoint.pt"),
    )
    trainer.train()

    *_, asked = patients(512, 1)
    lengths = torch.full((512,), steps)

    def on_time(request):
        _, x_t, _ = sample_patients(
            trainer.ema.ema_model,
            layout,
            dataset.min,
            dataset.max,
            request,
            lengths,
            seed=0,
        )
        flag = (x_t[:, :, 1] == 1).float().argmax(dim=1)
        level = x_t[:, :, 0].argmax(dim=1)
        return [(v == asked[:, 0]).float().mean().item() for v in (flag, level)]

    assert min(on_time(asked)) >= 0.95
    # The condition, not something else, puts the event there.
    assert max(on_time((asked + 1) % steps)) <= 0.2


# V8: read-back rules.

# Three patients of 5 visits: age, sex (2 classes), site (4), then P1 (6) and delay.
LAYOUT_8 = ChannelLayout(
    ("age", "sex", "site", "P1", "delay"), (0, 2, 4, 6, 0), n_static=3, max_visits=5
)
AGES = [0.1, 0.2, 0.3, 0.4, 1.0]  # mean 0.4, median 0.3
GENERATED = torch.tensor(
    [
        [
            AGES,
            [1, 1, 0, 0, 0],
            [2, 2, 1, 1, 3],
            [5, 4, 3, 2, 2],
            [0, 0.2, 0.4, 0.6, 0.8],
        ],
        [[0.5] * 5, [1] * 5, [3] * 5, [1, 2, 3, 4, 5], [0, 0.1, 0.1, 0.1, 0.1]],
        [[0.2] * 5, [0] * 5, [0, 0, 0, 1, 0], [1] * 5, [0.3] * 5],
    ]
)
LENGTHS = torch.tensor([3, 5, 1])


def test_read_back_takes_the_mean_and_the_most_frequent_class():
    x_s, x_t = LAYOUT_8.read_back(GENERATED, LENGTHS)
    # Site: classes 1 and 2 tie in the first patient; the smaller code wins.
    expected = torch.tensor([[0.4, 0.0, 1.0], [0.5, 1.0, 3.0], [0.2, 0.0, 0.0]])
    assert torch.allclose(x_s, expected)
    assert x_t.shape == (3, 5, 2)
    assert torch.equal(x_t[0, :3], GENERATED[0, 3:, :3].T)
    assert torch.equal(x_t[1], GENERATED[1, 3:].T)
    assert not x_t[0, 3:].any() and not x_t[2, 1:].any()
    x_s, x_t = LAYOUT_8.read_back(GENERATED, torch.tensor([3, 2, 1]))
    assert x_t.shape == (3, 3, 2)


def test_drift_report():
    report = LAYOUT_8.drift_report(GENERATED)
    # Patients 1 and 3 have a categorical static that varies; patient 2 has none.
    assert report["patients"] == 3
    assert report["categorical_not_constant"] == pytest.approx(2 / 3)
    assert report["continuous_sd"].keys() == {"age"}
    assert report["continuous_sd"]["age"] == pytest.approx(np.std(AGES) / 3, rel=1e-5)


def test_encode_refuses_what_the_model_cannot_read():
    x_s, x_t, lengths, _ = invented(4)
    assert LAYOUT.encode(x_s, x_t, lengths).shape == (4, 6, 8)
    bad = x_s.clone()
    bad[0, 1] = -1  # an unknown category
    with pytest.raises(ValueError, match="codes"):
        LAYOUT.encode(bad, x_t, lengths)
    bad = x_t.clone()
    bad[0, 0, 0] = 6  # one class past the last
    with pytest.raises(ValueError, match="codes"):
        LAYOUT.encode(x_s, bad, lengths)
    with pytest.raises(ValueError, match="lengths"):
        LAYOUT.encode(x_s, x_t, torch.tensor([1, 2, 3, 9]))
    with pytest.raises(ValueError, match="past"):
        LAYOUT.encode(x_s, torch.ones_like(x_t), torch.ones(4, dtype=torch.long))


# V10 and V12: checkpoints.


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """Their trainer after 15 steps on invented patients: the EMA copy was last
    updated at step 11, so it differs from the trained model."""
    if not CLONE.is_dir():
        pytest.skip(f"TimeDiff not fetched (`{FETCH_COMMAND}`)")
    x_s, x_t, lengths, first = invented(64)
    dataset = dataset_of(x_s, x_t, lengths, first)
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("etdiff") / "timediff_invented.pt"
    trainer = load_timediff().ETDiff(
        build_diffusion(LAYOUT, HIDDEN),
        dataset,
        train_batch_size=8,
        diff_num_steps=15,
        sample_every=10**9,
        check_point_path=str(path),
    )
    trainer.train()
    return trainer, dataset, path


def test_reloaded_ema_weights_sample_as_the_trained_ema(trained):
    trainer, dataset, path = trained
    device = trainer.device
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    reloaded = load_ema_weights(build_diffusion(LAYOUT, HIDDEN), checkpoint)
    _, _, lengths, first = invented(8, seed=2)

    def generator_states():
        cuda = [torch.cuda.get_rng_state()] if torch.cuda.is_available() else []
        return [torch.get_rng_state(), *cuda]

    def sample(model, caller_seed):
        # The draws depend on `seed` only, and the caller's generators, CPU and
        # CUDA, are left alone whatever the model's device.
        torch.manual_seed(caller_seed)
        states = generator_states()
        samples = sample_patients(
            model, LAYOUT, dataset.min, dataset.max, first, lengths, seed=3
        )
        after = generator_states()
        assert all(torch.equal(a, b) for a, b in zip(states, after))
        return samples

    in_memory = sample(trainer.ema.ema_model, 10)
    from_checkpoint = sample(reloaded.to(device), 11)
    assert all(torch.equal(a, b) for a, b in zip(in_memory, from_checkpoint))
    # Else the check could not tell the EMA weights from the trained ones.
    assert not torch.equal(in_memory[2], sample(trainer.model, 10)[2])
    sample(build_diffusion(LAYOUT, HIDDEN), 12)  # on the CPU


def test_load_trained_gives_the_trained_ema_model(trained):
    trainer, dataset, path = trained
    config = {
        "hidden": HIDDEN,
        "layout": dataclasses.asdict(LAYOUT),
        "min": dataset.min.flatten().tolist(),
        "max": dataset.max.flatten().tolist(),
        "data_dir": str(path.parent),
        "timediff_commit": TIMEDIFF_COMMIT,
    }
    (path.parent / "config_invented.json").write_text(json.dumps(config))
    loaded = load_trained(path.parent, "invented", device=trainer.device)
    assert loaded.layout == LAYOUT
    assert loaded.config == json.loads(json.dumps(config))
    assert torch.equal(loaded.min, dataset.min) and torch.equal(loaded.max, dataset.max)
    assert not loaded.diffusion.training
    _, _, lengths, first = invented(8, seed=2)
    samples = [
        sample_patients(model, LAYOUT, low, high, first, lengths, seed=3)
        for model, low, high in (
            (trainer.ema.ema_model, dataset.min, dataset.max),
            (loaded.diffusion, loaded.min, loaded.max),
        )
    ]
    assert all(torch.equal(a, b) for a, b in zip(*samples))
    config["timediff_commit"] = "0" * 40
    (path.parent / "config_other.json").write_text(json.dumps(config))
    (path.parent / "timediff_other.pt").symlink_to(path)
    with pytest.raises(TimeDiffSourceError):
        load_trained(path.parent, "other", device=trainer.device)


@needs_clone
def test_checkpoints_hold_no_condition(trained):
    td = load_timediff()
    width = LAYOUT.denoiser_width + CONDITION_CHANNELS
    plain = plain_timediff(td, LAYOUT, width, HIDDEN).state_dict()
    # Their keys, with the denoiser under the wrapper's `rnn`.
    expected = {
        key.replace("model.", "model.rnn.", 1): value.shape
        for key, value in plain.items()
    }
    model = build_diffusion(LAYOUT, HIDDEN)

    def shapes(state):
        return {key: value.shape for key, value in state.items()}

    during = []
    model.model.register_forward_pre_hook(
        lambda m, args: during.append(shapes(model.state_dict()))
    )
    dataset = dataset_of(*invented(8))
    batch = batch_of(dataset)
    model(batch)
    assert model.model.condition is None
    model.sample(dataset.condition[:2])
    assert model.model.condition is None
    with pytest.raises(AssertionError):  # their check of the number of visits
        model(batch[..., :-1])
    assert model.model.condition is None
    assert shapes(model.state_dict()) == expected
    assert during and all(state == expected for state in during)

    trainer, _, path = trained
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    ema = {
        f"{copy}.{key}": shape
        for copy in ("online_model", "ema_model")
        for key, shape in expected.items()
    }
    assert shapes(checkpoint["diff_model"]) == expected
    assert {
        k: v
        for k, v in shapes(checkpoint["ema"]).items()
        if k not in ("initted", "step")
    } == ema
