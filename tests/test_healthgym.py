"""
Tests for ct_patientflow/healthgym.py, the Health Gym adapter, and the port it adapts,
ct_patientflow/healthgym_v1.py (checks V1-V4, V6-V8, V10 and V12 of
docs/healthgym_baseline.md).

Most run on invented patients, on the CPU. The real-data ones read the restricted
data in place, assert aggregates only and write nothing derived from them. V7 trains
on the CPU for about a minute and a half. The comparison with Health Gym's notebook
reads the clone that third_party/fetch_healthgym.sh fetches.
"""

import ast
import dataclasses
import difflib
import hashlib
import json
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ct_patientflow import healthgym_v1 as hg
from ct_patientflow import paths
from ct_patientflow import timediff as tdm
from ct_patientflow.healthgym import (
    HEALTHGYM_COMMIT,
    HYPERPARAMETERS,
    LADDER,
    LOSS_COLUMNS,
    NOTEBOOK,
    NOTEBOOK_SHA256,
    ConditionedHealthGym,
    checkpoint_paths,
    curriculum_loaders,
    data_types,
    from_design,
    load_trained,
    sample_patients,
    to_design,
    training_tensors,
)
from ct_patientflow.timediff import ChannelLayout, condition_channels

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = paths.BUILD_DIR
CLONE = REPO_ROOT / "third_party" / "Health_Gym_AI"
FETCH_COMMAND = "bash third_party/fetch_healthgym.sh"
# SHA-256 of ct_patientflow/healthgym_v1.py, which is never edited.
VENDORED_SHA256 = "fee1ff9736807fd1e554c027397a033e94589d0437d719cf04b861b358fd727b"

needs_clone = pytest.mark.skipif(
    not CLONE.is_dir(), reason=f"Health Gym not fetched (`{FETCH_COMMAND}`)"
)
needs_data = pytest.mark.skipif(
    not DATA_DIR.is_dir(), reason="restricted data not found"
)
needs_timediff = pytest.mark.skipif(
    not tdm.timediff_dir().is_dir(),
    reason=f"TimeDiff not fetched (`{tdm.FETCH_COMMAND}`)",
)
pytestmark = [
    # Raised by `encode_features`; its message holds data values.
    pytest.mark.filterwarnings(
        "ignore:Setting an item of incompatible dtype:FutureWarning"
    ),
    # Their `normalize_data` divides by zero on a constant categorical channel, whose
    # values it then restores.
    pytest.mark.filterwarnings("ignore:invalid value encountered in divide"),
    # Their `LoadPreTrain` calls `torch.load` without `weights_only`.
    pytest.mark.filterwarnings("ignore:You are using `torch.load`:FutureWarning"),
]

# Invented patients: 3 statics (continuous, 2 and 3 classes), 3 temporals (two items
# of 6 classes, the visit delay), up to 8 visits.
LAYOUT = ChannelLayout(
    names=("age", "sex", "site", "P1", "P2", "delay"),
    classes=(0, 2, 3, 6, 6, 0),
    n_static=3,
    max_visits=8,
)
# Their hyperparameters at small widths and batches, for the CPU.
SMALL = dict(HYPERPARAMETERS, Hyper001_BatchSize=16, Hyper006_ID=8, Hyper007_HD=16)


def invented(n: int, seed: int = 0):
    """Invented data-module tensors (x_s, x_t, lengths) and first event visits."""
    g = torch.Generator().manual_seed(seed)

    def column(classes, *shape):
        if classes == 0:
            return torch.rand(*shape, generator=g)
        return torch.randint(0, classes, shape, generator=g).float()

    lengths = torch.randint(1, LAYOUT.max_visits + 1, (n,), generator=g)
    s, steps = LAYOUT.n_static, LAYOUT.max_visits
    x_s = torch.stack([column(k, n) for k in LAYOUT.classes[:s]], dim=1)
    x_t = torch.stack([column(k, n, steps) for k in LAYOUT.classes[s:]], dim=-1)
    x_t[torch.arange(steps) >= lengths.view(-1, 1)] = 0.0
    first = (torch.rand(n, 5, generator=g) * lengths.view(-1, 1)).floor()
    first[torch.rand(n, 5, generator=g) < 0.5] = torch.nan
    return x_s, x_t, lengths, first


def tensors(n: int, seed: int = 0):
    """Design matrices (n, 8, 19) and condition channels (n, 8, 6) of invented
    patients, as `training_tensors` gives them."""
    x_s, x_t, lengths, first = invented(n, seed)
    design = to_design(LAYOUT.encode(x_s, x_t, lengths), LAYOUT)
    return design, condition_channels(first, lengths, LAYOUT.max_visits).transpose(1, 2)


def small_model(design, seed: int = 0, **kwargs) -> ConditionedHealthGym:
    torch.manual_seed(seed)
    return ConditionedHealthGym(
        Hyper002_Epochs=10**6,
        **SMALL,
        data_types=data_types(LAYOUT),
        correlation_real=hg.correlation(design),
        device="cpu",
        **kwargs,
    )


def shapes(state):
    return {key: value.shape for key, value in state.items()}


# V1: pinned source.


def test_the_vendored_port_is_pinned():
    vendored = Path(hg.__file__).read_bytes()
    assert hashlib.sha256(vendored).hexdigest() == VENDORED_SHA256


# The notebook cells the port comes from, and what of them it leaves out: the
# seeding call opening each, the plotting imports, ART's back-transform and schema,
# and the module-level correlation target.
NOTEBOOK_CELLS = (1, 7, 16, 21, 26, 30, 31)
OMITTED = """
# ========================
# Visualization
# ========================
import matplotlib.pyplot as plt
import seaborn as sns
seed_all()
# ========================
# Back-transform features
# ========================
def backtransform_art_tensor(
    tensor: torch.Tensor,
    feature_names: List[str],
    transform_params: Dict[str, dict],
    real_columns: List[str] = ("VL", "CD4"),
) -> pd.DataFrame:
    \"\"\"
    Expects `tensor` with real cols in scaled Box–Cox space ([0,1]).
    Steps: unscale to Box–Cox → inverse Box–Cox → subtract eps.
    \"\"\"
    x = tensor.detach().clone()
    idx_map = {n: i for i, n in enumerate(feature_names)}
    for col in real_columns:
        if col not in idx_map:
            continue
        i = idx_map[col]
        p = transform_params[col]
        bc = x[:, i] * p["range"] + p["min"]
        x[:, i] = inverse_boxcox_torch(bc, p["lambda"], p["eps"])
    return pd.DataFrame(x.cpu().numpy(), columns=feature_names)
seed_all()
# --- Canonical column names for downstream ---
REAL_COLS = ["VL", "CD4"]
CAT_SIZES = {
    "Gender": 2,
    "Ethnic": 4,
    "Base_Drug_Combo": 6,
    "Extra_PI": 6,
    "Extra_pk_En": 2,
}
# ---- Building schema ----
dtype = build_dtype(REAL_COLS, CAT_SIZES)
TOTAL_DIM = validate_dtype(dtype)
FEATURE_NAMES = expand_feature_names(dtype)
assert len(FEATURE_NAMES) == TOTAL_DIM
seed_all()
seed_all()
correlation_real = correlation(All_Trainable_Data)
seed_all()
seed_all()
"""
# Their lines that the port's tagged lines replace (PORT-A to PORT-D).
REPLACED = """
                 continue_info=[False, 'G_SD', 'D_SD', 0]):
        self.correlation_real = correlation_real.cuda()
        self.CUDA = torch.cuda.is_available()
        self.G = Generator(Hyper006_ID, Hyper007_HD, data_types)
        self.D = Discriminator(Hyper007_HD, data_types)
        if self.CUDA:
            self.G = self.G.cuda()
            self.D = self.D.cuda()
        z = torch.rand((num_samples, seq_len, self.ID)).cuda()
        alpha = torch.rand((self.batch_size, 1, 1)).cuda().expand_as(data_real)
            grad_outputs=torch.ones_like(prob_interpolated).cuda(),
        gradients = gradients.view(self.batch_size, -1)
    def train(self, All_loader):
                    data_real = data_real.cuda()
                    if (np.mod(batch_idx + 1, round(len(Cur_loader) / 5)) == 0) or \\
"""
# The port's lines in their place, and those it adds (PORT-A to PORT-D).
ADDED = """
                 continue_info=[False, 'G_SD', 'D_SD', 0],
                 device=None):   # PORT-C: added keyword, HealthGym hardcoded .cuda()
        self.device = torch.device(device) if device is not None else torch.device(  # PORT-C
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.correlation_real = correlation_real.to(self.device)   # PORT-C (was .cuda())
        self.CUDA = self.device.type == "cuda"                     # PORT-C
        self.G = Generator(Hyper006_ID, Hyper007_HD, data_types).to(self.device)   # PORT-C
        self.D = Discriminator(Hyper007_HD, data_types).to(self.device)            # PORT-C
        z = torch.rand((num_samples, seq_len, self.ID)).to(self.device)  # PORT-C
        if self.CUDA:   # PORT-C
                gradient_penalty = self._gradient_penalty(data_real, data_fake)
        else:   # PORT-C
        cur_batch = data_real.shape[0]   # PORT-A: was self.batch_size, wrong for partial batches
        alpha = torch.rand((cur_batch, 1, 1)).to(self.device).expand_as(data_real)   # PORT-A, PORT-C
            grad_outputs=torch.ones_like(prob_interpolated).to(self.device),  # PORT-C
        gradients = gradients.view(cur_batch, -1)   # PORT-A
    def train(self, All_loader, max_generator_steps=None):   # PORT-B
        self.generator_steps = getattr(self, "generator_steps", 0)   # PORT-B
                    data_real = data_real.to(self.device)   # PORT-C
                    self.generator_steps += 1   # PORT-B
                    report_every = max(1, round(len(Cur_loader) / 5))   # PORT-D
                    if (np.mod(batch_idx + 1, report_every) == 0) or \\
                    if max_generator_steps is not None and \\
                       self.generator_steps >= max_generator_steps:   # PORT-B
                        return self.generator_steps
        return self.generator_steps   # PORT-B
"""


def code_lines(text: str):
    """Non-blank lines of `text`, whitespace removed (as ``diff -w`` compares)."""
    return [re.sub(r"\s+", "", line) for line in text.splitlines() if line.strip()]


@needs_clone
def test_the_vendored_port_is_their_notebook_but_for_the_port_changes():
    commit = subprocess.run(
        ["git", "-C", str(CLONE), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    notebook = (CLONE / NOTEBOOK).read_bytes()
    cells = json.loads(notebook)["cells"]
    theirs = "\n".join("".join(cells[i]["source"]) for i in NOTEBOOK_CELLS)
    source = Path(hg.__file__).read_text(encoding="utf-8")
    # After the module docstring, which holds their licence and the port's notes.
    docstring_end = ast.parse(source).body[0].end_lineno
    their_lines = code_lines(theirs)
    our_lines = code_lines("\n".join(source.splitlines()[docstring_end:]))
    matcher = difflib.SequenceMatcher(None, their_lines, our_lines, autojunk=False)
    omitted, replaced, added = [], [], []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "delete":
            omitted += their_lines[i1:i2]
        elif tag != "equal":
            replaced += their_lines[i1:i2]
            added += our_lines[j1:j2]
    assert commit == HEALTHGYM_COMMIT
    assert hashlib.sha256(notebook).hexdigest() == NOTEBOOK_SHA256
    assert omitted == code_lines(OMITTED)
    assert replaced == code_lines(REPLACED)
    assert added == code_lines(ADDED)


# V2: their computation is untouched.


def test_without_condition_channels_it_is_health_gym_bit_for_bit():
    design, _ = tensors(64)
    theirs = hg.Execute_D004(
        Hyper002_Epochs=10**6,
        **SMALL,
        data_types=data_types(LAYOUT),
        correlation_real=hg.correlation(design),
        device="cpu",
    )
    ours = small_model(design, condition_channels=0)
    ours.G.load_state_dict(theirs.G.state_dict())
    ours.D.load_state_dict(theirs.D.state_dict())
    runs = []
    for model in (theirs, ours):
        torch.manual_seed(1)
        critic = model._critic_train_iteration(design[:16])
        generator = model._generator_train_iteration(8)
        grads = [p.grad.clone() for p in (*model.D.parameters(), *model.G.parameters())]
        if model is ours:
            ours.condition = torch.zeros(4, 8, 0)
        torch.manual_seed(2)
        samples = model.generate_data(8, 4)
        runs.append((critic, generator, grads, samples))
    critic_a, generator_a, grads_a, samples_a = runs[0]
    critic_b, generator_b, grads_b, samples_b = runs[1]
    assert critic_a == critic_b and generator_a == generator_b
    assert all(torch.equal(a, b) for a, b in zip(grads_a, grads_b))
    assert torch.equal(samples_a, samples_b)
    assert ours.losses == [(8, *critic_b, *generator_b)]
    # Their `train`, from the same weights, seed and shuffles.
    ours.condition = None
    for model in (theirs, ours):
        torch.manual_seed(3)
        loaders = curriculum_loaders(design, lengths=(4, 8), batch_size=16)
        assert model.train(loaders, max_generator_steps=9) == 9
    for a, b in ((theirs.G, ours.G), (theirs.D, ours.D)):
        assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))
    assert len(ours.losses) == 10 and len(LOSS_COLUMNS) == len(ours.losses[0])


# V3: layout round trip on the real data.


@pytest.fixture(scope="module")
def real():
    """The data module of the build and its layout."""
    ds = tdm.data_module(DATA_DIR)
    return ds, ChannelLayout.from_data_module(ds)


@needs_data
def test_the_design_round_trip_gives_the_real_tensors(real):
    ds, layout = real
    x_s, x_t, lengths, *_ = ds.train_dataset[:]
    design, condition = training_tensors(ds, layout)
    types = data_types(layout)
    model = ConditionedHealthGym(
        Hyper002_Epochs=1,
        **HYPERPARAMETERS,
        data_types=types,
        correlation_real=hg.correlation(design),
        device="cpu",
    )
    widths = (
        tuple(design.shape[1:]),
        hg.validate_dtype(types),
        int(types["embedding_size"].sum()),
        model.D.linear1.in_features,
        condition.size(-1),
    )
    sizes = tuple(
        sum(p.numel() for p in net.parameters()) for net in (model.G, model.D)
    )
    data = from_design(design, layout)
    exact = torch.equal(data, layout.encode(x_s, x_t, lengths))
    x_s_back, x_t_back = layout.read_back(data, lengths)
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
    real_frame = ds.sample_to_df(x_s, x_t, lengths)
    back_frame = ds.sample_to_df(x_s_back, x_t_back, lengths)
    continuous = [layout.names[i] for i in layout.numerical]
    rest = [c for c in real_frame if c not in continuous]
    frames_equal = (
        real_frame.shape == back_frame.shape
        and real_frame[rest].equals(back_frame[rest])
        and np.allclose(real_frame[continuous], back_frame[continuous], rtol=1e-5)
    )
    # Every block is one-hot; past a patient's length, each item block is at class 0
    # and the continuous temporal channels are 0.
    past = torch.arange(layout.max_visits) >= lengths.view(-1, 1)
    start, one_hot, padded_at_zero = len(layout.numerical), True, True
    for i in layout.categorical:
        block = design[..., start : start + layout.classes[i]]
        one_hot &= bool(
            (block.sum(dim=-1) == 1).all() and ((block == 0) | (block == 1)).all()
        )
        if i >= s:
            padded_at_zero &= bool((block[past][:, 0] == 1).all())
        start += layout.classes[i]
    temporal_reals = [k for k, i in enumerate(layout.numerical) if i >= s]
    padded_at_zero &= not design[past][:, temporal_reals].any()
    assert [
        widths == ((31, 172), 172, 152, 158, 6),
        sizes == (341_932, 301_985),
        exact,
        codes_exact,
        error <= 1e-6,
        frames_equal,
        one_hot,
        padded_at_zero,
    ] == [True] * 8


# V4: the same inputs as TimeDiff on the real data.


@needs_data
@needs_timediff
def test_the_inputs_are_timediffs(real):
    ds, layout = real
    design, condition = training_tensors(ds, layout)
    dataset = tdm.training_dataset(ds, layout)
    conditions_equal = torch.equal(condition, dataset.condition.transpose(1, 2))
    codes = dataset.data[:, layout.categorical].long()
    blocks = [F.one_hot(codes[:, j], k) for j, k in enumerate(layout.num_classes)]
    reals = len(layout.numerical)
    one_hot_equal = torch.equal(
        design[..., reals:], torch.cat([b.float() for b in blocks], dim=-1)
    )
    values = tdm.denormalise(dataset.data, dataset.min, dataset.max, layout)
    error = (
        (design[..., :reals] - values[:, layout.numerical].transpose(1, 2)).abs().max()
    )
    # Each loader row is the first visits of one training patient: none is spliced.
    samples = torch.cat([design, condition], dim=-1)
    loaders = curriculum_loaders(samples)
    rungs_whole = True
    for length, loader in loaders.items():
        patients = {p.numpy().tobytes() for p in samples[:, :length]}
        batches = [batch for batch, _ in loader]
        rungs_whole &= len(batches) == len(samples) // 256 and all(
            len(batch) == 256 and all(p.numpy().tobytes() in patients for p in batch)
            for batch in batches
        )
    assert [
        conditions_equal,
        one_hot_equal,
        error.item() <= 1e-6,
        sorted(loaders) == list(LADDER),
        rungs_whole,
    ] == [True] * 5


# V6: the condition reaches both networks, and only them.


def test_the_condition_reaches_both_networks_and_not_the_penalty(monkeypatch):
    design, condition = tensors(16)
    other = tensors(16, seed=1)[1]
    assert not torch.equal(condition, other)
    model = small_model(design)
    outputs, scores = [], []
    for c in (condition, other):
        model.condition = c
        torch.manual_seed(1)
        outputs.append(model.generate_data(8, 16))
        scores.append(model.D(design))
    assert not torch.equal(*outputs) and not torch.equal(*scores)

    seen = {"correlation": []}
    grad, correlation = hg.autograd.grad, hg.correlation

    def spy_grad(outputs, inputs, **kwargs):
        seen["inputs"], seen["condition"] = inputs, model.condition
        return grad(outputs=outputs, inputs=inputs, **kwargs)

    def spy_correlation(x, *args, **kwargs):
        seen["correlation"].append(x.size(-1))
        return correlation(x, *args, **kwargs)

    monkeypatch.setattr(hg, "autograd", SimpleNamespace(grad=spy_grad))
    monkeypatch.setattr(hg, "correlation", spy_correlation)
    model._critic_train_iteration(torch.cat([design, condition], dim=-1))
    model._generator_train_iteration(8)
    width = design.size(-1)
    # The penalty's gradient is taken w.r.t. the interpolated data alone, with the
    # batch's condition fixed.
    assert seen["inputs"].shape == (16, 8, width)
    assert torch.equal(seen["condition"], condition)
    assert seen["correlation"] == [width]
    assert model.correlation_real.shape == (width, width)
    for misshaped in (condition[..., :5], condition[:8], condition[:, :4], None):
        model.condition = misshaped
        with pytest.raises(ValueError, match="condition"):
            model.generate_data(8, 16)


# V7: it can learn a condition.

# Generator updates; 600 already put the event on time for 99.8% of the samples.
V7_STEPS = 800


def test_it_learns_to_put_an_event_where_the_condition_asks():
    # One event; a two-class channel equal to the event channel and a continuous one
    # raised at the event visit. Their trainer and hyperparameters, at small widths.
    steps = 8
    layout = ChannelLayout(("level", "flag"), (0, 2), n_static=0, max_visits=steps)

    def patients(n, seed):
        g = torch.Generator().manual_seed(seed)
        visit = torch.randint(0, steps, (n,), generator=g)
        at = (torch.arange(steps) == visit.view(-1, 1)).float()
        first = torch.full((n, 5), torch.nan)
        first[:, 0] = visit.float()
        return torch.stack([0.1 + 0.8 * at, at], dim=1), first

    data, first = patients(2048, 0)
    design = to_design(data, layout)
    condition = condition_channels(first, torch.full((2048,), steps), steps)
    hyperparameters = dict(
        HYPERPARAMETERS, Hyper001_BatchSize=64, Hyper006_ID=16, Hyper007_HD=32
    )
    torch.manual_seed(0)
    model = ConditionedHealthGym(
        Hyper002_Epochs=10**6,
        **hyperparameters,
        data_types=data_types(layout),
        correlation_real=hg.correlation(design),
        device="cpu",
    )
    samples = torch.cat([design, condition.transpose(1, 2)], dim=-1)
    loaders = curriculum_loaders(samples, lengths=(steps,), batch_size=64)
    model.train(loaders, max_generator_steps=V7_STEPS)

    _, asked = patients(512, 1)

    def on_time(request):
        _, x_t, _ = sample_patients(
            model.G, 16, layout, request, torch.full((512,), steps), seed=0
        )
        flag = (x_t[:, :, 1] == 1).float().argmax(dim=1)
        level = x_t[:, :, 0].argmax(dim=1)
        return [(v == asked[:, 0]).float().mean().item() for v in (flag, level)]

    assert min(on_time(asked)) >= 0.9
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


def test_read_back_takes_the_shared_rules_and_ties_to_the_first_class():
    design = to_design(GENERATED, LAYOUT_8)
    # The continuous channels, then the blocks of sex, site and P1.
    assert design.shape == (3, 5, 2 + 2 + 4 + 6)
    assert torch.equal(from_design(design, LAYOUT_8), GENERATED)
    x_s, x_t = LAYOUT_8.read_back(from_design(design, LAYOUT_8), LENGTHS)
    # Site: classes 1 and 2 tie in the first patient; the smaller code wins.
    expected = torch.tensor([[0.4, 0.0, 1.0], [0.5, 1.0, 3.0], [0.2, 0.0, 0.0]])
    assert torch.allclose(x_s, expected)
    assert torch.equal(x_t[0, :3], GENERATED[0, 3:, :3].T)
    # Within a block, equally likely classes read as the first of them.
    soft = design.clone()
    soft[0, 0, 4:8] = torch.tensor([0.3, 0.3, 0.2, 0.2])
    soft[0, 1, 4:8] = torch.tensor([0.1, 0.4, 0.4, 0.1])
    soft[0, 2, 8:14] = torch.full((6,), 1 / 6)
    data = from_design(soft, LAYOUT_8)
    assert data[0, 2, :2].tolist() == [0, 1] and data[0, 3, 2] == 0


# V10 and V12: checkpoints.


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    """A model after 5 generator updates on invented patients, its state dicts saved
    as the training script saves them, with a config."""
    design, condition = tensors(64)
    model = small_model(design)
    loaders = curriculum_loaders(
        torch.cat([design, condition], dim=-1), lengths=(4, 8), batch_size=16
    )
    model.train(loaders, max_generator_steps=5)
    path = tmp_path_factory.mktemp("healthgym")
    G_path, D_path = checkpoint_paths(path, "invented")
    torch.save(model.G.state_dict(), G_path)
    torch.save(model.D.state_dict(), D_path)
    config = {
        "layout": dataclasses.asdict(LAYOUT),
        "hyperparameters": SMALL,
    }
    (path / "config_invented.json").write_text(json.dumps(config))
    return model, path, design, condition


def test_the_reloaded_generator_samples_as_the_trained_one(trained):
    model, path, _, _ = trained
    loaded = load_trained(path, "invented", device="cpu")
    assert loaded.layout == LAYOUT and loaded.noise_width == SMALL["Hyper006_ID"]
    assert not loaded.generator.training
    _, _, lengths, first = invented(8, seed=2)

    def generator_states():
        cuda = [torch.cuda.get_rng_state()] if torch.cuda.is_available() else []
        return [torch.get_rng_state(), *cuda]

    def sample(G, noise_width, caller_seed, seed=3):
        # The draws depend on `seed` only, and the caller's generators are left alone.
        torch.manual_seed(caller_seed)
        states = generator_states()
        samples = sample_patients(G, noise_width, LAYOUT, first, lengths, seed=seed)
        assert all(torch.equal(a, b) for a, b in zip(states, generator_states()))
        return samples

    in_memory = sample(model.G, SMALL["Hyper006_ID"], 10)
    reloaded = sample(loaded.generator, loaded.noise_width, 11)
    assert all(torch.equal(a, b) for a, b in zip(in_memory, reloaded))
    assert not torch.equal(in_memory[2], sample(model.G, 8, 10, seed=4)[2])
    # The patients are read back by `ChannelLayout.read_back` (V8).
    x_s, x_t = LAYOUT.read_back(in_memory[2], lengths)
    assert torch.equal(in_memory[0], x_s) and torch.equal(in_memory[1], x_t)


def test_checkpoints_hold_no_condition_and_it_is_cleared(trained):
    model, path, design, condition = trained
    types = data_types(LAYOUT)
    hidden, noise = SMALL["Hyper007_HD"], SMALL["Hyper006_ID"]
    # Their networks' keys and shapes; the generator reads 6 more inputs, as does
    # the critic's first linear.
    expected_G = shapes(hg.Generator(noise + 6, hidden, types).state_dict())
    expected_D = shapes(hg.Discriminator(hidden, types).state_dict())
    expected_D["linear1.weight"] = torch.Size(
        [hidden, int(types["embedding_size"].sum()) + 6]
    )
    G_path, D_path = checkpoint_paths(path, "invented")
    saved = [torch.load(p, weights_only=True) for p in (G_path, D_path)]
    assert [shapes(s) for s in saved] == [expected_G, expected_D]
    assert model.condition is None

    fresh = small_model(design)
    during = []
    fresh.D.register_forward_pre_hook(
        lambda m, args: during.append(
            (
                fresh.condition is not None,
                shapes(fresh.G.state_dict()),
                shapes(fresh.D.state_dict()),
            )
        )
    )
    samples = torch.cat([design, condition], dim=-1)
    fresh.train(curriculum_loaders(samples, (8,), 16), max_generator_steps=2)
    assert during and all(state == (True, expected_G, expected_D) for state in during)
    assert fresh.condition is None
    # A failed call: a condition column short, so the critic reads a block short.
    with pytest.raises(RuntimeError):
        fresh.train(curriculum_loaders(samples[..., :-1], (8,), 16))
    assert fresh.condition is None
    # Sampling passes the condition to the generator, setting none.
    _, _, lengths, first = invented(4, seed=5)
    sample_patients(fresh.G, noise, LAYOUT, first, lengths, seed=0)
    assert fresh.condition is None
