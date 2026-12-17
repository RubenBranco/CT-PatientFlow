"""Tests for ct_patientflow/guidance.py on invented events and small CPU fields."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from ct_patientflow import paths
from ct_patientflow.guidance import (
    ConditionedModels,
    drop_events,
    guided,
    load_conditioned,
    null_class,
    null_events,
    solve,
    static_velocity,
    temporal_velocity,
    trained_examples,
)
from ct_patientflow.models import transformer
from ct_patientflow.models.vec_fields import MLP, TransformerVecField

NO_EVENT, PAD = 5, 6
NULL = null_class(PAD)
DIM = 16
SEQ_LEN = 6


def random_events(n: int, width: int, seed: int = 0):
    """Rows of real event classes and padding, never the null class."""
    gen = torch.Generator().manual_seed(seed)
    events = torch.randint(0, PAD + 1, (n, width), generator=gen)
    events_idx = torch.randint(0, 2 * SEQ_LEN, (n, width), generator=gen)
    return events, events_idx


# Two patients with events, one without (one NO_EVENT token at 2 x length).
EVENTS = torch.tensor([[0, 3, PAD], [NO_EVENT, PAD, PAD], [1, 2, 4]])
EVENTS_IDX = torch.tensor([[1, 4, 0], [2 * 5, 0, 0], [0, 2, 3]])
SEQ_SIZES = torch.tensor([4, 5, SEQ_LEN])


@pytest.fixture(autouse=True)
def cpu_attention(monkeypatch):
    """
    Swaps the xformers kernel, which needs CUDA, for PyTorch's attention. The model's
    own non-xformers path cannot run here: it calls `view` on a transposed tensor.
    """

    def attention(query, key, value, attn_bias):
        # xformers layout (batch, seq, heads, head_dim) and default scale.
        out = F.scaled_dot_product_attention(
            *(a.transpose(1, 2) for a in (query, key, value)), attn_mask=attn_bias
        )
        return out.transpose(1, 2).contiguous()

    monkeypatch.setattr(transformer, "memory_efficient_attention", attention)


@pytest.fixture(scope="module")
def fields():
    """Small static and temporal fields sharing an 8-row event table."""
    torch.manual_seed(0)
    table = nn.Embedding(NULL + 1, DIM, padding_idx=PAD)
    net_static = MLP(
        DIM,
        embedding_layer=table,
        events_dim=DIM,
        out_dim=DIM,
        hidden_dim=32,
        num_hidden_layers=1,
        time_varying=True,
        event_padding_cls=PAD,
    ).eval()
    net_temporal = TransformerVecField(
        input_dim=DIM,
        transformer_encoder_n_heads=2,
        transformer_encoder_dim_forward=32,
        transformer_encoding_n_layers=2,
        time_embedding_size=DIM,
        causal=True,
        embedding_layer=table,
        events_dim=DIM,
        events_padding_cls=PAD,
        use_xformers_attn=True,
    ).eval()
    return table, net_static, net_temporal


@pytest.fixture(scope="module")
def latents():
    gen = torch.Generator().manual_seed(1)
    n = EVENTS.size(0)
    return (
        torch.tensor(0.3),
        torch.randn(n, DIM, generator=gen),
        torch.randn(n, SEQ_LEN, DIM, generator=gen),
    )


def test_null_events():
    events, events_idx = null_events(3, 4, NULL, PAD)
    assert events.dtype == events_idx.dtype == torch.long
    assert events.tolist() == [[NULL, PAD, PAD, PAD]] * 3
    assert events_idx.tolist() == [[0] * 4] * 3


def test_drop_events_p0_is_identity():
    events, events_idx = random_events(100, 5)
    gen = torch.Generator().manual_seed(0)
    out, out_idx = drop_events(events, events_idx, 0.0, NULL, PAD, gen)
    assert torch.equal(out, events) and torch.equal(out_idx, events_idx)


def test_drop_events_p1_gives_null_rows():
    events, events_idx = random_events(100, 5)
    before = events.clone(), events_idx.clone()
    gen = torch.Generator().manual_seed(0)
    out, out_idx = drop_events(events, events_idx, 1.0, NULL, PAD, gen)
    null, null_idx = null_events(100, 5, NULL, PAD)
    assert torch.equal(out, null) and torch.equal(out_idx, null_idx)
    assert torch.equal(events, before[0]) and torch.equal(events_idx, before[1])


def test_drop_rate():
    n, p = 10_000, 0.1
    events, events_idx = random_events(n, 5)
    gen = torch.Generator().manual_seed(0)
    out, out_idx = drop_events(events, events_idx, p, NULL, PAD, gen)
    dropped = out[:, 0] == NULL
    kept = ~dropped
    assert torch.equal(out[kept], events[kept])
    assert torch.equal(out_idx[kept], events_idx[kept])
    assert (out_idx[dropped] == 0).all()
    # 5 standard errors of a binomial proportion.
    assert abs(dropped.float().mean().item() - p) < 5 * (p * (1 - p) / n) ** 0.5


def test_main_stream_does_not_depend_on_p():
    events, events_idx = random_events(64, 5)

    def next_draws(p):
        torch.manual_seed(0)
        if p is not None:
            gen = torch.Generator().manual_seed(1)
            drop_events(events, events_idx, p, NULL, PAD, gen)
        return torch.rand(8)

    baseline = next_draws(None)
    for p in (0.0, 0.1, 1.0):
        assert torch.equal(next_draws(p), baseline)


def test_guided():
    gen = torch.Generator().manual_seed(0)
    v_cond, v_null = torch.randn(2, 4, 3, generator=gen)
    assert torch.equal(guided(v_cond, v_null, 1.0), v_cond)


@torch.no_grad()
def test_fields_accept_null_rows(fields, latents):
    """Null rows give finite velocities that do not depend on the padding width."""
    _, net_static, net_temporal = fields
    t, x_static, x_temporal = latents
    x_t = torch.concat((x_static, t.repeat(x_static.size(0), 1)), dim=1)
    v_static, v_temporal = [], []
    for width in (1, 3, 7):
        null, null_idx = null_events(3, width, NULL, PAD)
        v_static.append(net_static(x_t, events=null, events_idx=null_idx))
        v_temporal.append(
            net_temporal(t, x_temporal, x_static, null, null_idx, seq_sizes=SEQ_SIZES)
        )
    for v in v_static + v_temporal:
        assert torch.isfinite(v).all()
    for v in v_static[1:]:
        torch.testing.assert_close(v, v_static[0])
    for v in v_temporal[1:]:
        torch.testing.assert_close(v, v_temporal[0])


@torch.no_grad()
def test_zeros_mode_reproduces_submitted_sampler(fields, latents):
    """The closures of the submitted generators, verbatim, give the same bits."""
    _, net_static, net_temporal = fields
    t, x_static, x_temporal = latents
    gamma = 2.0
    events, events_idx = EVENTS, EVENTS_IDX

    def submitted_static(t, x):
        return gamma * net_static(
            torch.concat((x, t.repeat(x.size(0), 1)), dim=1),
            events=events,
            events_idx=events_idx,
        ) + (1 - gamma) * net_static(
            torch.concat((x, t.repeat(x.size(0), 1)), dim=1),
            events=None,
            events_idx=None,
        )

    def submitted_temporal(t, x):
        return gamma * net_temporal(
            t, x, x_static, events, events_idx, seq_sizes=SEQ_SIZES
        ) + (1 - gamma) * net_temporal(
            t,
            x,
            conditional_static=None,
            events=None,
            events_idx=torch.zeros((x.size(0), events.size(1))),
            null_vector_event_size=events.size(1),
            seq_sizes=SEQ_SIZES,
        )

    static = static_velocity(net_static, events, events_idx, gamma, "zeros")
    temporal = temporal_velocity(
        net_temporal, x_static, events, events_idx, SEQ_SIZES, gamma, "zeros"
    )
    assert torch.equal(static(t, x_static), submitted_static(t, x_static))
    assert torch.equal(temporal(t, x_temporal), submitted_temporal(t, x_temporal))


@torch.no_grad()
def test_gamma_one_skips_null_pass(fields, latents):
    _, net_static, net_temporal = fields
    t, x_static, x_temporal = latents
    calls = []
    hooks = [
        net.register_forward_hook(lambda *_: calls.append(1))
        for net in (net_static, net_temporal)
    ]
    static = static_velocity(net_static, EVENTS, EVENTS_IDX, 1.0, "token", NULL)(
        t, x_static
    )
    temporal = temporal_velocity(
        net_temporal, x_static, EVENTS, EVENTS_IDX, SEQ_SIZES, 1.0, "token", NULL
    )(t, x_temporal)
    for hook in hooks:
        hook.remove()
    assert len(calls) == 2
    x_t = torch.concat((x_static, t.repeat(x_static.size(0), 1)), dim=1)
    assert torch.equal(static, net_static(x_t, events=EVENTS, events_idx=EVENTS_IDX))
    assert torch.equal(
        temporal,
        net_temporal(t, x_temporal, x_static, EVENTS, EVENTS_IDX, seq_sizes=SEQ_SIZES),
    )


@torch.no_grad()
def test_token_mode_uses_null_rows(fields, latents):
    _, net_static, net_temporal = fields
    t, x_static, x_temporal = latents
    gamma = 2.0
    null, null_idx = null_events(3, EVENTS.size(1), NULL, PAD)
    x_t = torch.concat((x_static, t.repeat(x_static.size(0), 1)), dim=1)
    expected_static = guided(
        net_static(x_t, events=EVENTS, events_idx=EVENTS_IDX),
        net_static(x_t, events=null, events_idx=null_idx),
        gamma,
    )
    expected_temporal = guided(
        net_temporal(t, x_temporal, x_static, EVENTS, EVENTS_IDX, seq_sizes=SEQ_SIZES),
        net_temporal(t, x_temporal, x_static, null, null_idx, seq_sizes=SEQ_SIZES),
        gamma,
    )
    static = static_velocity(net_static, EVENTS, EVENTS_IDX, gamma, "token", NULL)
    temporal = temporal_velocity(
        net_temporal, x_static, EVENTS, EVENTS_IDX, SEQ_SIZES, gamma, "token", NULL
    )
    assert torch.equal(static(t, x_static), expected_static)
    assert torch.equal(temporal(t, x_temporal), expected_temporal)


@pytest.mark.parametrize("null_mode", ["zeros", "token"])
def test_solve_returns_final_latents(fields, latents, null_mode):
    table, net_static, net_temporal = fields
    _, z_static0, z_temporal0 = latents
    models = ConditionedModels(table, net_static, net_temporal, NULL, {})
    z_static, z_temporal = solve(
        models, z_static0, z_temporal0, EVENTS, EVENTS_IDX, SEQ_SIZES, 2.0, null_mode
    )
    assert z_static.shape == z_static0.shape
    assert z_temporal.shape == z_temporal0.shape
    assert torch.isfinite(z_static).all() and torch.isfinite(z_temporal).all()
    assert not torch.equal(z_static, z_static0)


@pytest.fixture
def saved_model(fields, tmp_path):
    """The small fields saved as the training script does, under version "v"."""
    table, net_static, net_temporal = fields
    for module, prefix in (
        (table, "events_embeddings"),
        (net_static, "net_static"),
        (net_temporal, "net_temporal"),
    ):
        torch.save(module, tmp_path / f"{prefix}_v.pt")
    return tmp_path


def write_config(models_dir, **config):
    (models_dir / "config_v.json").write_text(json.dumps(config))


def test_load_conditioned_without_config(saved_model):
    models = load_conditioned(saved_model, "v", "cpu", "zeros")
    assert models.null_cls is None and models.config == {}
    assert not models.net_static.training and not models.net_temporal.training
    with pytest.raises(ValueError, match="condition dropout"):
        load_conditioned(saved_model, "v", "cpu", "token")


def test_load_conditioned_trained_null_token(saved_model):
    write_config(saved_model, p_uncond=0.1, null_cls=NULL)
    for null_mode in ("zeros", "token"):
        assert load_conditioned(saved_model, "v", "cpu", null_mode).null_cls == NULL


def test_load_conditioned_untrained_null_token(saved_model):
    """Without dropout the null row never gets a gradient: no null class."""
    write_config(saved_model, p_uncond=0.0, null_cls=NULL)
    assert load_conditioned(saved_model, "v", "cpu", "zeros").null_cls is None
    with pytest.raises(ValueError, match="condition dropout"):
        load_conditioned(saved_model, "v", "cpu", "token")


def test_load_conditioned_null_class_outside_table(saved_model):
    write_config(saved_model, p_uncond=0.1, null_cls=NULL + 1)
    with pytest.raises(ValueError, match="outside the event table"):
        load_conditioned(saved_model, "v", "cpu", "token")


def test_trained_examples_are_prefixes_unless_the_config_says_full(tmp_path):
    assert trained_examples(tmp_path, "v") == "prefixes"  # the submitted model
    write_config(tmp_path, p_uncond=0.1, null_cls=NULL)
    assert trained_examples(tmp_path, "v") == "prefixes"
    write_config(tmp_path, p_uncond=0.1, null_cls=NULL, examples="full")
    assert trained_examples(tmp_path, "v") == "full"


# The generators sample the paper's models by default.
@pytest.mark.parametrize(
    "script, version, gamma",
    [
        ("generate_datasets_conditioned_random", "null_p0.1_s42", 4.0),
        ("generate_datasets_conditioned_random_stratified", "null_p0.1_s42", 4.0),
        ("generate_datasets_unconditioned", "uncond_s42", 1.0),
    ],
)
def test_generators_default_to_the_papers_models(script, version, gamma, monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "evaluation_notebooks"
    monkeypatch.syspath_prepend(str(scripts))  # they import run_prognosis
    spec = importlib.util.spec_from_file_location(script, scripts / f"{script}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(sys, "argv", [script, "--gens-dir", "gens"])
    args = module.parse_args()
    models = paths.RESULTS_DIR / "models"
    assert (args.models_dir, args.version, args.vae, args.gamma) == (
        models,
        version,
        models / "vae_final.pt",
        gamma,
    )
    assert args.data_dir == paths.BUILD_DIR
    assert getattr(args, "null", "token") == "token"
