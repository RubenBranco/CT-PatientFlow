"""
Classifier-free guidance over the clinical event condition.

Both conditioned fields read the events as tokens, so the null condition is one more
event class: a row ``[NULL, PAD, ...]`` at position 0. Training with `drop_events`
teaches it; sampling then mixes the conditional and null velocities with `guided`.

Null modes at sampling:

- ``"zeros"``: the submitted sampler. The static field gets a zero vector in place of
  the pooled events; the temporal field gets zero event embeddings and a zero static
  latent. The submitted models never saw these inputs in training.
- ``"token"``: the learned null token. The temporal field keeps the static latent, so
  guidance acts on the events only.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Tuple

import torch
import torchdiffeq
from torch import Tensor, nn

from ct_patientflow.models.vec_fields import MLP, TransformerVecField
from ct_patientflow.paths import RESULTS_DIR

NULL_MODES = ("zeros", "token")
# The paper's models, in ``$CT_PFLOW_RESULTS/models``, and its sampler: the defaults of
# the generators and of ``run_adherence.py``. The conditioned model (seed 42, condition
# dropout 0.1) samples with the learned null token at gamma 4, the unconditioned one at
# gamma 1. The submitted models are read through explicit arguments.
PAPER_MODELS_DIR = RESULTS_DIR / "models"
PAPER_VERSION = "null_p0.1_s42"
PAPER_UNCONDITIONED_VERSION = "uncond_s42"
PAPER_VAE = PAPER_MODELS_DIR / "vae_final.pt"
PAPER_NULL = "token"
PAPER_GAMMA = 4.0
PAPER_UNCONDITIONED_GAMMA = 1.0


def model_config(models_dir: Path, version: str) -> dict:
    """
    Returns a model's training config, ``config_{version}.json`` in `models_dir`, or
    an empty dict if there is none (as for the submitted model).
    """
    config_path = Path(models_dir) / f"config_{version}.json"
    return json.loads(config_path.read_text()) if config_path.exists() else {}


def trained_examples(models_dir: Path, version: str) -> str:
    """
    Returns the training examples of a conditioned model, ``"prefixes"`` or
    ``"full"`` (``--examples`` of the training script), from its config:
    ``"prefixes"`` without a config (the submitted model) or without the key (models
    trained before the option).
    """
    return model_config(models_dir, version).get("examples", "prefixes")


def null_class(padding_cls: int) -> int:
    """
    Returns the null event class, one past the padding class: the event table then has
    ``null_class(padding_cls) + 1`` rows.
    """
    return padding_cls + 1


def null_events(
    n: int, width: int, null_cls: int, padding_cls: int, device=None
) -> Tuple[Tensor, Tensor]:
    """
    Returns `n` null rows of `width` tokens: the events ``[NULL, PAD, ...]`` and their
    positions, all 0. Both are long tensors of shape (n, width).
    """
    events = torch.full((n, width), padding_cls, dtype=torch.long, device=device)
    events[:, 0] = null_cls
    return events, torch.zeros((n, width), dtype=torch.long, device=device)


def drop_events(
    events: Tensor,
    events_idx: Tensor,
    p: float,
    null_cls: int,
    padding_cls: int,
    generator: torch.Generator,
) -> Tuple[Tensor, Tensor]:
    """
    Replaces each patient's events and positions by the null row with probability `p`.

    The draws come from `generator` only, so every other random number in training is
    the same whatever `p` is. The inputs are not modified.
    """
    drop = torch.rand(events.size(0), generator=generator, device=generator.device) < p
    drop = drop.to(events.device).unsqueeze(1)
    null, null_idx = null_events(
        events.size(0), events.size(1), null_cls, padding_cls, events.device
    )
    return torch.where(drop, null, events), torch.where(drop, null_idx, events_idx)


def guided(v_cond: Tensor, v_null: Tensor, gamma: float) -> Tensor:
    """
    Returns the guided velocity, in the submitted sampler's arithmetic order.
    """
    return gamma * v_cond + (1 - gamma) * v_null


@dataclass
class ConditionedModels:
    """The modules of a conditioned model, its training config and its null class."""

    events_embeddings: nn.Embedding
    net_static: MLP
    net_temporal: TransformerVecField
    null_cls: Optional[int]
    config: dict


def load_conditioned(
    models_dir: Path, version: str, device, null_mode: str
) -> ConditionedModels:
    """
    Loads a conditioned model saved as the training script (and the training notebook
    of the submitted version, commit c7d4e0a) do, in eval mode, with its ``config_{version}.json`` when present. `null_cls` is the null
    class of a model trained with condition dropout (``p_uncond > 0`` in its config),
    None otherwise: the submitted model has no config, and a model trained with
    ``p_uncond = 0`` never updates the null row.

    Raises:
        `ValueError`: If `null_mode` is ``"token"`` and the model has no trained null
            class, or if the configured null class is outside the event table.
    """
    models_dir = Path(models_dir)
    config = model_config(models_dir, version)
    null_cls = config.get("null_cls") if config.get("p_uncond", 0) > 0 else None
    if null_mode == "token" and null_cls is None:
        raise ValueError(
            f'Null mode "token" needs a model trained with condition dropout'
            f" (p_uncond > 0 and a null class in {models_dir}/config_{version}.json)"
        )

    def load(name: str) -> nn.Module:
        path = models_dir / f"{name}_{version}.pt"
        module = torch.load(path, map_location=device, weights_only=False)
        return module.eval().to(device)

    events_embeddings = load("events_embeddings")
    net_static = load("net_static")
    net_temporal = load("net_temporal")
    if null_cls is not None and null_cls >= events_embeddings.num_embeddings:
        raise ValueError(
            f"Null class {null_cls} is outside the event table"
            f" ({events_embeddings.num_embeddings} rows)"
        )
    return ConditionedModels(
        events_embeddings, net_static, net_temporal, null_cls, config
    )


def static_velocity(
    net_static: MLP,
    events: Tensor,
    events_idx: Tensor,
    gamma: float,
    null_mode: str,
    null_cls: Optional[int] = None,
) -> Callable[[Tensor, Tensor], Tensor]:
    """
    Returns the guided velocity ``f(t, x)`` of the static field, for
    `torchdiffeq.odeint`. At ``gamma == 1`` the null pass is skipped.
    """
    null, null_idx = None, None
    if null_mode == "token":
        null, null_idx = null_events(
            *events.shape, null_cls, net_static.event_padding_cls, events.device
        )

    def velocity(t: Tensor, x: Tensor) -> Tensor:
        x_t = torch.concat((x, t.repeat(x.size(0), 1)), dim=1)
        v_cond = net_static(x_t, events=events, events_idx=events_idx)
        if gamma == 1:
            return v_cond
        return guided(v_cond, net_static(x_t, events=null, events_idx=null_idx), gamma)

    return velocity


def temporal_velocity(
    net_temporal: TransformerVecField,
    z_static: Tensor,
    events: Tensor,
    events_idx: Tensor,
    seq_sizes: Tensor,
    gamma: float,
    null_mode: str,
    null_cls: Optional[int] = None,
) -> Callable[[Tensor, Tensor], Tensor]:
    """
    Returns the guided velocity ``f(t, x)`` of the temporal field given the static
    latent `z_static`, for `torchdiffeq.odeint`. At ``gamma == 1`` the null pass is
    skipped.
    """
    if null_mode == "token":
        tokens, tokens_idx = null_events(
            *events.shape, null_cls, net_temporal.events_padding_cls, events.device
        )
        null = dict(conditional_static=z_static, events=tokens, events_idx=tokens_idx)
    else:
        null = dict(
            conditional_static=None,
            events=None,
            events_idx=torch.zeros(events.shape, device=events.device),
            null_vector_event_size=events.size(1),
        )

    def velocity(t: Tensor, x: Tensor) -> Tensor:
        v_cond = net_temporal(t, x, z_static, events, events_idx, seq_sizes=seq_sizes)
        if gamma == 1:
            return v_cond
        return guided(v_cond, net_temporal(t, x, seq_sizes=seq_sizes, **null), gamma)

    return velocity


@torch.no_grad()
def solve(
    models: ConditionedModels,
    z_static0: Tensor,
    z_temporal0: Tensor,
    events: Tensor,
    events_idx: Tensor,
    seq_sizes: Tensor,
    gamma: float,
    null_mode: str,
) -> Tuple[Tensor, Tensor]:
    """
    Solves the static field from `z_static0`, then the temporal field from
    `z_temporal0` given the static result, both guided, and returns the two final
    states (the latents to decode).
    """
    # The submitted sampler's settings.
    ode_times = torch.linspace(0, 1, 100).to(z_static0.device)
    options = dict(atol=1e-4, rtol=1e-4, method="dopri5")
    static = static_velocity(
        models.net_static, events, events_idx, gamma, null_mode, models.null_cls
    )
    z_static = torchdiffeq.odeint(static, z_static0, ode_times, **options)[-1]
    temporal = temporal_velocity(
        models.net_temporal,
        z_static,
        events,
        events_idx,
        seq_sizes,
        gamma,
        null_mode,
        models.null_cls,
    )
    z_temporal = torchdiffeq.odeint(temporal, z_temporal0, ode_times, **options)[-1]
    return z_static, z_temporal
