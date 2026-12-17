"""
Adapter for TimeDiff (Tian et al., JAMIA 2024, doi 10.1093/jamia/ocae229) as a
conditioned baseline.

TimeDiff's repository has no licence, so none of it is in ours:
``third_party/fetch_timediff.sh`` clones it at `TIMEDIFF_COMMIT` into
``third_party/TimeDiff`` (git-ignored; ``TIMEDIFF_DIR`` overrides the location) and
`load_timediff` imports from the clone after checking the SHA-256 of its core files.
Their files are never edited, copied or patched; their loss, sampler and trainer run
unchanged.

Each patient is one tensor of `ChannelLayout` channels by ``max_visits`` visits: the
data module's static features repeated at every visit (TimeDiff's own way of adding
age), then its temporal features, past the patient's length the data module's zeros
(class 0 for the items). TimeDiff has no conditioning; the one change to its method
is a `ConditionedRNN` that appends condition channels (`condition_channels`: the
first visit of each event and whether each visit exists) to the input of their
``RNN`` denoiser. They are never noised, predicted or in the loss. With no condition
channel the model would be TimeDiff bit for bit.
"""

import functools
import hashlib
import importlib
import json
import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.data import Dataset

from ct_patientflow.adherence import EVENTS
from ct_patientflow.data import BrainteaserDataModuleWithEvents, CategoricalFeature

TIMEDIFF_COMMIT = "811e22d06ff521008b43fa80374506921d764c6c"
DEFAULT_TIMEDIFF_DIR = Path(__file__).resolve().parents[1] / "third_party" / "TimeDiff"
FETCH_COMMAND = "bash third_party/fetch_timediff.sh"
# SHA-256 of the core files at `TIMEDIFF_COMMIT`, by path in the clone.
CORE_SHA256 = {
    "models/ETDiff/mixed_diffusion.py": "476ae3b33d73ad44483c871bbdb8b99a1757bc55cbe96ff448f5006861a55d98",
    "models/ETDiff/blocks.py": "34885f4219d16b064853995097410d719564c968897e23fcd4fb1dfffe2d11f1",
    "models/ETDiff/et_diff.py": "92a5fb24f960038d88ae3988e71cee39be575dbaf29c1ef741cba439f63cfc54",
    "models/ETDiff/utils.py": "cd0379cc78aa85898b6d0c08f2ab04fd63bb9f9e4c9b3280650888dedabdd361",
}

DATA_SEED = 42  # data-module seed of every producer script
# Per visit: whether each event of `EVENTS` first occurs there, whether the visit exists.
CONDITION_CHANNELS = len(EVENTS) + 1
# The paper's (A.4.2) where it and their script differ: lambda, layers, bidirectional.
RNN_HYPERPARAMETERS = {
    "layers": 2,
    "model": "lstm",
    "dropout": 0.0,
    "bidirectional": True,
    "self_condition": False,
    "embed_dim": 64,
    "time_dim": 256,
}
DIFFUSION_HYPERPARAMETERS = {
    "timesteps": 1000,
    "beta_schedule": "cosine",
    "auto_normalize": True,
    "loss_lambda": 0.01,
}


class TimeDiffSourceError(RuntimeError):
    """The TimeDiff clone is missing or differs from the pinned commit."""


def timediff_dir() -> Path:
    """The clone: ``TIMEDIFF_DIR`` if set, else `DEFAULT_TIMEDIFF_DIR`."""
    return Path(os.environ.get("TIMEDIFF_DIR", DEFAULT_TIMEDIFF_DIR)).resolve()


def load_timediff(directory: Optional[Path] = None) -> SimpleNamespace:
    """
    TimeDiff's classes and functions from the clone in `directory` (default
    `timediff_dir`), after checking its core files against `CORE_SHA256`.

    The clone is appended to ``sys.path`` (never put first, where its top-level
    ``models``, ``data``, ``evaluate`` and ``helpers`` would shadow other packages),
    and each imported module must lie inside it.

    Returns:
        A namespace with their ``MixedDiffusion``, ``RNN``, ``ETDiff``,
        ``normalize_data``, ``replace_nan_with_mean`` and ``reverse_normalize``, our
        ``ConditionedMixedDiffusion`` and the clone's ``directory``.

    Raises:
        `TimeDiffSourceError`: if a core file is missing or differs, or a module was
            imported from elsewhere. The message gives `FETCH_COMMAND`.
    """
    return _load(Path(directory or timediff_dir()).resolve())


@functools.lru_cache(maxsize=None)
def _load(directory: Path) -> SimpleNamespace:
    for name, expected in CORE_SHA256.items():
        path = directory / name
        if not path.is_file():
            raise TimeDiffSourceError(
                f"TimeDiff not found at {directory} ({name} missing); fetch it with "
                f"`{FETCH_COMMAND}` or set TIMEDIFF_DIR"
            )
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise TimeDiffSourceError(
                f"{path} differs from TimeDiff at {TIMEDIFF_COMMIT}; remove the clone "
                f"and fetch it again with `{FETCH_COMMAND}`"
            )
    if str(directory) not in sys.path:
        sys.path.append(str(directory))
    modules = {
        name: importlib.import_module(f"models.ETDiff.{name}")
        for name in ("mixed_diffusion", "blocks", "et_diff", "utils")
    }
    for module in modules.values():
        if not Path(module.__file__).resolve().is_relative_to(directory):
            raise TimeDiffSourceError(
                f"{module.__name__} was imported from {module.__file__}, not from the "
                f"clone at {directory}; another `models` package comes first on "
                "sys.path"
            )
    utils = modules["utils"]
    mixed_diffusion = modules["mixed_diffusion"].MixedDiffusion
    return SimpleNamespace(
        MixedDiffusion=mixed_diffusion,
        ConditionedMixedDiffusion=_conditioned_diffusion(mixed_diffusion),
        RNN=modules["blocks"].RNN,
        ETDiff=modules["et_diff"].ETDiff,
        normalize_data=utils.normalize_data,
        replace_nan_with_mean=utils.replace_nan_with_mean,
        reverse_normalize=utils.reverse_normalize,
        directory=directory,
    )


@dataclass(frozen=True)
class ChannelLayout:
    """
    The data channels of a patient tensor (channels, `max_visits`): the static
    features (the first `n_static`, each repeated at every visit), then the temporal
    ones, in the data module's feature order. ``classes`` holds each channel's class
    count, 0 for a continuous one. Values are the data module's: class codes and
    scaled continuous values.
    """

    names: Tuple[str, ...]
    classes: Tuple[int, ...]
    n_static: int
    max_visits: int

    @classmethod
    def from_data_module(cls, ds: BrainteaserDataModuleWithEvents) -> "ChannelLayout":
        """The layout of a set-up data module's features (its static tensor's
        columns, then its temporal tensor's)."""
        static = list(ds.features.static_features())
        features = static + list(ds.features.temporal_features())
        return cls(
            names=tuple(f.name for f in features),
            classes=tuple(
                len(f.values) if isinstance(f, CategoricalFeature) else 0
                for f in features
            ),
            n_static=len(static),
            max_visits=ds.max_visits,
        )

    @property
    def numerical(self) -> List[int]:
        """The continuous channels (TimeDiff's ``numerical_features_indices``)."""
        return [i for i, k in enumerate(self.classes) if k == 0]

    @property
    def categorical(self) -> List[int]:
        """The categorical channels (TimeDiff's ``categorical_features_indices``)."""
        return [i for i, k in enumerate(self.classes) if k > 0]

    @property
    def num_classes(self) -> List[int]:
        """Class counts of the `categorical` channels."""
        return [k for k in self.classes if k > 0]

    @property
    def diffusion_channels(self) -> int:
        """``MixedDiffusion``'s ``channels``: data channels + categorical channels."""
        return len(self.classes) + len(self.categorical)

    @property
    def denoiser_width(self) -> int:
        """The denoiser's output width: one per continuous channel, one per class."""
        return len(self.numerical) + sum(self.num_classes)

    def encode(self, x_s: Tensor, x_t: Tensor, lengths: Tensor) -> Tensor:
        """
        Patient tensors from the data module's static (patients, statics), temporal
        (patients, `max_visits`, temporals) and length (patients,) tensors.

        Returns:
            Float tensor (patients, channels, `max_visits`).

        Raises:
            `ValueError`: if a length is outside 1..`max_visits`, a categorical value
                is not a code 0..classes-1, or a visit past a patient's length is not
                zero.
        """
        if (
            x_t.size(1) != self.max_visits
            or not ((1 <= lengths) & (lengths <= self.max_visits)).all()
        ):
            raise ValueError(
                f"x_t needs {self.max_visits} visits, lengths 1..{self.max_visits}"
            )
        static = x_s.unsqueeze(-1).expand(-1, -1, self.max_visits)
        data = torch.cat([static, x_t.transpose(1, 2)], dim=1).float().contiguous()
        codes = data[:, self.categorical]
        classes = torch.tensor(self.num_classes).view(1, -1, 1)
        if not ((codes >= 0) & (codes < classes) & (codes == codes.round())).all():
            raise ValueError("categorical values must be codes 0..classes-1")
        if x_t[_past(lengths, self.max_visits)].any():
            raise ValueError("visits past a patient's length must be zero")
        return data

    def read_back(self, data: Tensor, lengths: Tensor) -> Tuple[Tensor, Tensor]:
        """
        The data module's tensors from patient tensors `data` (patients, channels,
        `max_visits`), as `sample_to_df` reads them: a continuous static is its mean
        over the visits, a categorical static its most frequent class (ties to the
        smallest code); the temporal features are the first `lengths` visits, zero
        after.

        Returns:
            Float tensors (patients, statics) and (patients, longest length,
            temporals).
        """
        static = data[:, : self.n_static]
        x_s = static.mean(dim=-1)
        for i in [i for i in self.categorical if i < self.n_static]:
            counts = F.one_hot(static[:, i].long(), self.classes[i]).sum(dim=1)
            x_s[:, i] = counts.argmax(dim=-1).float()  # the first of tied maxima
        steps = int(lengths.max())
        x_t = data[:, self.n_static :, :steps].transpose(1, 2).clone()
        x_t[_past(lengths, steps)] = 0.0
        return x_s, x_t

    def drift_report(self, data: Tensor) -> Dict:
        """
        How far generated statics drift over the visits of patient tensors `data`:
        the share of patients with a categorical static not constant over the
        visits, and, per continuous static, the mean over patients of its standard
        deviation over the visits (population SD, on the data module's scale).
        """
        static = data[:, : self.n_static]
        categorical = [i for i in self.categorical if i < self.n_static]
        numerical = [i for i in self.numerical if i < self.n_static]
        varies = (static[:, categorical] != static[:, categorical, :1]).any(dim=-1)
        sd = static[:, numerical].std(dim=-1, correction=0).mean(dim=0)
        return {
            "patients": len(data),
            "categorical_not_constant": varies.any(dim=-1).float().mean().item(),
            "continuous_sd": {self.names[i]: s.item() for i, s in zip(numerical, sd)},
        }


def _past(lengths: Tensor, steps: int) -> Tensor:
    """Boolean (patients, `steps`): True at the visits past each patient's length."""
    return torch.arange(steps) >= lengths.view(-1, 1)


def condition_channels(first: Tensor, lengths: Tensor, max_visits: int) -> Tensor:
    """
    The condition channels of patients with events first at `first` and `lengths`
    visits.

    Args:
        first: the visit at which each event of `EVENTS` first occurs, NaN if never
            (patients, 5), as `first_visits` or ``run_adherence.real_prompts`` give
            it.
        lengths: long tensor (patients,), each 1..`max_visits`.
        max_visits: visits per patient tensor.

    Returns:
        Float tensor (patients, `CONDITION_CHANNELS`, `max_visits`): per event a
        channel that is 1 at its first visit, then a channel that is 1 at the visits
        before the length.

    Raises:
        `ValueError`: if a length is outside 1..`max_visits` or an event's first
            visit is not one of the patient's visits.
    """
    lengths = torch.as_tensor(lengths).long()
    if not ((1 <= lengths) & (lengths <= max_visits)).all():
        raise ValueError(f"lengths must be 1..{max_visits}")
    first = torch.as_tensor(first, dtype=torch.float32)
    if (
        (first >= lengths.view(-1, 1)).any()
        or (first < 0).any()
        or (first.nan_to_num(0) % 1 != 0).any()
    ):
        raise ValueError("an event's first visit must be one of the patient's visits")
    # NaN equals no visit, so an event that never occurs has an empty channel.
    events = (torch.arange(max_visits) == first.unsqueeze(-1)).float()
    exists = (~_past(lengths, max_visits)).float().unsqueeze(1)
    return torch.cat([events, exists], dim=1)


def first_visits(events: Tensor, events_idx: Tensor) -> Tensor:
    """
    The visit at which each event of `EVENTS` first occurs, NaN if never, from the
    data module's event classes and visits (patients, tokens); the no-event and
    padding classes are ignored.

    Returns:
        Float tensor (patients, 5).
    """
    first = torch.full((len(events), len(EVENTS)), torch.nan)
    for k in range(len(EVENTS)):
        hit = events == k
        visit = torch.where(hit, events_idx, events_idx.max() + 1).min(dim=1).values
        occurs = hit.any(dim=1)
        first[occurs, k] = visit[occurs].float()
    return first


def data_module(data_dir: Path) -> BrainteaserDataModuleWithEvents:
    """The set-up data module of `data_dir`: one full trajectory per patient, with
    events (the module every TimeDiff model is trained on and decodes with)."""
    ds = BrainteaserDataModuleWithEvents(
        DATA_SEED, 32, data_dir, include_events=True, split_by_events=False
    )
    ds.setup("fit")
    return ds


class TimeDiffDataset(Dataset):
    """
    Training patients for TimeDiff's ``ETDiff`` trainer: the patient tensors
    normalised by their ``replace_nan_with_mean`` and ``normalize_data`` (categorical
    channels untouched), followed by the condition channels. ``min`` and ``max`` are
    the per-channel (1, data channels, 1) tensors ``normalize_data`` returns, which
    the trainer and `denormalise` read. Unlike their ``TimeSeriesDataset``, nothing is
    cached on disk.
    """

    def __init__(self, data: Tensor, condition: Tensor, layout: ChannelLayout):
        td = load_timediff()
        self.data, self.min, self.max = td.normalize_data(
            td.replace_nan_with_mean(data), layout.categorical
        )
        if self.data.isnan().any():
            raise ValueError("a continuous channel is constant: normalised to NaN")
        self.condition = condition.float()

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, i: int) -> Tensor:
        return torch.cat([self.data[i], self.condition[i]])


def training_dataset(
    ds: BrainteaserDataModuleWithEvents, layout: ChannelLayout
) -> TimeDiffDataset:
    """The training patients of a set-up data module `ds` (from `data_module`) with
    their condition channels."""
    x_s, x_t, lengths, events, events_idx = ds.train_dataset[:]
    return TimeDiffDataset(
        layout.encode(x_s, x_t, lengths),
        condition_channels(
            first_visits(events, events_idx), lengths, layout.max_visits
        ),
        layout,
    )


class ConditionedRNN(nn.Module):
    """
    TimeDiff's ``RNN`` denoiser reading condition channels after its input.

    The condition is a plain attribute (never a buffer, so it is in no checkpoint and
    no EMA copy), set only inside `conditioned`. Their ``MixedDiffusion`` reads
    ``self_condition`` from its denoiser.
    """

    def __init__(self, rnn: nn.Module, condition_channels: int):
        super().__init__()
        self.rnn = rnn
        self.condition_channels = condition_channels
        self.self_condition = rnn.self_condition
        self.condition = None

    @contextmanager
    def conditioned(self, condition: Tensor) -> Iterator[None]:
        """Within the block, the denoiser reads `condition` (batch,
        `condition_channels`, visits)."""
        if condition.size(1) != self.condition_channels:
            raise ValueError(f"expected {self.condition_channels} condition channels")
        self.condition = condition
        try:
            yield
        finally:
            self.condition = None

    def forward(self, x: Tensor, time: Tensor, x_self_cond=None) -> Tensor:
        if self.condition is None:
            raise RuntimeError("no condition: call the model inside `conditioned`")
        x = torch.cat([x, self.condition.to(x)], dim=1)
        return self.rnn(x, time, x_self_cond)


def _conditioned_diffusion(mixed_diffusion: type) -> type:
    """`mixed_diffusion` (their ``MixedDiffusion``) with condition channels."""

    class ConditionedMixedDiffusion(mixed_diffusion):
        """
        Their ``MixedDiffusion`` over a `ConditionedRNN`. `forward` takes the data
        channels followed by the condition channels (as `TimeDiffDataset` gives
        them) and `sample` the condition; both hand the condition to the denoiser
        and run their loss or sampler unchanged.
        """

        def forward(self, sample: Tensor, *args, **kwargs) -> Tensor:
            n = self.channels - len(self.categorical_features_indices)
            with self.model.conditioned(sample[:, n:]):
                return super().forward(sample[:, :n], *args, **kwargs)

        @torch.no_grad()
        def sample(self, condition: Tensor) -> Tensor:
            with self.model.conditioned(condition.to(self.log_alpha.device)):
                return super().sample(len(condition))

    return ConditionedMixedDiffusion


def default_hidden(layout: ChannelLayout) -> int:
    """Their script's hidden size, ``(dataset.channels + len(categorical_cols)) * 4``
    (``etdiff_train.py``): 312 for our data."""
    return layout.diffusion_channels * 4


def build_diffusion(layout: ChannelLayout, hidden: int) -> nn.Module:
    """
    TimeDiff's mixed diffusion model for `layout`, as ``etdiff_train.py`` builds it,
    with `RNN_HYPERPARAMETERS` and `DIFFUSION_HYPERPARAMETERS`, a denoiser of
    `hidden` units per direction (`default_hidden` is theirs) reading the
    `CONDITION_CHANNELS` condition channels. The denoiser's width is
    `ChannelLayout.denoiser_width`, which their script's ``channels +
    len(categorical_cols)`` equals only for binary categoricals.

    Returns:
        A ``ConditionedMixedDiffusion`` (`load_timediff`).
    """
    td = load_timediff()
    width = layout.denoiser_width
    rnn = td.RNN(
        input_channels=width + CONDITION_CHANNELS,
        hidden_channels=hidden,
        output_channels=width,
        **RNN_HYPERPARAMETERS,
    )
    return td.ConditionedMixedDiffusion(
        model=ConditionedRNN(rnn, CONDITION_CHANNELS),
        seq_length=layout.max_visits,
        channels=layout.diffusion_channels,
        numerical_features_indices=layout.numerical,
        categorical_features_indices=layout.categorical,
        categorical_num_classes=layout.num_classes,
        **DIFFUSION_HYPERPARAMETERS,
    )


def load_ema_weights(diffusion: nn.Module, checkpoint: Dict) -> nn.Module:
    """Loads into `diffusion` (from `build_diffusion`) the EMA weights of a checkpoint
    that their ``ETDiff.save_weights`` wrote, which their sampling uses; returns it."""
    prefix = "ema_model."
    diffusion.load_state_dict(
        {
            key[len(prefix) :]: value
            for key, value in checkpoint["ema"].items()
            if key.startswith(prefix)
        }
    )
    return diffusion


@dataclass(frozen=True)
class TrainedTimeDiff:
    """
    A trained model as `load_trained` gives it: the diffusion model with its EMA
    weights (eval mode), its layout, the ``min`` and ``max`` of its training data
    (1, data channels, 1), as `TimeDiffDataset` has them, and its training config.
    """

    diffusion: nn.Module
    layout: ChannelLayout
    min: Tensor
    max: Tensor
    config: Dict


def load_trained(models_dir: Path, name: str, device="cuda") -> TrainedTimeDiff:
    """
    The model `name` that the training script wrote to `models_dir`:
    ``config_{name}.json`` (with ``hidden``, ``layout`` as `dataclasses.asdict`
    gives it, ``min`` and ``max`` flattened, ``timediff_commit``) and
    ``timediff_{name}.pt`` (their ``ETDiff.save_weights`` checkpoint), on `device`.

    Raises:
        `TimeDiffSourceError`: if the model was trained on another TimeDiff commit.
    """
    models_dir = Path(models_dir)
    config = json.loads((models_dir / f"config_{name}.json").read_text())
    if config["timediff_commit"] != TIMEDIFF_COMMIT:
        raise TimeDiffSourceError(
            f"{name} was trained on TimeDiff {config['timediff_commit']}, not "
            f"{TIMEDIFF_COMMIT}"
        )
    stored = config["layout"]
    layout = ChannelLayout(
        names=tuple(stored["names"]),
        classes=tuple(stored["classes"]),
        n_static=stored["n_static"],
        max_visits=stored["max_visits"],
    )
    checkpoint = torch.load(
        models_dir / f"timediff_{name}.pt", map_location="cpu", weights_only=True
    )
    diffusion = load_ema_weights(build_diffusion(layout, config["hidden"]), checkpoint)
    return TrainedTimeDiff(
        diffusion=diffusion.to(device).eval(),
        layout=layout,
        min=torch.tensor(config["min"]).view(1, -1, 1),
        max=torch.tensor(config["max"]).view(1, -1, 1),
        config=config,
    )


def denormalise(
    data: Tensor, data_min: Tensor, data_max: Tensor, layout: ChannelLayout
) -> Tensor:
    """Patient tensors back on the data module's scale: their ``reverse_normalize``
    with `TimeDiffDataset`'s ``min`` and ``max`` on the continuous channels (the
    categorical ones were never normalised)."""
    td = load_timediff()
    numerical = layout.numerical
    data = data.clone()
    data[:, numerical] = td.reverse_normalize(
        data[:, numerical],
        data_min.view(1, -1, 1)[:, numerical],
        data_max.view(1, -1, 1)[:, numerical],
    )
    return data


def sample_patients(
    diffusion: nn.Module,
    layout: ChannelLayout,
    data_min: Tensor,
    data_max: Tensor,
    first: Tensor,
    lengths: Tensor,
    seed: int,
) -> Tuple[Tensor, Tensor, Tensor]:
    """
    Samples one patient per prompt (events first at `first`, `lengths` visits, as in
    `condition_channels`) with their sampler.

    Their sampler draws from torch's global generators; these are seeded with `seed`
    inside ``torch.random.fork_rng``, so the draws depend on `seed` alone and the
    caller's random state is left as it was. Each call restarts the noise from
    `seed`, so callers must pass a distinct seed per batch.

    Returns:
        The read-back static and temporal tensors (`ChannelLayout.read_back`) and the
        patient tensors (patients, channels, visits) they come from (for
        `ChannelLayout.drift_report`), on the data module's scale, on the CPU.
    """
    lengths = torch.as_tensor(lengths).long()
    condition = condition_channels(first, lengths, layout.max_visits)
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        data = diffusion.sample(condition)
    data = denormalise(data, data_min.cpu(), data_max.cpu(), layout)
    return (*layout.read_back(data, lengths), data)
