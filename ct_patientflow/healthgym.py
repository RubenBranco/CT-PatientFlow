"""
Adapter for Health Gym v1 (Kuo et al., Scientific Data 2022) as a conditioned
baseline.

Their WGAN-GP is `ct_patientflow.healthgym_v1`, a port of the Health Gym v1 notebook
(MIT licence) at `HEALTHGYM_COMMIT`, pinned by its SHA-256 and never edited. Their
`Generator`, `MyLSTM`, loader (`Execute_C003`), losses and ``train`` run unchanged,
with their hyperparameters (`HYPERPARAMETERS`).

Each patient is TimeDiff's patient tensor (`ChannelLayout.encode` in
`ct_patientflow.timediff`: the data module's statics repeated at every visit, its
temporal features, past the patient's length its zeros) written as their design
matrix (`to_design`) at every one of ``max_visits`` visits, so a visit past the length
is one-hot at class 0. Continuous values stay the data module's [0, 1] values (no
Box-Cox). As every patient of their ART data has 60 steps, every patient here has
``max_visits``, so their loader reshapes rows into patients without splicing them;
their curriculum of lengths is rescaled to `LADDER`, and their ``correlation_real`` is
computed once, on the full-length training patients.

Health Gym has no conditioning; the one change to their method is that both
networks read TimeDiff's condition channels (`condition_channels`: the first visit of
each event and whether each visit exists) at every visit: the generator after their
noise, the critic after its soft embeddings, in its first linear
(`ConditionedDiscriminator`). The gradient penalty interpolates the data only. With no
condition channel the model is theirs bit for bit from the same weights (the critic's
first linear is drawn last, so the same seed alone does not give their
initialisation).
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Sequence, Tuple

import pandas as pd
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch import Tensor, nn
from torch.utils.data import DataLoader

from ct_patientflow import healthgym_v1 as hg
from ct_patientflow.data import BrainteaserDataModuleWithEvents
from ct_patientflow.timediff import (
    CONDITION_CHANNELS,
    ChannelLayout,
    condition_channels,
    first_visits,
)

HEALTHGYM_COMMIT = "c538dc92909623b78c6c3a570baa71836148abf5"
NOTEBOOK = "Blogs/Blogs003_HandsOn(HealthGymV1)/2025_09_23_WganGp_Example.ipynb"
NOTEBOOK_SHA256 = "e5d33ef5c69675206180b5a5f44d415431a2c85f95a56325155e1a6e412f2574"
# Their cell 35, untuned; the epochs and the step budget are the training script's.
HYPERPARAMETERS = {
    "Hyper001_BatchSize": 256,
    "Hyper003_G_iter": 5,
    "Hyper004_GP_Lambda": 10,
    "Hyper005_C_Lambda": 10,
    "Hyper006_ID": 128,
    "Hyper007_HD": 128,
    "Hyper008_LR": 1e-3,
    "Hyper009_Betas": (0.9, 0.99),
}
# Their curriculum [10, 20, 30, 40, 50, 60] for 60 steps, rescaled to 31 visits.
LADDER = (5, 10, 16, 21, 26, 31)
# Their loaders' shuffle generator, `torch.Generator().manual_seed(42)`.
LOADER_SEED = 42
# One row per generator update: its length, the last critic update's losses (their
# ``_critic_train_iteration``), then the generator's (their
# ``_generator_train_iteration``).
LOSS_COLUMNS = ("length", "D_loss", "GP", "D_real", "D_fake", "G_loss", "Corr")


def data_types(layout: ChannelLayout) -> pd.DataFrame:
    """Their ``dtype`` frame (``build_dtype``) for `layout`: the continuous channels,
    then the categorical ones with their class counts, in `layout` order."""
    return hg.build_dtype(
        [layout.names[i] for i in layout.numerical],
        {layout.names[i]: layout.classes[i] for i in layout.categorical},
    )


def to_design(data: Tensor, layout: ChannelLayout) -> Tensor:
    """
    Their design matrix (``design_from_dtype``, without Box-Cox) of patient tensors
    `data` (patients, channels, visits) with `layout`'s class codes.

    Returns:
        Float tensor (patients, visits, design width): the continuous channels, then
        a one-hot block per categorical channel, as `data_types` orders them.
    """
    reals = data[:, layout.numerical].transpose(1, 2)
    blocks = [
        F.one_hot(data[:, i].long(), layout.classes[i]).float()
        for i in layout.categorical
    ]
    return torch.cat([reals, *blocks], dim=-1)


def from_design(design: Tensor, layout: ChannelLayout) -> Tensor:
    """
    Patient tensors (patients, channels, visits) from design matrices `design`
    (patients, visits, design width): the continuous values as they are, each
    categorical block's most likely class (ties to the first).
    """
    data = design.new_zeros(len(design), len(layout.classes), design.size(1))
    start = len(layout.numerical)
    data[:, layout.numerical] = design[..., :start].transpose(1, 2)
    for i in layout.categorical:
        end = start + layout.classes[i]
        data[:, i] = design[..., start:end].argmax(dim=-1).float()
        start = end
    return data


def training_tensors(
    ds: BrainteaserDataModuleWithEvents, layout: ChannelLayout
) -> Tuple[Tensor, Tensor]:
    """
    The training patients of a set-up data module `ds` (``timediff.data_module``).

    Returns:
        Their design matrices (patients, ``max_visits``, design width), on which
        their ``correlation`` gives ``correlation_real``, and their condition
        channels (patients, ``max_visits``, `CONDITION_CHANNELS`); `curriculum_loaders`
        reads the two concatenated.
    """
    x_s, x_t, lengths, events, events_idx = ds.train_dataset[:]
    design = to_design(layout.encode(x_s, x_t, lengths), layout)
    condition = condition_channels(
        first_visits(events, events_idx), lengths, layout.max_visits
    )
    return design, condition.transpose(1, 2)


def curriculum_loaders(
    samples: Tensor,
    lengths: Sequence[int] = LADDER,
    batch_size: int = HYPERPARAMETERS["Hyper001_BatchSize"],
) -> Dict[int, DataLoader]:
    """
    Their curriculum loaders (cell 22): per length, the first `length` visits of each
    patient's rows `samples` (patients, visits, columns; their ``slice_by_len`` on
    tensors) through their ``Execute_C003`` (shuffled, ``drop_last``), all shuffled by
    one generator seeded with `LOADER_SEED`.

    Returns:
        Their ``train``'s ``All_loader``: length -> loader of (patients, length,
        columns) batches.
    """
    generator = torch.Generator().manual_seed(LOADER_SEED)
    loaders = {}
    for length in lengths:
        rows = samples[:, :length].reshape(-1, samples.size(-1))
        loaders[length], _ = hg.Execute_C003(
            pd.DataFrame(rows.numpy()),
            batch_size=batch_size,
            cur_len=length,
            drop_incomplete=True,
            generator=generator,
        )
    return loaders


class ConditionedLinear(nn.Linear):
    """
    A linear layer reading condition channels after its input. The condition is a
    plain attribute (never a buffer, so it is in no checkpoint), set and cleared
    through `ConditionedHealthGym.condition`.
    """

    def __init__(self, in_features: int, condition_channels: int, out_features: int):
        super().__init__(in_features + condition_channels, out_features)
        self.condition = None

    def forward(self, x: Tensor) -> Tensor:
        return super().forward(torch.cat([x, self.condition.to(x)], dim=-1))


class ConditionedDiscriminator(hg.Discriminator):
    """Their critic, whose first linear reads `condition_channels` condition
    channels after the continuous values and soft embeddings; their ``forward``."""

    def __init__(
        self, Hyper007_HD: int, data_types: pd.DataFrame, condition_channels: int
    ):
        super().__init__(Hyper007_HD, data_types)
        self.linear1 = ConditionedLinear(
            self.linear1.in_features, condition_channels, Hyper007_HD
        )


def generate(G: nn.Module, condition: Tensor, noise_width: int) -> Tensor:
    """
    Their ``generate_data`` with a condition: their uniform noise (``torch.rand`` of
    `noise_width` per visit, on the CPU generator), then the condition (patients,
    visits, condition channels), into their generator `G`.

    Returns:
        Design matrices (patients, visits, design width), on `G`'s device.
    """
    device = next(G.parameters()).device
    num_samples, seq_len, _ = condition.shape
    z = torch.rand((num_samples, seq_len, noise_width)).to(device)
    return G(torch.cat([z, condition.to(device)], dim=-1))


class ConditionedHealthGym(hg.Execute_D004):
    """
    Their ``Execute_D004`` with condition channels: the loaders' rows are the design
    columns followed by `condition_channels` condition columns (as
    `curriculum_loaders` gives them, from `training_tensors`).

    Their ``__init__`` with two changes: the generator reads ``Hyper006_ID`` noise
    channels and the condition, the critic is a `ConditionedDiscriminator`.
    `_critic_train_iteration` sets each batch's condition, which the generator update
    that follows reuses (``batch_size`` fakes, as many as the real batch under
    ``drop_last``), and records the losses that `_generator_train_iteration` writes
    to `losses`, one row (`LOSS_COLUMNS`) per generator update. Their ``train``,
    ``_correlation_loss`` and ``_gradient_penalty`` run unchanged; `train` clears the
    condition however it ends.
    """

    def __init__(
        self,
        Hyper001_BatchSize,
        Hyper002_Epochs,
        Hyper003_G_iter,
        Hyper004_GP_Lambda,
        Hyper005_C_Lambda,
        Hyper006_ID,
        Hyper007_HD,
        Hyper008_LR,
        Hyper009_Betas,
        data_types,
        correlation_real,
        continue_info=(False, "G_SD", "D_SD", 0),
        device=None,
        condition_channels=CONDITION_CHANNELS,
    ):
        self.batch_size = Hyper001_BatchSize
        self.epochs = Hyper002_Epochs
        self.G_iter = Hyper003_G_iter
        self.gp_weight = Hyper004_GP_Lambda
        self.c_weight = Hyper005_C_Lambda
        self.ID = Hyper006_ID
        self.HD = Hyper007_HD
        self.lr = Hyper008_LR
        self.betas = Hyper009_Betas
        self.device = (
            torch.device(device)
            if device is not None
            else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.correlation_real = correlation_real.to(self.device)
        self.CUDA = self.device.type == "cuda"
        self.condition_channels = condition_channels
        self.losses = []
        self.G = hg.Generator(
            Hyper006_ID + condition_channels, Hyper007_HD, data_types
        ).to(self.device)
        self.D = ConditionedDiscriminator(
            Hyper007_HD, data_types, condition_channels
        ).to(self.device)
        G_SD, D_SD = hg.LoadPreTrain(continue_info)
        if G_SD != 0:
            self.G.load_state_dict(G_SD)
            self.D.load_state_dict(D_SD)
            self.PreviousEpoch = continue_info[3]
        else:
            self.PreviousEpoch = 0
        self.D_opt = optim.Adam(self.D.parameters(), lr=self.lr, betas=self.betas)
        self.G_opt = optim.Adam(self.G.parameters(), lr=self.lr, betas=self.betas)

    @property
    def condition(self):
        """The condition (batch, visits, `condition_channels`) both networks read, or
        None; held by the critic's first linear."""
        return self.D.linear1.condition

    @condition.setter
    def condition(self, condition):
        self.D.linear1.condition = condition

    def generate_data(self, seq_len, num_samples=None):
        if num_samples is None:
            num_samples = self.batch_size
        expected = (num_samples, seq_len, self.condition_channels)
        if self.condition is None or tuple(self.condition.shape) != expected:
            raise ValueError(f"the condition must be shaped {expected}")
        return generate(self.G, self.condition, self.ID)

    def _critic_train_iteration(self, data_real):
        n = data_real.size(-1) - self.condition_channels
        self.condition = data_real[..., n:]
        self._critic_losses = super()._critic_train_iteration(data_real[..., :n])
        return self._critic_losses

    def _generator_train_iteration(self, seq_len):
        G_loss, corr_loss = super()._generator_train_iteration(seq_len)
        self.losses.append((seq_len, *self._critic_losses, G_loss, corr_loss))
        return G_loss, corr_loss

    def train(self, All_loader, max_generator_steps=None):
        try:
            return super().train(All_loader, max_generator_steps)
        finally:
            self.condition = None


def sample_patients(
    G: nn.Module,
    noise_width: int,
    layout: ChannelLayout,
    first: Tensor,
    lengths: Tensor,
    seed: int,
) -> Tuple[Tensor, Tensor, Tensor]:
    """
    Samples one patient per prompt (events first at `first`, `lengths` visits, as in
    `condition_channels`) from a conditioned generator `G` (``ConditionedHealthGym.G``
    or `load_trained`'s), at ``layout.max_visits`` visits.

    The noise is drawn from torch's global generators, seeded with `seed` inside
    ``torch.random.fork_rng``, so the draws depend on `seed` alone and the caller's
    random state is left as it was. Each call restarts the noise from `seed`, so
    callers must pass a distinct seed per batch.

    Returns:
        The read-back static and temporal tensors (`ChannelLayout.read_back`) and the
        patient tensors (patients, channels, visits) they come from (for
        `ChannelLayout.drift_report`), on the CPU.
    """
    lengths = torch.as_tensor(lengths).long()
    condition = condition_channels(first, lengths, layout.max_visits).transpose(1, 2)
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(seed)
        design = generate(G, condition, noise_width)
    data = from_design(design.cpu(), layout)
    return (*layout.read_back(data, lengths), data)


def checkpoint_paths(models_dir: Path, name: str) -> Tuple[Path, Path]:
    """Where model `name`'s generator and critic state dicts are saved, one file
    each, as their notebook saves them and their ``LoadPreTrain`` reads them."""
    models_dir = Path(models_dir)
    return (
        models_dir / f"healthgym_{name}_G.pt",
        models_dir / f"healthgym_{name}_D.pt",
    )


@dataclass(frozen=True)
class TrainedHealthGym:
    """A trained generator as `load_trained` gives it (eval mode), its noise width,
    layout and training config."""

    generator: nn.Module
    noise_width: int
    layout: ChannelLayout
    config: Dict


def load_trained(models_dir: Path, name: str, device="cuda") -> TrainedHealthGym:
    """
    The generator of model `name` that the training script wrote to `models_dir`:
    ``config_{name}.json`` (with ``layout`` as `dataclasses.asdict` gives it and
    ``hyperparameters`` as `HYPERPARAMETERS`) and the generator state dict at
    `checkpoint_paths`, on `device`.
    """
    config = json.loads((Path(models_dir) / f"config_{name}.json").read_text())
    stored = config["layout"]
    layout = ChannelLayout(
        names=tuple(stored["names"]),
        classes=tuple(stored["classes"]),
        n_static=stored["n_static"],
        max_visits=stored["max_visits"],
    )
    noise_width = config["hyperparameters"]["Hyper006_ID"]
    G = hg.Generator(
        noise_width + CONDITION_CHANNELS,
        config["hyperparameters"]["Hyper007_HD"],
        data_types(layout),
    )
    G_path, _ = checkpoint_paths(models_dir, name)
    G.load_state_dict(torch.load(G_path, map_location="cpu", weights_only=True))
    return TrainedHealthGym(
        generator=G.to(device).eval(),
        noise_width=noise_width,
        layout=layout,
        config=config,
    )
