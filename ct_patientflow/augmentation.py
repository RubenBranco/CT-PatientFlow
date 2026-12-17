"""
Training sets made from real snapshots: real plus synthetic snapshots, bootstrap
cohorts of the real patients, jittered copies and oversampled positives.

The tensors are those of `df_to_endpoint_tensor_dataset`: static (the kept static
features, the continuous ones MinMax-scaled), temporal (per visit the 12 ALSFRS-R
item codes, 0 = missing and 1-5 = scores 0-4, then the days since the previous
visit; padded past the prefix), prefix length and label. The classifier packs
each sequence by its prefix length, so the padding is never read.

Pure tensor and numpy functions; no I/O.
"""

from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import TensorDataset

# The magnitudes of `jitter_snapshots`, fixed before any run and never tuned.
JITTER_MAGNITUDES = {"item_step_p": 0.1, "gap_log_sd": 0.1, "static_sd_fraction": 0.1}


def concatenate(first: TensorDataset, second: TensorDataset) -> TensorDataset:
    """
    The snapshots of `first`, then those of `second`, with the temporal tensors
    zero-padded to the longer of the two.

    Asserts that each part, trimmed of the added padding, equals its source.
    """
    width = max(first.tensors[1].shape[1], second.tensors[1].shape[1])
    parts = [list(part.tensors) for part in (first, second)]
    for tensors in parts:
        tensors[1] = torch.nn.functional.pad(
            tensors[1], (0, 0, 0, width - tensors[1].shape[1])
        )
    joined = TensorDataset(*(torch.cat(pair) for pair in zip(*parts)))

    rows = (slice(0, len(first)), slice(len(first), None))
    for part, part_rows in zip((first, second), rows):
        for source, tensor in zip(part.tensors, joined.tensors):
            trimmed = tensor[part_rows][tuple(map(slice, source.shape))]
            assert torch.equal(trimmed, source), "a part differs from its source"
    return joined


def snapshot_indices(patient_idx: np.ndarray, drawn: np.ndarray) -> np.ndarray:
    """
    The snapshots of each patient in `drawn`, in the order drawn and with
    multiplicity: a patient drawn twice gives its snapshots twice, a patient
    without snapshots gives none. `patient_idx` is the patient of each snapshot.
    """
    order = np.argsort(patient_idx, kind="stable")
    start = np.searchsorted(patient_idx, drawn, side="left", sorter=order)
    end = np.searchsorted(patient_idx, drawn, side="right", sorter=order)
    return np.concatenate([order[s:e] for s, e in zip(start, end)])


def jitter_snapshots(
    static: torch.Tensor,
    temporal: torch.Tensor,
    seq_lengths: torch.Tensor,
    static_continuous: List[int],
    reference_static: torch.Tensor,
    rng: np.random.Generator,
    item_step_p: float,
    gap_log_sd: float,
    static_sd_fraction: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Label-preserving noise on the inputs of each snapshot, drawn independently for
    every snapshot and only within its prefix (the padding is left as it is):

    - each item code strictly between the bounds (2-4, scores 1-3) moves one point
      down with probability `item_step_p` and one point up with the same
      probability; an item at a bound (codes 1 and 5) or missing (code 0) stays
      as it is, so the noise has zero mean;
    - each gap but the first visit's is multiplied by exp(e), e ~ N(0,
      `gap_log_sd`^2);
    - each static column in `static_continuous` gets N(0, (`static_sd_fraction` x
      its SD over `reference_static`)^2), clipped to its range there.

    `reference_static` holds one row per training patient, with the columns of
    `static`. Returns new static and temporal tensors; with every magnitude 0 they
    equal the inputs.
    """
    static, temporal = static.clone(), temporal.clone()
    in_prefix = torch.arange(temporal.shape[1]) < seq_lengths[:, None]

    items = temporal[..., :-1]
    interior = (items > 1) & (items < 5) & in_prefix[..., None]
    u = torch.from_numpy(rng.random(int(interior.sum())))
    items[interior] += (u >= 1 - item_step_p).float() - (u < item_step_p).float()

    gaps = temporal[..., -1]
    later = in_prefix.clone()
    later[:, 0] = False
    factor = np.exp(gap_log_sd * rng.standard_normal(int(later.sum())))
    gaps[later] = gaps[later] * torch.from_numpy(factor).float()

    reference = reference_static[:, static_continuous].double().numpy()
    noise = rng.standard_normal((len(static), len(static_continuous)))
    noise *= static_sd_fraction * reference.std(axis=0)
    static[:, static_continuous] = torch.clamp(
        static[:, static_continuous] + torch.from_numpy(noise).float(),
        torch.from_numpy(reference.min(axis=0)).float(),
        torch.from_numpy(reference.max(axis=0)).float(),
    )
    return static, temporal


def oversample_positives(labels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """
    Every snapshot once, then positives drawn uniformly with replacement until the
    positives equal the negatives.

    Asserts that the positives are the minority.
    """
    positives = np.flatnonzero(labels == 1)
    n_draws = len(labels) - 2 * len(positives)
    assert n_draws > 0, "the positives are not the minority"
    return np.concatenate([np.arange(len(labels)), rng.choice(positives, n_draws)])
