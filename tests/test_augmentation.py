"""
Tests for ct_patientflow/augmentation.py. Every snapshot here is invented.
"""

import numpy as np
import pytest
import torch
from torch.utils.data import TensorDataset

from ct_patientflow.augmentation import (
    JITTER_MAGNITUDES,
    concatenate,
    jitter_snapshots,
    oversample_positives,
    snapshot_indices,
)

ZERO = dict.fromkeys(JITTER_MAGNITUDES, 0.0)
PAD_GAP = 3.5  # a padding gap that is not 0, like the inverse-transformed one
CONTINUOUS = [0, 2]  # static columns of `snapshots`; column 1 is categorical


def snapshots(n: int, width: int, seed: int = 0) -> TensorDataset:
    """
    `n` snapshots in the layout of `df_to_endpoint_tensor_dataset`: static columns
    [continuous, categorical, continuous], then per visit 12 item codes (0 =
    missing) and the gap (0 at the first visit), padding past the prefix.
    """
    g = torch.Generator().manual_seed(seed)
    seq_lengths = torch.randint(1, width + 1, (n,), generator=g)
    items = torch.randint(0, 6, (n, width, 12), generator=g).float()
    gaps = torch.randint(20, 400, (n, width, 1), generator=g).float()
    gaps[:, 0] = 0.0
    temporal = torch.cat([items, gaps], dim=-1)
    padding = torch.arange(width) >= seq_lengths[:, None]
    temporal[padding] = torch.tensor([0.0] * 12 + [PAD_GAP])
    static = torch.stack(
        [
            torch.rand(n, generator=g),
            torch.randint(0, 3, (n,), generator=g).float(),
            torch.rand(n, generator=g),
        ],
        dim=1,
    )
    labels = (torch.rand(n, generator=g) < 0.2).float()
    return TensorDataset(static, temporal, seq_lengths, labels)


def jitter(ds: TensorDataset, seed: int = 0, magnitudes=JITTER_MAGNITUDES):
    static, temporal, seq_lengths, _ = ds.tensors
    return jitter_snapshots(
        static,
        temporal,
        seq_lengths,
        CONTINUOUS,
        static,
        np.random.default_rng(seed),
        **magnitudes,
    )


def test_concatenate():
    first, second = snapshots(5, 3), snapshots(4, 6, seed=1)
    for a, b in ((first, second), (second, first)):
        joined = concatenate(a, b)
        assert len(joined) == len(a) + len(b)
        assert joined.tensors[1].shape == (len(joined), 6, 13)
        for part, rows in ((a, slice(0, len(a))), (b, slice(len(a), None))):
            static, temporal, seq_lengths, labels = joined[rows]
            width = part.tensors[1].shape[1]
            assert torch.equal(temporal[:, :width], part.tensors[1])
            assert (temporal[:, width:] == 0).all()
            assert torch.equal(static, part.tensors[0])
            assert torch.equal(seq_lengths, part.tensors[2])
            assert torch.equal(labels, part.tensors[3])


def test_snapshot_indices():
    # Patient 2 has no snapshot; patient 4 is never drawn.
    patient_idx = np.array([0, 0, 1, 3, 3, 3, 4])
    # Each patient once, in order: the snapshot set itself.
    assert snapshot_indices(patient_idx, np.arange(5)).tolist() == list(range(7))
    # In the order drawn, with multiplicity.
    drawn = np.array([3, 0, 3, 2])
    assert snapshot_indices(patient_idx, drawn).tolist() == [3, 4, 5, 0, 1, 3, 4, 5]
    # The snapshots of a patient need not be adjacent; they keep their order.
    rows = snapshot_indices(np.array([1, 0, 1]), np.array([1, 0]))
    assert rows.tolist() == [0, 2, 1]


def test_jitter_zero_magnitudes():
    ds = snapshots(200, 8)
    static, temporal = jitter(ds, magnitudes=ZERO)
    assert torch.equal(static, ds.tensors[0])
    assert torch.equal(temporal, ds.tensors[1])


def test_jitter():
    ds = snapshots(4000, 8)
    static0, temporal0, seq_lengths, _ = [t.clone() for t in ds.tensors]
    static, temporal = jitter(ds)

    # The inputs are left as they are, and a key gives one draw.
    for tensor, before in zip(ds.tensors, (static0, temporal0)):
        assert torch.equal(tensor, before)
    again = jitter(ds)
    assert torch.equal(again[0], static) and torch.equal(again[1], temporal)
    assert not torch.equal(jitter(ds, seed=1)[1], temporal)

    in_prefix = torch.arange(8) < seq_lengths[:, None]
    items, items0 = temporal[..., :-1], temporal0[..., :-1]
    # Items at a bound (codes 1 and 5) stay put, as do missing ones (code 0).
    interior = (items0 > 1) & (items0 < 5) & in_prefix[..., None]
    assert torch.equal(items[~interior], items0[~interior])
    # Interior items move down and up at 0.1 each: zero mean.
    step = items[interior] - items0[interior]
    assert set(step.unique().tolist()) == {-1.0, 0.0, 1.0}
    assert step.eq(-1).float().mean() == pytest.approx(0.1, abs=0.01)
    assert step.eq(1).float().mean() == pytest.approx(0.1, abs=0.01)
    assert step.mean() == pytest.approx(0, abs=0.01)

    gaps, gaps0 = temporal[..., -1], temporal0[..., -1]
    later = in_prefix.clone()
    later[:, 0] = False
    log_ratio = (gaps[later] / gaps0[later]).log()
    assert log_ratio.mean() == pytest.approx(0, abs=0.01)
    assert log_ratio.std() == pytest.approx(0.1, rel=0.05)

    assert torch.equal(static[:, 1], static0[:, 1])  # categorical
    for column in CONTINUOUS:
        noise = static[:, column] - static0[:, column]
        sd = static0[:, column].std().item()
        assert static[:, column].min() >= static0[:, column].min()
        assert static[:, column].max() <= static0[:, column].max()
        # Clipping at the range only trims the far tails.
        inside = (static[:, column] > static0[:, column].min()) & (
            static[:, column] < static0[:, column].max()
        )
        assert noise[inside].std().item() == pytest.approx(0.1 * sd, rel=0.1)


def test_jitter_keeps_padding_and_first_gaps():
    # Untouched whatever they hold, here padding items and first gaps that are
    # not 0.
    ds = snapshots(500, 6)
    static, temporal, seq_lengths, _ = ds.tensors
    padding = torch.arange(6) >= seq_lengths[:, None]
    temporal[..., :-1][padding] = 4.0
    temporal[:, 0, -1] = 30.0
    _, out = jitter(ds)
    assert torch.equal(out[padding], temporal[padding])
    assert torch.equal(out[:, 0, -1], temporal[:, 0, -1])
    assert not torch.equal(out, temporal)


def test_jitter_reference_range():
    # The SD and the range come from the reference patients, not the snapshots.
    ds = snapshots(500, 4)
    static, temporal, seq_lengths, _ = ds.tensors
    reference = static.clone()
    reference[:, 0] = torch.linspace(0.4, 0.6, len(static))
    out, _ = jitter_snapshots(
        static,
        temporal,
        seq_lengths,
        [0],
        reference,
        np.random.default_rng(0),
        **{**ZERO, "static_sd_fraction": 1.0},
    )
    assert out[:, 0].min() >= 0.4 and out[:, 0].max() <= 0.6
    assert torch.equal(out[:, 1:], static[:, 1:])


def test_jitter_reference_sd():
    # The snapshots spread far less than the reference patients, whose range
    # (0-1) clips nothing: the noise SD is 0.1 x the reference SD.
    ds = snapshots(4000, 4)
    static, temporal, seq_lengths, _ = ds.tensors
    static[:, 0] = 0.45 + 0.1 * static[:, 0]
    reference = torch.linspace(0, 1, 1370)[:, None].expand(-1, 3)
    out, _ = jitter_snapshots(
        static,
        temporal,
        seq_lengths,
        [0],
        reference,
        np.random.default_rng(0),
        **JITTER_MAGNITUDES,
    )
    noise = out[:, 0] - static[:, 0]
    sd = reference[:, 0].double().std().item()
    assert noise.std().item() == pytest.approx(0.1 * sd, rel=0.05)


def test_oversample_positives():
    labels = np.array([0, 1, 0, 0, 1, 0, 0], dtype=np.float32)
    rows = oversample_positives(labels, np.random.default_rng(0))
    assert rows[:7].tolist() == list(range(7))  # every original snapshot
    assert len(rows) == 10 and (labels[rows[7:]] == 1).all()
    assert (labels[rows] == 1).sum() == (labels[rows] == 0).sum()
    again = oversample_positives(labels, np.random.default_rng(0))
    assert np.array_equal(rows, again)

    for balanced_or_majority in ([0, 1], [1, 1, 0]):
        with pytest.raises(AssertionError, match="minority"):
            oversample_positives(
                np.array(balanced_or_majority), np.random.default_rng(0)
            )
