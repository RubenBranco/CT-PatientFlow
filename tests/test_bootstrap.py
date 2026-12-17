"""Tests for ct_patientflow/bootstrap.py on invented data only."""

import numpy as np
import pytest
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    roc_auc_score,
)

from ct_patientflow import bootstrap as bs
from ct_patientflow.metrics import binary_metrics

WEIGHTED = {
    "auroc": bs.weighted_auroc,
    "auprc": bs.weighted_auprc,
    "balanced_accuracy": bs.weighted_balanced_accuracy,
    "brier": bs.weighted_brier,
}
SKLEARN = {
    "auroc": lambda y, p, w: roc_auc_score(y, p, sample_weight=w),
    "auprc": lambda y, p, w: average_precision_score(y, p, sample_weight=w),
    "balanced_accuracy": lambda y, p, w: balanced_accuracy_score(
        y, p >= 0.5, sample_weight=w
    ),
    "brier": lambda y, p, w: brier_score_loss(y, p, sample_weight=w),
}


def random_rows(seed, n_rows=120, n_patients=30):
    """Labels, probabilities rounded to one decimal (many ties) and a patient
    per row, every patient holding at least one row."""
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, n_rows)
    probs = np.round(rng.random(n_rows), 1)
    extra = rng.integers(0, n_patients, n_rows - n_patients)
    patient = rng.permutation(np.r_[np.arange(n_patients), extra])
    return labels, probs, patient


@pytest.mark.parametrize("metric", WEIGHTED)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_weighted_metrics_equal_sklearn_with_sample_weight(metric, seed):
    labels, probs, _ = random_rows(seed)
    rng = np.random.default_rng(100 + seed)
    weights = rng.random((4, labels.size)) * (rng.random((4, labels.size)) > 0.2)
    weights[1] = rng.integers(0, 4, labels.size)  # integer weights, some zero
    rows = np.arange(labels.size)  # one weight per row
    got = WEIGHTED[metric](labels, probs, rows, weights)
    want = [SKLEARN[metric](labels, probs, w) for w in weights]
    assert got.shape == (4,)
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)


@pytest.mark.parametrize("metric", WEIGHTED)
def test_unit_weights_equal_binary_metrics(metric):
    labels, probs, patient = random_rows(3)
    got = WEIGHTED[metric](labels, probs, patient, np.ones(patient.max() + 1))
    assert got == pytest.approx(binary_metrics(labels, probs)[metric], abs=1e-12)


@pytest.mark.parametrize("metric", WEIGHTED)
def test_integer_patient_weights_equal_duplicated_rows(metric):
    labels, probs, patient = random_rows(4)
    multiplicities = np.random.default_rng(5).integers(0, 4, patient.max() + 1)
    rows = np.repeat(np.arange(labels.size), multiplicities[patient])
    got = WEIGHTED[metric](labels, probs, patient, multiplicities)
    want = binary_metrics(labels[rows], probs[rows])[metric]
    assert got == pytest.approx(want, abs=1e-12)


@pytest.mark.parametrize("metric", WEIGHTED)
def test_replicate_without_both_classes_is_nan(metric):
    labels = np.array([0, 1, 0, 0])
    probs = np.array([0.2, 0.7, 0.4, 0.9])
    patient = np.array([0, 1, 1, 2])
    weights = np.array([[1, 0, 1], [0, 1, 0], [1, 1, 1]])  # no positive; ok; ok
    got = WEIGHTED[metric](labels, probs, patient, weights)
    assert np.isnan(got[0])
    assert np.isfinite(got[1:]).all()


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_citl_is_the_weighted_mean_probability_minus_the_observed_rate(seed):
    labels, probs, _ = random_rows(seed)
    rng = np.random.default_rng(100 + seed)
    weights = rng.random((4, labels.size)) * (rng.random((4, labels.size)) > 0.2)
    weights[1] = rng.integers(0, 4, labels.size)  # integer weights, some zero
    rows = np.arange(labels.size)
    got = bs.weighted_calibration_in_the_large(labels, probs, rows, weights)
    want = [
        np.average(probs, weights=w) - np.average(labels, weights=w) for w in weights
    ]
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)


def test_citl_hand_worked_with_patient_weights():
    labels = [1, 0, 0, 1]
    probs = [0.5, 0.4, 0.3, 0.9]
    patient = [0, 0, 1, 2]
    weights = np.array([[1, 1, 1], [2, 0, 1], [0, 3, 0]])
    got = bs.weighted_calibration_in_the_large(labels, probs, patient, weights)
    # Unit: (2.1 - 2) / 4. [2, 0, 1]: (2 (-0.5 + 0.4) + (0.9 - 1)) / 5. [0, 3, 0]:
    # patient 1 alone, no positive.
    np.testing.assert_allclose(got[:2], [0.025, -0.06], rtol=0, atol=1e-12)
    assert np.isnan(got[2])


def test_citl_integer_patient_weights_equal_duplicated_rows():
    labels, probs, patient = random_rows(4)
    multiplicities = np.random.default_rng(5).integers(0, 4, patient.max() + 1)
    rows = np.repeat(np.arange(labels.size), multiplicities[patient])
    got = bs.weighted_calibration_in_the_large(labels, probs, patient, multiplicities)
    assert got == pytest.approx(probs[rows].mean() - labels[rows].mean(), abs=1e-12)


def test_patient_multiplicities_draw_every_patient_count_per_replicate():
    weights = bs.patient_multiplicities(np.random.default_rng(0), 7, 500)
    assert weights.shape == (500, 7)
    assert (weights.sum(axis=1) == 7).all()


def test_group_replicates_average_the_drawn_runs():
    run_values = np.array([[1.0, 2.0], [3.0, 4.0]])  # (runs, replicates)
    draws = np.array([[0, 0], [0, 1]])  # replicate 0: run 0 twice; 1: runs 0, 1
    np.testing.assert_array_equal(bs.group_replicates(run_values, draws), [1, 3])


def bootstrap(groups, labels, patient, n_replicates=60, chunk_size=10_000, seed=0):
    group_rngs = {
        key: np.random.default_rng([seed, i + 1]) for i, key in enumerate(groups)
    }
    return bs.bootstrap_groups(
        labels,
        patient,
        groups,
        WEIGHTED,
        n_replicates,
        np.random.default_rng([seed, 0]),
        group_rngs,
        chunk_size,
    )


def invented_groups(labels, n_runs=(3, 2), seed=0):
    rng = np.random.default_rng(seed)
    return {
        f"g{i}": np.clip(labels * 0.3 + rng.random((n, labels.size)) * 0.7, 0, 1)
        for i, n in enumerate(n_runs)
    }


def test_bootstrap_groups_same_seed_same_output_and_chunking_invisible():
    labels, _, patient = random_rows(7)
    groups = invented_groups(labels)
    whole = bootstrap(groups, labels, patient)
    again = bootstrap(groups, labels, patient)
    chunked = bootstrap(groups, labels, patient, chunk_size=7)
    other_seed = bootstrap(groups, labels, patient, seed=1)
    for metric in WEIGHTED:
        for key in groups:
            reps = whole.replicates[metric][key]
            np.testing.assert_array_equal(reps, again.replicates[metric][key])
            np.testing.assert_array_equal(reps, chunked.replicates[metric][key])
            assert not np.array_equal(reps, other_seed.replicates[metric][key])


def test_bootstrap_groups_counts_undefined_replicates():
    labels = np.array([1, 0, 0])
    patient = np.array([0, 1, 2])
    groups = {"g": np.array([[0.9, 0.1, 0.4]])}
    result = bootstrap(groups, labels, patient, n_replicates=400)
    nan = np.isnan(result.replicates["auroc"]["g"])
    # The positive patient is left out with probability (2/3)^3.
    assert result.undefined == nan.sum() > 0
    for metric in WEIGHTED:
        assert (nan == np.isnan(result.replicates[metric]["g"])).all()


def test_groups_share_the_patient_resample():
    """Two groups holding the same single run differ in no replicate: every
    group is scored under the same patient multiplicities (the pairing)."""
    labels, _, patient = random_rows(8)
    run = invented_groups(labels, n_runs=(1,))["g0"]
    result = bootstrap({"a": run, "b": run}, labels, patient, n_replicates=200)
    for metric in WEIGHTED:
        a, b = result.replicates[metric]["a"], result.replicates[metric]["b"]
        assert np.array_equal(a, b)
        assert np.unique(a).size > 1  # the replicates do vary


def test_contrast_hand_worked():
    a = np.array([0.1, 0.2, -0.1, 0.0, 0.3, np.nan])
    c = bs.contrast(0.8, a, 0.7, np.zeros(6), margin=0.05)
    assert c["delta"] == pytest.approx(0.1)
    assert c["replicates"] == 5  # the NaN replicate is dropped
    assert c["p_superior"] == pytest.approx(3 / 6)  # 1 + #{-0.1, 0.0}
    assert c["p_non_inferior"] == pytest.approx(2 / 6)  # 1 + #{-0.1}
    assert c["p_inferior"] == pytest.approx(5 / 6)  # 1 + #{0.1, 0.2, 0.0, 0.3}
    assert c["p_two_sided"] == 1
    np.testing.assert_allclose(
        [c["ci_low"], c["ci_high"]], np.percentile(a[:5], [2.5, 97.5])
    )


@pytest.mark.parametrize("n_replicates", [199, 1000, 4001])
def test_one_sided_flags_agree_with_the_interval(n_replicates):
    """p < 0.025 puts the interval bound beyond the null, also at the cut: k
    differences at or below the null (one exactly on it), the rest above."""
    margin = 0.05
    rng = np.random.default_rng(n_replicates)
    zeros = np.zeros(n_replicates)
    for k in range(int(0.05 * n_replicates)):
        below = -rng.random(k) * 0.01
        above = 0.001 + rng.random(n_replicates - k) * 0.1
        if k:
            below[0] = 0.0
        deltas = rng.permutation(np.r_[below, above])
        superiority = bs.contrast(0, deltas, 0, zeros, margin)
        if superiority["p_superior"] < 0.025:
            assert superiority["ci_low"] > 0
        non_inferiority = bs.contrast(0, deltas - margin, 0, zeros, margin)
        if non_inferiority["p_non_inferior"] < 0.025:
            assert non_inferiority["ci_low"] > -margin
        inferiority = bs.contrast(0, -deltas, 0, zeros, margin)
        if inferiority["p_inferior"] < 0.025:
            assert inferiority["ci_high"] < 0
        # The p-value crosses 0.025 within the range of k.
        assert superiority["p_superior"] < 0.025 or k > 0.025 * n_replicates - 2


def test_holm_hand_worked():
    adjusted, multiplier, setter = bs.holm([0.01, 0.04, 0.03, 0.005])
    # Sorted: 0.005 x 4 = 0.02; 0.01 x 3 = 0.03; 0.03 x 2 = 0.06; 0.04 x 1 -> 0.06.
    np.testing.assert_allclose(adjusted, [0.03, 0.06, 0.06, 0.02])
    np.testing.assert_array_equal(multiplier, [3, 2, 2, 4])
    np.testing.assert_array_equal(setter, [0, 2, 2, 3])
    np.testing.assert_allclose(bs.holm([0.5, 0.6])[0], [1, 1])  # capped at 1


def test_holm_counts_missing_hypotheses_as_never_rejected():
    adjusted = bs.holm([0.01, 0.02], n_hypotheses=4)[0]
    np.testing.assert_allclose(adjusted, [0.04, 0.06])  # 0.01 x 4, 0.02 x 3
    np.testing.assert_allclose(
        adjusted, bs.holm([0.01, 0.02, 1, 1])[0][:2]
    )  # same as padding with p = 1
    with pytest.raises(ValueError):
        bs.holm([0.1, 0.2, 0.3], n_hypotheses=2)


def test_holm_monte_carlo_error_uses_the_setting_p_value():
    p = np.array([0.01, 0.04, 0.03, 0.005])
    error = bs.holm_monte_carlo_error(p, 1000)

    def se(value, multiplier):
        return multiplier * np.sqrt(value * (1 - value) / 1000)

    np.testing.assert_allclose(
        error, [se(0.01, 3), se(0.03, 2), se(0.03, 2), se(0.005, 4)]
    )
