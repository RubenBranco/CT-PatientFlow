"""
Paired patient-level bootstrap for comparing groups of prognosis runs.

All runs of a task score the same test snapshots, so in each replicate they
share one resample of the test patients: that is the pairing. A replicate
draws each patient's multiplicity from Multinomial(P, 1/P), and every snapshot
of a patient is weighted by its patient's multiplicity. The weighted metrics
take these multiplicities for many replicates at once: each reduces a run to
per-patient sums and then needs one matrix product with the multiplicities.

A group of runs (an arm at a training size: its datasets; the real arm: its
seeds) is resampled as well: in each replicate it draws its runs with
replacement, independently of the other groups, and averages them.
`contrast` turns the replicates of two groups into a difference with a
percentile interval and bootstrap p-values, and `holm` adjusts a family of
p-values.

Pure numpy; no I/O.
"""

from dataclasses import dataclass
from typing import Callable, Dict, Hashable, Mapping, Optional, Tuple

import numpy as np

# metric(labels, probs, patient, weights) -> one value per replicate.
Metric = Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray], np.ndarray]


def patient_multiplicities(
    rng: np.random.Generator, n_patients: int, n_replicates: int
) -> np.ndarray:
    """
    How many times each test patient is drawn in each replicate.

    Returns:
        Integer array of shape (n_replicates, n_patients), each row a draw from
        Multinomial(n_patients, 1 / n_patients).
    """
    probabilities = np.full(n_patients, 1.0 / n_patients)
    return rng.multinomial(n_patients, probabilities, size=n_replicates)


def _inputs(labels, probs, patient, weights):
    """The metric arguments as arrays: bool labels, float probs and weights."""
    labels = np.asarray(labels).astype(bool)
    probs = np.asarray(probs, dtype=np.float64)
    patient = np.asarray(patient, dtype=np.int64)
    weights = np.asarray(weights, dtype=np.float64)
    return labels, probs, patient, weights


def _per_patient(values: np.ndarray, patient: np.ndarray, n_patients: int):
    """Sum of ``values`` (one per row) over the rows of each patient."""
    return np.bincount(patient, weights=values, minlength=n_patients)


def _rows_to_patients(patient: np.ndarray, n_patients: int) -> np.ndarray:
    """One-hot matrix of shape (rows, patients): row i -> its patient."""
    return np.eye(n_patients)[patient]


def _class_totals(labels, patient, weights) -> Tuple[np.ndarray, np.ndarray]:
    """Weight of the positive rows and of the negative rows, per replicate."""
    n_patients = weights.shape[-1]
    positives = _per_patient(labels.astype(np.float64), patient, n_patients)
    negatives = _per_patient((~labels).astype(np.float64), patient, n_patients)
    return weights @ positives, weights @ negatives


def _defined_only(values, total_pos, total_neg) -> np.ndarray:
    """NaN where a replicate has no positive or no negative weight."""
    return np.where((total_pos > 0) & (total_neg > 0), values, np.nan)


def weighted_auroc(labels, probs, patient, weights) -> np.ndarray:
    """
    Area under the ROC curve with row weights, ties counted as half.

    The weighted share of (positive, negative) row pairs in which the positive
    row scores higher, a tie counting one half: ``roc_auc_score`` with
    ``sample_weight``. Row i has weight ``weights[..., patient[i]]``.

    Args:
        labels: 0/1 label per row (test snapshot), shape (rows,).
        probs: predicted probability per row, shape (rows,).
        patient: the weight column of each row (its patient), shape (rows,).
        weights: weight per patient, shape (patients,) or (replicates, patients).

    Returns:
        Shape ``weights.shape[:-1]``: one value per replicate. Like every metric
        here, NaN where a replicate has no positive or no negative weight.
    """
    labels, probs, patient, weights = _inputs(labels, probs, patient, weights)
    n_patients = weights.shape[-1]
    pos, neg = probs[labels], probs[~labels]
    # Per (positive row, negative row): 1 if the positive scores higher, 1/2 on a tie.
    wins = (pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])
    # Summed over the row pairs of each (positive's patient, negative's patient).
    patient_wins = (
        _rows_to_patients(patient[labels], n_patients).T
        @ wins
        @ _rows_to_patients(patient[~labels], n_patients)
    )
    total_pos, total_neg = _class_totals(labels, patient, weights)
    with np.errstate(divide="ignore", invalid="ignore"):
        auroc = ((weights @ patient_wins) * weights).sum(axis=-1) / (
            total_pos * total_neg
        )
    return _defined_only(auroc, total_pos, total_neg)


def weighted_auprc(labels, probs, patient, weights) -> np.ndarray:
    """
    Average precision with row weights: ``average_precision_score`` with
    ``sample_weight``.

    AP sums, over the distinct scores t from high to low, the gain in recall at
    t times the precision at t, where t predicts positive every row scoring at
    least t. Only the scores of positive rows raise the recall, so only those
    thresholds are summed. Arguments and return value as in `weighted_auroc`.
    """
    labels, probs, patient, weights = _inputs(labels, probs, patient, weights)
    n_patients = weights.shape[-1]
    thresholds = np.unique(probs[labels])
    at_or_above = probs[None, :] >= thresholds[:, None]  # (thresholds, rows)
    at = probs[None, :] == thresholds[:, None]
    to_patients = _rows_to_patients(patient, n_patients)

    def weighted_count(rows):  # rows: (thresholds, rows) -> (..., thresholds)
        return weights @ (rows.astype(np.float64) @ to_patients).T

    true_pos = weighted_count(at_or_above & labels)
    false_pos = weighted_count(at_or_above & ~labels)
    new_true_pos = weighted_count(at & labels)
    predicted_pos = true_pos + false_pos
    precision = np.divide(
        true_pos,
        predicted_pos,
        out=np.zeros_like(true_pos),
        where=predicted_pos > 0,  # else no true positive is gained there
    )
    total_pos, total_neg = _class_totals(labels, patient, weights)
    with np.errstate(divide="ignore", invalid="ignore"):
        auprc = (new_true_pos * precision).sum(axis=-1) / total_pos
    return _defined_only(auprc, total_pos, total_neg)


def weighted_balanced_accuracy(
    labels, probs, patient, weights, threshold: float = 0.5
) -> np.ndarray:
    """
    Mean of the weighted true-positive and true-negative rates, predicting
    positive when ``probs >= threshold``. Arguments and return value as in
    `weighted_auroc`.
    """
    labels, probs, patient, weights = _inputs(labels, probs, patient, weights)
    n_patients = weights.shape[-1]
    predicted = probs >= threshold
    true_pos = weights @ _per_patient(
        (labels & predicted).astype(np.float64), patient, n_patients
    )
    true_neg = weights @ _per_patient(
        (~labels & ~predicted).astype(np.float64), patient, n_patients
    )
    total_pos, total_neg = _class_totals(labels, patient, weights)
    with np.errstate(divide="ignore", invalid="ignore"):
        balanced_accuracy = (true_pos / total_pos + true_neg / total_neg) / 2
    return _defined_only(balanced_accuracy, total_pos, total_neg)


def weighted_brier(labels, probs, patient, weights) -> np.ndarray:
    """
    Weighted mean squared error of the probabilities, sum w (p - y)^2 / sum w.
    Arguments and return value as in `weighted_auroc`; NaN without a positive or
    a negative too, so that every metric uses the same replicates.
    """
    labels, probs, patient, weights = _inputs(labels, probs, patient, weights)
    squared_error = _per_patient((probs - labels) ** 2, patient, weights.shape[-1])
    total_pos, total_neg = _class_totals(labels, patient, weights)
    # Summed per replicate rather than by a matrix product, whose rounding can
    # depend on the number of replicates (the other metrics' products are exact).
    with np.errstate(divide="ignore", invalid="ignore"):
        brier = (weights * squared_error).sum(axis=-1) / (total_pos + total_neg)
    return _defined_only(brier, total_pos, total_neg)


def weighted_calibration_in_the_large(labels, probs, patient, weights) -> np.ndarray:
    """
    Calibration-in-the-large: the weighted mean probability minus the weighted
    observed rate, sum w (p - y) / sum w; above 0 when the probabilities are too
    high on average. It is linear in the probabilities, so the mean over runs is
    the value of their mean prediction (the bias of a group's mean). Arguments,
    return value and summation as in `weighted_brier`.
    """
    labels, probs, patient, weights = _inputs(labels, probs, patient, weights)
    residual = _per_patient(probs - labels, patient, weights.shape[-1])
    total_pos, total_neg = _class_totals(labels, patient, weights)
    with np.errstate(divide="ignore", invalid="ignore"):
        citl = (weights * residual).sum(axis=-1) / (total_pos + total_neg)
    return _defined_only(citl, total_pos, total_neg)


def group_replicates(run_values: np.ndarray, draws: np.ndarray) -> np.ndarray:
    """
    Mean of the drawn runs in each replicate.

    Args:
        run_values: metric of each run in each replicate, shape (runs, replicates).
        draws: indices of the runs drawn in each replicate, shape (replicates, k).

    Returns:
        Shape (replicates,).
    """
    return np.take_along_axis(run_values.T, draws, axis=1).mean(axis=1)


@dataclass
class GroupBootstrap:
    """
    Bootstrap of the run groups of one task (`bootstrap_groups`).

    Attributes:
        point: metric -> group -> mean of the group's runs on the full test set.
        replicates: metric -> group -> group mean per replicate, shape
            (replicates,).
        undefined: replicates without a positive or a negative; every metric is
            NaN in them.
    """

    point: Dict[str, Dict[Hashable, float]]
    replicates: Dict[str, Dict[Hashable, np.ndarray]]
    undefined: int


def bootstrap_groups(
    labels: np.ndarray,
    patient: np.ndarray,
    groups: Mapping[Hashable, np.ndarray],
    metrics: Mapping[str, Metric],
    n_replicates: int,
    patient_rng: np.random.Generator,
    group_rngs: Mapping[Hashable, np.random.Generator],
    chunk_size: int = 10_000,
) -> GroupBootstrap:
    """
    Paired bootstrap of groups of runs that score the same test rows.

    In each replicate the patient multiplicities are drawn once, from
    ``patient_rng``, and shared by every run. Each group then draws as many runs
    as it has, with replacement, from its own generator in ``group_rngs``, and
    averages their metric under those weights. The point estimate of a group is
    the mean of its runs at unit weights (the full test set).

    Replicates are generated ``chunk_size`` at a time to bound memory. Each
    generator is consumed in replicate order and by nothing else, so the result
    does not depend on ``chunk_size``.

    Args:
        labels: 0/1 label per test row, shape (rows,).
        patient: patient index of each row, every value in [0, patients) used.
        groups: group key -> predicted probabilities of its runs, shape
            (runs, rows).
        metrics: name -> weighted metric, e.g. `weighted_auroc`.
        n_replicates: number of bootstrap replicates.
        patient_rng: generator of the patient multiplicities.
        group_rngs: group key -> generator of that group's run draws.
        chunk_size: replicates generated at a time.
    """
    labels = np.asarray(labels).astype(bool)
    patient = np.asarray(patient, dtype=np.int64)
    n_patients = int(patient.max()) + 1
    if np.unique(patient).size != n_patients:
        raise ValueError("patient indices must be 0, 1, ..., P - 1, each used")
    groups = {key: np.atleast_2d(np.asarray(probs)) for key, probs in groups.items()}

    unit = np.ones(n_patients)
    point = {
        name: {
            key: float(np.mean([metric(labels, p, patient, unit) for p in probs]))
            for key, probs in groups.items()
        }
        for name, metric in metrics.items()
    }

    parts = {name: {key: [] for key in groups} for name in metrics}
    undefined = 0
    for start in range(0, n_replicates, chunk_size):
        size = min(chunk_size, n_replicates - start)
        weights = patient_multiplicities(patient_rng, n_patients, size)
        weights = weights.astype(np.float64)
        total_pos, total_neg = _class_totals(labels, patient, weights)
        undefined += int(np.sum((total_pos == 0) | (total_neg == 0)))
        for key, probs in groups.items():
            n_runs = len(probs)
            draws = group_rngs[key].integers(n_runs, size=(size, n_runs))
            for name, metric in metrics.items():
                run_values = np.stack(
                    [metric(labels, p, patient, weights) for p in probs]
                )
                parts[name][key].append(group_replicates(run_values, draws))

    replicates = {
        name: {key: np.concatenate(chunks) for key, chunks in by_group.items()}
        for name, by_group in parts.items()
    }
    return GroupBootstrap(point=point, replicates=replicates, undefined=undefined)


def contrast(
    point_a: float,
    replicates_a: np.ndarray,
    point_b: float,
    replicates_b: np.ndarray,
    margin: float = 0.0,
) -> Dict[str, float]:
    """
    Difference A - B: point estimate, 95% percentile interval and p-values.

    The replicate differences are ``replicates_a - replicates_b``; those that
    are NaN are dropped, leaving n. Each one-sided p-value is
    (1 + count) / (n + 1):

    - ``p_superior`` (null: A - B <= 0): count of differences <= 0;
    - ``p_non_inferior`` (null: A - B <= -margin): count of differences <= -margin;
    - ``p_inferior`` (null: A - B >= 0): count of differences >= 0;
    - ``p_two_sided``: min(1, 2 x the smaller of ``p_superior`` and ``p_inferior``).

    Returns:
        Dict with ``delta`` (``point_a - point_b``), ``ci_low`` and ``ci_high``
        (2.5th and 97.5th percentiles of the differences), ``replicates`` (n)
        and the four p-values.
    """
    deltas = replicates_a - replicates_b
    deltas = deltas[np.isfinite(deltas)]
    n = deltas.size
    ci_low, ci_high = np.percentile(deltas, [2.5, 97.5])

    def p_value(count) -> float:
        return float((1 + count) / (n + 1))

    p_superior = p_value(np.sum(deltas <= 0))
    p_inferior = p_value(np.sum(deltas >= 0))
    return {
        "delta": float(point_a - point_b),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "replicates": int(n),
        "p_superior": p_superior,
        "p_non_inferior": p_value(np.sum(deltas <= -margin)),
        "p_inferior": p_inferior,
        "p_two_sided": min(1.0, 2 * min(p_superior, p_inferior)),
    }


def holm(
    p_values, n_hypotheses: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Holm step-down adjusted p-values.

    The k-th smallest of m p-values (k = 1..m) is multiplied by m - k + 1; the
    adjusted p-value is the running maximum of these products in that order,
    capped at 1. With ``n_hypotheses`` larger than the number of p-values, the
    missing hypotheses count as never rejected (p = 1), so the adjustment is
    the one over the whole family.

    Returns:
        ``(adjusted, multiplier, setter)``, each in the order of ``p_values``:
        ``adjusted[i] = min(1, multiplier[i] * p_values[setter[i]])``, where
        ``setter[i]`` is the index of the p-value whose product sets
        ``adjusted[i]``.
    """
    p = np.asarray(p_values, dtype=np.float64)
    m = p.size if n_hypotheses is None else n_hypotheses
    if m < p.size:
        raise ValueError(f"n_hypotheses={m} < {p.size} p-values")
    order = np.argsort(p, kind="stable")
    multipliers = (m - np.arange(p.size)).astype(np.float64)
    products = multipliers * p[order]
    running = np.maximum.accumulate(products)
    # Rank (in sorted order) of the product that sets each running maximum.
    new_maximum = np.ones(p.size, dtype=bool)
    new_maximum[1:] = products[1:] > running[:-1]
    setter_rank = np.maximum.accumulate(np.where(new_maximum, np.arange(p.size), 0))

    adjusted = np.empty(p.size)
    multiplier = np.empty(p.size)
    setter = np.empty(p.size, dtype=np.int64)
    adjusted[order] = np.minimum(running, 1.0)
    multiplier[order] = multipliers[setter_rank]
    setter[order] = order[setter_rank]
    return adjusted, multiplier, setter


def holm_monte_carlo_error(
    p_values, n_replicates, n_hypotheses: Optional[int] = None
) -> np.ndarray:
    """
    Monte-Carlo standard error of each Holm-adjusted bootstrap p-value.

    The Holm multiplier times sqrt(p (1 - p) / n) of the raw p-value p that sets
    the adjusted one, n being that p-value's replicates (a scalar or one per
    p-value).
    """
    p = np.asarray(p_values, dtype=np.float64)
    n = np.broadcast_to(np.asarray(n_replicates, dtype=np.float64), p.shape)
    _, multiplier, setter = holm(p, n_hypotheses)
    p_set = p[setter]
    return multiplier * np.sqrt(p_set * (1 - p_set) / n[setter])
