"""
Fidelity of generated patients against the real train patients (F1-F4).

The metrics of PatientFlow's evaluation and further ones. Every
function takes harmonised visit frames or the per-patient frames of
`ct_patientflow.patient_frames`; none reads or writes files.

- F1, marginals: KS, Welch t and Wasserstein distance of each numeric static column
  (sentinels as missing); the 3-SD tail shares, per tail, of the patients whose value
  lies below or above the real train mean -/+ 3 SD; a G-test with a permutation
  p-value and the Jensen-Shannon distance of each categorical column, with levels
  only one side holds as their own level; support coverage, the mean over
  categorical columns of the generated over the real number of levels.
- F2, joint structure: static correlation distance (PCD; Cramer's V on contingency
  tables restricted to the real levels, with 1 added to every cell of both sides'
  tables) and within-patient temporal PCD, eMSAS, lag-1 correlation of each item,
  inter-visit intervals, visit counts, per-item missingness and co-missingness,
  first-visit bulbar and limb subscores by onset site.
- F3, clinical rules: onset rule R1 and recovery rule R2 (a value more than 1 above
  the minimum of the item's earlier observed values; visits where the item is -1
  are ignored).
- F4, events: occurrence, co-occurrence, order and simultaneous events, and the
  share of the event combinations unique in real train that other patients hold.

Rates are `Rate`s and group means `Mean`s (`ct_patientflow.disclosure`), so that
what describes fewer than `MIN_PATIENTS` real patients can be bounded or withheld.
Real numeric missingness and never-observed items (`COARSE`) are published in whole
percent (`published_real`).
"""

from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from typing import Dict, Iterable, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
from msas_pytorch import msas
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, ttest_ind, wasserstein_distance
from scipy.stats.contingency import association

from ct_patientflow.disclosure import (
    MIN_PATIENTS,
    WITHHELD,
    Mean,
    Metric,
    Rate,
    shown,
    value,
)
from ct_patientflow.patient_frames import (
    CATEGORICAL,
    EVENTS,
    INTERVAL,
    ITEMS,
    LEVELS,
    NUMERIC,
    combination_keys,
    event_visits,
    static_frame,
    to_tensors,
)

P_THRESHOLD = 0.01
N_PERMUTATIONS = 999
BULBAR = ("P1", "P2", "P3")
LIMB = ("P4", "P5", "P6", "P7", "P8", "P9")
LIMB_SITE = ("Limb_O", "Limbs_Impairment", "Limbs_Side")
RARE_LEVELS = ("order", "timed")
EMSAS_STATISTICS = (torch.mean, torch.std, torch.median, torch.max, torch.min)


# F1: marginals


def numeric_tests(real: pd.Series, other: pd.Series) -> Dict[str, Metric]:
    """
    KS, Welch t and Wasserstein distance of `other` against `real` (missing values
    dropped), and the 3-SD tail shares: the patients of `other` whose value lies
    below or above the mean of `real` -/+ 3 SD (ddof 1), over all its patients (a
    missing value is in neither tail), so that the total is the number of patients.
    """
    n_other = len(other)
    real = real.dropna().to_numpy(float)
    other = other.dropna().to_numpy(float)
    ks = ks_2samp(real, other)
    welch = ttest_ind(real, other, equal_var=False)
    mean, sd = real.mean(), real.std(ddof=1)
    return {
        "ks_stat": float(ks.statistic),
        "ks_p": float(ks.pvalue),
        "welch_t": float(welch.statistic),
        "welch_p": float(welch.pvalue),
        "wasserstein": float(wasserstein_distance(real, other)),
        "below_3sd": Rate(int((other < mean - 3 * sd).sum()), n_other),
        "above_3sd": Rate(int((other > mean + 3 * sd).sum()), n_other),
    }


def _level_counts(real: pd.Series, other: pd.Series) -> np.ndarray:
    """2 x levels table of the values, over the levels either side holds."""
    values = np.concatenate([real.to_numpy(), other.to_numpy()]).astype(str)
    _, codes = np.unique(values, return_inverse=True)
    n_levels = codes.max() + 1
    return np.stack(
        [
            np.bincount(codes[: len(real)], minlength=n_levels),
            np.bincount(codes[len(real) :], minlength=n_levels),
        ]
    )


def g_statistic(table: np.ndarray) -> np.ndarray:
    """Log-likelihood ratio statistic of each 2 x L table in `table` (..., 2, L),
    without continuity correction."""
    table = np.asarray(table, dtype=float)
    expected = (
        table.sum(-1, keepdims=True)
        * table.sum(-2, keepdims=True)
        / table.sum((-2, -1), keepdims=True)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(table > 0, table * np.log(table / expected), 0.0)
    return 2 * terms.sum((-2, -1))


def g_test(
    real: pd.Series,
    other: pd.Series,
    rng: np.random.Generator,
    n_permutations: int = N_PERMUTATIONS,
) -> Tuple[float, float]:
    """
    G statistic of `real` vs `other` and its permutation p-value: the share of
    tables, drawn with the margins fixed (each a permutation of the pooled values),
    whose statistic is at least the observed one, counting the observed table.
    """
    table = _level_counts(real, other)
    observed = float(g_statistic(table))
    if table.shape[1] < 2:
        return observed, 1.0
    totals = table.sum(0)
    first = rng.multivariate_hypergeometric(totals, len(real), size=n_permutations)
    null = g_statistic(np.stack([first, totals - first], axis=-2))
    return observed, float((1 + (null >= observed - 1e-9).sum()) / (1 + n_permutations))


def js_distance(real: pd.Series, other: pd.Series) -> float:
    """Jensen-Shannon distance (base 2) between the level frequencies."""
    table = _level_counts(real, other)
    return float(jensenshannon(table[0], table[1], base=2))


def support_coverage(
    real: pd.DataFrame, other: pd.DataFrame, columns: Sequence[str] = CATEGORICAL
) -> float:
    """Support coverage: the mean over `columns` of the number of levels in `other`
    over that in `real`."""
    return float(
        np.mean(
            [
                other[c].nunique(dropna=False) / real[c].nunique(dropna=False)
                for c in columns
            ]
        )
    )


# F2: joint structure, progression, missingness


def static_correlations(
    static: pd.DataFrame,
    numeric: Sequence[str] = NUMERIC,
    categorical: Sequence[str] = CATEGORICAL,
    levels: Optional[Dict[str, np.ndarray]] = None,
) -> np.ndarray:
    """
    Static correlation matrix over `numeric` + `categorical`: Pearson between
    numeric columns (pairwise complete), Cramer's V between categorical ones, NaN
    between the two kinds. Each contingency table is restricted to `levels` per
    categorical column (the real ones; default: the frame's own) and 1 is added to
    every cell, so a frame compared with itself scores 0.
    """
    columns = [*numeric, *categorical]
    codes, sizes = {}, {}
    for column in categorical:
        column_levels = np.unique(static[column]) if levels is None else levels[column]
        codes[column] = pd.Categorical(static[column], categories=column_levels).codes
        sizes[column] = len(column_levels)
    corrs = np.eye(len(columns))
    for i, j in combinations(range(len(columns)), 2):
        a, b = columns[i], columns[j]
        if a in codes and b in codes:
            kept = (codes[a] >= 0) & (codes[b] >= 0)
            table = np.bincount(
                codes[a][kept] * sizes[b] + codes[b][kept],
                minlength=sizes[a] * sizes[b],
            ).reshape(sizes[a], sizes[b])
            corrs[i, j] = association(table + 1)
        elif a in numeric and b in numeric:
            corrs[i, j] = static[a].corr(static[b])
        else:
            corrs[i, j] = np.nan
        corrs[j, i] = corrs[i, j]
    return corrs


def within_patient_correlations(
    frame: pd.DataFrame, items: Sequence[str] = ITEMS, min_periods: int = 10
) -> pd.DataFrame:
    """Temporal correlation: Pearson between items after centring each on its
    patient's mean, -1 as missing, visits with no observed item dropped."""
    x = frame[["REF", *items]].copy()
    x[list(items)] = x[list(items)].replace(-1, np.nan)
    x = x[x[list(items)].notna().any(axis=1)]
    centred = x[list(items)] - x.groupby("REF")[list(items)].transform("mean")
    return centred.corr(method="pearson", min_periods=min_periods)


def pcd(real: np.ndarray, other: np.ndarray) -> float:
    """Pairwise correlation distance: Frobenius norm of the difference, NaN as 0."""
    return float(
        np.linalg.norm(np.nan_to_num(np.asarray(real) - np.asarray(other)), "fro")
    )


def missing_correlations(frame: pd.DataFrame) -> np.ndarray:
    """
    Phi correlations between the items' never-observed indicators (`missingness`).
    An item whose indicator is constant correlates 0 with the others and 1 with
    itself, so a side without the pattern is not scored as matching it.
    """
    corr = np.nan_to_num(missingness(frame)[0].astype(float).corr().to_numpy())
    np.fill_diagonal(corr, 1.0)
    return corr


def emsas(module, real: pd.DataFrame, other: pd.DataFrame) -> float:
    """
    eMSAS (``msas_pytorch``) of `other` against `real` (equal numbers of patients),
    both encoded by the legacy data `module` (left unchanged). The first visit's
    interval is 0 on both sides (`harmonise`). A static level train lacks (real
    test patients can hold one) is a category of its own; the extra, empty elsewhere,
    leaves the score unchanged.
    """
    real_static, real_temporal, _ = to_tensors(module, real)
    other_static, other_temporal, _ = to_tensors(module, other)
    static, temporal = (
        module.features.static_features(),
        module.features.temporal_features(),
    )
    indices = static.categorical_features_indices()
    n_levels = torch.LongTensor(static.categorical_features_num_categories())
    for tensor in (real_static, other_static):
        codes = tensor[:, indices]
        tensor[:, indices] = torch.where(codes < 0, n_levels.to(codes.dtype), codes)
    return msas(
        real_temporal,
        other_temporal,
        list(EMSAS_STATISTICS),
        discrete_temporal_features_indices=torch.LongTensor(
            temporal.categorical_features_indices()
        ),
        discrete_temporal_features_num_categories=torch.LongTensor(
            temporal.categorical_features_num_categories()
        ),
        real_static_data=real_static,
        synthetic_static_data=other_static,
        discrete_static_features_indices=torch.LongTensor(
            static.categorical_features_indices()
        ),
        discrete_static_features_num_categories=n_levels + 1,
        enforce_temporal_shape=False,
    ).item()


def lag1_correlations(frame: pd.DataFrame) -> pd.Series:
    """Per item, Pearson correlation between consecutive visits of a patient, over
    the pairs in which both are observed."""
    items = frame[list(ITEMS)].where(frame[list(ITEMS)].ne(-1))
    following = items.groupby(frame["REF"]).shift(-1)
    return pd.Series({item: items[item].corr(following[item]) for item in ITEMS})


def intervals(frame: pd.DataFrame) -> np.ndarray:
    """Days between consecutive visits (every visit but each patient's first)."""
    return frame.loc[frame["REF"].duplicated(), INTERVAL].to_numpy(float)


def visit_counts(frame: pd.DataFrame) -> np.ndarray:
    return frame.groupby("REF").size().to_numpy()


def missingness(frame: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Per patient and item: missing (-1) at every visit, and mixed (missing at some
    visits, observed at others; never in the real data)."""
    missing = frame[list(ITEMS)].eq(-1).groupby(frame["REF"], sort=False)
    every, some = missing.all(), missing.any()
    return every, some & ~every


def first_visit_subscores(frame: pd.DataFrame) -> pd.DataFrame:
    """Per patient: onset site, and the bulbar (P1-P3) and limb (P4-P9) sums at the
    first visit (NaN if an item is missing)."""
    first = frame.groupby("REF", sort=False).first()
    out = pd.DataFrame({"Onset": first["Onset"]})
    for name, items in (("bulbar", BULBAR), ("limb", LIMB)):
        scores = first[list(items)]
        out[name] = scores.sum(axis=1).where(scores.ge(0).all(axis=1))
    return out


# F3: clinical rules


def onset_rule_violations(static: pd.DataFrame) -> pd.Series:
    """
    Rule R1 per patient: a bulbar or axial/respiratory onset must have
    every limb column "not related" or "unknown"; a limb onset none "not related"
    (limb columns lowercased, onset compared as stored).
    """
    onset = static["Onset"]
    limb = static[list(LIMB_SITE)].apply(lambda s: s.str.lower())
    bulbar_like = onset.isin(["bulbar", "axial/resp"])
    unrelated = limb.isin(["not related", "unknown"]).all(axis=1)
    related = limb.ne("not related").all(axis=1)
    return (bulbar_like & ~unrelated) | ((onset == "limbs") & ~related)


def recovery_rule_violations(frame: pd.DataFrame, delta: float = 1) -> pd.Series:
    """
    Rule R2 per patient: some item exceeds by more than `delta` the minimum of its
    earlier observed values. A -1 is neither a value nor a minimum.
    """
    by = frame["REF"]
    items = frame[list(ITEMS)].where(frame[list(ITEMS)].ne(-1))
    earlier_min = items.groupby(by).cummin().groupby(by).shift(1).groupby(by).ffill()
    return (items > earlier_min + delta).any(axis=1).groupby(by, sort=False).any()


# F4: events


def event_rates(visits: pd.DataFrame) -> Dict[str, Rate]:
    """
    From `event_visits`: each event's occurrence; per pair of events, co-occurrence
    (linked: one event only, the other only, neither), and, among patients with both,
    the first before the second and both at one visit (linked: the second first, and
    the co-occurrence's linked counts, since the occurrence rates pin their shared
    total); patients with two events first at one visit.
    """
    occurs = visits.notna()
    n = len(visits)
    occurrence = {e: int(occurs[e].sum()) for e in EVENTS}
    rates = {f"occurrence/{e}": Rate(occurrence[e], n) for e in EVENTS}
    simultaneous = pd.Series(False, index=visits.index)
    for a, b in combinations(EVENTS, 2):
        both = int((occurs[a] & occurs[b]).sum())
        same = visits[a] == visits[b]
        simultaneous |= same
        before, tied = int((visits[a] < visits[b]).sum()), int(same.sum())
        only_a, only_b = occurrence[a] - both, occurrence[b] - both
        neither = n - only_a - only_b - both
        venn = (only_a, only_b, neither)
        rates[f"cooccurrence/{a}+{b}"] = Rate(both, n, venn)
        linked = (both - before - tied, *venn)
        rates[f"order/{a}<{b}"] = Rate(before, both, linked)
        rates[f"order/{a}={b}"] = Rate(tied, both, linked)
    rates["simultaneous"] = Rate(int(simultaneous.sum()), n)
    return rates


def reproduced(train_keys: Iterable, other_keys: Iterable) -> Rate:
    """Share of the combinations unique in real train held by some other patient
    (linked: the other patients holding one beyond the first per combination)."""
    unique = {key for key, count in Counter(train_keys).items() if count == 1}
    holders = [key for key in other_keys if key in unique]
    held = len(set(holders))
    return Rate(held, len(unique), (len(holders) - held,))


# Per frame and against the reference


def describe(
    frame: pd.DataFrame, sentinels: Dict[str, float], onsets: Sequence[str]
) -> Dict[str, Metric]:
    """The rates and means of one frame: numeric missingness, item missingness,
    lag-1 correlations, subscores by onset site (`onsets`), R1, R2, events."""
    static = static_frame(frame, sentinels)
    n = len(static)
    out: Dict[str, Metric] = {
        f"F1/missing/{c}": Rate(int(static[f"{c} missing"].sum()), n) for c in NUMERIC
    }
    every, mixed = missingness(frame)
    for item in ITEMS:
        out[f"F2/never_observed/{item}"] = Rate(int(every[item].sum()), n)
        out[f"F2/mixed/{item}"] = Rate(int(mixed[item].sum()), n)
    out["F2/mixed_any_item"] = Rate(int(mixed.any(axis=1).sum()), n)
    for item, r in lag1_correlations(frame).items():
        out[f"F2/lag1/{item}"] = float(r)
    subscores = first_visit_subscores(frame)
    for onset in onsets:
        group = subscores[subscores["Onset"] == onset]
        for name in ("bulbar", "limb"):
            scores = group[name].dropna()
            out[f"F2/{name}_by_onset/{onset}"] = Mean(float(scores.mean()), len(scores))
    out["F3/R1_onset"] = Rate(int(onset_rule_violations(static).sum()), n)
    out["F3/R2_recovery"] = Rate(int(recovery_rule_violations(frame).sum()), n)
    for name, rate in event_rates(event_visits(frame)).items():
        out[f"F4/{name}"] = rate
    return out


# Real shares published in whole percent where one step covers at least
# `COARSE_STEP_PATIENTS` patients, and withheld where it does not: at three decimals,
# two nested items would pin the 1-4 patients between them.
COARSE = ("F1/missing/", "F2/never_observed/")
COARSE_DECIMALS = 2
COARSE_STEP_PATIENTS = 10


def whole_percent(
    rate: Rate, population: Optional[int] = None, withhold: bool = True
) -> Union[float, str]:
    """The real `rate` as `shown` (bounds over `population` patients, `withhold`) in
    whole percent, one above 0 that rounds to 0 as "< 0.01"."""
    out = shown(
        rate, True, population=population, decimals=COARSE_DECIMALS, withhold=withhold
    )
    if out == 0 and rate.count > 0:
        return f"< {10.0 ** -COARSE_DECIMALS:g}"
    return out


def published_real(
    metric: str,
    record: Metric,
    population: Optional[int] = None,
    withhold: bool = True,
) -> Union[float, str]:
    """
    The real value `record` of `metric` as published: `shown` (bounds over
    `population` patients, `withhold`), except that a share of `COARSE` is in
    `whole_percent` and withheld when one step covers fewer than
    `COARSE_STEP_PATIENTS` of its patients.
    """
    if not metric.startswith(COARSE):
        return shown(record, True, population=population, withhold=withhold)
    if record.total * 10.0**-COARSE_DECIMALS < COARSE_STEP_PATIENTS:
        return WITHHELD
    return whole_percent(record, population, withhold)


# Gap: mean absolute difference from real train over the components with a prefix.
GAPS = {
    "F2/lag1_gap": ("F2/lag1/",),
    "F2/subscore_gap": ("F2/bulbar_by_onset/", "F2/limb_by_onset/"),
    "F4/occurrence_gap": ("F4/occurrence/",),
    "F4/cooccurrence_gap": ("F4/cooccurrence/",),
    "F4/order_gap": ("F4/order/",),
}


@dataclass(frozen=True)
class Reference:
    """Real train, with what every comparison reuses."""

    frame: pd.DataFrame
    static: pd.DataFrame
    sentinels: Dict[str, float]
    module: object
    onsets: Tuple[str, ...]
    described: Dict[str, Metric]
    static_corr: np.ndarray
    levels: Dict[str, np.ndarray]
    temporal_corr: pd.DataFrame
    missing_corr: np.ndarray
    keys: Dict[str, pd.Series]
    gaps: Dict[str, Tuple[str, ...]]
    withheld_gaps: frozenset
    gap_values: Dict[str, float]


def make_reference(
    frame: pd.DataFrame,
    sentinels: Dict[str, float],
    module,
    holdout: Optional[pd.DataFrame] = None,
) -> Reference:
    """
    `Reference` of the real train `frame`. The onset sites compared are those with
    at least `MIN_PATIENTS` patients with both first-visit subscores. Each of `GAPS`
    runs, for every comparison, over the components that `published_real` publishes
    as values both for real train and for the real `holdout` patients; when none is,
    over those published for real train, and the holdout's own gap is then withheld
    (`withheld_gaps`), so that no bounded rate or mean can be recovered from a gap.
    """
    static = static_frame(frame, sentinels)
    subscores = first_visit_subscores(frame).dropna()
    sizes = subscores["Onset"].value_counts()
    onsets = tuple(sorted(sizes.index[sizes >= MIN_PATIENTS]))
    visits = event_visits(frame)
    levels = {c: np.unique(static[c]) for c in CATEGORICAL}
    described = describe(frame, sentinels, onsets)
    frames = [(described, len(static))]
    if holdout is not None:
        frames.append((describe(holdout, sentinels, onsets), holdout["REF"].nunique()))
    published = [
        {k for k in d if not isinstance(published_real(k, d[k], n), str)}
        for d, n in frames
    ]
    gaps, withheld_gaps = {}, set()
    for name, prefixes in GAPS.items():
        components = sorted(k for k in described if k.startswith(prefixes))
        in_all = tuple(k for k in components if all(k in s for s in published))
        in_train = tuple(k for k in components if k in published[0])
        if in_all:
            gaps[name] = in_all
        elif in_train:
            gaps[name] = in_train
            withheld_gaps.update([name] if len(frames) > 1 else [])
    gap_values = {
        k: value(described[k]) for components in gaps.values() for k in components
    }
    return Reference(
        frame=frame,
        static=static,
        sentinels=sentinels,
        module=module,
        onsets=onsets,
        described=described,
        static_corr=static_correlations(static, levels=levels),
        levels=levels,
        temporal_corr=within_patient_correlations(frame),
        missing_corr=missing_correlations(frame),
        keys={level: combination_keys(visits, level) for level in LEVELS},
        gaps=gaps,
        withheld_gaps=frozenset(withheld_gaps),
        gap_values=gap_values,
    )


def _mean_abs_gap(ref: Reference, other: Dict[str, Metric], name: str) -> float:
    """Mean absolute difference from real train (`ref.gap_values`) over the
    components of gap `name`."""
    gaps = [abs(value(other[k]) - ref.gap_values[k]) for k in ref.gaps[name]]
    return float(np.nanmean(gaps))


def compare(
    ref: Reference,
    other: pd.DataFrame,
    rng: np.random.Generator,
    emsas_real: pd.DataFrame,
    with_visit_counts: bool,
    n_permutations: int = N_PERMUTATIONS,
) -> Dict[str, Metric]:
    """
    Every F1-F4 metric of the patients `other` against real train `ref`: `describe`
    of `other`, the tests and distances, and the `GAPS` to real train's rates and
    means (over `ref.gaps`). eMSAS compares
    `other` with `emsas_real`, real train patients as many as `other`.
    """
    out = describe(other, ref.sentinels, ref.onsets)
    static = static_frame(other, ref.sentinels)
    for column in NUMERIC:
        for name, metric in numeric_tests(ref.static[column], static[column]).items():
            out[f"F1/{name}/{column}"] = metric
    for column in CATEGORICAL:
        g, p = g_test(ref.static[column], static[column], rng, n_permutations)
        out[f"F1/g_stat/{column}"], out[f"F1/g_p/{column}"] = g, p
        out[f"F1/js/{column}"] = js_distance(ref.static[column], static[column])
    for test, columns in (("ks", NUMERIC), ("welch", NUMERIC), ("g", CATEGORICAL)):
        failing = [out[f"F1/{test}_p/{c}"] <= P_THRESHOLD for c in columns]
        out[f"F1/{test}_failing_share"] = float(np.mean(failing))
    out["F1/support_coverage"] = support_coverage(ref.static, static)

    out["F2/static_pcd"] = pcd(
        ref.static_corr, static_correlations(static, levels=ref.levels)
    )
    out["F2/temporal_pcd"] = pcd(ref.temporal_corr, within_patient_correlations(other))
    out["F2/emsas"] = emsas(ref.module, emsas_real, other)
    real_intervals, other_intervals = intervals(ref.frame), intervals(other)
    out["F2/intervals_ks"] = float(ks_2samp(real_intervals, other_intervals).statistic)
    out["F2/intervals_wasserstein"] = float(
        wasserstein_distance(real_intervals, other_intervals)
    )
    if with_visit_counts:
        real_counts, other_counts = visit_counts(ref.frame), visit_counts(other)
        out["F2/visit_counts_ks"] = float(ks_2samp(real_counts, other_counts).statistic)
        out["F2/visit_counts_wasserstein"] = float(
            wasserstein_distance(real_counts, other_counts)
        )
    out["F2/comissing_pcd"] = pcd(ref.missing_corr, missing_correlations(other))
    for name in ref.gaps:
        out[name] = _mean_abs_gap(ref, out, name)
    return out
