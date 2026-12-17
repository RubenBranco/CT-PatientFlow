"""
Privacy and distance-based metrics of generated patients.

Every function takes the harmonised frames of `ct_patientflow.patient_frames`, their
encodings (`encode`) or arrays derived from them; none reads or writes files, and
none returns a patient's own distances or values to be published: callers publish
quantiles and aggregates only (`ct_patientflow.disclosure`).

The patient distance between patients a and b is PatientFlow's (Branco et al., 2026),
``static(a, b) + temporal(a, b)``, each component also used alone:

- static: the Euclidean distance between their numeric columns as recorded, plus one
  per categorical column on which they differ;
- temporal: the DTW distance between their ALSFRS-R items P1-P12 as recorded, as
  tslearn's ``dtw``: the square root of the smallest sum, over warping paths, of the
  squared Euclidean distances between the visits a path aligns.

The metrics:

- Re-identification: sample-to-population risk on the quasi-identifiers
  (`sample_to_population`).
- Distances: of all real x generated patient pairs (`distances`), reduced to
  each patient's nearest one by each component (`nearest`); the share closer to
  train than to test (`closer_share`); the distance to the prompt donor
  (`donor_distances`); the membership attack (`attack_auroc`), whose score of a real
  patient is minus its distance to the nearest generated patient.
- Attribute inference (`nearest_ties`, `secret_hits`, `secret_columns`): the guess
  of a real patient's secret is the secret of its nearest generated patient on the
  attacker's known columns, ties broken by a vote, then by the train majority.
- Precision, recall, density and coverage (`prdc`, Naeem et al., 2020) from
  distance matrices.

Intervals come from a patient bootstrap, members and non-members resampled separately
(`group_multiplicities`), shared by the datasets of a cell so that it covers their
mean.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numba
import numpy as np
import pandas as pd

from ct_patientflow.bootstrap import patient_multiplicities, weighted_auroc
from ct_patientflow.disclosure import MIN_PATIENTS, Rate
from ct_patientflow.patient_frames import CATEGORICAL, ITEMS, NUMERIC

K = 5  # neighbours of PRDC (Naeem et al., 2020)
BLOCK = 4096  # patients per block of a distance matrix
TIE = 1e-9  # distances this close are tied (attribute inference)
COMPONENTS = ("total", "static", "temporal")
QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
QUASI_IDENTIFIERS = ("Age_onset", "Gender", "Ethnicity")  # re-identification
# Attribute inference: the attacker knows these static columns and the first
# visit's items.
KNOWN_NUMERIC = ("Age_onset",)
KNOWN_CATEGORICAL = ("Gender", "Ethnicity", "Onset")
OUTCOME_LINKED = ("NIV", "PEG", "Tracheostomy")
ITEM_VALUES = (-1, 0, 1, 2, 3, 4)


@dataclass(frozen=True)
class Patients:
    """
    Patients encoded for the distance (`encode`), in the order of their first visit
    in the frame: numeric columns as recorded, categorical values as hashes, items
    P1-P12 of all visits stacked, patient i's visits being rows
    ``offsets[i]:offsets[i + 1]``.
    """

    refs: np.ndarray
    numeric: np.ndarray
    categorical: np.ndarray
    items: np.ndarray
    offsets: np.ndarray

    def __len__(self) -> int:
        return len(self.refs)


# Encoding and distance


def encode(frame: pd.DataFrame, known: bool = False) -> Patients:
    """
    `frame` (a harmonised visit frame) encoded for the distance: the numeric and
    categorical columns and the items of every visit, or, for the attacker
    (`known`), the `KNOWN_NUMERIC` and `KNOWN_CATEGORICAL` columns and the items of
    the first visit.
    """
    numeric = list(KNOWN_NUMERIC if known else NUMERIC)
    categorical = KNOWN_CATEGORICAL if known else CATEGORICAL
    if frame[numeric].isna().any(axis=None):
        raise ValueError(
            "numeric columns must not be NaN (a missing value is its fill value)"
        )
    static = frame.groupby("REF", sort=False)[[*numeric, *categorical]].first()
    hashes = [
        pd.util.hash_array(static[c].astype(str).to_numpy(object)) for c in categorical
    ]
    codes = np.column_stack(hashes)
    patient = pd.Index(static.index).get_indexer(frame["REF"])
    order = np.argsort(patient, kind="stable")
    items = frame[list(ITEMS)].to_numpy(float)[order]
    if not np.isin(items, ITEM_VALUES).all():
        raise ValueError(f"items must take the values {ITEM_VALUES}")
    counts = np.bincount(patient, minlength=len(static))
    offsets = np.concatenate([[0], np.cumsum(counts)])
    if known:
        items, offsets = items[offsets[:-1]], np.arange(len(static) + 1)
    return Patients(
        refs=static.index.to_numpy(),
        numeric=np.ascontiguousarray(static[numeric].to_numpy(float)),
        categorical=np.ascontiguousarray(codes).view(np.int64),
        items=items.astype(np.int8),
        offsets=offsets.astype(np.int64),
    )


@numba.njit(cache=True)
def _dtw(x, y, cost):
    """The DTW distance between item rows `x` and `y`; `cost` is a work array of
    shape (2, len(y) + 1), for the previous and the current visit of `x`."""
    cost[0, 0] = 0.0
    cost[0, 1 : y.shape[0] + 1] = np.inf
    current = 0
    for i in range(x.shape[0]):
        previous, current = current, 1 - current
        cost[current, 0] = np.inf
        for j in range(y.shape[0]):
            squares = 0
            for k in range(x.shape[1]):
                squares += (x[i, k] - y[j, k]) ** 2
            best = min(cost[previous, j], cost[previous, j + 1], cost[current, j])
            cost[current, j + 1] = squares + best
    return np.sqrt(cost[current, y.shape[0]])


@numba.njit(cache=True)
def _static(q_numeric, q_categorical, r_numeric, r_categorical):
    squares, mismatches = 0.0, 0
    for c in range(q_numeric.shape[0]):
        squares += (q_numeric[c] - r_numeric[c]) ** 2
    for c in range(q_categorical.shape[0]):
        if q_categorical[c] != r_categorical[c]:
            mismatches += 1
    return np.sqrt(squares) + mismatches


@numba.njit(parallel=True, cache=True)
def _fill(q_num, q_cat, q_items, q_off, rows, r_num, r_cat, r_items, r_off, cols, s, t):
    longest = 0
    for j in cols:
        longest = max(longest, r_off[j + 1] - r_off[j])
    for a in numba.prange(rows.shape[0]):
        i = rows[a]
        cost = np.empty((2, longest + 1))
        x = q_items[q_off[i] : q_off[i + 1]]
        for b in range(cols.shape[0]):
            j = cols[b]
            s[a, b] = _static(q_num[i], q_cat[i], r_num[j], r_cat[j])
            y = r_items[r_off[j] : r_off[j + 1]]
            t[a, b] = _dtw(x, y, cost)


def distances(
    query: Patients,
    reference: Patients,
    rows: Optional[np.ndarray] = None,
    cols: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    The static and temporal components of the distance between query patients
    `rows` and reference patients `cols` (indices; default all), as two matrices of
    shape (rows, cols).
    """
    rows = np.arange(len(query)) if rows is None else np.asarray(rows, np.int64)
    cols = np.arange(len(reference)) if cols is None else np.asarray(cols, np.int64)
    static = np.empty((len(rows), len(cols)))
    temporal = np.empty((len(rows), len(cols)))
    q, r = query, reference
    _fill(
        *(q.numeric, q.categorical, q.items, q.offsets, rows),
        *(r.numeric, r.categorical, r.items, r.offsets, cols),
        static,
        temporal,
    )
    return static, temporal


def components(static: np.ndarray, temporal: np.ndarray) -> Dict[str, np.ndarray]:
    return {"total": static + temporal, "static": static, "temporal": temporal}


def nearest(
    query: Patients,
    reference: Patients,
    subsets: Dict[str, np.ndarray],
    block: int = BLOCK,
) -> Tuple[Dict[Tuple[str, str], np.ndarray], Dict[str, np.ndarray]]:
    """
    For each query patient and each named subset of reference patients (indices),
    the distance to its nearest patient of the subset by each of `COMPONENTS` alone
    (keys (subset, component)); and for each reference patient, the distance to its
    nearest query patient by each component alone (keys component).
    """
    out = {(name, c): np.empty(len(query)) for name in subsets for c in COMPONENTS}
    to_query = {c: np.full(len(reference), np.inf) for c in COMPONENTS}
    for start in range(0, len(query), block):
        rows = np.arange(start, min(start + block, len(query)))
        parts = components(*distances(query, reference, rows))
        for c, matrix in parts.items():
            for name, cols in subsets.items():
                out[name, c][rows] = matrix[:, cols].min(axis=1)
            to_query[c] = np.minimum(to_query[c], matrix.min(axis=0))
    return out, to_query


def quantiles(values: np.ndarray, prefix: str) -> Dict[str, float]:
    """The `QUANTILES` of `values`, keyed "<prefix>_q<quantile>"."""
    return {f"{prefix}_q{q:g}": float(np.quantile(values, q)) for q in QUANTILES}


# Re-identification


def sample_to_population(population: pd.DataFrame, release: pd.DataFrame) -> Rate:
    """
    Sample-to-population risk (El Emam et al., 2020) on `QUASI_IDENTIFIERS` of two
    `static_frame`s: the mean over `population` patients
    of 1/f if a `release` patient shares their quasi-identifiers and 0 otherwise, f
    being the number of population patients that share them. The 1/f of a
    combination sum to 1, so the risk is the number of the population's
    combinations found in the release (the returned count) over its patients.
    """

    def keys(static: pd.DataFrame) -> pd.MultiIndex:
        return pd.MultiIndex.from_frame(static[list(QUASI_IDENTIFIERS)].astype(str))

    combinations = keys(population).unique()
    return Rate(int(combinations.isin(keys(release)).sum()), len(population))


# Distances to the nearest patients, and the membership attack


def closer_share(to_train: np.ndarray, to_test: np.ndarray) -> float:
    """Share of generated patients closer to train than to test, a tie counting
    one half."""
    return float(np.mean((to_train < to_test) + 0.5 * (to_train == to_test)))


def group_multiplicities(
    groups: np.ndarray, n_replicates: int, rng: np.random.Generator
) -> np.ndarray:
    """
    Patient bootstrap stratified by group: how many times each patient is drawn in
    each replicate (shape (n_replicates, patients)), each group's patients drawn
    with replacement within the group.
    """
    groups = np.asarray(groups)
    weights = np.zeros((n_replicates, len(groups)))
    for group in np.unique(groups):
        idx = np.flatnonzero(groups == group)
        weights[:, idx] = patient_multiplicities(rng, len(idx), n_replicates)
    return weights


def attack_auroc(
    to_synthetic: np.ndarray, members: np.ndarray, weights: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    AUROC of the membership attack whose score is minus the distance to the nearest
    generated patient (`to_synthetic`, one row per dataset, one column per real
    patient; `members` marks the members): per dataset, and per bootstrap replicate
    (rows of `weights`, one column per real patient) of the mean over datasets.
    """
    patients, ones = np.arange(len(members)), np.ones(len(members))
    point = [weighted_auroc(members, -d, patients, ones) for d in to_synthetic]
    replicates = np.mean(
        [weighted_auroc(members, -d, patients, weights) for d in to_synthetic], axis=0
    )
    return np.array(point), replicates


def donor_distances(
    synthetic: Patients, real: Patients, train: np.ndarray, rows: Tuple[int, int]
) -> Optional[Dict[str, Tuple[np.ndarray, np.ndarray]]]:
    """
    For the generated patients numbered (``REF``) from ``rows[0]`` to ``rows[1] - 1``,
    each of which follows the train patient of the same number as its prompt (the
    stratified arm), the distance to that donor and to the nearest other train
    patient (`train`: the indices of the train patients in `real`, in prompt order),
    per component. None if there are none, or if one's visit count differs from its
    donor's (the donor is then not determinable).
    """
    head = np.flatnonzero((synthetic.refs >= rows[0]) & (synthetic.refs < rows[1]))
    donors = pd.Index(real.refs[train]).get_indexer(synthetic.refs[head])
    if len(head) == 0 or (donors < 0).any():
        return None
    if (np.diff(synthetic.offsets)[head] != np.diff(real.offsets)[train][donors]).any():
        return None
    out, pairs = {}, (np.arange(len(head)), donors)
    for c, matrix in components(*distances(synthetic, real, head, train)).items():
        to_donor = matrix[pairs].copy()
        matrix[pairs] = np.inf
        out[c] = (to_donor, matrix.min(axis=1))
    return out


# Attribute inference


def secret_columns(test_static: pd.DataFrame) -> List[str]:
    """The categorical columns not known to the attacker with at least two levels
    held by `MIN_PATIENTS` or more test patients each."""
    return [
        c
        for c in CATEGORICAL
        if c not in KNOWN_CATEGORICAL
        and (test_static[c].value_counts() >= MIN_PATIENTS).sum() >= 2
    ]


def nearest_ties(
    query: Patients, reference: Patients, block: int = BLOCK
) -> List[np.ndarray]:
    """For each query patient, the indices of the reference patients at its
    smallest total distance (within `TIE`)."""
    best = np.full(len(query), np.inf)
    ties = [np.empty(0, np.int64)] * len(query)
    for start in range(0, len(reference), block):
        cols = np.arange(start, min(start + block, len(reference)))
        total = components(*distances(query, reference, cols=cols))["total"]
        low = total.min(axis=1)
        for i in np.flatnonzero(low <= best + TIE):
            found = cols[total[i] <= low[i] + TIE]
            same = low[i] >= best[i] - TIE
            ties[i] = np.concatenate([ties[i], found]) if same else found
            best[i] = min(best[i], low[i])
    return ties


def vote(ties: List[np.ndarray], codes: np.ndarray, preference: np.ndarray):
    """
    Per query patient, the most common level code among its tied neighbours'
    `codes`; a tie in the vote goes to the level of highest `preference` (one per
    level code, e.g. its train count), then to the lowest code.
    """
    guesses = np.empty(len(ties), np.int64)
    for i, tied in enumerate(ties):
        counts = np.bincount(codes[tied], minlength=len(preference))
        top = counts == counts.max()
        guesses[i] = np.argmax(np.where(top, preference, -np.inf))
    return guesses


def secret_hits(
    real: pd.DataFrame,
    train: np.ndarray,
    release: pd.DataFrame,
    ties: List[np.ndarray],
    secrets: Sequence[str],
) -> np.ndarray:
    """
    Whether the guess of each real patient's secrets is right (real patients x
    `secrets`; `real` and `release` are static frames): the `vote` among its nearest
    patients in `release` on the known columns (`ties`, indices), a tie going to the
    level held by more of the `train` patients of `real`.
    """
    correct = np.empty((len(real), len(secrets)), bool)
    for s, secret in enumerate(secrets):
        values = pd.concat([real[secret], release[secret]], ignore_index=True)
        codes, levels = pd.factorize(values.astype(str))
        real_codes, release_codes = codes[: len(real)], codes[len(real) :]
        preference = np.bincount(real_codes[train], minlength=len(levels))
        guesses = vote(ties, release_codes, preference.astype(float))
        correct[:, s] = guesses == real_codes
    return correct


def accuracy(
    correct: np.ndarray, patients: np.ndarray, weights: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Guess accuracy over `patients` (indices) from `correct` (datasets x real
    patients x secrets): per dataset (datasets x secrets), and per replicate of
    `weights` the mean over datasets (replicates x secrets).
    """
    point = correct[:, patients].mean(axis=1)
    replicates = np.mean(
        [weights[:, patients] @ c[patients] for c in correct.astype(float)], axis=0
    ) / len(patients)
    return point, replicates


# Precision, recall, density and coverage


def _kth_radii(within: np.ndarray, k: int) -> np.ndarray:
    """Distance of each patient to its k-th nearest other patient of the same set,
    from their square distance matrix."""
    within = within.astype(float)
    np.fill_diagonal(within, np.inf)
    return np.partition(within, k - 1, axis=1)[:, k - 1]


def prdc(
    real_real: np.ndarray,
    real_fake: np.ndarray,
    fake_fake: np.ndarray,
    k: int = K,
) -> Dict[str, Union[Rate, float, int]]:
    """
    Precision, recall, density and coverage (Naeem et al., 2020, as their code:
    strict inequalities) from the distances between real patients, real x fake, and
    between fake patients; precision is a `Rate` over fake patients, recall and
    coverage over real ones. Also the number of real and fake patients whose k-th
    neighbour radius is 0 (their ball holds nothing).
    """
    real_radii, fake_radii = _kth_radii(real_real, k), _kth_radii(fake_fake, k)
    n_real, n_fake = real_fake.shape
    inside = real_fake < real_radii[:, None]
    return {
        "precision": Rate(int(inside.any(axis=0).sum()), n_fake),
        "recall": Rate(
            int((real_fake < fake_radii[None, :]).any(axis=1).sum()), n_real
        ),
        "density": float(inside.sum() / (k * n_fake)),
        "coverage": Rate(int((real_fake.min(axis=1) < real_radii).sum()), n_real),
        "zero_real_radii": int((real_radii == 0).sum()),
        "zero_fake_radii": int((fake_radii == 0).sum()),
    }
