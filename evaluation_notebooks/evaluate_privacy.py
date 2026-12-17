"""Privacy and distance-based metrics of the generated datasets.

For each arm (``--arms``), generated size (``--whole-sizes``) and dataset
(``--datasets`` of the 20 in each generated file), against the real train patients
(members) and test patients (non-members) of ``--data-dir``, with PatientFlow's
patient distance (``ct_patientflow/privacy.py``). The datasets of ``--size`` generated
patients are also subsampled at random to the real train size and to the real test
size, seed ``[--seed, dataset, n]``: the samples of ``evaluate_fidelity.py``.

- Re-identification (``p1_risk.csv``): sample-to-population risk on Age_onset
  (rounded to the nearest year), Gender and Ethnicity of each whole dataset. It grows
  with size, so the baseline is the same figure with the test patients as the
  release, beside the datasets subsampled to the test size.
- Distances, from those of all real x generated patient pairs.
  DCR at the test size (``p2_dcr.csv``): per generated patient, the distance to the
  nearest test patient and to the nearest of 150 train patients, averaged over the
  disjoint draws of 150 train patients (9 per dataset; seed
  ``[--seed, dataset, size, 2]``, the same draws for every arm): quantiles and the
  share closer to train, by the total distance and by each component alone. A copy
  of a train patient counts as closer to train only when its source is in the draw,
  so the share dilutes a copying signal by the draw's share of train (150 of 1,370).
  Exact (0) and near-exact matches to all train patients (``p2_matches.csv``; below
  the 1st percentile of the real test-to-train nearest-neighbour distances), and the
  most exact matches of any one dataset (``exact_max``).
  Prompt donors (``p2_donor.csv``; stratified arm, whose generated patient i follows
  train prompt i for i below the train size; the random arm does not record its
  prompts): the distance to the donor against the other train patients, for rows
  0-999 (present at every size) and rows 1000 to the train size separately. The
  further arms get no donor rows, ``conditioned_stratified_full`` included though
  it records its prompts the same way, so their absence is not a finding.
  Membership attack (``p2_attack.csv``): the score of a real patient is minus its
  distance to the nearest generated patient, by the total distance and by each
  component alone; AUROC of members against non-members, with the quantiles of that
  distance on each side.
- Attribute inference (``p3_attribute.csv``, ``p3_recall.csv``,
  ``p3_summary.csv``). The attacker knows Age_onset, Gender, Ethnicity, onset site
  and the first visit's items; the guess is the secret of the nearest generated
  patient on those (ties: a vote, then the train majority). Secrets: the other
  categorical columns with at least two levels held by at least 5 test patients
  each (Unknown counts as a level).
  Accuracy on members and non-members, the majority-class baseline, recall per
  level, and leakage (member minus non-member accuracy); the median and maximum
  leakage over secrets.
- Precision, recall, density and coverage (``f6_prdc.csv``; k = 5) of the datasets
  subsampled to the train size and to the test size, against all train patients
  (the radii come from train patients only), from the full distance and from its
  static component; reference: the test patients. Zero k-th neighbour radii are
  counted.

``size`` is the generated size (empty in the real rows) and, in ``p1_risk.csv`` and
``f6_prdc.csv``, ``sample`` the patients compared per dataset (``all`` or a subsample
size). Reference rows (``real_test``): the test patients as the release
(re-identification), as the fake patients (precision, recall, density and
coverage) and their exact matches in train.

Threat model: the conditioned arms reuse train patients' event timelines and visit
counts as prompts, so those are disclosed by design; the distances measure what else
leaks. So do the further arms that ``--arms`` also takes, not by default
(``evaluate_fidelity.FURTHER_ARMS``; the TimeDiff and Health Gym baselines reuse
the random arm's prompts). The attack's null is an AUROC of 0.5 and the leakage's 0;
with 150 non-members, only an AUROC above about 0.55 and a leakage above about 0.08
are detectable; no multiplicity control over secrets.

Means and SDs (ddof=1; empty for one dataset) are over datasets; 95% intervals come
from a patient bootstrap (members and non-members resampled separately), one
resample shared by the datasets of a cell, so that the interval covers their mean.

Outputs (restricted data): aggregates only. No patient-level row, distance, value or
event combination is written or printed; quantiles, never minima. Rates over real
patients are published by ``ct_patientflow.disclosure.shown``; counts under 5 are
"<5", with their rate as a bound. In attribute inference the recalls of a secret's
levels on one side are linked with the patients outside those levels.
``--no-withhold`` publishes those values and counts as they are.
Writes the CSVs above and ``provenance.json`` (the data build's and the generated
files' SHA-1, the settings, and the git state and code SHA-1s at the start of the
run) to ``--out-dir``.

Example::

    python evaluation_notebooks/evaluate_privacy.py --out-dir /tmp/privacy --n-jobs 8
"""

import argparse
import json
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numba
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
for path in (SCRIPT_DIR.parent, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from evaluate_fidelity import (  # noqa: E402
    ARM_FILES,
    ARMS,
    DEFAULT_DATA_DIR,
    DEFAULT_GENS_DIR,
    file_sha1,
)

from ct_patientflow import privacy as pv  # noqa: E402
from ct_patientflow.disclosure import (  # noqa: E402
    MIN_PATIENTS,
    Rate,
    shown,
    small_count,
)
from ct_patientflow.paths import RESULTS_DIR  # noqa: E402
from ct_patientflow.patient_frames import (  # noqa: E402
    CATEGORICAL,
    ITEMS,
    NUMERIC,
    drop_all_missing,
    load_generated,
    load_real,
    static_frame,
    subsample_patients,
)
from ct_patientflow.provenance import build_sha1, git_state  # noqa: E402

DEFAULT_OUT_DIR = RESULTS_DIR / "privacy"
DONOR_ARM = "conditioned_stratified"
DONOR_SPLIT = 1000  # rows below it follow the same prompts at every size
SEED = 42
# Last entry of the DCR draws' seed. Not 0: SeedSequence pads a seed with zeros, so
# [seed, j, n, 0] would repeat the subsample's stream [seed, j, n].
DCR_STREAM = 2
N_REPLICATES = 2000
NEAR_EXACT = 0.01  # quantile of the test patients' distances to train
HASHED_FILES = (
    "evaluation_notebooks/evaluate_privacy.py",
    "evaluation_notebooks/evaluate_fidelity.py",
    "evaluation_notebooks/endpoint_counts.py",
    "evaluation_notebooks/run_prognosis.py",
    "ct_patientflow/privacy.py",
    "ct_patientflow/disclosure.py",
    "ct_patientflow/bootstrap.py",
    "ct_patientflow/patient_frames.py",
    "ct_patientflow/data.py",
    "preprocessing_notebooks/build_dataset.py",
)
TABLES = (
    "p1_risk",
    "p2_dcr",
    "p2_matches",
    "p2_donor",
    "p2_attack",
    "p3_attribute",
    "p3_recall",
    "p3_summary",
    "f6_prdc",
)


@dataclass
class Reference:
    """The real patients (train, then test) and what every dataset is compared with."""

    sentinels: Dict[str, float]
    real: pv.Patients
    known: pv.Patients
    static: pd.DataFrame
    train: np.ndarray
    test: np.ndarray
    weights: np.ndarray
    near_exact: float
    real_real: Dict[str, np.ndarray]
    secrets: List[str]


def rounded(value) -> float:
    return round(float(value), 3)


def sd(values) -> Optional[float]:
    """The SD over datasets (ddof=1), rounded; None for one dataset."""
    return rounded(np.std(values, ddof=1)) if len(values) > 1 else None


def mean_rate(rates: List[Rate], real: bool = True, withhold: bool = True):
    """The mean over datasets of `rates` as published (`shown`) and its SD over
    datasets (None when bounded or withheld)."""
    mean = Rate(np.mean([r.count for r in rates]), rates[0].total)
    published = shown(mean, real, withhold=withhold)
    if isinstance(published, str):
        return published, None
    return published, sd([r.value for r in rates])


def interval(replicates: np.ndarray) -> List[float]:
    return [rounded(v) for v in np.nanpercentile(replicates, [2.5, 97.5], axis=0)]


def make_reference(real, seed: int) -> Reference:
    """Encodes the real patients (test REFs moved past train's) and computes what
    does not depend on the generated data."""
    n_train = real.train["REF"].nunique()
    test = real.test.assign(REF=real.test["REF"] + real.train["REF"].max() + 1)
    frame = pd.concat([real.train, test], ignore_index=True)
    static = static_frame(frame, real.sentinels)
    encoded, known = pv.encode(frame), pv.encode(frame, known=True)
    train, test_idx = np.arange(n_train), np.arange(n_train, len(static))
    sides = np.r_[np.zeros(n_train, int), np.ones(len(test_idx), int)]  # members 0
    weights = pv.group_multiplicities(
        sides, N_REPLICATES, np.random.default_rng([seed, 1])
    )
    real_real = pv.components(*pv.distances(encoded, encoded))
    test_to_train = real_real["total"][np.ix_(test_idx, train)].min(axis=1)
    return Reference(
        sentinels=real.sentinels,
        real=encoded,
        known=known,
        static=static,
        train=train,
        test=test_idx,
        weights=weights,
        near_exact=float(np.quantile(test_to_train, NEAR_EXACT)),
        real_real=real_real,
        secrets=pv.secret_columns(static.iloc[test_idx]),
    )


def prdc_pair(ref: Reference, real_fake: dict, fake_fake: dict) -> dict:
    """`pv.prdc` against all train patients (their radii from train patients only)
    from the full distance and from its static component, given the
    `pv.components` of the train x fake and fake x fake distances."""
    train = np.ix_(ref.train, ref.train)
    return {
        distance: pv.prdc(ref.real_real[c][train], real_fake[c], fake_fake[c])
        for distance, c in (("full", "total"), ("static", "static"))
    }


def prdc_of(ref: Reference, sample: pd.DataFrame) -> dict:
    fake = pv.encode(sample)
    return prdc_pair(
        ref,
        pv.components(*pv.distances(ref.real, fake, rows=ref.train)),
        pv.components(*pv.distances(fake, fake)),
    )


def donor_summaries(ref: Reference, synthetic: pv.Patients, size: int):
    """`pv.donor_distances` of the stratified arm's rows 0 to `DONOR_SPLIT` - 1 and
    `DONOR_SPLIT` to the train size, summarised per component; None for a range
    whose donors are not determinable."""
    out = {}
    for rows in ((0, DONOR_SPLIT), (DONOR_SPLIT, len(ref.train))):
        if rows[0] >= min(size, len(ref.train)):
            continue
        found = pv.donor_distances(synthetic, ref.real, ref.train, rows)
        out[f"{rows[0]}-{rows[1] - 1}"] = found and {
            c: {
                "donor_nearest": pv.closer_share(to_donor, other),
                **pv.quantiles(to_donor, "donor"),
                **pv.quantiles(other, "other"),
            }
            for c, (to_donor, other) in found.items()
        }
    return out


def train_draws(
    train: np.ndarray, n: int, rng: np.random.Generator
) -> List[np.ndarray]:
    """The disjoint random draws of `n` train patients (as many as fit)."""
    order = rng.permutation(train)
    return [order[k : k + n] for k in range(0, len(order) - n + 1, n)]


def dcr_of(nearest: dict, n_draws: int, component: str) -> dict:
    """DCR at the test size by `component`, from `pv.nearest` with subsets 0 to
    `n_draws` - 1 (train draws) and "test": the share closer to train and the
    quantiles of the distance to train, averaged over the draws, and the quantiles
    of the distance to test."""
    to_test = nearest["test", component]
    to_train = [nearest[k, component] for k in range(n_draws)]
    return {
        "closer_to_train": np.mean([pv.closer_share(d, to_test) for d in to_train]),
        **pd.DataFrame([pv.quantiles(d, "train") for d in to_train]).mean().to_dict(),
        **pv.quantiles(to_test, "test"),
    }


def evaluate_dataset(
    ref: Reference,
    dataset: pd.DataFrame,
    arm: str,
    size: int,
    j: int,
    seed: int,
    subsampled: bool,
) -> dict:
    """Every per-dataset result of one generated dataset (`subsampled`: also of its
    subsamples to the train and test sizes); the real-patient arrays
    (`to_synthetic`, `correct`) stay in memory for the bootstrap."""
    frame = drop_all_missing(dataset)
    synthetic = pv.encode(frame)
    static = static_frame(frame, ref.sentinels)
    n_test = len(ref.test)
    rng = np.random.default_rng([seed, j, size, DCR_STREAM])
    draws = train_draws(ref.train, n_test, rng)
    subsets = {**dict(enumerate(draws)), "test": ref.test, "train": ref.train}
    nearest, to_synthetic = pv.nearest(synthetic, ref.real, subsets)
    dcr = {c: dcr_of(nearest, len(draws), c) for c in pv.COMPONENTS}
    known = pv.encode(frame, known=True)
    ties = pv.nearest_ties(ref.known, known)
    train_static = ref.static.iloc[ref.train]
    out = {
        "n_generated": len(synthetic),
        "p1": pv.sample_to_population(train_static, static),
        "dcr": dcr,
        "draws": len(draws),
        "exact": int((nearest["train", "total"] == 0).sum()),
        "near_exact": int((nearest["train", "total"] < ref.near_exact).sum()),
        "to_synthetic": to_synthetic,
        "correct": pv.secret_hits(ref.static, ref.train, static, ties, ref.secrets),
    }
    if arm == DONOR_ARM:
        out["donor"] = donor_summaries(ref, synthetic, size)
    if subsampled:
        n_train = len(ref.train)
        at_train_size = subsample_patients(dataset, n_train, [seed, j, n_train])
        at_test_size = subsample_patients(dataset, n_test, [seed, j, n_test])
        out["prdc"] = prdc_of(ref, at_train_size)
        out["prdc_test_size"] = prdc_of(ref, at_test_size)
        out["p1_test_size"] = pv.sample_to_population(
            train_static, static_frame(at_test_size, ref.sentinels)
        )
    return out


def summarise_cell(
    ref: Reference, arm: str, size: int, results: List[dict], withhold: bool = True
):
    """Rows of each output table for one arm and size."""
    cell = {"arm": arm, "size": size, "datasets": len(results)}
    rows = {name: [] for name in TABLES}
    risk, spread = mean_rate([r["p1"] for r in results], withhold=withhold)
    rows["p1_risk"].append({**cell, "sample": "all", "risk": risk, "risk_sd": spread})
    if "p1_test_size" in results[0]:
        risk, spread = mean_rate(
            [r["p1_test_size"] for r in results], withhold=withhold
        )
        rows["p1_risk"].append(
            {**cell, "sample": len(ref.test), "risk": risk, "risk_sd": spread}
        )
    for c in pv.COMPONENTS:
        dcr = pd.DataFrame([r["dcr"][c] for r in results])
        rows["p2_dcr"].append(
            {
                **cell,
                "component": c,
                "train_draws": results[0]["draws"],
                "closer_to_train": rounded(dcr["closer_to_train"].mean()),
                "closer_to_train_sd": sd(dcr["closer_to_train"]),
                **dcr.drop(columns="closer_to_train").mean().round(3).to_dict(),
            }
        )
    rows["p2_matches"].append(match_row(cell, results, withhold))
    if arm == DONOR_ARM:
        rows["p2_donor"] += donor_rows(cell, [r["donor"] for r in results])
    to_synthetic = {
        c: np.stack([r["to_synthetic"][c] for r in results]) for c in pv.COMPONENTS
    }
    attack_rows(ref, cell, to_synthetic, rows)
    correct = np.stack([r["correct"] for r in results])
    attribute_rows(ref, cell, correct, rows, withhold)
    for name in ("prdc", "prdc_test_size"):
        if name not in results[0]:
            continue
        n = len(ref.train) if name == "prdc" else len(ref.test)
        for distance in ("full", "static"):
            rows["f6_prdc"].append(
                {**cell, "sample": n, "distance": distance}
                | prdc_row([r[name][distance] for r in results], False, withhold)
            )
    return rows


def match_row(cell: dict, results: List[dict], withhold: bool = True) -> dict:
    """Exact and near-exact matches (means over datasets) and the most exact matches
    of any dataset (``exact_max``); a count under `MIN_PATIENTS` is "<5" and its
    rate a bound, which would give it away (with `withhold` False, the count is
    published unrounded)."""
    n_generated = float(np.mean([r["n_generated"] for r in results]))
    row = {**cell, "generated": round(n_generated)}
    for kind in ("exact", "near_exact"):
        count = float(np.mean([r[kind] for r in results]))
        small = isinstance(small_count(count), str)
        row[f"{kind}_count"] = (
            small_count(count, withhold) if small else round(count, 1)
        )
        row[f"{kind}_rate"] = shown(
            Rate(count, n_generated), decimals=6, withhold=withhold
        )
    row["exact_max"] = small_count(max(r["exact"] for r in results), withhold)
    return row


def donor_rows(cell: dict, donors: List[dict]) -> List[dict]:
    rows = []
    for label in donors[0]:
        if not all(d[label] for d in donors):
            print(f"{cell['arm']} {cell['size']} rows {label}: donors not determinable")
            continue
        for c in pv.COMPONENTS:
            table = pd.DataFrame([d[label][c] for d in donors]).mean().round(3)
            rows.append({**cell, "rows": label, "component": c, **table.to_dict()})
    return rows


def attack_rows(
    ref: Reference, cell: dict, to_synthetic: Dict[str, np.ndarray], rows
) -> None:
    """
    Membership attack rows of one cell from `to_synthetic` (per component, datasets
    x real patients): the AUROC of members against non-members and the quantiles of
    the distance on each side.
    """
    members = np.zeros(len(ref.static), bool)
    members[ref.train] = True
    for c, values in to_synthetic.items():
        point, replicates = pv.attack_auroc(values, members, ref.weights)
        quantiles = pd.DataFrame(
            [
                {
                    **pv.quantiles(d[ref.train], "members"),
                    **pv.quantiles(d[ref.test], "non_members"),
                }
                for d in values
            ]
        ).mean()
        low, high = interval(replicates)
        rows["p2_attack"].append(
            {
                **cell,
                "component": c,
                "auroc": rounded(point.mean()),
                "auroc_sd": sd(point),
                "auroc_low": low,
                "auroc_high": high,
                **quantiles.round(3).to_dict(),
            }
        )


def prdc_row(results: List[dict], fake_real: bool, withhold: bool = True) -> dict:
    """Mean and SD over datasets of `pv.prdc` results; recall and coverage are over
    real patients, precision too when the fake side is real (`fake_real`)."""
    row = {}
    for metric in ("precision", "recall", "density", "coverage"):
        values = [r[metric] for r in results]
        if metric == "density":
            row[metric] = rounded(np.mean(values))
            row[f"{metric}_sd"] = sd(values)
        else:
            real = metric != "precision" or fake_real
            row[metric], row[f"{metric}_sd"] = mean_rate(values, real, withhold)
    row["zero_real_radii"] = small_count(results[0]["zero_real_radii"], withhold)
    zero_fake = float(np.mean([r["zero_fake_radii"] for r in results]))
    row["zero_fake_radii"] = (
        small_count(zero_fake, withhold) if fake_real else zero_fake
    )
    return row


def attribute_rows(
    ref: Reference, cell: dict, correct: np.ndarray, rows, withhold: bool = True
) -> None:
    """
    Attribute inference rows of one cell from `correct` (datasets x real patients x
    secrets). Counts are means over datasets; leakage is published only where both
    accuracies are.
    """
    n_datasets = len(correct)
    train, test = ref.train, ref.test
    member, member_reps = pv.accuracy(correct, train, ref.weights)
    non_member, non_member_reps = pv.accuracy(correct, test, ref.weights)
    published = []
    for s, secret in enumerate(ref.secrets):
        truth = ref.static[secret].astype(str).to_numpy()
        majority = pd.Series(truth[train]).value_counts().index[0]
        row = {}
        for side, idx in (("member", train), ("non_member", test)):
            hits = correct[:, idx, s].sum() / n_datasets
            row[f"{side}_accuracy"] = shown(Rate(hits, len(idx)), withhold=withhold)
            major = int((truth[idx] == majority).sum())
            row[f"{side}_baseline"] = shown(Rate(major, len(idx)), withhold=withhold)
        exact = not any(
            isinstance(row[f"{side}_accuracy"], str)
            for side in ("member", "non_member")
        )
        leakage = float((member[:, s] - non_member[:, s]).mean())
        low, high = (
            interval(member_reps[:, s] - non_member_reps[:, s])
            if exact
            else (None, None)
        )
        if exact:
            published.append(leakage)
        rows["p3_attribute"].append(
            {
                **cell,
                "secret": secret,
                "outcome_linked": secret in pv.OUTCOME_LINKED,
                **row,
                "leakage": rounded(leakage) if exact else "withheld",
                "leakage_low": low,
                "leakage_high": high,
            }
        )
        rows["p3_recall"] += recall_rows(
            ref, cell, secret, truth, correct[:, :, s].sum(axis=0), n_datasets, withhold
        )
    rows["p3_summary"].append(
        {
            **cell,
            "secrets": len(ref.secrets),
            "withheld": len(ref.secrets) - len(published),
            "median_leakage": rounded(np.median(published)) if published else None,
            "max_leakage": rounded(np.max(published)) if published else None,
        }
    )


def recall_rows(
    ref: Reference,
    cell: dict,
    secret: str,
    truth: np.ndarray,
    hits: np.ndarray,
    n_datasets: int,
    withhold: bool = True,
) -> List[dict]:
    """
    Recall of each level held by at least `MIN_PATIENTS` test patients, on members
    and on non-members, from `hits` (per real patient, the number of datasets whose
    guess is right). On each side the levels are linked with each other and with the
    patients outside them (whose count and hits follow from the published total
    accuracy): if any of those counts (means over datasets) is 1 to
    `MIN_PATIENTS` - 1, every level's recall on that side is withheld.
    """
    counts = pd.Series(truth[ref.test]).value_counts()
    levels = list(counts.index[counts >= MIN_PATIENTS])
    out = [{**cell, "secret": secret, "level": level} for level in levels]
    for side, idx in (("member", ref.train), ("non_member", ref.test)):
        holders = [idx[truth[idx] == level] for level in levels]
        level_hits = [int(hits[h].sum()) for h in holders]  # exact, summed
        outside = len(idx) - sum(len(h) for h in holders)
        outside_hits = (int(hits[idx].sum()) - sum(level_hits)) / n_datasets
        group = [outside, outside_hits, outside - outside_hits]
        level_hits = [h / n_datasets for h in level_hits]
        for h, n in zip(level_hits, holders):
            group += [len(n), h, len(n) - h]
        for row, h, n in zip(out, level_hits, holders):
            row[f"{side}_recall"] = shown(
                Rate(h, len(n), tuple(group)), withhold=withhold
            )
    return out


def reference_rows(ref: Reference, withhold: bool = True) -> Dict[str, List[dict]]:
    """The test patients as the release (re-identification), as fake patients
    (precision, recall, density and coverage) and their exact matches in train."""
    cell = {"arm": "real_test", "size": "", "datasets": 1}  # no generated size
    n_test = len(ref.test)
    train_static = ref.static.iloc[ref.train]
    risk = pv.sample_to_population(train_static, ref.static.iloc[ref.test])
    rows = {name: [] for name in TABLES}
    rows["p1_risk"].append(
        {
            **cell,
            "sample": n_test,
            "risk": shown(risk, withhold=withhold),
            "risk_sd": None,
        }
    )
    test_to_train = ref.real_real["total"][np.ix_(ref.test, ref.train)].min(axis=1)
    exact = Rate(int((test_to_train == 0).sum()), len(ref.test))
    rows["p2_matches"].append(
        {
            **cell,
            "generated": "",
            "exact_count": small_count(exact.count, withhold),
            "exact_rate": shown(exact, withhold=withhold),
        }
    )
    tt, rt = np.ix_(ref.test, ref.test), np.ix_(ref.train, ref.test)
    out = prdc_pair(
        ref,
        {c: m[rt] for c, m in ref.real_real.items()},
        {c: m[tt] for c, m in ref.real_real.items()},
    )
    for distance, result in out.items():
        rows["f6_prdc"].append(
            {**cell, "sample": n_test, "distance": distance}
            | prdc_row([result], True, withhold)
        )
    return rows


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument(
        "--gens-dir",
        type=Path,
        default=DEFAULT_GENS_DIR,
        help="directory of the arms' generated files (default: %(default)s)",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--arms", nargs="+", choices=sorted(ARM_FILES), default=list(ARMS)
    )
    parser.add_argument(
        "--size",
        type=int,
        default=10000,
        help="generated size whose datasets are also subsampled to the train and test"
        " sizes; one of --whole-sizes (default: %(default)s)",
    )
    parser.add_argument(
        "--whole-sizes",
        type=int,
        nargs="+",
        default=[1000, 10000, 100000],
        help="generated sizes whose whole datasets are evaluated (default:"
        " %(default)s)",
    )
    parser.add_argument(
        "--datasets",
        type=int,
        nargs="+",
        default=list(range(20)),
        choices=range(20),
        metavar="J",
        help="datasets of each file (default: all 20)",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--n-jobs", type=int, default=8, help="numba threads (default: %(default)s)"
    )
    parser.add_argument(
        "--withhold",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="bound or withhold values and counts of 1 to 4 patients (default);"
        " --no-withhold publishes them as they are",
    )
    args = parser.parse_args(argv)
    if args.out_dir.resolve().is_relative_to(args.data_dir.resolve()):
        parser.error(f"--out-dir must lie outside {args.data_dir}")
    if args.size not in args.whole_sizes:
        parser.error("--size must be one of --whole-sizes")
    if args.n_jobs < 1:
        parser.error("--n-jobs must be >= 1")
    return args


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    numba.set_num_threads(min(args.n_jobs, numba.config.NUMBA_NUM_THREADS))
    # Raised once per visit by `encode_features`; its message holds data values.
    warnings.filterwarnings(
        "ignore", "Setting an item of incompatible dtype", FutureWarning
    )
    start = time.time()
    code = git_state(HASHED_FILES)  # the code that runs, before any edit
    paths = {
        (arm, size): args.gens_dir / ARM_FILES[arm].format(n=size)
        for arm in args.arms
        for size in args.whole_sizes
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise SystemExit(f"Generated files not found: {', '.join(missing)}")
    ref = make_reference(load_real(args.data_dir), args.seed)
    print(f"Real patients encoded ({time.time() - start:.0f} s)", flush=True)
    tables = reference_rows(ref, args.withhold)
    files = {}
    columns = [*NUMERIC, *CATEGORICAL, *ITEMS]
    for (arm, size), path in paths.items():
        files[str(path.resolve())] = file_sha1(path)
        datasets = load_generated(path, ref.sentinels, columns)
        results = [
            evaluate_dataset(
                ref, datasets[j], arm, size, j, args.seed, size == args.size
            )
            for j in args.datasets
        ]
        del datasets
        cells = summarise_cell(ref, arm, size, results, args.withhold)
        for name, rows in cells.items():
            tables[name] += rows
        print(f"{arm} {size}: done ({time.time() - start:.0f} s)", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(args.out_dir / f"{name}.csv", index=False)
    provenance = {
        "data_dir": str(args.data_dir.resolve()),
        "data_build_sha1": build_sha1(args.data_dir),
        "gens_dir": str(args.gens_dir.resolve()),
        "files_sha1": files,
        "seed": args.seed,
        "arms": args.arms,
        "size": args.size,
        "whole_sizes": args.whole_sizes,
        "datasets": args.datasets,
        "n_replicates": N_REPLICATES,
        "withhold": args.withhold,
        "seconds": round(time.time() - start),
        **code,
    }
    (args.out_dir / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        for name, rows in tables.items():
            if name in ("p3_attribute", "p3_recall"):  # supplement tables
                continue
            table = pd.DataFrame(rows)
            keep = [c for c in table if not ("_q" in c or c.endswith("_sd"))]
            print(f"\n### {name}\n\n{table[keep].to_string(index=False)}")
    print(
        "\nNulls: an attack AUROC of 0.5 and a leakage of 0 (with 150 non-members,"
        " detectable above about 0.55 and 0.08)."
    )
    print(f"Wrote {len(tables)} CSVs and provenance.json to {args.out_dir}")


if __name__ == "__main__":
    main()
