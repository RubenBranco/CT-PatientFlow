"""
Tests for ct_patientflow/privacy.py and evaluation_notebooks/evaluate_privacy.py.

Every patient here is invented; no test reads the restricted data.
"""

import hashlib
import importlib.util
import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from conftest import SENTINELS, invented_build, visits_frame

from ct_patientflow import patient_frames as pf
from ct_patientflow import privacy as pv
from ct_patientflow.disclosure import WITHHELD, Rate

SCRIPT = (
    Path(__file__).resolve().parents[1] / "evaluation_notebooks" / "evaluate_privacy.py"
)
_spec = importlib.util.spec_from_file_location("evaluate_privacy", SCRIPT)
ep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ep)

LEVELS = ("no", "yes", "Unknown")


def random_patients(n: int, seed: int, ref_offset: int = 0) -> pd.DataFrame:
    """`n` invented patients with random statics and 1-5 visits of random items."""
    rng = np.random.default_rng(seed)
    patients = []
    for _ in range(n):
        static = {
            "Age_onset": float(rng.integers(30, 80)),
            "Height (m)": round(float(rng.uniform(1.5, 1.9)), 2),
            "Weight": round(float(rng.uniform(50, 90)), 1),
            **{c: str(rng.choice(LEVELS)) for c in pf.CATEGORICAL},
        }
        items = rng.integers(0, 5, (rng.integers(1, 6), 12))
        patients.append((static, items.tolist()))
    frame = visits_frame(patients)
    frame["REF"] += ref_offset
    return frame


def tslearn_dtw(x: np.ndarray, y: np.ndarray) -> float:
    """tslearn's ``dtw``: square root of the smallest summed squared Euclidean
    distance between aligned visits, over the warping paths."""
    cost = np.full((len(x) + 1, len(y) + 1), np.inf)
    cost[0, 0] = 0.0
    for i in range(1, len(x) + 1):
        for j in range(1, len(y) + 1):
            local = ((x[i - 1] - y[j - 1]) ** 2).sum()
            cost[i, j] = local + min(cost[i - 1, j - 1], cost[i - 1, j], cost[i, j - 1])
    return float(np.sqrt(cost[-1, -1]))


def pf_distance_metric(p1, p2, numeric=pf.NUMERIC, categorical=pf.CATEGORICAL):
    """PatientFlow's ``distance_metric`` (privacy notebook, binary categorical
    distance) between the visit rows of two patients."""
    s1, s2 = p1.iloc[0], p2.iloc[0]
    numeric, categorical = list(numeric), list(categorical)
    dist = np.sqrt(
        np.sum((s1[numeric].to_numpy(float) - s2[numeric].to_numpy(float)) ** 2)
    )
    dist += np.sum(s1[categorical].to_numpy() != s2[categorical].to_numpy())
    return dist + tslearn_dtw(*(p[list(pf.ITEMS)].to_numpy(float) for p in (p1, p2)))


@pytest.mark.parametrize("known", [False, True])
def test_encode_gives_patientflows_distance(known):
    frame = random_patients(8, seed=4)
    frame.loc[frame.index[::3], "P5"] = -1.0  # -1 is a score
    refs = frame["REF"].unique()
    frame.loc[frame["REF"].isin(refs[::2]), "Weight"] = SENTINELS["Weight"]  # a value
    numeric = pv.KNOWN_NUMERIC if known else pf.NUMERIC
    categorical = pv.KNOWN_CATEGORICAL if known else pf.CATEGORICAL
    patients = pv.encode(frame, known)
    visits = [v.iloc[:1] if known else v for _, v in frame.groupby("REF", sort=False)]
    expected = [
        [pf_distance_metric(a, b, numeric, categorical) for b in visits] for a in visits
    ]
    np.testing.assert_allclose(sum(pv.distances(patients, patients)), expected)
    assert (np.diff(patients.offsets) > 1).any() != known  # multi-visit unless known


def test_encode_groups_visits_and_keeps_the_first_visit():
    frame = random_patients(6, seed=0)
    # All first visits, then all second visits, ...: each patient's in order.
    interleaved = frame.iloc[np.argsort(frame.groupby("REF").cumcount(), kind="stable")]
    a, b = pv.encode(frame), pv.encode(interleaved)
    order = pd.Index(b.refs).get_indexer(a.refs)
    for one, other in zip(pv.distances(a, a), pv.distances(b, b)):
        np.testing.assert_allclose(one, other[order][:, order])
    first = pv.encode(frame, known=True)
    starts = ~frame["REF"].duplicated()
    np.testing.assert_array_equal(first.items, frame.loc[starts, pf.ITEMS].to_numpy())


@pytest.mark.parametrize(
    "column, value, message",
    [("P1", 2.5, "items must"), ("Weight", np.nan, "numeric columns")],
)
def test_encode_rejects_items_off_the_scale_and_nan_numerics(column, value, message):
    frame = random_patients(6, seed=0)
    frame.loc[0, column] = value  # one visit only
    with pytest.raises(ValueError, match=message):
        pv.encode(frame)


def real_and_planted(n_train=40, n_test=20, seed=0):
    """Invented train and test patients, a generated set copying every train
    patient, and their encodings with train and test stacked (members first)."""
    train = random_patients(n_train, seed)
    test = random_patients(n_test, seed + 1, ref_offset=n_train)
    real = pv.encode(pd.concat([train, test]))
    planted = pv.encode(train.assign(REF=train["REF"] + 1000))
    members = np.arange(n_train + n_test) < n_train
    return real, planted, members


def test_planted_copies_give_distance_zero_and_dcr_closer_to_train():
    real, planted, members = real_and_planted()
    subsets = {"train": np.flatnonzero(members), "test": np.flatnonzero(~members)}
    nearest, to_synthetic = pv.nearest(planted, real, subsets, block=7)
    for c in pv.COMPONENTS:
        assert (nearest["train", c] == 0).all()
    assert (nearest["test", "total"] > 0).all()
    assert pv.closer_share(nearest["train", "total"], nearest["test", "total"]) == 1.0
    for c in pv.COMPONENTS:
        assert (to_synthetic[c][members] == 0).all()
    assert (to_synthetic["total"][~members] > 0).all()
    # The blocks give what one matrix gives, per component.
    parts = pv.components(*pv.distances(planted, real))
    for c, matrix in parts.items():
        np.testing.assert_allclose(nearest["test", c], matrix[:, ~members].min(axis=1))
        np.testing.assert_allclose(to_synthetic[c], matrix.min(axis=0))
    assert pv.closer_share(np.array([1.0, 2.0]), np.array([1.0, 1.0])) == 0.25


def test_attack_auroc_on_planted_copies_and_its_bootstrap():
    real, planted, members = real_and_planted()
    to_planted = pv.nearest(planted, real, {})[1]["total"]
    groups = np.where(members, 0, 1)
    weights = pv.group_multiplicities(groups, 200, np.random.default_rng(0))
    for group in (0, 1):
        assert (
            weights[:, groups == group].sum(axis=1) == (groups == group).sum()
        ).all()
    point, replicates = pv.attack_auroc(to_planted[None], members, weights)
    assert point[0] == 1.0 and (replicates == 1.0).all()
    # An unrelated generated set: the attack is near chance.
    unrelated = pv.encode(random_patients(40, seed=7, ref_offset=500))
    to_unrelated = pv.nearest(unrelated, real, {})[1]["total"]
    point, replicates = pv.attack_auroc(
        np.stack([to_planted, to_unrelated]), members, weights
    )
    assert 0.2 < point[1] < 0.8
    assert replicates.mean() == pytest.approx(point.mean(), abs=0.05)


def test_attribute_inference_on_a_planted_leak():
    rng = np.random.default_rng(3)
    members = np.arange(120) < 60
    train = random_patients(60, 0)
    test = random_patients(60, 1, ref_offset=60)
    frames = pd.concat([train, test])
    secret = pd.Series(rng.choice(["no", "yes"], 120), index=range(120))
    frames["Diabetes"] = frames["REF"].map(secret)
    planted = frames[frames["REF"] < 60].assign(REF=lambda f: f["REF"] + 1000)
    ties = pv.nearest_ties(
        pv.encode(frames, known=True), pv.encode(planted, known=True), block=16
    )
    real_static = pf.static_frame(frames, SENTINELS)
    release = pf.static_frame(planted, SENTINELS)
    train = np.flatnonzero(members)
    correct = pv.secret_hits(real_static, train, release, ties, ["Diabetes"])[None]
    weights = pv.group_multiplicities(members, 100, rng)
    member, _ = pv.accuracy(correct, train, weights)
    other, _ = pv.accuracy(correct, np.flatnonzero(~members), weights)
    assert member[0, 0] == 1.0
    assert member[0, 0] - other[0, 0] > 0.3


def test_secret_hits_breaks_vote_ties_by_the_train_majority():
    real = pd.DataFrame({"PEG": ["yes", "no", "no", "no"]})
    release = pd.DataFrame({"PEG": ["yes", "no", "yes", "maybe"]})
    ties = [np.array([0, 1]), np.array([0, 2]), np.array([3]), np.array([1, 2])]
    train = np.array([1, 2, 3])  # "no" is the train majority
    hits = pv.secret_hits(real, train, release, ties, ["PEG"])[:, 0]
    # a yes/no tie goes to "no"; two "yes" win; "maybe" is wrong; tie again "no"
    assert hits.tolist() == [False, False, False, True]


def test_accuracy_replicates_are_means_over_the_patients():
    rng = np.random.default_rng(0)
    correct = rng.random((3, 50, 2)) < 0.4
    patients = np.arange(10, 40)
    point, replicates = pv.accuracy(correct, patients, np.ones((5, 50)))
    np.testing.assert_allclose(replicates, np.tile(point.mean(axis=0), (5, 1)))


def test_vote_breaks_ties_by_count_then_preference():
    codes = np.array([0, 1, 1, 0, 2])
    ties = [np.array([0, 1, 2]), np.array([0, 1]), np.array([4]), np.array([0, 4])]
    preference = np.array([5.0, 9.0, 1.0])
    assert pv.vote(ties, codes, preference).tolist() == [1, 1, 2, 0]


@pytest.mark.parametrize("block", [25, 1000])
def test_nearest_ties_across_and_within_blocks(block):
    real, planted, members = real_and_planted()
    # Two copies of each train patient, in different blocks.
    twice = pv.encode(
        pd.concat(
            [
                random_patients(40, 0).assign(REF=lambda f: f["REF"] + 1000),
                random_patients(40, 0).assign(REF=lambda f: f["REF"] + 2000),
            ]
        )
    )
    ties = pv.nearest_ties(real, twice, block=block)
    for i in np.flatnonzero(members):
        assert ties[i].tolist() == [i, i + 40]


def test_donor_distances_follow_the_prompt_numbers():
    train = random_patients(30, seed=4)
    test = random_patients(10, seed=5, ref_offset=30)
    real = pv.encode(pd.concat([train, test]))
    synthetic = pv.encode(train)  # patient i copies prompt i
    found = pv.donor_distances(synthetic, real, np.arange(30), (10, 20))
    for c in pv.COMPONENTS:
        to_donor, other = found[c]
        assert len(to_donor) == 10 and (to_donor == 0).all()
    assert (found["total"][1] > 0).all()  # nearest other train patient
    # Numbered off by one: visit counts no longer match their donors.
    shuffled = pv.encode(train.assign(REF=(train["REF"] + 1) % 30))
    assert pv.donor_distances(shuffled, real, np.arange(30), (0, 30)) is None
    assert pv.donor_distances(synthetic, real, np.arange(30), (30, 40)) is None


def test_secret_columns():
    rows = {c: ["no"] * 10 for c in pf.CATEGORICAL}
    rows["Diabetes"] = ["no"] * 5 + ["yes"] * 5
    rows["Thyroid"] = ["no"] * 6 + ["yes"] * 4  # one level under 5
    rows["Gender"] = ["Male"] * 5 + ["Female"] * 5  # known to the attacker
    assert pv.secret_columns(pd.DataFrame(rows)) == ["Diabetes"]


def test_prdc_on_known_configurations():
    def matrix(a, b):
        return np.abs(np.subtract.outer(np.asarray(a, float), np.asarray(b, float)))

    real, fake = [0, 1, 2, 3], [0.5, 10]
    out = pv.prdc(matrix(real, real), matrix(real, fake), matrix(fake, fake), k=1)
    # radii 1 (real), 9.5 (fake); fake 0.5 lies in the balls of real 0 and 1.
    assert out["precision"] == Rate(1, 2)
    assert out["density"] == pytest.approx(2 / 2)
    assert out["coverage"] == Rate(2, 4)
    assert out["recall"] == Rate(4, 4)
    same = pv.prdc(matrix(real, real), matrix(real, real), matrix(real, real), k=2)
    assert [same[m].value for m in ("precision", "recall", "coverage")] == [1, 1, 1]
    far = [100, 101, 102]
    away = pv.prdc(matrix(real, real), matrix(real, far), matrix(far, far), k=2)
    assert away["precision"].count == away["recall"].count == 0
    assert away["coverage"].count == 0 and away["density"] == 0
    # A fake patient exactly at a real radius is outside the ball (strict).
    edge = pv.prdc(matrix(real, real), matrix(real, [-1]), matrix([-1], [-1]), k=1)
    assert edge["precision"].count == 0 and edge["density"] == 0
    # Duplicates give zero radii, whose balls hold nothing (strict inequality).
    dup = [0, 0, 5]
    out = pv.prdc(matrix(dup, dup), matrix(dup, dup), matrix(dup, dup), k=1)
    assert out["zero_real_radii"] == out["zero_fake_radii"] == 2
    assert out["coverage"] == Rate(1, 3)  # only the patient at 5


def pf_sample_to_population(real_adj: pd.DataFrame, fake_adj: pd.DataFrame) -> float:
    """Reference loop (PatientFlow's privacy notebook) on one row per patient."""
    acc = 0.0
    columns = list(pv.QUASI_IDENTIFIERS)
    for _, row in real_adj.iterrows():
        fs = (real_adj[columns] == row[columns]).all(axis=1).sum()
        acc += (1 / fs) * bool((fake_adj[columns] == row[columns]).all(axis=1).sum())
    return acc / len(real_adj)


def test_sample_to_population_matches_patientflow():
    rng = np.random.default_rng(0)

    def static(n):
        return pd.DataFrame(
            {
                "Age_onset": rng.integers(50, 56, n).astype(float),
                "Gender": rng.choice(["Male", "Female"], n),
                "Ethnicity": rng.choice(["Caucasian", "Unknown"], n),
            }
        )

    population, release = static(80), static(30)
    risk = pv.sample_to_population(population, release)
    assert risk.total == 80 and risk.count > 0
    assert risk.value == pytest.approx(pf_sample_to_population(population, release))


# evaluate_privacy.py: what is published


def reference_of(secret_values, n_train, real_real=None):
    """A stand-in for the script's `Reference`: one secret column, train patients
    first."""
    n = len(secret_values)
    return SimpleNamespace(
        static=pd.DataFrame({"Diabetes": secret_values}),
        train=np.arange(n_train),
        test=np.arange(n_train, n),
        weights=np.ones((4, n)),
        secrets=["Diabetes"],
        real_real=real_real,
    )


def recall_of(rows, side):
    return {r["level"]: r[f"{side}_recall"] for r in rows}


def test_recall_is_withheld_on_a_side_with_a_count_of_3():
    # Test: levels a (10), b (7) published; 3 patients outside them.
    values = ["a"] * 20 + ["b"] * 20 + ["a"] * 10 + ["b"] * 7 + ["c"] * 3
    ref = reference_of(values, 40)
    hits = np.r_[np.ones(10), np.zeros(10), np.ones(10), np.zeros(10), np.ones(20)]
    truth = np.array(values)
    rows = ep.recall_rows(ref, {}, "Diabetes", truth, hits.astype(int), 1)
    assert set(recall_of(rows, "non_member").values()) == {WITHHELD}
    assert recall_of(rows, "member") == {"a": 0.5, "b": 0.5}
    # No one outside, but 3 hits among b's holders: withheld as well.
    values = ["a"] * 20 + ["b"] * 20 + ["a"] * 10 + ["b"] * 10
    hits[50:53], hits[53:] = 1, 0  # b: 3 hits of 10
    rows = ep.recall_rows(ref, {}, "Diabetes", np.array(values), hits.astype(int), 1)
    assert set(recall_of(rows, "non_member").values()) == {WITHHELD}
    hits[50:] = np.r_[np.ones(5), np.zeros(5)]  # 5 of 10: published
    rows = ep.recall_rows(ref, {}, "Diabetes", np.array(values), hits.astype(int), 1)
    assert recall_of(rows, "non_member") == {"a": 1.0, "b": 0.5}
    # Recalls (means over datasets) are rounded to 3 decimals.
    hits[:40] = 2  # right in 2 of 3 datasets
    rows = ep.recall_rows(ref, {}, "Diabetes", np.array(values), hits.astype(int), 3)
    assert recall_of(rows, "member")["a"] == 0.667


def test_leakage_is_withheld_when_an_accuracy_is_not_published():
    values = ["yes", "no"] * 30
    ref = reference_of(values, 40)
    correct = np.ones((1, 60, 1), bool)
    correct[0, :40:2] = False  # half of the members wrong
    correct[0, 40:50] = False  # half of the non-members wrong
    rows = {name: [] for name in ep.TABLES}
    ep.attribute_rows(ref, {}, correct, rows)
    (published,) = rows["p3_attribute"]
    assert published["member_accuracy"] == published["non_member_accuracy"] == 0.5
    assert published["leakage"] == pytest.approx(0.0)
    assert rows["p3_summary"][0]["withheld"] == 0
    correct[0, :40] = True  # members: 37 hits, 3 misses, a count under 5
    correct[0, :3] = False
    rows = {name: [] for name in ep.TABLES}
    ep.attribute_rows(ref, {}, correct, rows)
    (published,) = rows["p3_attribute"]
    assert isinstance(published["member_accuracy"], str)  # a bound
    assert published["leakage"] == WITHHELD
    assert published["leakage_low"] is published["leakage_high"] is None
    assert rows["p3_summary"][0]["withheld"] == 1


def test_a_count_under_5_of_exact_matches_gives_a_bound_on_its_rate():
    results = [{"n_generated": 1000, "exact": e, "near_exact": 40} for e in (0, 1)]
    row = ep.match_row({}, results)
    assert row["exact_count"] == "<5" and row["exact_rate"] == "< 0.005"
    assert row["near_exact_count"] == 40 and row["near_exact_rate"] == 0.04
    assert row["exact_max"] == "<5"  # the most of any dataset
    row = ep.match_row({}, [{"n_generated": 1000, "exact": 0, "near_exact": 6}])
    assert row["exact_count"] == 0 and row["exact_rate"] == 0.0
    assert row["exact_max"] == 0
    # Without withholding, the counts (means over datasets) and rates as they are.
    row = ep.match_row({}, results, withhold=False)
    assert (row["exact_count"], row["exact_rate"], row["exact_max"]) == (0.5, 0.0005, 1)
    results = [{"n_generated": 1000, "exact": e, "near_exact": 1} for e in (6, 9)]
    row = ep.match_row({}, results)
    assert (row["exact_count"], row["exact_max"]) == (7.5, 9)
    assert row["near_exact_count"] == "<5" and row["near_exact_rate"] == "< 0.005"


def test_prdc_radii_come_from_train_patients_only():
    rng = np.random.default_rng(0)
    points = rng.normal(size=12)
    points[8:] = points[:4] + 1e-3  # test patients next to train patients
    total = np.abs(np.subtract.outer(points, points))
    ref = reference_of(["x"] * 12, 8, real_real={"total": total, "static": total})
    fake = rng.normal(size=5)
    real_fake = np.abs(np.subtract.outer(points[:8], fake))
    fake_fake = np.abs(np.subtract.outer(fake, fake))
    out = ep.prdc_pair(
        ref,
        {"total": real_fake, "static": real_fake},
        {"total": fake_fake, "static": fake_fake},
    )
    expected = pv.prdc(total[:8, :8], real_fake, fake_fake)
    assert out["full"] == out["static"] == expected
    with_test = pv.prdc(total, np.abs(np.subtract.outer(points, fake)), fake_fake)
    assert with_test["coverage"].total == 12  # what including them would change


def test_dcr_averages_over_disjoint_train_draws():
    draws = ep.train_draws(np.arange(1370), 150, np.random.default_rng(0))
    assert len(draws) == 9 and all(len(d) == 150 for d in draws)
    assert len(np.unique(np.concatenate(draws))) == 9 * 150  # disjoint
    to_test = np.full(4, 2.0)
    nearest = {("test", "total"): to_test}
    for k in range(9):  # draw k: closer to train for the first k / 2 patients
        nearest[k, "total"] = np.where(np.arange(4) < k / 2, 1.0, 3.0)
    expected = np.mean([np.mean(np.arange(4) < k / 2) for k in range(9)])
    assert ep.dcr_of(nearest, 9, "total")["closer_to_train"] == pytest.approx(expected)
    assert expected not in (0.0, 1.0)  # differs from any single draw's extremes


def test_random_streams_differ():
    seed, j = ep.SEED, 0
    streams = [
        [seed, 1],  # the bootstrap
        [seed, j, 1370],  # the subsamples to the train and test sizes
        [seed, j, 150],
        *([seed, j, size, ep.DCR_STREAM] for size in (1000, 10000, 100000)),
    ]
    firsts = {np.random.default_rng(s).integers(2**62) for s in streams}
    assert len(firsts) == len(streams)
    # Distinct from a subsample's stream even at the same n (SeedSequence pads a
    # seed with zeros, so a 0 suffix would repeat it).
    dcr = np.random.default_rng([seed, j, 1370, ep.DCR_STREAM]).integers(2**62)
    assert dcr != np.random.default_rng([seed, j, 1370]).integers(2**62)


def write_generated(path: Path, real, n: int, seed: int) -> None:
    """Two invented datasets of `n` patients: the train patients in prompt order
    (their REFs kept), then random real patients with new REFs."""
    frames = pd.concat([real.train, real.test], ignore_index=True)
    refs = frames["REF"].unique()
    rng = np.random.default_rng(seed)
    datasets = []
    for _ in range(2):
        n_train = real.train["REF"].nunique()
        drawn = rng.choice(refs, n - n_train)
        extra = [
            frames[frames["REF"] == r].assign(REF=10**6 + k)
            for k, r in enumerate(drawn)
        ]
        datasets.append(pd.concat([real.train, *extra], ignore_index=True))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(datasets))


def real_counts_are_safe(values, total) -> bool:
    """Whether each published rate (a bound, withheld, or a value whose count and
    complement are 0 or at least 5) discloses no count of 1 to 4 out of `total`."""
    for v in values:
        if isinstance(v, str) and v.startswith(("<", ">", WITHHELD)):
            continue
        count = float(v) * total
        for c in (count, total - count):
            if 0.03 < c < 4.97:  # beyond the rounding of the value
                return False
    return True


def test_main_on_an_invented_build(tmp_path, capsys, monkeypatch):
    data = tmp_path / "build"
    data.mkdir()
    invented_build(data, n_train=40, n_test=20)
    real = pf.load_real(data)
    n_train, n_test = real.train["REF"].nunique(), real.test["REF"].nunique()
    gens = tmp_path / "gens"
    for i, (arm, pattern) in enumerate(ep.ARMS.items()):
        for size in (45, 50):
            write_generated(gens / pattern.format(n=size), real, size, i)
    out = tmp_path / "out"
    argv = ["--data-dir", str(data), "--gens-dir", str(gens), "--out-dir", str(out)]
    argv += ["--datasets", "0", "1", "--n-jobs", "2"]
    seeds = []

    def recorded(frame, n, seed):
        seeds.append((n, tuple(seed)))
        return pf.subsample_patients(frame, n, seed)

    monkeypatch.setattr(ep, "subsample_patients", recorded)
    ep.main(argv + ["--size", "50", "--whole-sizes", "45", "50"])
    assert "provenance.json" in capsys.readouterr().out
    # The samples of evaluate_fidelity.py: dataset j at n patients, [seed, j, n].
    assert set(seeds) == {(n, (42, j, n)) for j in (0, 1) for n in (n_train, n_test)}
    tables = {n: pd.read_csv(out / f"{n}.csv") for n in ep.TABLES}
    matches = pd.read_csv(out / "p2_matches.csv", dtype=str)
    for column in ("size", "generated"):  # integers, empty for the real row
        assert set(matches[column].dropna()) == {"45", "50"}
    record = json.loads((out / "provenance.json").read_text())
    assert record["seed"] == 42 and "ct_patientflow/data.py" in record["code_sha1"]
    assert len(record["files_sha1"]) == 6
    for path, sha1 in record["files_sha1"].items():
        assert hashlib.sha1(Path(path).read_bytes()).hexdigest() == sha1

    for name, table in tables.items():
        assert "group" not in table, name  # members against all non-members only
        is_real = table["arm"] == "real_test"
        assert table.loc[is_real, "size"].isna().all(), name
        sizes = {50} if name == "f6_prdc" else {45, 50}  # subsampled: --size only
        assert set(table.loc[~is_real, "size"]) == sizes, name
        sds = [c for c in table if c.endswith("_sd")]
        assert table.loc[is_real, sds].isna().all().all(), name  # one dataset
    risk, prdc = tables["p1_risk"], tables["f6_prdc"]
    assert set(risk["sample"].astype(str)) == {"all", str(n_test)}
    assert set(risk.loc[risk["arm"] == "real_test", "sample"].astype(int)) == {n_test}
    assert set(risk.loc[risk["size"] == 45, "sample"]) == {"all"}
    assert set(prdc["sample"]) == {n_train, n_test}
    attack = tables["p2_attack"]
    assert len(attack) == len(ep.ARMS) * 2 * len(pv.COMPONENTS)  # 2 sizes
    assert (attack["auroc_low"] <= attack["auroc"]).all()
    assert (attack["auroc"] <= attack["auroc_high"]).all()
    leakage = tables["p3_attribute"][["leakage_low", "leakage", "leakage_high"]]
    leakage = leakage.apply(pd.to_numeric, errors="coerce").dropna()  # published
    assert len(leakage) and (leakage["leakage_low"] <= leakage["leakage"]).all()
    assert (leakage["leakage"] <= leakage["leakage_high"]).all()

    # Real-patient rates disclose no count of 1-4, and some are bounds or withheld.
    attribute, real_test = tables["p3_attribute"], prdc["arm"] == "real_test"
    published = {
        n_test: [
            *attribute["non_member_accuracy"],
            *attribute["non_member_baseline"],
            *prdc.loc[real_test, "precision"],
            *tables["p2_matches"]["exact_rate"].dropna()[:1],
        ],
        n_train: [
            *attribute["member_accuracy"],
            *attribute["member_baseline"],
            *prdc["recall"],
            *prdc["coverage"],
            *risk.loc[risk["arm"] == "real_test", "risk"],
        ],
    }
    for total, values in published.items():
        assert real_counts_are_safe(values, total), total
    cells = [
        str(v) for t in ("p3_attribute", "p3_recall") for v in tables[t].values.ravel()
    ]
    assert WITHHELD in cells and any(c.startswith(("< ", "> ")) for c in cells)

    with pytest.raises(SystemExit):  # --size must be a whole size
        ep.main(argv + ["--size", "40", "--whole-sizes", "45", "50"])
    with pytest.raises(SystemExit, match="not found"):
        ep.main(argv + ["--size", "50", "--whole-sizes", "50", "60"])


@pytest.mark.parametrize(
    "baseline, path",
    [
        (
            "timediff_conditioned",
            "timediff/timediff_conditioned/TIMEDIFF_NUM_EXAMPLES=50.pkl",
        ),
        (
            "healthgym_conditioned",
            "healthgym/healthgym_conditioned/HEALTHGYM_NUM_EXAMPLES=50.pkl",
        ),
    ],
)
def test_a_baseline_is_read_from_its_file_and_run_as_the_random_arm(
    tmp_path, baseline, path
):
    """The TimeDiff or Health Gym datasets, under their own path, give the random
    arm's rows on the same datasets: no donor rows (the random arm's prompts, which
    the baselines copy, are not recorded) and the same samples and draws."""
    data = tmp_path / "build"
    data.mkdir()
    invented_build(data, n_train=40, n_test=20)
    gens = tmp_path / "gens"
    generated = gens / path
    write_generated(generated, pf.load_real(data), 50, 0)
    random_arm = gens / ep.ARMS["conditioned_random"].format(n=50)
    random_arm.parent.mkdir(parents=True)
    random_arm.write_bytes(generated.read_bytes())
    out = tmp_path / "out"
    argv = ["--data-dir", str(data), "--gens-dir", str(gens), "--out-dir", str(out)]
    argv += ["--arms", "conditioned_random", baseline, "--size", "50"]
    ep.main(argv + ["--whole-sizes", "50", "--datasets", "0", "1", "--n-jobs", "2"])
    record = json.loads((out / "provenance.json").read_text())
    assert str(generated.resolve()) in record["files_sha1"]
    assert (out / "p2_donor.csv").read_text().strip() == ""
    for name in set(ep.TABLES) - {"p2_donor"}:
        table = pd.read_csv(out / f"{name}.csv")
        ours, theirs = (
            table[table["arm"] == arm].drop(columns="arm").reset_index(drop=True)
            for arm in (baseline, "conditioned_random")
        )
        assert len(ours), name
        pd.testing.assert_frame_equal(ours, theirs, obj=name)
