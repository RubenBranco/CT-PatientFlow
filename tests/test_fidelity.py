"""
Tests for ct_patientflow/fidelity.py.

Every patient here is invented; no test reads the restricted data. The `reference_*`
functions are the reference implementation (PatientFlow's evaluation notebooks
``metrics`` and ``distribution_plots``), copied with their globals made arguments,
for the parity checks.
"""

import importlib.util
import json
import pickle
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import pytest
from conftest import (
    SENTINELS,
    UNSEEN,
    invented_build,
    scores,
    visits_frame,
)
from scipy.stats import chi2_contingency, pearsonr
from scipy.stats.contingency import association

from ct_patientflow import fidelity as fd
from ct_patientflow import patient_frames as pf
from ct_patientflow.disclosure import MIN_PATIENTS, WITHHELD, Rate, shown, value

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "evaluation_notebooks"
    / "evaluate_fidelity.py"
)
_spec = importlib.util.spec_from_file_location("evaluate_fidelity", SCRIPT)
ef = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ef)

nan = np.nan


# Reference implementation


def reference_support_coverage(real, gen_df, categorical_feats):
    return (1 / len(categorical_feats)) * sum(
        [
            len(gen_df[feat].unique()) / len(real[feat].unique())
            for feat in categorical_feats
        ]
    )


def reference_correlations(df, feats, numerical_feats, categorical_feats, fake, real):
    corrs = np.zeros((len(feats), len(feats)), dtype=np.float32)
    for col, feat1 in enumerate(feats):
        for row, feat2 in enumerate(feats):
            if feat1 == feat2:
                corrs[row, col] = 1.0
            elif feat1 in categorical_feats and feat2 in categorical_feats:
                obs = pd.crosstab(df[feat1], df[feat2])
                if fake:
                    obs = obs.reindex(real[feat1].unique(), fill_value=0)
                    obs = obs.reindex(real[feat2].unique(), axis=1, fill_value=0)
                    obs += 1
                corrs[row, col] = association(obs)
            elif feat1 in numerical_feats and feat2 in numerical_feats:
                corrs[row, col] = pearsonr(df[feat1], df[feat2])[0]
            else:
                corrs[row, col] = np.nan
    return corrs


def reference_temporal_correlations(
    df: pd.DataFrame,
    patient_col: str = "REF",
    temporal_feats: Optional[List[str]] = None,
    missing_value: float = -1.0,
    min_periods: int = 10,
) -> pd.DataFrame:
    if temporal_feats is None:
        temporal_feats = [f"P{i}" for i in range(1, 13)]
    x = df[[patient_col] + temporal_feats].copy()
    x[temporal_feats] = x[temporal_feats].replace(missing_value, np.nan)
    x = x[x[temporal_feats].notna().any(axis=1)].copy()
    x[temporal_feats] = x.groupby(patient_col)[temporal_feats].transform(
        lambda s: s - s.mean()
    )
    return x[temporal_feats].corr(method="pearson", min_periods=min_periods)


# Invented data


def random_visits(n_patients: int, seed: int, missing: bool = False) -> pd.DataFrame:
    """Random patients of 1-6 visits with drifting item scores (with -1 at random
    if `missing`) and random static columns."""
    rng = np.random.default_rng(seed)
    patients = []
    for _ in range(n_patients):
        n_visits = int(rng.integers(1, 7))
        start = rng.integers(1, 5, size=12)
        steps = rng.integers(-1, 2, size=(n_visits, 12)).cumsum(axis=0)
        items = np.clip(start + steps, 0, 4)
        if missing:
            items = np.where(rng.random(items.shape) < 0.2, -1, items)
        static = {
            "Age_onset": float(rng.integers(30, 80)),
            "Height (m)": float(rng.integers(150, 195)) / 100,
            "Weight": float(rng.integers(500, 1000)) / 10,
            "Onset": str(rng.choice(["bulbar", "limbs", "axial/resp", "Unknown"])),
            "Limb_O": str(rng.choice(["LL", "UL", "not related", "Unknown"])),
            "Limbs_Impairment": str(rng.choice(["both", "distal", "not related"])),
            "Limbs_Side": str(rng.choice(["left", "right", "not related", "Unknown"])),
            "Gender": str(rng.choice(["Male", "Female"])),
            "Ethnicity": str(rng.choice(["a", "b", "c"])),
        }
        patients.append((static, items.tolist()))
    return visits_frame(patients)


# F3: rules


def item_series(values):
    """One patient whose P1 takes `values` (other items at 4)."""
    return visits_frame([({}, [scores(P1=v) for v in values])])


@pytest.mark.parametrize(
    "values, violates",
    [
        ([-1, 3, 3], False),  # leading -1: not a minimum
        ([-1, -1, 2], False),
        ([2, -1, 3], False),  # interleaved -1: not a minimum, 3 is within delta of 2
        ([2, -1, 4], True),  # 4 > 2 + 1 across the -1
        ([3, 1, -1, 2], False),
        ([3, 1, -1, 3], True),  # the minimum 1 holds across the -1
        ([4, 3, 4], False),  # within delta
        ([2, 4], True),
    ],
)
def test_recovery_rule_masks_missing(values, violates):
    assert fd.recovery_rule_violations(item_series(values)).tolist() == [violates]


def test_recovery_rule_is_per_patient():
    # the first patient's minimum 0 does not carry over to the second
    frame = visits_frame([({}, [scores(P1=0)] * 2), ({}, [scores(P1=3)] * 2)])
    assert fd.recovery_rule_violations(frame).tolist() == [False, False]


def test_onset_rule_cases():
    rows = [
        ("bulbar", "not related", "Unknown", "not related", False),
        ("bulbar", "UL", "not related", "not related", True),
        ("axial/resp", "unknown", "unknown", "unknown", False),
        ("axial/resp", "UL", "not related", "not related", True),
        ("limbs", "LL", "distal", "left", False),
        ("limbs", "LL", "not related", "left", True),
        ("generalized", "not related", "not related", "not related", False),
        ("Unknown", "UL", "both", "left", False),
    ]
    static = pd.DataFrame([r[:4] for r in rows], columns=["Onset", *fd.LIMB_SITE])
    assert fd.onset_rule_violations(static).tolist() == [r[4] for r in rows]


# F1: marginals


def test_three_sd_shares_count_either_tail():
    rng = np.random.default_rng(0)
    real = pd.Series(rng.normal(70, 10, 2000))
    mean, sd = real.mean(), real.std()
    other = pd.Series([mean - 4 * sd, mean, mean + sd, nan])  # one value below only
    tests = fd.numeric_tests(real, other)
    # over all patients: the missing value is in neither tail
    assert tests["below_3sd"] == Rate(1, 4)
    assert tests["above_3sd"] == Rate(0, 4)
    same = fd.numeric_tests(real, real)
    assert same["ks_stat"] == 0 and same["wasserstein"] == 0 and same["welch_p"] == 1


def test_g_statistic_matches_scipy_and_permutation_p_values():
    table = np.array([[30, 50, 20], [25, 60, 15]])
    expected = chi2_contingency(table, correction=False, lambda_="log-likelihood")[0]
    assert fd.g_statistic(table) == pytest.approx(expected)
    rng = np.random.default_rng(0)
    real = pd.Series(["Yes"] * 50 + ["No"] * 50)
    _, p_same = fd.g_test(real, real.copy(), rng, 199)
    assert p_same > 0.5
    _, p_far = fd.g_test(real, pd.Series(["Yes"] * 90 + ["No"] * 10), rng, 199)
    assert p_far == 1 / 200


def test_g_test_counts_levels_only_one_side_holds():
    real = pd.Series(["a"] * 50 + ["b"] * 50)
    other = pd.Series(["a"] * 45 + ["b"] * 45 + ["c"] * 10)
    assert fd._level_counts(real, other).tolist() == [[50, 50, 0], [45, 45, 10]]
    g, p = fd.g_test(real, other, np.random.default_rng(0), 999)
    assert g > 0 and p < 0.01
    assert fd.js_distance(real, real) == 0 and fd.js_distance(real, other) > 0


def test_support_coverage_matches_the_reference_implementation():
    real = random_visits(40, 0)
    other = random_visits(30, 1)
    other.loc[other["Ethnicity"] == "c", "Ethnicity"] = "a"  # a level fewer
    columns = ["Gender", "Ethnicity", "Onset", "Limb_O"]
    expected = reference_support_coverage(real, other, columns)
    assert fd.support_coverage(real, other, columns) == pytest.approx(expected)
    assert expected < 1


# F2: joint structure


def test_static_correlations_match_the_reference_implementation():
    # Both sides: tables on the real levels, plus 1 in every cell.
    real = pf.static_frame(random_visits(80, 0), SENTINELS)
    other = pf.static_frame(random_visits(60, 1), SENTINELS)
    other.loc[other.index[:5], "Gender"] = "Other"  # a level real lacks
    numeric = ["Age_onset", "Height (m)", "Weight"]
    categorical = ["Gender", "Ethnicity", "Onset", "Limb_O", "Limbs_Side"]
    feats = numeric + categorical
    levels = {c: np.unique(real[c]) for c in categorical}
    for frame in (real, other):
        corr = fd.static_correlations(frame, numeric, categorical, levels)
        expected = reference_correlations(
            frame, feats, numeric, categorical, True, real
        )
        np.testing.assert_allclose(corr, expected, rtol=1e-5, atol=1e-6)
    real_corr = fd.static_correlations(real, numeric, categorical)
    np.testing.assert_allclose(
        real_corr, fd.static_correlations(real, numeric, categorical, levels)
    )
    assert np.isnan(real_corr[0, 3])


def test_static_pcd_of_identical_frames_is_zero():
    static = pf.static_frame(random_visits(40, 0), SENTINELS)
    numeric = ["Age_onset", "Height (m)", "Weight"]
    categorical = ["Gender", "Ethnicity", "Onset", "Limb_O", "Limbs_Side"]
    levels = {c: np.unique(static[c]) for c in categorical}
    corr = fd.static_correlations(static, numeric, categorical)
    same = fd.static_correlations(static.copy(), numeric, categorical, levels)
    assert fd.pcd(corr, same) == 0


def test_pcd_on_known_correlations():
    x = np.arange(20.0)
    up = pd.DataFrame({"a": x, "b": 2 * x + 1})
    down = pd.DataFrame({"a": x, "b": -x})
    corr_up = fd.static_correlations(up, ["a", "b"], [])
    corr_down = fd.static_correlations(down, ["a", "b"], [])
    np.testing.assert_allclose(corr_up, [[1, 1], [1, 1]])
    assert fd.pcd(corr_up, corr_down) == pytest.approx(np.sqrt(8))
    # pairwise complete: a missing value does not void the correlation
    up.loc[3, "b"] = nan
    assert fd.static_correlations(up, ["a", "b"], [])[0, 1] == pytest.approx(1)


def test_within_patient_correlations_match_the_reference_and_known_values():
    frame = random_visits(50, 2, missing=True)
    np.testing.assert_allclose(
        fd.within_patient_correlations(frame),
        reference_temporal_correlations(frame),
        atol=1e-12,
    )
    # P2 moves with P1 within each patient, P3 against it; levels differ by patient
    patients = []
    for level in range(4):
        rows = []
        for t in range(4):
            row = scores(P1=t, P2=t if level % 2 else t // 2 * 2, P3=4 - t)
            rows.append([min(v, 4) for v in row])
        patients.append(({}, rows))
    corr = fd.within_patient_correlations(visits_frame(patients), ["P1", "P3"])
    assert corr.loc["P1", "P3"] == pytest.approx(-1)


def test_lag1_correlations_skip_missing_pairs():
    frame = visits_frame(
        [
            ({}, [scores(P1=v, P2=4 - v) for v in seq])
            for seq in ([0, 1, 2, 3], [4, 3, -1, 2], [1, 2])
        ]
    )
    lag1 = fd.lag1_correlations(frame)
    pairs = np.array([[0, 1], [1, 2], [2, 3], [4, 3], [1, 2]])
    assert lag1["P1"] == pytest.approx(np.corrcoef(pairs.T)[0, 1])
    assert np.isnan(lag1["P5"])  # constant


def test_comissing_pcd_does_not_reward_a_constant_column():
    together = [({}, [scores(P1=-1, P2=-1)] * 2)] * 10 + [({}, [scores()] * 2)] * 30
    real = fd.missing_correlations(visits_frame(together))
    none_missing = fd.missing_correlations(visits_frame([({}, [scores()] * 2)] * 40))
    assert real[0, 1] == pytest.approx(1) and none_missing[0, 1] == 0
    assert np.diag(none_missing).tolist() == [1.0] * 12
    # the side without the pattern does not match it
    assert fd.pcd(real, none_missing) == pytest.approx(np.sqrt(2))
    assert fd.pcd(real, real) == 0


def test_missingness_never_and_mixed():
    frame = visits_frame(
        [
            ({}, [scores(P1=-1), scores(P1=-1)]),  # P1 never observed
            ({}, [scores(P2=-1), scores(P2=3)]),  # P2 mixed
            ({}, [scores()]),
        ]
    )
    every, mixed = fd.missingness(frame)
    assert every["P1"].tolist() == [True, False, False]
    assert mixed["P2"].tolist() == [False, True, False]
    assert not mixed["P1"].any() and not every["P2"].any()


def test_first_visit_subscores():
    frame = visits_frame(
        [
            ({"Onset": "bulbar"}, [scores(P1=1, P2=2, P3=3, P4=0), scores()]),
            ({"Onset": "limbs"}, [scores(P2=-1)]),
        ]
    )
    sub = fd.first_visit_subscores(frame)
    assert sub["bulbar"].tolist()[0] == 6 and np.isnan(sub["bulbar"].tolist()[1])
    assert sub["limb"].tolist() == [20, 24]
    assert sub["Onset"].tolist() == ["bulbar", "limbs"]


def test_intervals_and_visit_counts():
    frame = visits_frame([({}, [scores()] * 3), ({}, [scores()])])
    assert fd.intervals(frame).tolist() == [30.0, 30.0]
    assert fd.visit_counts(frame).tolist() == [3, 1]


# F4: events


def test_event_rates_counts():
    visits = pd.DataFrame(
        [
            [1, 2, nan, 2, nan],
            [0, 0, nan, nan, nan],
            [3, 1, 2, nan, nan],
            [nan, nan, nan, nan, nan],
        ],
        columns=list(pf.EVENTS),
    )
    rates = fd.event_rates(visits)
    assert rates["occurrence/C1"] == Rate(3, 4)
    assert rates["occurrence/C5"] == Rate(0, 4)
    assert rates["cooccurrence/C1+C2"] == Rate(3, 4)
    assert rates["order/C1<C2"] == Rate(1, 3)
    assert rates["order/C1=C2"] == Rate(1, 3)
    assert rates["cooccurrence/C2+C4"] == Rate(1, 4)
    assert rates["order/C2=C4"] == Rate(1, 1)
    assert rates["order/C4=C5"] == Rate(0, 0)
    assert rates["simultaneous"] == Rate(2, 4)


def test_reproduction():
    train = [("a",), ("a",), ("b",), ("c",), ("d",)]  # b, c, d unique in train
    other = [("a",), ("b",), ("b",), ("e",)]
    assert fd.reproduced(train, other) == Rate(1, 3)
    # linked: holders beyond the first of a reproduced combination
    assert fd.reproduced(train, other).linked == (1,)


def test_cooccurrence_and_order_rates_link_the_counts_they_give_away():
    # Venn: C2 in 10 patients, C3 in 20, both in 8, so C2 only in 2
    rows = (
        [[nan, 1, 2, nan, nan]] * 6  # C2 before C3
        + [[nan, 3, 2, nan, nan]] * 2  # C3 before C2
        + [[nan, 1, nan, nan, nan]] * 2
        + [[nan, nan, 2, nan, nan]] * 12
        + [[nan] * 5] * 30
    )
    rates = fd.event_rates(pd.DataFrame(rows, columns=list(pf.EVENTS)))
    co = rates["cooccurrence/C2+C3"]
    assert co == Rate(8, 52) and co.linked == (2, 12, 30)
    assert shown(co) == WITHHELD and shown(co, real=False) == 0.154
    before, tied = rates["order/C2<C3"], rates["order/C2=C3"]
    assert before == Rate(6, 8) and tied == Rate(0, 8)
    assert before.linked == tied.linked == (2, 2, 12, 30)  # C3 first, then Venn
    assert shown(before) == shown(tied) == WITHHELD
    # no small linked count: shown
    assert shown(rates["occurrence/C3"]) == 0.385
    # C4 then C5 in 8 patients, C5 first in 7 (not small), C4 only in 3: with the
    # occurrence rates the order rates' total would give C4 only away
    rows = (
        [[nan, nan, nan, 1, 2]] * 8
        + [[nan, nan, nan, 2, 1]] * 7
        + [[nan, nan, nan, 1, nan]] * 3
        + [[nan] * 5] * 30
    )
    rates = fd.event_rates(pd.DataFrame(rows, columns=list(pf.EVENTS)))
    before, tied = rates["order/C4<C5"], rates["order/C4=C5"]
    assert before == Rate(8, 15) and before.linked[0] == 7
    assert shown(rates["cooccurrence/C4+C5"]) == WITHHELD
    assert shown(before) == shown(tied) == WITHHELD
    assert shown(before, real=False) == 0.533


# End to end


@pytest.fixture(scope="module")
def invented_real(tmp_path_factory):
    path = tmp_path_factory.mktemp("build")
    invented_build(path, n_train=40, n_test=12)
    return pf.load_real(path)


def test_compare_with_itself(invented_real):
    real = invented_real
    ref = fd.make_reference(real.train, real.sentinels, real.module)
    out = fd.compare(ref, real.train, np.random.default_rng(0), real.train, True, 99)
    for name in (
        "static_pcd",
        "temporal_pcd",
        "lag1_gap",
        "intervals_ks",
        "visit_counts_ks",
    ):
        assert out[f"F2/{name}"] == pytest.approx(0, abs=1e-12), name
    assert out["F2/emsas"] == pytest.approx(1)
    assert out["F1/support_coverage"] == 1
    assert out["F1/ks_failing_share"] == out["F1/g_failing_share"] == 0
    assert out["F4/occurrence_gap"] == out["F4/cooccurrence_gap"] == 0
    assert set(ref.described) <= set(out)


def test_compare_with_test_patients(invented_real):
    real = invented_real
    ref = fd.make_reference(real.train, real.sentinels, real.module)
    n_test = real.test["REF"].nunique()
    emsas_real = pf.subsample_patients(real.train, n_test, 0)
    weights = real.module.seq_lengths_weights.clone()
    assert UNSEEN in set(real.test["FUS mutation"])  # a level train lacks
    out = fd.compare(ref, real.test, np.random.default_rng(0), emsas_real, False, 99)
    assert "F2/visit_counts_ks" not in out
    assert 0 < out["F2/emsas"] <= 1
    assert real.module.seq_lengths_weights.equal(weights)  # module left unchanged
    assert out["F1/below_3sd/Age_onset"].total == n_test
    assert all(0 <= value(v) <= 1 for k, v in out.items() if isinstance(v, Rate))


def test_gaps_skip_components_bounded_for_real_patients(invented_real):
    real = invented_real
    ref = fd.make_reference(real.train, real.sentinels, real.module, real.test)
    published = {}
    for split, frame in (("train", real.train), ("test", real.test)):
        described = fd.describe(frame, real.sentinels, ref.onsets)
        n = frame["REF"].nunique()
        published[split] = {
            k
            for k, m in described.items()
            if not isinstance(shown(m, population=n), str)
        }
    assert set(ref.gaps) <= set(fd.GAPS) and ref.withheld_gaps <= set(ref.gaps)
    for name, components in ref.gaps.items():
        assert components and set(components) <= published["train"], name
        if name in ref.withheld_gaps:  # no component shown for both
            assert not set(components) & published["test"], name
        else:
            assert set(components) <= published["test"], name
    train_only = fd.make_reference(real.train, real.sentinels, real.module)
    assert not train_only.withheld_gaps
    for name, components in ref.gaps.items():
        assert set(components) <= set(train_only.gaps[name])
    # a component outside the gap does not move it
    order = sorted(
        k
        for k in ref.described
        if k.startswith("F4/order/") and k not in ref.gaps.get("F4/order_gap", ())
    )
    assert order
    other = {**ref.described, order[0]: Rate(1, 1)}
    if "F4/order_gap" in ref.gaps:
        assert fd._mean_abs_gap(ref, other, "F4/order_gap") == 0


def test_withheld_gaps_when_no_component_is_shown_for_the_holdout():
    # Both onset sites hold at least 5 train patients but fewer than 5 test patients,
    # so no subscore mean is shown for test: the gap runs over train's, and the
    # holdout's own gap is withheld. Every event occurs in 2 train patients, so no
    # occurrence rate is shown even for train: there is no occurrence gap.
    bulbar = ({"Onset": "bulbar"}, [scores(P1=2)] * 2)
    other = ({}, [scores()] * 2)
    every_event = ({}, [scores(P1=1, P3=2, P5=1, P8=1, P12=3)] * 2)
    train = visits_frame([bulbar] * 6 + [other] * 30 + [every_event] * 2)
    test = visits_frame([bulbar] * 2 + [other] * 3)
    ref = fd.make_reference(train, SENTINELS, None, test)
    assert "F2/subscore_gap" in ref.withheld_gaps
    expected = tuple(
        f"F2/{name}_by_onset/{onset}"
        for name in ("bulbar", "limb")
        for onset in ("bulbar", "no")
    )
    assert ref.gaps["F2/subscore_gap"] == expected
    assert not fd.make_reference(train, SENTINELS, None).withheld_gaps
    assert "F4/occurrence/C1" in ref.described
    assert "F4/occurrence_gap" not in ref.gaps


def test_onset_sites_need_min_patients_with_both_subscores():
    patients = (
        [({"Onset": "bulbar"}, [scores()])] * MIN_PATIENTS
        + [({"Onset": "limbs"}, [scores()])] * (MIN_PATIENTS - 1)
        + [({"Onset": "generalized"}, [scores(P4=-1)])] * 10  # no limb subscore
    )
    ref = fd.make_reference(visits_frame(patients), SENTINELS, None)
    assert ref.onsets == ("bulbar",)


# The script's disclosure logic


def test_summary_row_bounds_reproduced_when_any_dataset_is_bounded():
    metric = "F4/timed_reproduced"
    mixed = [Rate(140, 143)] + [Rate(130, 143)] * 3  # 3 not reproduced
    row = ef.summary_row(metric, mixed, False)
    assert np.isnan(row["mean"]) and np.isnan(row["sd"])
    assert row["display"] == WITHHELD
    row = ef.summary_row(metric, [Rate(141, 143), Rate(140, 143)], False)
    assert row["display"] == "> 0.965" and np.isnan(row["mean"])
    row = ef.summary_row(metric, [Rate(100, 143), Rate(110, 143)], False)
    assert row["mean"] == pytest.approx(105 / 143)
    # linked counts of an arm's rate count generated patients: they bound nothing
    linked = [Rate(100, 143, (2,)), Rate(110, 143, (3,))]
    assert ef.summary_row(metric, linked, False)["mean"] == pytest.approx(105 / 143)
    assert ef.published(linked[0], counts_real=True) == 0.699
    # rates over generated patients only are exempt
    row = ef.summary_row("F4/simultaneous", [Rate(1, 100), Rate(3, 100)], False)
    assert row["mean"] == pytest.approx(0.02) and row["display"] == "0.02000 ± 0.01414"
    # Without withholding, every dataset's value counts.
    row = ef.summary_row(metric, mixed, False, withhold=False)
    assert row["mean"] == pytest.approx(530 / 572) and np.isfinite(row["sd"])
    assert ef.published(mixed[0], counts_real=True, withhold=False) == 0.979


def test_summary_row_of_real_values_without_withholding():
    row = ef.summary_row("F3/R1_onset", [Rate(3, 150)], True, 150, withhold=False)
    assert row["mean"] == row["display"] == 0.02
    row = ef.summary_row("F4/order/C1<C2", [Rate(30, 148)], True, 150, False)
    assert row["display"] == 0.203
    # The coarsening of missingness stays: whole percent, withheld for real test.
    row = ef.summary_row("F1/missing/Age_onset", [Rate(6, 1370)], True, 1370, False)
    assert row["display"] == "< 0.01"
    row = ef.summary_row("F1/missing/Height (m)", [Rate(3, 1370)], True, 1370, False)
    assert row["display"] == "< 0.01"
    row = ef.summary_row("F2/never_observed/P5", [Rate(30, 150)], True, 150, False)
    assert row["display"] == WITHHELD
    row = ef.summary_row("F2/subscore_gap", [None], True, 150, False)
    assert row["display"] == WITHHELD  # a gap withheld by the reference stays so


def test_summary_row_of_real_values():
    row = ef.summary_row("F3/R1_onset", [Rate(3, 150)], True, 150)
    assert np.isnan(row["mean"]) and row["display"] == "< 0.0333"
    row = ef.summary_row("F4/order/C1<C2", [Rate(30, 148)], True, 150)
    assert np.isnan(row["mean"]) and row["display"] == WITHHELD
    row = ef.summary_row("F2/subscore_gap", [None], True, 150)
    assert np.isnan(row["mean"]) and row["display"] == WITHHELD
    row = ef.summary_row("F3/R2_recovery", [Rate(30, 150)], True, 150)
    assert row["mean"] == row["display"] == 0.2
    row = ef.summary_row("F3/R2_recovery", [Rate(50, 150)], True, 150)
    assert row["mean"] == row["display"] == 0.333  # at the published precision
    row = ef.summary_row("F2/static_pcd", [1.23456], True, 150)
    assert row["mean"] == row["display"] == 1.235


# Real train has 1,370 patients, so a step of 1% covers 13.7 of them: two nested
# items 1 patient apart show the same value. Real test (150) would cover 1.5.
def test_summary_row_publishes_real_missingness_in_whole_percent():
    for item, count in (("P5", 24), ("P8", 23)):
        row = ef.summary_row(f"F2/never_observed/{item}", [Rate(count, 1370)], True)
        assert row["mean"] == row["display"] == 0.02
    row = ef.summary_row("F1/missing/Age_onset", [Rate(6, 1370)], True, 1370)
    assert np.isnan(row["mean"]) and row["display"] == "< 0.01"
    row = ef.summary_row("F1/missing/Weight", [Rate(0, 1370)], True, 1370)
    assert row["display"] == 0.0
    row = ef.summary_row("F1/missing/Height (m)", [Rate(3, 1370)], True, 1370)
    assert row["display"] == "< 0.00365"
    row = ef.summary_row("F2/never_observed/P5", [Rate(30, 150)], True, 150)
    assert np.isnan(row["mean"]) and row["display"] == WITHHELD
    # Other real rates keep three decimals; arms are unchanged.
    row = ef.summary_row("F2/mixed/P5", [Rate(24, 1370)], True, 1370)
    assert row["display"] == 0.018
    row = ef.summary_row("F2/never_observed/P5", [Rate(24, 1370)] * 2, False)
    assert row["mean"] == pytest.approx(24 / 1370)


def test_published_bounds_only_counts_of_real_patients():
    assert ef.published(Rate(141, 143), counts_real=True) == "> 0.965"
    assert ef.published(Rate(141, 143), counts_real=False) == 141 / 143
    assert ef.published(Rate(100, 143), counts_real=True) == 0.699


def test_plus_minus_keeps_the_mean_decimals():
    assert ef.plus_minus(1 / 3, 5.7e-17) == "0.3333 ± 0.0000"
    assert ef.plus_minus(25.4, 3.21) == "25.40 ± 3.21"
    assert ef.plus_minus(0.05, 0.003) == "0.05000 ± 0.00300"


PAPER_ARMS = {
    "conditioned_stratified": (
        "g4/conditioned_strat_oversample/CONDITIONED_UNBIASED_NUM_EXAMPLES={n}.pkl"
    ),
    "conditioned_random": (
        "g4/conditioned_oversample/CONDITIONED_UNBIASED_NUM_EXAMPLES={n}.pkl"
    ),
    "unconditioned": "uncond_g1/UNCONDITIONED_NUM_EXAMPLES={n}.pkl",
}


def test_the_paper_arms_stay_the_default_here_and_in_evaluate_privacy():
    assert ef.ARMS == PAPER_ARMS and ef.VISIT_COUNT_ARMS == ("unconditioned",)
    assert ef.parse_args([]).arms == list(PAPER_ARMS)
    # The full-trajectory model's datasets, under the conditioned arms' file names,
    # and the conditioned TimeDiff and Health Gym baselines'.
    assert ef.FURTHER_ARMS == {
        "conditioned_random_full": (
            "full_g4/conditioned_oversample/CONDITIONED_UNBIASED_NUM_EXAMPLES={n}.pkl"
        ),
        "conditioned_stratified_full": (
            "full_g4/conditioned_strat_oversample/"
            "CONDITIONED_UNBIASED_NUM_EXAMPLES={n}.pkl"
        ),
        "timediff_conditioned": (
            "timediff/timediff_conditioned/TIMEDIFF_NUM_EXAMPLES={n}.pkl"
        ),
        "healthgym_conditioned": (
            "healthgym/healthgym_conditioned/HEALTHGYM_NUM_EXAMPLES={n}.pkl"
        ),
        "conditioned_random_g1": (
            "g1/conditioned_oversample/CONDITIONED_UNBIASED_NUM_EXAMPLES={n}.pkl"
        ),
    }
    spec = importlib.util.spec_from_file_location(
        "evaluate_privacy", SCRIPT.with_name("evaluate_privacy.py")
    )
    ep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ep)
    assert ep.parse_args([]).arms == list(PAPER_ARMS)
    # The further arms are taken when asked for, from the same registry.
    baselines = ["timediff_conditioned", "healthgym_conditioned"]
    assert ep.parse_args(["--arms", *baselines]).arms == baselines
    with pytest.raises(SystemExit):  # a prognosis arm without generated files
        ep.parse_args(["--arms", "bootstrap"])


@pytest.mark.parametrize("arm", ["unconditioned", "conditioned_random_full"])
def test_main_on_an_invented_build_publishes_real_values_only_as_shown(tmp_path, arm):
    data = tmp_path / "build"
    data.mkdir()
    invented_build(data, n_train=40, n_test=12)
    real = pf.load_real(data)
    generated = tmp_path / "gens" / ef.ARM_FILES[arm].format(n=40)
    generated.parent.mkdir(parents=True)
    generated.write_bytes(pickle.dumps([real.train, real.train]))
    out = tmp_path / "out"
    ef.main(
        [
            *("--data-dir", str(data), "--gens-dir", str(tmp_path / "gens")),
            *("--out-dir", str(out), "--arms", arm, "--size", "40"),
            *("--datasets", "0", "1", "--reproduction-sizes", "40"),
            *("--n-jobs", "1", "--n-permutations", "19"),
        ]
    )
    summary = pd.read_csv(out / "fidelity_summary.csv", dtype={"display": str})
    datasets = pd.read_csv(out / "fidelity_datasets.csv")
    summary_only = summary["metric"].str.startswith(ef.SUMMARY_ONLY)
    real_rows = summary["comparison"].isin([ef.REAL_TRAIN, ef.REAL_TEST])
    assert summary_only.any() and not (summary_only & real_rows).any()
    assert not datasets.columns.str.startswith(ef.SUMMARY_ONLY).any()
    # a real value is published as `shown` gives it: a number, or a bound or
    # withheld with no mean
    for _, row in summary[real_rows].iterrows():
        if row["display"].startswith(("<", ">", WITHHELD)):
            assert np.isnan(row["mean"]), row["metric"]
        else:
            assert row["mean"] == float(row["display"]), row["metric"]
    # every rate over 1-4 real patients, or all but 1-4 of them, is not shown
    ref = fd.make_reference(real.train, real.sentinels, real.module)
    small = 0
    for comparison, frame in ((ef.REAL_TRAIN, real.train), (ef.REAL_TEST, real.test)):
        rows = summary[summary["comparison"] == comparison].set_index("metric")
        for metric, rate in fd.describe(frame, real.sentinels, ref.onsets).items():
            if isinstance(rate, Rate) and (
                0 < rate.count < MIN_PATIENTS
                or 0 < rate.total - rate.count < MIN_PATIENTS
            ):
                small += 1
                assert np.isnan(rows.loc[metric, "mean"]), (comparison, metric)
    assert small  # e.g. the one patient with each sentinel in each split
    provenance = json.loads((out / "provenance.json").read_text())
    assert {"ct_patientflow/disclosure.py", "ct_patientflow/data.py"} <= set(
        provenance["code_sha1"]
    )
    assert str(generated) in provenance["files_sha1"]
