"""Tests for evaluation_notebooks/compare_prognosis.py on invented runs only."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ct_patientflow import paths
from ct_patientflow.metrics import binary_metrics

SCRIPTS = Path(__file__).resolve().parents[1] / "evaluation_notebooks"


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cp = load_script("compare_prognosis")
sp = load_script("summarize_prognosis")
rp = load_script("run_prognosis")  # its arm tuples only; no data is loaded

N_PATIENTS = 20
PATIENT_REFS = 900_000 + 7 * np.arange(N_PATIENTS)  # not 0..P-1, never written


def invented_rows(task):
    """Two or three snapshots per patient; half the patients reach the event."""
    rng = np.random.default_rng(task)
    snapshots = rng.integers(2, 4, N_PATIENTS)
    refs = np.repeat(PATIENT_REFS, snapshots)
    prefix_len = np.concatenate([np.arange(1, n + 1) for n in snapshots])
    labels = np.repeat(np.arange(N_PATIENTS) % 2, snapshots) * (prefix_len > 1)
    return pd.DataFrame(
        {
            "patient_ref": refs.astype(np.int64),
            "prefix_len": prefix_len.astype(np.int64),
            "label": labels.astype(np.int8),
            "in_unified": np.ones(refs.size, dtype=bool),
        }
    )


def noisy(labels, rng, signal):
    """Probabilities whose AUROC grows with ``signal`` in [0, 1] (0: random,
    0.5 and above: perfect); a negative signal inverts the ranking."""
    strength = abs(signal)
    probs = strength * labels + rng.random(labels.size) * (1 - strength)
    return probs if signal >= 0 else 1 - probs


def invented_runs(signal, tasks=(1, 2, 3, 4, 5), sizes=None, n_datasets=2, seed=0):
    """Runs as ``load_runs`` returns them. ``signal``: arm -> signal strength
    (0 = random scores, 1 = perfect), for the arms to invent; the real-sized
    arms get seeds 1 and 2, the others ``n_datasets`` datasets per size."""
    rng = np.random.default_rng(seed)
    sizes = sp.SIZES if sizes is None else sizes
    runs = []
    for task in tasks:
        rows = invented_rows(task)
        labels = rows["label"].to_numpy()
        cells = []
        for arm in (a for a in sp.ALL_ARMS if a in signal):
            if arm in cp.REAL_SIZED_ARMS:
                cells += [(arm, "real", 0, s) for s in (1, 2)]
            else:
                cells += [(arm, n, ds, 42) for n in sizes for ds in range(n_datasets)]
        for arm, size, dataset, run_seed in cells:
            pred = rows.assign(prob=noisy(labels, rng, signal[arm]))
            meta = {"arm": arm, "task": task, "size": size, "dataset": dataset}
            runs.append({**meta, "seed": run_seed, "predictions": pred})
    return runs


def table(
    runs, metric="auroc", n_replicates=2000, margin=0.05, pairs=None, sizes=sp.SIZES
):
    data = cp.task_data(runs)
    boot = cp.bootstrap_tasks(data, [metric], n_replicates, seed=1)
    primary = cp.DEFAULT_PRIMARY
    return cp.contrast_table(boot, data, metric, 1, primary, margin, pairs, sizes)


def test_task_data_numbers_patients_and_stacks_groups():
    runs = invented_runs({"real": 0.3, **dict.fromkeys(sp.SYNTHETIC_ARMS, 0.5)})
    data = cp.task_data(runs)
    assert sorted(data) == [1, 2, 3, 4, 5]
    d = data[1]
    assert d.n_patients == N_PATIENTS
    assert set(d.patient) == set(range(N_PATIENTS))
    assert d.positive_patients == N_PATIENTS // 2
    assert d.groups[("real", "real")].shape == (2, d.labels.size)
    assert len(d.groups) == 1 + len(sp.SYNTHETIC_ARMS) * len(sp.SIZES)


def test_task_data_rejects_runs_with_other_rows_or_order():
    runs = invented_runs({"real": 0.3, **dict.fromkeys(sp.SYNTHETIC_ARMS, 0.5)})
    runs[5]["predictions"] = runs[5]["predictions"].iloc[::-1]
    with pytest.raises(ValueError, match="differ in their test rows"):
        cp.task_data(runs)


def test_task_data_rejects_rows_outside_the_unified_set():
    runs = invented_runs({"real": 0.3, **dict.fromkeys(sp.SYNTHETIC_ARMS, 0.5)})
    runs[3]["predictions"].loc[0, "in_unified"] = False
    with pytest.raises(ValueError, match="outside the unified test set"):
        cp.task_data(runs)


def test_identical_arms_give_zero_delta_and_an_interval_around_zero():
    signal = dict.fromkeys(sp.ARMS, 0.4)
    runs = invented_runs(signal, tasks=(1,), sizes=(1000,), n_datasets=2)
    real = [r for r in runs if r["arm"] == "real"]
    for run in runs:  # every synthetic group holds the real arm's two runs
        if run["arm"] != "real":
            run["predictions"] = real[run["dataset"] % 2]["predictions"]
    result = table(runs, n_replicates=500)
    assert (result["delta"].abs() < 1e-12).all()
    assert ((result["ci_low"] < 0) & (result["ci_high"] > 0)).all()
    assert (~result.loc[result["arm_b"] == "real", "superior"].astype(bool)).all()


def test_planted_shift_gives_superior():
    signal = {"real": 0.0, **dict.fromkeys(sp.SYNTHETIC_ARMS, 0.9)}
    result = table(invented_runs(signal))
    primary = result[result["family"] == "conditioned_stratified vs real"]
    assert len(primary) == cp.FAMILY_CELLS
    assert (primary["label"] == "superior").all()
    assert (primary["delta"] > 0).all()
    # Pairs of synthetic arms: two-sided p, no labels or one-sided p-values.
    pairs = result[result["arm_b"] != "real"]
    assert pairs["label"].isna().all() and pairs["p_superior"].isna().all()
    assert pairs["p_two_sided_adj"].notna().all()


def test_planted_deficit_gives_inferior():
    signal = {"real": 0.9, **dict.fromkeys(sp.SYNTHETIC_ARMS, 0.0)}
    result = table(invented_runs(signal))
    vs_real = result[result["arm_b"] == "real"]
    assert (vs_real["label"] == "inferior").all()


def test_adjusted_flags_agree_with_the_intervals_and_raw_p():
    # AUROC about 0.68 (real, stratified), 0.18 (unconditioned), 1 (random).
    signal = {"real": 0.15, "unconditioned": -0.3}
    signal.update(conditioned_random=0.9, conditioned_stratified=0.15)
    margin = 0.3  # wide, for 20 test patients
    result = table(invented_runs(signal, n_datasets=3, seed=3), margin=margin)
    labelled = result[result["arm_b"] == "real"]
    for h in cp.ONE_SIDED:
        assert (labelled[f"p_{h}_adj"] >= labelled[f"p_{h}"]).all()
    sup = labelled["superior"].astype(bool)
    ni = labelled["non_inferior"].astype(bool)
    inf = labelled["inferior"].astype(bool)
    assert (labelled.loc[sup, "ci_low"] > 0).all()
    assert (labelled.loc[ni, "ci_low"] > -margin).all()
    assert (labelled.loc[inf, "ci_high"] < 0).all()
    assert (~sup | ni).all()  # superior implies non-inferior
    assert sup.any() and (ni & ~sup).any() and inf.any()


def test_point_estimates_are_mean_full_test_set_metrics():
    signal = {"real": 0.3, **dict.fromkeys(sp.SYNTHETIC_ARMS, 0.6)}
    runs = invented_runs(signal, tasks=(2,), sizes=(5000,))
    result = table(runs, metric="auprc", n_replicates=50)
    row = result[result["family"] == "unconditioned vs real"].iloc[0]

    def mean(arm):
        return np.mean(
            [
                binary_metrics(r["predictions"]["label"], r["predictions"]["prob"])[
                    "auprc"
                ]
                for r in runs
                if r["arm"] == arm
            ]
        )

    assert row["mean_a"] == pytest.approx(mean("unconditioned"), abs=1e-12)
    assert row["mean_b"] == pytest.approx(mean("real"), abs=1e-12)


def test_equal_mass_bins_split_the_ranks_evenly():
    probs = np.array([0.9, 0.1, 0.5, 0.3, 0.7, 0.2, 0.8])
    bins = cp.equal_mass_bins(probs, 3)
    # Sorted 0.1 0.2 0.3 | 0.5 0.7 | 0.8 0.9: sizes 3, 2, 2.
    np.testing.assert_array_equal(bins, [2, 0, 1, 0, 1, 0, 2])
    ties = cp.equal_mass_bins(np.full(20, 0.5))  # ties split by position
    np.testing.assert_array_equal(ties, np.repeat(np.arange(10), 2))


def test_ece_hand_worked():
    # Bins of 2 after sorting: {0.1, 0.2} with labels {0, 1} and {0.7, 0.9} with
    # {1, 1}: 1/2 |0.15 - 0.5| + 1/2 |0.8 - 1|.
    probs = np.array([0.7, 0.2, 0.9, 0.1])
    labels = np.array([1, 1, 1, 0], dtype=bool)
    assert cp.expected_calibration_error(labels, probs, 2) == pytest.approx(0.275)
    # Ten bins of two rows, one positive each, at 0.5: calibrated in every bin.
    labels = np.arange(20) % 2 == 1
    assert cp.expected_calibration_error(labels, np.full(20, 0.5)) == 0
    # Opposite gaps in two bins add up; calibration-in-the-large cancels them.
    probs = np.array([0.0, 0.0, 1.0, 1.0])
    labels = np.array([1, 1, 0, 0], dtype=bool)
    assert cp.expected_calibration_error(labels, probs, 2) == 1


def rows_of(spec):
    """Rows (bin, patient, label) from {bin: [(patients, label), ...]}."""
    bins, patient, labels = [], [], []
    for b, groups in spec.items():
        for patients, label in groups:
            bins += [b] * len(patients)
            patient += list(patients)
            labels += [label] * len(patients)
    return np.array(bins), np.array(patient), np.array(labels, dtype=bool)


def assert_every_bin_enough(merged, labels, patient):
    for b in np.unique(merged):
        counts = cp._patients_with_and_without(merged == b, labels, patient)
        assert min(counts) >= cp.MIN_PATIENTS


def test_merge_bins_joins_bins_until_five_with_and_five_without():
    bins, patient, labels = rows_of(
        {
            0: [(range(0, 6), 0), (range(6, 8), 1)],  # 2 with: short
            1: [(range(10, 13), 1)],  # with bin 0: 5 with, 6 without
            2: [(range(20, 25), 1), (range(25, 30), 0)],  # enough alone
            3: [(range(40, 41), 0)],  # short, joins bin 2
        }
    )
    merged = cp.merge_bins(bins, labels, patient)
    np.testing.assert_array_equal(np.unique(merged[bins == 0]), [0])
    np.testing.assert_array_equal(np.unique(merged[bins == 1]), [0])
    np.testing.assert_array_equal(np.unique(merged[np.isin(bins, [2, 3])]), [1])
    assert_every_bin_enough(merged, labels, patient)


def test_merge_bins_absorbs_lower_bins_when_a_merge_turns_without_into_with():
    bins, patient, labels = rows_of(
        {
            0: [(range(0, 5), 1), (range(5, 10), 0)],
            1: [(range(10, 15), 1), (range(15, 20), 0)],
            # Patients 15-19 again, now positive: bins 1 and 2 hold none without.
            2: [(range(15, 20), 1)],
        }
    )
    merged = cp.merge_bins(bins, labels, patient)
    np.testing.assert_array_equal(merged, np.zeros(bins.size))
    assert_every_bin_enough(merged, labels, patient)


def test_merge_bins_withheld_when_every_absorption_falls_short():
    # Bins 0-2 hold 5 with and 5 without each; bin 3 makes every "without"
    # patient positive, so absorbing bins 2, 1 and 0 in turn never holds enough.
    bins, patient, labels = rows_of(
        {
            0: [(range(0, 5), 1), (range(5, 10), 0)],
            1: [(range(10, 15), 1), (range(15, 20), 0)],
            2: [(range(20, 25), 1), (range(25, 30), 0)],
            3: [([*range(5, 10), *range(15, 20), *range(25, 30)], 1)],
        }
    )
    for b in range(3):
        assert min(cp._patients_with_and_without(bins == b, labels, patient)) >= 5
    assert cp.merge_bins(bins, labels, patient) is None


def test_merge_bins_and_curve_withheld_below_five_patients():
    bins, patient, labels = rows_of({0: [(range(4), 1), (range(4, 20), 0)]})
    assert cp.merge_bins(bins, labels, patient) is None
    probs = np.random.default_rng(0).random((3, bins.size))
    assert cp.reliability_curve(labels, patient, probs) == []


def test_reliability_curve_pools_runs_with_the_weighted_run_spread():
    # Patients 0-9 negative, 10-19 positive. Run A ranks them perfectly; run B
    # puts 0-4 at 0.2, 10-14 at 0.3, 15-19 at 0.7 and 5-9 at 0.8. Two bins of 20
    # pooled predictions: A's negatives with B's lower 10; then the rest.
    labels = np.arange(20) >= 10
    patient = np.arange(20)
    run_a = np.where(labels, 0.9, 0.1)
    run_b = np.repeat([0.2, 0.8, 0.3, 0.7], 5)
    curve = cp.reliability_curve(labels, patient, np.stack([run_a, run_b]), n_bins=2)
    assert [c["bin"] for c in curve] == [0, 1]
    low, high = curve
    assert low["predictions"] == high["predictions"] == 20
    assert low["mean_probability"] == pytest.approx((1 + 1 + 1.5) / 20)
    assert high["mean_probability"] == pytest.approx((3.5 + 4 + 9) / 20)
    assert low["observed_rate"] == pytest.approx(0.25)  # A 0/10, B 5/10
    assert high["observed_rate"] == pytest.approx(0.75)  # A 10/10, B 5/10
    assert low["observed_rate_std"] == pytest.approx(0.25)
    assert high["observed_rate_std"] == pytest.approx(0.25)
    assert low["runs_in_bin"] == high["runs_in_bin"] == 2
    pooled_labels, pooled_patient = np.tile(labels, 2), np.tile(patient, 2)
    merged = cp.merge_bins(
        cp.equal_mass_bins(np.r_[run_a, run_b], 2), pooled_labels, pooled_patient
    )
    counts = [
        cp._patients_with_and_without(merged == b, pooled_labels, pooled_patient)
        for b in (0, 1)
    ]
    assert counts == [(5, 10), (10, 5)]  # with and without a positive snapshot
    assert not {"patients_with_positive", "patients_without_positive"} & set(low)


def test_reliability_curve_of_one_run_has_no_run_spread():
    labels = np.arange(20) % 2 == 1  # 5 with and 5 without in each half
    probs = np.linspace(0, 1, 20)
    curve = cp.reliability_curve(labels, np.arange(20), probs, n_bins=2)
    assert [c["runs_in_bin"] for c in curve] == [1, 1]
    assert [c["observed_rate"] for c in curve] == [0.5, 0.5]
    assert all(np.isnan(c["observed_rate_std"]) for c in curve)


def test_reliability_curve_run_spread_weights_runs_by_their_predictions():
    rows = invented_rows(1)
    labels = rows["label"].to_numpy().astype(bool)
    patient = np.unique(rows["patient_ref"], return_inverse=True)[1]
    rng = np.random.default_rng(1)
    probs = np.stack([noisy(labels, rng, s) for s in (0.1, 0.4, 0.4, 0.7)])
    curve = cp.reliability_curve(labels, patient, probs, n_bins=4)
    assert len(curve) >= 2
    pooled_labels = np.tile(labels, len(probs))
    run = np.repeat(np.arange(len(probs)), labels.size)
    merged = cp.merge_bins(
        cp.equal_mass_bins(probs.ravel(), 4), pooled_labels, np.tile(patient, 4)
    )
    for c in curve:
        rates, counts = [], []
        for r in range(len(probs)):
            members = (merged == c["bin"]) & (run == r)
            if members.any():
                rates.append(pooled_labels[members].mean())
                counts.append(members.sum())
        mean = np.average(rates, weights=counts)
        assert c["observed_rate"] == pytest.approx(mean)
        spread = np.sqrt(np.average((np.array(rates) - mean) ** 2, weights=counts))
        assert c["observed_rate_std"] == pytest.approx(spread)
        assert c["runs_in_bin"] == len(rates)
    assert_every_bin_enough(merged, pooled_labels, np.tile(patient, 4))


def test_calibration_table_gives_citl_its_run_spread_and_ece_over_runs():
    rows = invented_rows(2)
    labels = rows["label"].to_numpy().astype(bool)
    patient = np.unique(rows["patient_ref"], return_inverse=True)[1]
    prevalence = labels.mean()
    # Two runs biased by +0.1 and -0.1: they cancel in the group's CITL.
    biased = np.stack([np.full(labels.size, prevalence + d) for d in (0.1, -0.1)])
    noisy_runs = np.stack(
        [noisy(labels, np.random.default_rng(s), 0.4) for s in (1, 2, 3)]
    )
    data = {
        2: cp.TaskData(
            labels=labels,
            patient=patient,
            groups={("real", "real"): biased, ("unconditioned", 1000): noisy_runs},
        )
    }
    table = cp.calibration_table(data)
    assert list(table.columns) == cp.CALIBRATION_COLUMNS
    real, synthetic = table.iloc[0], table.iloc[1]
    assert real["citl_mean"] == pytest.approx(0, abs=1e-12)
    assert real["citl_mean_abs"] == pytest.approx(0.1)
    citl = [p.mean() - labels.mean() for p in noisy_runs]
    assert synthetic["citl_mean"] == pytest.approx(np.mean(citl))
    assert synthetic["citl_mean_abs"] == pytest.approx(np.mean(np.abs(citl)))
    ece = [cp.expected_calibration_error(labels, p) for p in noisy_runs]
    assert synthetic["ece_mean"] == pytest.approx(np.mean(ece))
    assert synthetic["ece_std"] == pytest.approx(np.std(ece))  # ddof=0
    assert synthetic["n_runs"] == 3


def write_runs(root, runs):
    for run in runs:
        run_dir = root / run["arm"] / f"task={run['task']}" / f"size={run['size']}"
        run_dir = run_dir / f"ds={run['dataset']}" / f"seed={run['seed']}"
        run_dir.mkdir(parents=True)
        run["predictions"].to_parquet(run_dir / "predictions.parquet", index=False)
        meta = {k: run[k] for k in ("arm", "task", "size", "dataset", "seed")}
        (run_dir / "run.json").write_text(json.dumps(meta))


def test_load_runs_reads_the_requested_columns(tmp_path):
    write_runs(tmp_path, invented_runs({"real": 0.3}, sizes=(), tasks=(1,)))
    default = sp.load_runs(tmp_path)
    assert list(default[0]["predictions"].columns) == ["label", "prob", "in_unified"]
    full = sp.load_runs(tmp_path, columns=cp.PREDICTION_COLUMNS)
    assert list(full[0]["predictions"].columns) == list(cp.PREDICTION_COLUMNS)


def test_main_writes_csvs_deterministically_without_patient_refs(tmp_path, capsys):
    signal = {"real": 0.3, **dict.fromkeys(sp.SYNTHETIC_ARMS, 0.5)}
    sizes = (1000, 2000, 100000)  # 2K: no reliability curve
    write_runs(tmp_path / "runs", invented_runs(signal, (1, 2), sizes))
    argv = ["--out-dir", str(tmp_path / "runs"), "--replicates", "300"]
    cp.main(argv)
    printed = capsys.readouterr().out
    cp.main(argv + ["--stats-dir", str(tmp_path / "again"), "--n-jobs", "2"])
    capsys.readouterr()

    for metric in cp.METRICS:
        csv = tmp_path / "stats" / f"contrasts_{metric}.csv"
        text = csv.read_text()
        assert text == (tmp_path / "again" / csv.name).read_text()
        result = pd.read_csv(csv, dtype={"size": str})
        assert list(result.columns) == cp.COLUMNS
        assert len(result) == 6 * 2 * 3  # families x tasks x sizes
        assert not any(str(ref) in text for ref in PATIENT_REFS)
        assert (result["seed"] == cp.DEFAULT_SEED).all()
        assert (result["primary"] == cp.DEFAULT_PRIMARY).all()
        # Groups: 2 tasks x (real + 3 arms x 3 sizes), their means those of the
        # contrasts.
        groups = pd.read_csv(
            tmp_path / "stats" / f"groups_{metric}.csv", dtype={"size": str}
        )
        assert list(groups.columns) == cp.GROUP_COLUMNS and len(groups) == 2 * 10
        assert (groups["ci_low"] <= groups["ci_high"]).all()
        mean = {(g.task, g.arm, g.size): g.mean for g in groups.itertuples()}
        for r in result.itertuples():
            size_b = "real" if r.arm_b == "real" else r.size
            assert r.mean_a == mean[r.task, r.arm_a, r.size]
            assert r.mean_b == mean[r.task, r.arm_b, size_b]
        # 6 of 40 cells per family; Holm still multiplies the smallest p by 40.
        for _, family in result.groupby("family"):
            for h in (*cp.ONE_SIDED, "two_sided"):
                raw = family[f"p_{h}"].dropna()
                if len(raw):
                    smallest = family[f"p_{h}_adj"].min()
                    assert smallest == pytest.approx(min(1, 40 * raw.min()))
    assert "### conditioned_stratified vs real: AUROC (primary)" in printed
    assert "Family incomplete: 6/40 cells" in printed
    assert "9/10" not in printed and "1/2 for 2 seeds" in printed
    assert "**Warning:** with 300 replicates" in printed  # below 1,600
    assert not any(str(ref) in printed for ref in PATIENT_REFS)

    # Calibration: one row per group; curves for real and the 1K and 100K groups.
    calibration = pd.read_csv(tmp_path / "stats" / "calibration_groups.csv")
    assert list(calibration.columns) == cp.CALIBRATION_COLUMNS
    assert len(calibration) == 2 * 10
    citl = pd.read_csv(tmp_path / "stats" / "groups_citl.csv")
    np.testing.assert_array_equal(calibration["citl_mean"], citl["mean"])
    curves = pd.read_csv(
        tmp_path / "stats" / "reliability_curves.csv", dtype={"size": str}
    )
    assert list(curves.columns) == cp.CURVE_COLUMNS
    assert curves.groupby(["task", "arm", "size"]).ngroups == 2 * 7
    assert set(curves["size"]) == {"real", "1000", "100000"}
    for name in ("calibration_groups.csv", "reliability_curves.csv"):
        text = (tmp_path / "stats" / name).read_text()
        assert text == (tmp_path / "again" / name).read_text()
        assert not any(str(ref) in text for ref in PATIENT_REFS)
    assert "## Calibration-in-the-large" in printed
    assert "in the bias of the group mean" in printed
    assert "Reliability curves withheld" not in printed

    provenance = json.loads((tmp_path / "stats" / "provenance.json").read_text())
    assert provenance["out_dir"] == str((tmp_path / "runs").resolve())
    assert provenance["replicates"] == 300 and provenance["seed"] == cp.DEFAULT_SEED
    assert provenance["metrics"] == list(cp.METRICS) and provenance["n_jobs"] == 1
    assert provenance["families"] == [
        f"{a}:{b}" for a, b in cp.families(cp.DEFAULT_PRIMARY)
    ]
    assert provenance["family_sizes"] is None
    assert provenance["runs"] == 2 * 20
    assert set(provenance["code_sha1"]) == set(cp.HASHED_FILES)
    assert {"git_commit", "git_dirty", "seconds"} <= set(provenance)


def test_adding_citl_leaves_the_other_metrics_csvs_byte_identical(tmp_path, capsys):
    signal = {"real": 0.3, **dict.fromkeys(sp.SYNTHETIC_ARMS, 0.5)}
    write_runs(tmp_path / "runs", invented_runs(signal, (1, 3), (1000, 10000)))
    argv = ["--out-dir", str(tmp_path / "runs"), "--replicates", "200"]
    cp.main(argv + ["--stats-dir", str(tmp_path / "four"), "--metric", *sp.METRICS])
    cp.main(argv + ["--stats-dir", str(tmp_path / "five")])
    capsys.readouterr()
    assert not (tmp_path / "four" / "contrasts_citl.csv").exists()
    for metric in sp.METRICS:
        for kind in ("contrasts", "groups"):
            name = f"{kind}_{metric}.csv"
            four = (tmp_path / "four" / name).read_bytes()
            assert four == (tmp_path / "five" / name).read_bytes()


PAPER_SIGNAL = {"real": 0.3, **dict.fromkeys(sp.SYNTHETIC_ARMS, 0.5)}


def test_further_arms_leave_the_paper_arms_stream_keys_unchanged():
    for index, arm in enumerate(sp.ARMS):  # the keys the paper's stats used
        assert cp._stream(7, 3, (arm, 10000)) == [7, 3, 1 + index, 10000]
    assert cp._stream(7, 3, ("real", "real")) == [7, 3, 1, 0]
    keys = [cp._stream(7, 3)] + [
        cp._stream(7, 3, (arm, size))
        for arm in sp.ALL_ARMS
        for size in ("real", *sp.SIZES)
    ]
    assert len({tuple(k) for k in keys}) == len(keys)


def test_the_arm_tuples_match_the_runners():
    assert sp.FURTHER_ARMS == rp.FURTHER_ARMS
    assert cp.REAL_SIZED_ARMS == rp.REAL_SIZED_ARMS


def test_further_runs_leave_the_paper_contrasts_and_groups_unchanged():
    tasks, sizes = (1, 2), (1000, 10000)
    paper = invented_runs(PAPER_SIGNAL, tasks, sizes)
    extra = invented_runs({"bootstrap": 0.4, "oversample": 0.6}, tasks, sizes, seed=5)
    alone = table(paper, n_replicates=300)
    pd.testing.assert_frame_equal(alone, table(extra + paper, n_replicates=300))
    groups = []
    for runs in (paper, extra + paper):
        data = cp.task_data(runs)
        boot = cp.bootstrap_tasks(data, ["auroc"], 300, seed=1)
        frame = cp.group_table(boot, data, "auroc", 1)
        groups.append(frame[frame["arm"].isin(sp.ARMS)].reset_index(drop=True))
    pd.testing.assert_frame_equal(*groups)


def test_families_choose_the_contrasts_and_their_order():
    signal = {**PAPER_SIGNAL, "bootstrap": 0.4, "jitter": 0.4}
    runs = invented_runs(signal, tasks=(1, 2), sizes=(1000, 10000))
    pairs = [("jitter", "bootstrap"), ("conditioned_random", "bootstrap")]
    pairs.append(("bootstrap", "real"))
    result = table(runs, n_replicates=200, pairs=pairs, sizes=(1000, 10000))
    families = list(dict.fromkeys(result["family"]))
    assert families == [cp.family_name(a, b) for a, b in pairs]
    assert result.groupby("family").size().eq(2 * 2).all()  # tasks x sizes
    labelled = result["arm_b"] == "real"
    assert result.loc[labelled, "label"].notna().all()
    assert result.loc[~labelled, "label"].isna().all()


def test_a_real_sized_arm_has_one_cell_per_task_whatever_the_sizes():
    signal = {"real": 0.0, "oversample": 0.9, "bootstrap": 0.5}
    runs = invented_runs(signal, sizes=(1000, 10000))
    pairs = [("oversample", "real"), ("bootstrap", "real")]
    result = table(runs, pairs=pairs, sizes=(1000, 10000))
    oversample = result[result["arm_a"] == "oversample"]
    assert oversample["task"].tolist() == list(sp.TASKS)
    assert (oversample["size"] == "real").all() and (oversample["n_runs_a"] == 2).all()
    assert (oversample["label"] == "superior").all()
    for family, n_cells in (("oversample vs real", 5), ("bootstrap vs real", 10)):
        cells = result[result["family"] == family]
        assert len(cells) == n_cells
        for h in cp.ONE_SIDED:
            expected = cp.holm(cells[f"p_{h}"].to_numpy(), n_cells)[0]
            np.testing.assert_array_equal(cells[f"p_{h}_adj"], expected)


def test_a_design_call_holms_over_its_own_cells_with_the_same_contrasts(
    tmp_path, capsys
):
    write_runs(tmp_path / "runs", invented_runs(PAPER_SIGNAL, sizes=(1000, 10000)))
    argv = ["--out-dir", str(tmp_path / "runs"), "--replicates", "300"]
    argv += ["--metric", "auroc", "auprc"]
    cp.main(argv)
    capsys.readouterr()
    family = "conditioned_random:real"
    design = ["--stats-dir", str(tmp_path / "design"), "--families", family]
    cp.main(argv + design + ["--family-sizes", "10000"])
    printed = capsys.readouterr().out
    assert "Holm-adjusted over 5 cells" in printed and "over 40" not in printed
    assert "Warning" not in printed
    assert "Family incomplete" not in printed and "| 1K |" not in printed

    for metric in ("auroc", "auprc"):
        name = f"contrasts_{metric}.csv"
        everything = pd.read_csv(tmp_path / "stats" / name, dtype={"size": str})
        rows = pd.read_csv(tmp_path / "design" / name, dtype={"size": str})
        assert set(rows["family"]) == {"conditioned_random vs real"}
        default = everything[everything["family"] == "conditioned_random vs real"]
        paper = default[default["size"] == "10000"].reset_index(drop=True)
        assert len(rows) == len(paper) == 5 and len(default) == 10
        adjusted = [c for c in cp.COLUMNS if "_adj" in c] + [*cp.ONE_SIDED, "label"]
        adjusted.append("borderline")
        same = [c for c in cp.COLUMNS if c not in adjusted]
        pd.testing.assert_frame_equal(rows[same], paper[same])
        for h in (*cp.ONE_SIDED, "two_sided"):
            raw = rows[f"p_{h}"].to_numpy()
            if np.isfinite(raw).all():
                expected = cp.holm(raw, 5)[0]
                np.testing.assert_allclose(rows[f"p_{h}_adj"], expected, rtol=1e-12)
    provenance = json.loads((tmp_path / "design" / "provenance.json").read_text())
    assert provenance["families"] == [family]
    assert provenance["family_sizes"] == [10000]


def test_a_designed_cell_without_runs_is_an_error(tmp_path, capsys):
    runs = invented_runs({"real": 0.3, "bootstrap": 0.5}, sizes=(1000, 10000))
    gone = ("bootstrap", 3, 10000)
    write_runs(
        tmp_path / "runs",
        [r for r in runs if (r["arm"], r["task"], r["size"]) != gone],
    )
    argv = ["--out-dir", str(tmp_path / "runs"), "--replicates", "50"]
    argv += ["--metric", "auroc", "--families", "bootstrap:real"]
    with pytest.raises(ValueError, match=r"bootstrap vs real C3 10K \(no runs of "):
        cp.main(argv + ["--family-sizes", "1000", "10000"])
    assert not (tmp_path / "stats").exists()  # refused before the bootstrap
    cp.main(argv)  # default sizes: the missing cell counts as never rejected
    assert "Family incomplete: 9/40 cells" in capsys.readouterr().out


def test_the_replicate_warning_counts_the_cells_of_the_call(tmp_path, capsys):
    write_runs(tmp_path / "runs", invented_runs(PAPER_SIGNAL, sizes=(1000, 100000)))
    argv = ["--out-dir", str(tmp_path / "runs"), "--replicates", "100"]
    argv += ["--metric", "auroc"]
    cp.main(argv)
    printed = capsys.readouterr().out
    assert (
        "p over 40 cells is 40/101" in printed and "at least 1600 replicates" in printed
    )
    cp.main(argv + ["--family-sizes", "1000", "100000"])
    printed = capsys.readouterr().out
    assert (
        "p over 10 cells is 10/101" in printed and "at least 400 replicates" in printed
    )
    cp.main(argv + ["--families", "unconditioned:real"])
    printed = capsys.readouterr().out
    assert "p over 40 cells" in printed


def test_parse_args_defaults_are_the_papers():
    # The statistics go to <out-dir>/../stats, so to $CT_PFLOW_RESULTS/stats.
    assert vars(cp.parse_args([])) == {
        "out_dir": str(paths.RESULTS_DIR / "runs"),
        "stats_dir": None,
        "replicates": 200_000,
        "seed": 20261124,
        "metric": list(cp.METRICS),
        "margin": 0.05,
        "primary": "conditioned_stratified",
        "families": cp.families("conditioned_stratified"),
        "family_sizes": None,
        "n_jobs": 1,
    }


def test_parse_args_reads_families_and_family_sizes():
    argv = ["--families", "jitter:bootstrap", "oversample:real"]
    args = cp.parse_args(argv + ["--family-sizes", "100000", "1000", "1000"])
    assert args.families == [("jitter", "bootstrap"), ("oversample", "real")]
    assert args.family_sizes == [1000, 100000]


@pytest.mark.parametrize(
    "argv",
    [
        ["--families", "bootstrap"],
        ["--families", "real:real"],
        ["--families", "boot:real"],
        ["--families", "oversample:bootstrap"],  # real-sized A, sized B
        ["--families", "jitter:real", "jitter:real"],
    ],
)
def test_parse_args_rejects_bad_families_and_sizes(argv, capsys):
    with pytest.raises(SystemExit):
        cp.parse_args(argv)
    assert "error" in capsys.readouterr().err
