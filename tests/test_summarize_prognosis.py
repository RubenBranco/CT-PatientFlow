"""Tests for evaluation_notebooks/summarize_prognosis.py on invented runs only."""

import importlib.util
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ct_patientflow import paths
from ct_patientflow.metrics import binary_metrics

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "evaluation_notebooks"
    / "summarize_prognosis.py"
)
_spec = importlib.util.spec_from_file_location("summarize_prognosis", SCRIPT)
sp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sp)

# Hand-checkable runs. A: AUROC 3/4, bal. acc. at 0.5 = 1/2, AUPRC 5/6,
# Brier 0.185. B: AUROC 1, bal. acc. 1, AUPRC 1, Brier 0.065.
LABELS = [0, 0, 1, 1]
PROBS_A = [0.1, 0.6, 0.4, 0.9]
PROBS_B = [0.2, 0.3, 0.7, 0.8]


def write_run(
    root,
    arm,
    task,
    size,
    dataset,
    seed,
    labels,
    probs,
    in_unified=None,
    complete=True,
    **meta,
):
    run_dir = root / arm / f"task={task}" / f"size={size}" / f"ds={dataset}"
    run_dir = run_dir / f"seed={seed}"
    run_dir.mkdir(parents=True)
    n = len(labels)
    pd.DataFrame(
        {
            "patient_ref": np.arange(n, dtype=np.int64),
            "prefix_len": np.ones(n, dtype=np.int64),
            "label": np.asarray(labels, dtype=np.int8),
            "prob": np.asarray(probs, dtype=np.float64),
            "in_unified": np.asarray(
                [True] * n if in_unified is None else in_unified, dtype=bool
            ),
        }
    ).to_parquet(run_dir / "predictions.parquet", index=False)
    if complete:
        info = {
            "arm": arm,
            "task": task,
            "size": size,
            "dataset": dataset,
            "seed": seed,
            "train_n": 100,
            "train_pos": 10,
            "train_prevalence": 0.1,
            "n_train_all_missing_item": None if arm == "real" else 0,
            "finished_at": "2026-11-09T18:10:00",
        }
        info.update(meta)
        (run_dir / "run.json").write_text(json.dumps(info))
    return run_dir


def test_views_filter_per_arm(tmp_path):
    labels = [0, 0, 1, 1, 1]
    probs = [0.1, 0.6, 0.4, 0.9, 0.2]
    in_unified = [True, True, True, True, False]
    cells = (("real", "real"), ("unconditioned", 1000), ("oversample", "real"))
    for arm, size in cells:
        write_run(tmp_path, arm, 1, size, 0, 42, labels, probs, in_unified)
    runs = sp.load_runs(tmp_path)

    original = sp.run_metrics(runs, "original").set_index("arm")
    unified = sp.run_metrics(runs, "unified").set_index("arm")
    assert original.loc["real", "n"] == 4  # real original = in_unified rows
    assert original.loc["unconditioned", "n"] == 5  # synthetic original = all
    assert original.loc["oversample", "n"] == 5  # a further arm: as synthetic
    assert unified.loc["real", "n"] == 4
    assert unified.loc["unconditioned", "n"] == 4
    assert unified.loc["oversample", "n"] == 4
    expected = binary_metrics(LABELS, PROBS_A)["auroc"]
    assert original.loc["real", "auroc"] == pytest.approx(expected)
    assert unified.loc["unconditioned", "auroc"] == pytest.approx(expected)


def test_incomplete_runs_are_ignored(tmp_path):
    write_run(tmp_path, "unconditioned", 1, 1000, 0, 42, LABELS, PROBS_A)
    write_run(
        tmp_path, "unconditioned", 1, 1000, 1, 42, LABELS, PROBS_B, complete=False
    )
    runs = sp.load_runs(tmp_path)
    assert [r["dataset"] for r in runs] == [0]
    assert "1/20" in sp.format_progress(runs, tmp_path)


def test_progress_lists_code_versions(tmp_path):
    code = {"evaluation_notebooks/run_prognosis.py": "a" * 40}
    for dataset in (0, 1):
        write_run(
            tmp_path,
            "unconditioned",
            1,
            1000,
            dataset,
            42,
            LABELS,
            PROBS_A,
            code_sha1=code,
        )
    write_run(tmp_path, "unconditioned", 1, 1000, 2, 42, LABELS, PROBS_B)
    short = sp._code_version(code)
    progress = sp.format_progress(sp.load_runs(tmp_path), tmp_path)
    assert f"{short} (2 runs), none (1 runs)" in progress


def test_seeds_filter(tmp_path, capsys):
    for seed in (42, 1, 2):
        write_run(tmp_path, "real", 1, "real", 0, seed, LABELS, PROBS_A)
    assert sorted(r["seed"] for r in sp.load_runs(tmp_path, seeds=[1, 42])) == [1, 42]
    sp.main(["--out-dir", str(tmp_path), "--seeds", "42", "1"])
    assert "(seeds 1, 42)" in capsys.readouterr().out
    summary = pd.read_csv(tmp_path / "summary_original_thr0.5_seeds1-42.csv")
    assert summary["n_runs"].tolist() == [2]
    assert not (tmp_path / "summary_original_thr0.5.csv").exists()


def test_aggregation_matches_hand_computation(tmp_path):
    arm = "conditioned_random"
    write_run(
        tmp_path,
        arm,
        2,
        1000,
        0,
        42,
        LABELS,
        PROBS_A,
        train_n=100,
        train_prevalence=0.1,
        n_train_all_missing_item=3,
    )
    write_run(
        tmp_path,
        arm,
        2,
        1000,
        1,
        42,
        LABELS,
        PROBS_B,
        train_n=300,
        train_prevalence=0.2,
        n_train_all_missing_item=5,
    )
    write_run(tmp_path, "real", 2, "real", 0, 42, LABELS, PROBS_B)
    summary = sp.aggregate(sp.run_metrics(sp.load_runs(tmp_path), "original", 0.5))

    assert list(summary["arm"]) == ["real", arm]  # real first
    row = summary.iloc[1]
    assert row["n_runs"] == 2
    assert row["auroc_mean"] == pytest.approx(0.875)
    assert row["auroc_std"] == pytest.approx(0.125)
    assert row["balanced_accuracy_mean"] == pytest.approx(0.75)
    assert row["balanced_accuracy_std"] == pytest.approx(0.25)
    assert row["auprc_mean"] == pytest.approx((5 / 6 + 1) / 2)
    assert row["auprc_std"] == pytest.approx((1 - 5 / 6) / 2)
    assert row["brier_mean"] == pytest.approx(0.125)
    assert row["brier_std"] == pytest.approx(0.06)
    assert row["train_prevalence_mean"] == pytest.approx(0.15)
    assert row["train_prevalence_std"] == pytest.approx(0.05)  # ddof=0
    assert row["train_prevalence_min"] == pytest.approx(0.1)
    assert row["train_prevalence_max"] == pytest.approx(0.2)
    assert row["n_train_all_missing_item_sum"] == 8
    assert row["all_missing_share"] == pytest.approx(8 / 400)
    assert row["all_missing_share_max"] == pytest.approx(3 / 100)  # per-run max
    real = summary.iloc[0]
    assert real["auroc_std"] == 0.0
    assert np.isnan(real["all_missing_share"])

    tables = sp.format_tables(summary, "original", 0.5)
    assert "### C2" in tables and "| n_runs |" in tables
    assert "| 2 | 0.875 ± 0.125 |" in tables and "| 2.00% (3.00%) |" in tables


def test_threshold_changes_balanced_accuracy_not_auroc(tmp_path):
    write_run(tmp_path, "unconditioned", 1, 1000, 0, 42, LABELS, PROBS_A)
    runs = sp.load_runs(tmp_path)
    at_05 = sp.run_metrics(runs, "original", 0.5).iloc[0]
    at_035 = sp.run_metrics(runs, "original", 0.35).iloc[0]
    assert at_05["balanced_accuracy"] == pytest.approx(0.5)
    assert at_035["balanced_accuracy"] == pytest.approx(0.75)
    assert at_05["auroc"] == at_035["auroc"] == pytest.approx(0.75)


def make_check_fixture(tmp_path):
    """Seed-42 runs: real (match), conditioned_random ds 3 (match) and ds 4
    (mismatch). Plus a seed-1 run."""
    out_dir, stored_dir = tmp_path / "runs", tmp_path / "stored"
    stored_dir.mkdir()
    probs_c = [0.1, 0.6, 0.7, 0.8, 0.3, 0.2]  # bal. acc. 2/3, not float32-exact
    labels_c = [0, 0, 1, 1, 1, 0]
    write_run(out_dir, "conditioned_random", 2, 5000, 3, 42, labels_c, probs_c)
    write_run(out_dir, "conditioned_random", 2, 5000, 4, 42, LABELS, PROBS_A)
    write_run(out_dir, "conditioned_random", 2, 5000, 5, 1, LABELS, PROBS_A)
    write_run(
        out_dir,
        "real",
        1,
        "real",
        0,
        42,
        LABELS + [1],
        PROBS_B + [0.1],
        in_unified=[True] * 4 + [False],
    )

    stored = np.zeros((5, 8, 20), dtype=np.float32)
    stored[1, 2, 3] = 2 / 3  # match (float32 rounding is within tolerance)
    stored[1, 2, 4] = 0.51  # mismatch: new value is 0.5
    stored[1, 2, 5] = 0.99  # seed 1: must not be compared
    with open(stored_dir / sp.STORED_FILES["conditioned_random"], "wb") as f:
        pickle.dump(stored, f)
    with open(stored_dir / sp.STORED_FILES["real"], "wb") as f:
        pickle.dump({t: [1.0] * 5 for t in range(1, 6)}, f)  # real original: 1.0
    return out_dir, stored_dir


def test_check_against_detects_match_and_mismatch(tmp_path):
    out_dir, stored_dir = make_check_fixture(tmp_path)
    check = sp.check_against(sp.load_runs(out_dir), stored_dir)
    # seed 1 is not compared; sorted rows
    assert check[["arm", "dataset"]].values.tolist() == [
        ["real", 0],
        ["conditioned_random", 3],
        ["conditioned_random", 4],
    ]
    cells = check.set_index(["arm", "dataset"])
    assert bool(cells.loc[("real", 0), "match"])
    assert bool(cells.loc[("conditioned_random", 3), "match"])
    mismatch = cells.loc[("conditioned_random", 4)]
    assert not bool(mismatch["match"])
    assert mismatch["new"] == pytest.approx(0.5)
    assert mismatch["stored"] == pytest.approx(0.51)
    assert mismatch["abs_delta"] == pytest.approx(0.01, abs=1e-6)

    report = sp.format_check(check, stored_dir)
    assert "Cells compared: 3" in report and "exact matches" in report
    assert "| conditioned_random | C2 | 5K | 4 | 0.500000 | 0.510000 |" in report


def test_check_against_through_main_writes_csv(tmp_path):
    out_dir, stored_dir = make_check_fixture(tmp_path)
    sp.main(["--out-dir", str(out_dir), "--check-against", str(stored_dir)])
    check = pd.read_csv(out_dir / "check_against.csv")
    assert check[["arm", "task", "size", "dataset", "match"]].values.tolist() == [
        ["real", 1, "real", 0, True],
        ["conditioned_random", 2, "5000", 3, True],
        ["conditioned_random", 2, "5000", 4, False],
    ]


def test_default_out_dir_is_the_papers_runs():
    assert Path(sp.parse_args([]).out_dir) == paths.RESULTS_DIR / "runs"


def test_cli_empty_and_end_to_end(tmp_path, capsys):
    sp.main(["--out-dir", str(tmp_path / "missing")])
    assert "No completed runs" in capsys.readouterr().out

    out_dir = tmp_path / "runs"
    write_run(out_dir, "unconditioned", 3, 1000, 0, 42, LABELS, PROBS_A)
    write_run(out_dir, "real", 3, "real", 0, 42, LABELS, PROBS_B)
    args = ["--out-dir", str(out_dir), "--view", "unified", "--threshold", "0.35"]
    sp.main(args)
    printed = capsys.readouterr().out
    assert "### Progress: 2 completed runs" in printed and "### C3" in printed
    summary = pd.read_csv(out_dir / "summary_unified_thr0.35.csv")
    assert len(summary) == 2
    assert sorted(p.name for p in out_dir.glob("*.csv")) == [
        "summary_unified_thr0.35.csv"
    ]


def test_progress_and_summary_with_further_arms(tmp_path):
    write_run(tmp_path, "unconditioned", 1, 1000, 0, 42, LABELS, PROBS_A)
    for seed in (42, 1):
        write_run(tmp_path, "real", 1, "real", 0, seed, LABELS, PROBS_A)
    for seed in (42, 1, 2):
        write_run(tmp_path, "oversample", 2, "real", 0, seed, LABELS, PROBS_A)
    for dataset in (0, 3):
        write_run(tmp_path, "bootstrap", 1, 10000, dataset, 42, LABELS, PROBS_A)
    write_run(tmp_path, "real_plus_unconditioned", 4, 1000, 1, 42, LABELS, PROBS_A)
    runs = sp.load_runs(tmp_path)
    progress = sp.format_progress(runs, tmp_path).splitlines()
    assert progress[4:9] == [
        "| real | real | 2 | 0 | 0 | 0 | 0 | 2 (seeds 1, 42) |",
        "| unconditioned | 1K | 1/20 | 0/20 | 0/20 | 0/20 | 0/20 | 1/100 |",
        "| real_plus_unconditioned | 1K | 0 | 0 | 0 | 1 | 0 | 1 (datasets 1) |",
        "| bootstrap | 10K | 2 | 0 | 0 | 0 | 0 | 2 (datasets 0, 3) |",
        "| oversample | real | 0 | 3 | 0 | 0 | 0 | 3 (seeds 1, 2, 42) |",
    ]
    assert "Synthetic grid: 1/2400 runs." in progress  # the paper's grid only

    summary = sp.aggregate(sp.run_metrics(runs))
    assert summary[["task", "arm"]].values.tolist() == [
        [1, "real"],
        [1, "unconditioned"],
        [1, "bootstrap"],
        [2, "oversample"],
        [4, "real_plus_unconditioned"],
    ]


def test_check_reads_the_paper_arms_only(tmp_path):
    out_dir, stored_dir = make_check_fixture(tmp_path)
    for seed in (42, 1):
        write_run(out_dir, "oversample", 1, "real", 0, seed, LABELS, PROBS_A)
    write_run(out_dir, "bootstrap", 2, 5000, 4, 42, LABELS, PROBS_A)
    runs = sp.load_runs(out_dir)
    check = sp.check_against(runs, stored_dir)
    assert check[["arm", "dataset"]].values.tolist() == [
        ["real", 0],
        ["conditioned_random", 3],
        ["conditioned_random", 4],
    ]
