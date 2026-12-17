"""Tests for evaluation_notebooks/paper_values.py: invented aggregate tables, and the
stored results when the results root ($CT_PFLOW_RESULTS) holds them."""

import importlib.util
import json
from itertools import product
from pathlib import Path

import pandas as pd
import pytest

from ct_patientflow import paths

SCRIPTS = Path(__file__).resolve().parents[1] / "evaluation_notebooks"


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pv = load_script("paper_values")
TASKS = (1, 2, 3, 4, 5)
SIZES = (1000, 2000, 5000, 10000, 25000, 50000, 75000, 100000)


def write(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def append(path: Path, rows) -> None:
    """`rows` after the rows already in the CSV at `path`, if any (read as text)."""
    old = []
    if path.exists():
        old = pd.read_csv(path, dtype=str, keep_default_na=False).to_dict("records")
    write(path, [*old, *rows])


# --- Formatting -------------------------------------------------------------------
def test_formatting_rounds_to_the_printed_decimals():
    assert pv.fixed(0.4974606) == "0.497"
    assert pv.fixed("0.009") == "0.009"
    assert pv.fixed(7.5379, 3) == "7.538"
    assert pv.percent(0.87949) == "87.9"
    assert pv.percent(0.07501) == "7.5"
    # A tie rounds half up from the decimal value, not from its binary neighbour.
    assert pv.percent(0.9455) == "94.6"
    assert pv.fixed(0.0005) == "0.001"
    assert pv.signed(0.115) == "+0.115"
    assert pv.signed(-0.0349) == "-0.035"
    assert pv.size_label(100000) == "100K"


@pytest.mark.parametrize("text", ["< 0.005", "> 0.991", "withheld"])
def test_shown_keeps_a_bound_or_a_withheld_value_as_stored(text):
    assert pv.shown(text) == text
    assert pv.shown("0.0094") == "0.009"


def test_one_needs_exactly_one_row():
    frame = pd.DataFrame({"arm": ["a", "a", "b"], "size": ["1", "2", "1"]})
    assert pv.one(frame, arm="a", size=2)["size"] == "2"
    with pytest.raises(ValueError):
        pv.one(frame, arm="a")
    with pytest.raises(ValueError):
        pv.one(frame, arm="c")


# --- Table 1 ----------------------------------------------------------------------
def adherence_tables(folder: Path, runs, gamma=None):
    """Grid tables of `runs` {run: on-time share}: every event's on-time share is the
    run's, occurrence 0.99, all on time half the on-time share."""
    timing, prompts = [], []
    for run, share in runs.items():
        common = {"prompt_set": "grid", "run": run}
        timing.append(
            {**common, "by": "all", "event": "", "on_time_requested": share}
            | {"occurrence": 0.99}
        )
        timing += [
            {**common, "by": "event", "event": e, "on_time_requested": share}
            | {"occurrence": 0.99}
            for e in pv.EVENTS
        ]
        prompts.append({**common, "by": "all", "all_on_time": share / 2})
    # A row of another prompt set, which the table must not read.
    timing.append({"prompt_set": "test", "run": "pooled", "by": "all", "event": ""})
    write(folder / "timing.csv", timing)
    write(folder / "prompts.csv", prompts)
    if gamma is not None:
        config = {"runs": [{"gamma": gamma} for run in runs if run != pv.POOLED]}
        (folder / "config.json").write_text(json.dumps(config))


def invented_adherence(root: Path) -> None:
    for name, (folder, run) in pv.ADHERENCE_ROWS.items():
        if run == pv.POOLED:
            seeds = {"s42": 0.909, "s1": 0.854, "s2": 0.875, pv.POOLED: 0.879}
            adherence_tables(root / folder, seeds, gamma=float(name))
        else:
            adherence_tables(root / folder, {run: 0.475})


def test_table1_reads_the_pooled_rows_with_the_models_range(tmp_path):
    invented_adherence(tmp_path)
    table = pv.table1(tmp_path).set_index("row")
    assert list(table.index) == ["1", "2", "3", "4", "6", "TimeDiff", "Health Gym"]
    four = table.loc["4"]
    assert (four["on_time"], four["on_time_low"], four["on_time_high"]) == (
        "87.9",
        "85.4",
        "90.9",
    )
    assert four["all_on_time"] == "44.0" and four["occurred"] == "99.0"
    assert list(four[list(pv.EVENTS)]) == ["87.9"] * 5
    timediff = table.loc["TimeDiff"]
    assert (timediff["on_time"], timediff["on_time_low"]) == ("47.5", "")


def test_table1_refuses_tables_of_another_gamma_or_missing_models(tmp_path):
    invented_adherence(tmp_path)
    folder = tmp_path / pv.ADHERENCE_ROWS["2"][0]
    adherence_tables(folder, {"s42": 0.8, "s1": 0.8, "s2": 0.8, "pooled": 0.8}, 3.0)
    with pytest.raises(ValueError, match="gamma"):
        pv.table1(tmp_path)
    adherence_tables(folder, {"s42": 0.8, "s1": 0.8, "pooled": 0.8}, 2.0)
    with pytest.raises(ValueError, match="model runs"):
        pv.table1(tmp_path)


# --- Tables 3 and 4 ---------------------------------------------------------------
def invented_fidelity_privacy(root: Path, value: float = 0.1234) -> None:
    """Every input of tables 3 and 4: each arm's measures equal `value`, the
    held-out patients' 0.5; TimeDiff's 1K near-exact matches are a bound."""
    for folder, arm in pv.ARMS.values():
        base = root / folder
        fidelity = [
            {"comparison": arm, "size": pv.FIDELITY_SIZE, "sample": s, "metric": m}
            | {"mean": value, "display": ""}
            for _, s, source, m in pv.FIDELITY_ROWS
            if source == "fidelity"
        ]
        rare = [
            {"comparison": arm, "size": size, "sample": "all"}
            | {"metric": pv.RARE_TIMED, "mean": value, "display": ""}
            for size in pv.PRIVACY_SIZES
        ]
        if folder == "":
            rare[2] = rare[2] | {"mean": "", "display": "> 0.991"}
        if arm == "conditioned_stratified":  # the first of the folder's three arms
            fidelity += [
                {"comparison": pv.REAL, "size": "", "sample": s, "metric": m}
                | {"mean": 0.5, "display": "0.5"}
                for _, s, source, m in pv.FIDELITY_ROWS
                if source == "fidelity" and s == pv.REAL_SAMPLE
            ]
            fidelity.append(
                {"comparison": pv.REAL, "size": "", "sample": 150}
                | {"metric": pv.RARE_TIMED, "mean": 0.03, "display": "0.03"}
            )
        if pv.REPRODUCTION_DIR[folder] == "fidelity":
            fidelity += rare
        else:
            write(base / pv.REPRODUCTION_DIR[folder] / "fidelity_summary.csv", rare)
        # The paper's three arms share one folder.
        append(base / "fidelity" / "fidelity_summary.csv", fidelity)
        sized = [{"arm": arm, "size": size} for size in pv.PRIVACY_SIZES]
        tables = {
            "p2_attack.csv": [
                r | {"component": "total", "auroc": value} for r in sized
            ],
            "p2_dcr.csv": [
                r | {"component": "total", "closer_to_train": value} for r in sized
            ],
            "p2_matches.csv": [r | {"near_exact_rate": value} for r in sized],
            "p3_summary.csv": [r | {"median_leakage": value} for r in sized],
            "f6_prdc.csv": [
                {"arm": arm, "size": pv.FIDELITY_SIZE, "sample": 1370}
                | {"distance": "full", "recall": value, "coverage": value}
            ],
        }
        if folder == "timediff":
            tables["p2_matches.csv"][0]["near_exact_rate"] = "< 0.005"
        for name, rows in tables.items():
            append(base / "privacy" / name, rows)
        detection = [
            {"arm": arm, "matched_auroc_mean": value, "full_auroc_mean": value}
        ]
        if arm == "conditioned_stratified":
            detection.append({"arm": "real", "matched_auroc_mean": 0.5})
        append(base / "detection" / "detection_summary.csv", detection)


def test_table3_has_every_arm_and_the_held_out_patients_at_150_only(tmp_path):
    invented_fidelity_privacy(tmp_path)
    table = pv.table3(tmp_path)
    assert len(table) == len(pv.FIDELITY_ROWS)
    assert (table[list(pv.ARMS)] == "0.123").all().all()
    at_150 = table["sample"] == pv.REAL_SAMPLE
    assert (table.loc[at_150, pv.REAL] == "0.500").all()
    assert (table.loc[~at_150, pv.REAL] == pv.NOT_COMPUTED).all()


def test_table4_keeps_bounds_and_adds_the_reference_row(tmp_path):
    invented_fidelity_privacy(tmp_path)
    table = pv.table4(tmp_path)
    assert len(table) == len(pv.ARMS) * len(pv.PRIVACY_SIZES) + 1
    rows = table.set_index(["arm", "size"])
    assert rows.loc[("TimeDiff", "1K"), "near_exact_matches"] == "< 0.005"
    assert rows.loc[("TimeDiff", "10K"), "near_exact_matches"] == "0.123"
    # The baselines' rare sequences come from their reproduction run.
    assert rows.loc[("Health Gym", "100K"), "rare_timed_sequences"] == "0.123"
    assert rows.loc[("Unconditioned", "100K"), "rare_timed_sequences"] == "> 0.991"
    reference = rows.loc[("Reference", "")]
    assert list(reference) == ["0.500", "0.500", "0.010", "0.000", "0.030"]


# --- Contrasts --------------------------------------------------------------------
def contrast_rows(arm_a, arm_b, delta, p=1.0, sizes=SIZES, **extra):
    """A cell per task and size; `delta` and `p` may be functions of (task, size)."""
    rows = []
    for task, size in product(TASKS, sizes):
        d = delta(task, size) if callable(delta) else delta
        q = p(task, size) if callable(p) else p
        rows.append(
            {"arm_a": arm_a, "arm_b": arm_b, "task": task, "size": size}
            | {"delta": d, "ci_low": d - 0.01, "ci_high": d + 0.02}
            | {"p_two_sided_adj": q, "p_two_sided": q / 2, "p_superior": 0.5}
            | {"label": "inconclusive", "borderline": False}
            | extra
        )
    return rows


def invented_stats(root: Path) -> None:
    """Every contrasts and groups file that the counts read: TimeDiff is 0.02 above
    random prompts, significantly on C4 from 10K; Health Gym lowest everywhere."""
    pairs = {stats: [] for stats in pv.STATS}
    for arm in pv.OUR_ARMS:
        pairs["paper"].append((arm, "real"))
        pairs["augment"] += [(arm, copy) for copy in pv.COPIES]
    pairs["paper"] += [
        ("conditioned_random", "conditioned_stratified"),
        ("unconditioned", "conditioned_stratified"),
        ("unconditioned", "conditioned_random"),
    ]
    pairs["timediff"] = [(pv.TIMEDIFF, "real"), (pv.TIMEDIFF, pv.RANDOM)]
    pairs["healthgym"] = [(pv.HEALTHGYM, "real"), (pv.HEALTHGYM, pv.RANDOM)]
    pairs["healthgym"].append((pv.HEALTHGYM, pv.TIMEDIFF))
    pairs["guidance1"] = [(pv.G1, b) for b in ("real", pv.RANDOM, "unconditioned")]
    pairs["guidance1"].append((pv.G1, pv.TIMEDIFF))
    for _, stats, arm_a, arm_b, _ in pv.BASELINE_CONTRASTS:
        if (arm_a, arm_b) not in pairs[stats]:
            pairs[stats].append((arm_a, arm_b))

    def significant_c4(task, size):
        return 0.001 if task == 4 and size >= 10000 else 0.9

    for stats, arm_pairs in pairs.items():
        sizes = (10000,) if stats.endswith("_full") else SIZES
        sizes = (1000, 10000, 100000) if stats == "augment" else sizes
        for metric in ("auroc", "auprc", "brier", "citl", "balanced_accuracy"):
            rows = []
            for arm_a, arm_b in arm_pairs:
                delta = 0.02 if arm_a == pv.TIMEDIFF else -0.03
                delta = -0.02 if arm_b == pv.TIMEDIFF else delta
                rows += contrast_rows(arm_a, arm_b, delta, significant_c4, sizes)
            write(root / pv.STATS[stats] / f"contrasts_{metric}.csv", rows)
    means = {
        "conditioned_stratified": 0.70,
        "conditioned_random": 0.72,
        "unconditioned": 0.71,
        pv.TIMEDIFF: 0.74,
        pv.HEALTHGYM: 0.60,
    }
    for arm, stats in pv.MEANS.items():
        rows = [{"arm": "real", "task": t, "size": "real", "mean": 0.7} for t in TASKS]
        rows += [
            {"arm": arm, "task": task, "size": size, "mean": means[arm]}
            for task, size in product(TASKS, SIZES)
        ]
        append(root / pv.STATS[stats] / "groups_auroc.csv", rows)


def test_contrasts_flip_the_sign_and_the_interval(tmp_path):
    invented_stats(tmp_path)
    plain = pv.contrasts(tmp_path, "guidance1", pv.G1, pv.TIMEDIFF)
    flipped = pv.contrasts(tmp_path, "guidance1", pv.G1, pv.TIMEDIFF, sign=-1)
    assert (flipped["delta"] == -plain["delta"]).all()
    assert (flipped["ci_low"] == -plain["ci_high"]).all()
    assert (flipped["ci_high"] == -plain["ci_low"]).all()
    assert flipped["significant"].sum() == 5  # C4 from 10K
    with pytest.raises(ValueError, match="no auroc contrast"):
        pv.contrasts(tmp_path, "guidance1", pv.G1, "nobody")


def test_cell_list_groups_sizes_by_task():
    cells = pd.DataFrame({"task": [4, 2, 4], "size": [10000, 50000, 2000]})
    assert pv.cell_list(cells) == "C2: 50K; C4: 2K, 10K"
    assert pv.cell_list(cells.iloc[:0]) == ""


def test_baseline_contrasts_count_each_direction(tmp_path):
    invented_stats(tmp_path)
    table = pv.baseline_contrasts(tmp_path).set_index("comparison")
    assert list(table.index) == [row[0] for row in pv.BASELINE_CONTRASTS]
    row = table.loc["TimeDiff - random prompts"]
    assert (row["cells"], row["first_arm_higher"]) == (40, 40)
    assert (row["significant_higher"], row["significant_lower"]) == (5, 0)
    assert (row["delta_min"], row["delta_max"]) == ("+0.020", "+0.020")
    assert row["significant_cells"] == "C4: 10K, 25K, 50K, 75K, 100K"
    # Stored as gamma 1 minus TimeDiff (-0.02), the row reads TimeDiff first.
    row = table.loc["TimeDiff - no guidance"]
    assert (row["first_arm_higher"], row["significant_higher"]) == (40, 5)
    row = table.loc["TimeDiff - full trajectories"]
    assert (row["cells"], row["significant_cells"]) == (5, "C4: 10K")


def test_contrast_counts_rank_the_five_arms(tmp_path):
    invented_stats(tmp_path)
    counts = pv.contrast_counts(tmp_path).set_index("key")
    assert counts.index.is_unique
    row = counts.loc["five arms, from 25K: timediff highest"]
    assert (row["count"], row["cells"]) == (20, 20)
    assert counts.loc["five arms, up to 10K: a paper arm highest", "count"] == 0
    assert counts.loc["five arms: healthgym lowest", "count"] == 40
    row = counts.loc["timediff vs gamma 1: higher mean"]
    assert (row["count"], row["delta_min"]) == (40, "+0.020")
    row = counts.loc["paper arm pairs: significant"]
    assert (row["count"], row["cells"], row["where"]) == (
        15,
        120,
        "C4: " + ", ".join(pv.size_label(s) for s in SIZES if s >= 10000),
    )


# --- Health Gym's divergence -----------------------------------------------------
def invented_healthgym(root: Path) -> None:
    """Two stages of 5,000 updates; in the second, the blocks' median penalty is 1
    but 3 in the block ending at update 8,000 and 500 in the next."""
    steps = range(1, 10001)
    gp = [
        500.0 if 8000 < s <= 9000 else 3.0 if 7000 < s <= 8000 else 1.0 for s in steps
    ]
    losses = {"stage": [1 + (s > 5000) for s in steps], "step": list(steps), "GP": gp}
    write(root / pv.HG_LOSSES, losses)
    on_time = {
        ("sanity_tables", "s42"): 0.186,
        ("sanity_tables", "s42_stage1"): 0.676,
        ("sanity_permuted_tables", "s42"): 0.04,
        ("sanity_permuted_tables", "s42_stage1"): 0.064,
    }
    for (folder, version), share in on_time.items():
        tables = root / "healthgym" / "adherence" / f"{folder}_{version}"
        run = {"prompt_set": "grid", "run": f"{folder}_{version}", "by": "all"}
        write(tables / "timing.csv", [run | {"on_time_requested": share}])
        write(tables / "prompts.csv", [run | {"prompts": 10240}])
    for version, duplicates in (("s42", 0.078), ("s42_stage1", 0.004)):
        path = root / "healthgym" / "checks" / f"gens_{version}" / pv.HG_REPORT
        path.parent.mkdir(parents=True)
        dataset = {"patients": 1000, "categorical_duplicate_share": duplicates}
        path.write_text(json.dumps({"collapse": {"datasets": [dataset]}}))
    config = {"steps_done": 5000, "hyperparameters": {"Hyper003_G_iter": 5}}
    (root / pv.HG_STAGE1_CONFIG).write_text(json.dumps(config))


def test_healthgym_divergence_finds_the_highest_block(tmp_path):
    invented_healthgym(tmp_path)
    values = pv.healthgym_divergence(tmp_path).set_index("key")["value"].to_dict()
    assert values == {
        "gp_blocks_before_peak": "3",
        "gp_blocks_before_peak_below_2": "2",
        "gp_last_update_before_peak": "8000",
        "gp_peak_median": "500",
        "on_time_own_request_final": "18.6",
        "on_time_own_request_stage1": "67.6",
        "on_time_other_request_final": "4.0",
        "on_time_other_request_stage1": "6.4",
        "categorical_duplicates_final": "7.8",
        "categorical_duplicates_stage1": "0.4",
        "grid_prompts": "10240",
        "generated_patients": "1000",
        "stage1_generator_updates": "5000",
        "stage1_critic_updates": "25000",
    }


def test_healthgym_divergence_refuses_checks_of_different_sizes(tmp_path):
    invented_healthgym(tmp_path)
    tables = tmp_path / "healthgym" / "adherence" / "sanity_tables_s42"
    run = {"prompt_set": "grid", "run": "sanity_tables_s42", "by": "all"}
    write(tables / "prompts.csv", [run | {"prompts": 5120}])
    with pytest.raises(ValueError, match="the checks differ"):
        pv.healthgym_divergence(tmp_path)


# --- Other numbers of the text ----------------------------------------------------
def run_json(root: Path, folder, arm, task, size, seed=42, **record) -> None:
    path = root / folder / arm / f"task={task}" / f"size={size}" / "ds=0"
    path = path / f"seed={seed}" / "run.json"
    path.parent.mkdir(parents=True)
    keys = {"arm": arm, "task": task, "size": size, "epochs": None, "max_steps": None}
    path.write_text(json.dumps(keys | record))


def test_passes_per_snapshot_by_group(tmp_path):
    run_json(
        tmp_path, pv.RUNS, "real", 1, "real", max_steps=2048, batch_size=64, train_n=100
    )
    run_json(
        tmp_path,
        pv.RUNS,
        "real",
        1,
        "real",
        1,
        max_steps=2048,
        batch_size=64,
        train_n=128,
    )
    for arm, n in (("unconditioned", 1000), ("conditioned_random", 4000)):
        run_json(
            tmp_path, pv.RUNS, arm, 1, 1000, max_steps=2048, batch_size=64, train_n=n
        )
        run_json(
            tmp_path,
            pv.RUNS,
            arm,
            1,
            100000,
            max_steps=2048,
            batch_size=1024,
            train_n=8 * n,
        )
    values = pv.passes(tmp_path)
    assert values == {
        "passes, real: lowest": "1024",
        "passes, real: highest": "1311",
        "passes, 1K: lowest": "33",
        "passes, 1K: highest": "131",
        "passes, 100K: lowest": "66",
        "passes, 100K: highest": "262",
    }


def test_budget_check_counts_the_steps_and_the_labels_that_change(tmp_path):
    for task, (budget, n) in {1: (4096, 100), 2: (8192, 300)}.items():
        run_json(
            tmp_path,
            pv.RUNS,
            "real",
            task,
            "real",
            max_steps=budget,
            batch_size=64,
            train_n=1000,
        )
        run_json(
            tmp_path,
            pv.RUNS_EPOCHS,
            "real",
            task,
            "real",
            epochs=1024,
            batch_size=64,
            train_n=n,
        )
    for stats, means in (
        (pv.STATS["paper"], (0.70, 0.80)),
        (pv.STATS_EPOCHS, (0.703, 0.809)),
    ):
        rows = [
            {"arm": "real", "task": t, "size": "real", "mean": m}
            for t, m in zip((1, 2), means)
        ]
        write(tmp_path / stats / "groups_auroc.csv", rows)
    labels = {"budget": ["superior", "non-inferior", "non-inferior"]}
    labels["epochs"] = ["non-inferior", "inconclusive", "non-inferior"]
    for name, stats in (("budget", pv.STATS["paper"]), ("epochs", pv.STATS_EPOCHS)):
        rows = []
        for arm in pv.OUR_ARMS:
            arm_labels = labels[name] if arm in pv.CONDITIONED else ["superior"] * 3
            rows += [
                {"arm_a": arm, "arm_b": "real", "task": 1, "size": size, "label": label}
                for size, label in zip((1000, 2000, 5000), arm_labels)
            ]
        write(tmp_path / stats / "contrasts_auroc.csv", rows)
    values = pv.budget_check(tmp_path)
    assert values == {
        # 1,024 epochs of 2 and of 5 batches, against 4,096 and 8,192 steps
        "budget check, fewer steps (percent): lowest": "38",
        "budget check, fewer steps (percent): highest": "50",
        "budget check, real AUROC gain: lowest": "0.003",
        "budget check, real AUROC gain: highest": "0.009",
        "budget check, conditioned: cells": "6",
        "budget check, conditioned: changed labels": "4",
        "budget check, conditioned: non-inferior to inconclusive": "2",
        "budget check, conditioned: superior to non-inferior": "2",
        "budget check, unconditioned: cells": "3",
        "budget check, unconditioned: changed labels": "0",
        "budget check: inferior cells": "0",
    }


@pytest.mark.parametrize(
    "stored, most", [(None, ""), (["0", "2", "1"], "2"), (["0", "<5", "0"], "<5")]
)
def test_most_exact_copies_reads_the_maximum_when_present(tmp_path, stored, most):
    rows = [{"arm": "real_test", "size": ""}] + [
        {"arm": "a", "size": size} for size in pv.PRIVACY_SIZES
    ]
    if stored is not None:
        rows = [rows[0] | {pv.EXACT_MAX: ""}] + [
            row | {pv.EXACT_MAX: value} for row, value in zip(rows[1:], stored)
        ]
    write(tmp_path / "privacy" / "p2_matches.csv", rows)
    assert pv.most_exact_copies(tmp_path, [""]) == most


def test_parameter_counts_sum_the_saved_networks(tmp_path):
    torch = pytest.importorskip("torch")
    models = tmp_path / "models"
    models.mkdir()
    sizes = {"vae_final": (100, 10), "events_embeddings_null_p0.1_s42": (5, 4)}
    sizes |= {"net_static_null_p0.1_s42": (1000, 1000)}
    sizes |= {"net_temporal_null_p0.1_s42": (200, 99)}
    for name, (n_in, n_out) in sizes.items():
        torch.save(torch.nn.Linear(n_in, n_out), models / f"{name}.pt")
    (tmp_path / "timediff" / "models").mkdir(parents=True)
    (tmp_path / "timediff/models/config_s42.json").write_text('{"parameters": 4081196}')
    config = {"parameters": {"G": 341932, "D": 301985}}
    (tmp_path / pv.HG_STAGE1_CONFIG).parent.mkdir(parents=True)
    (tmp_path / pv.HG_STAGE1_CONFIG).write_text(json.dumps(config))
    values = pv.parameter_counts(tmp_path)
    # 1,010 + (24 + 1,001,000 + 19,899) parameters
    assert values["parameters (M), CT-PatientFlow, VAEs"] == "0.00"
    assert values["parameters (M), CT-PatientFlow, flow matching networks"] == "1.02"
    assert values["parameters (M), CT-PatientFlow"] == "1.02"
    assert values["parameters (M), TimeDiff"] == "4.08"
    assert values["parameters (M), Health Gym"] == "0.64"


# --- The stored results -----------------------------------------------------------
def needed_inputs(root: Path) -> list:
    folders = [folder for folder, _ in pv.ADHERENCE_ROWS.values()]
    folders += [str(Path(folder) / "privacy") for folder, _ in pv.ARMS.values()]
    folders += list(pv.STATS.values())
    folders += ["healthgym/checks", "healthgym/adherence/sanity_tables_s42"]
    folders += [pv.RUNS_EPOCHS, pv.STATS_EPOCHS, "models"]
    return [root / folder for folder in folders]


needs_results = pytest.mark.skipif(
    not all(path.is_dir() for path in needed_inputs(paths.RESULTS_DIR)),
    reason="the results root ($CT_PFLOW_RESULTS) lacks the paper's aggregate outputs",
)


@needs_results
def test_the_stored_results_give_the_printed_values(tmp_path):
    pv.main(["--final-dir", str(paths.RESULTS_DIR), "--out-dir", str(tmp_path)])
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        f"{name}.csv" for name in pv.TABLES
    )
    read = lambda name: pd.read_csv(  # noqa: E731
        tmp_path / f"{name}.csv", dtype=str, keep_default_na=False
    )
    table1 = read("table1_adherence").set_index("row")
    assert list(table1.loc["4"]) == [
        "87.9",
        "85.4",
        "90.9",
        "55.0",
        "99.6",
        "97.0",
        "87.8",
        "70.1",
        "87.7",
        "97.1",
    ]
    assert table1.loc["Health Gym", "on_time"] == "59.2"
    table3 = read("table3_fidelity")
    first = table3.iloc[0]
    assert list(first[list(pv.ARMS) + [pv.REAL]]) == [
        "0.820",
        "0.705",
        "1.206",
        "0.473",
        "1.460",
        "0.610",
    ]
    table4 = read("table4_privacy").set_index(["arm", "size"])
    assert list(table4.loc[("Conditioned (random)", "1K")]) == [
        "0.596",
        "0.523",
        "0.009",
        "0.063",
        "0.497",
    ]
    contrasts = read("baseline_contrasts").set_index("comparison")
    assert list(contrasts.loc["TimeDiff - random prompts"])[:6] == [
        "40",
        "36",
        "8",
        "0",
        "-0.035",
        "+0.115",
    ]
    counts = read("contrast_counts").set_index("key")
    assert counts.loc["timediff vs gamma 1: higher mean", "count"] == "37"
    text = read("text_values").set_index("key")["value"]
    assert text["passes, 1K: highest"] == "2419"
    assert text["budget check, conditioned: changed labels"] == "8"
    assert text["parameters (M), CT-PatientFlow"] == "6.02"
    divergence = read("healthgym_divergence").set_index("key")["value"]
    assert divergence["gp_last_update_before_peak"] == "124000"
    assert divergence["gp_peak_median"] == "3528"
    assert divergence["on_time_own_request_final"] == "18.6"
    assert divergence["categorical_duplicates_final"] == "7.8"
