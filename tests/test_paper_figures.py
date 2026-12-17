"""
Tests for evaluation_notebooks/paper_figures.py on invented aggregate frames, and one
build of every item from the results in $CT_PFLOW_RESULTS, when they are there, into a
temporary folder.
"""

import importlib.util
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "evaluation_notebooks"


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pf = load_script("paper_figures")
BINS = list(pf.TIMING_BINS)


def histogram_row(prompt_set, run, by, event, shares):
    row = {"prompt_set": prompt_set, "run": run, "by": by, "event": event}
    return {**row, "group": "all" if by == "all" else None, "requests": "100"} | {
        b: str(s) for b, s in zip(BINS, shares)
    }


def invented_histogram():
    """Pooled rows of two prompt sets, events out of order, plus one seed's row."""
    on_time = {"C1": 0.9, "C2": 0.8, "C3": 0.7, "C4": 0.6, "C5": 0.5}
    rows = [histogram_row("grid", "seed_1", "all", None, [0, 0, 0, 0, 1, 0, 0, 0])]
    rows.append(histogram_row("grid", pf.POOLED, "all", None, [0.1] + [0.9 / 7] * 7))
    for event in ("C3", "C1", "C5", "C2", "C4"):
        share = on_time[event]
        rows.append(
            histogram_row(
                "grid", pf.POOLED, "event", event, [1 - share, 0, 0, 0, share, 0, 0, 0]
            )
        )
    rows += [
        histogram_row("test", pf.POOLED, by, event, [0.5, 0, 0, 0, 0.5, 0, 0, 0])
        for by, event in [("all", None)] + [("event", e) for e in on_time]
    ]
    return pd.DataFrame(rows).astype(str)


def test_timing_shares_reads_the_pooled_rows_in_event_order():
    shares = pf.timing_shares(invented_histogram(), "grid")
    assert shares["row"].tolist() == [pf.ALL_EVENTS, "C1", "C2", "C3", "C4", "C5"]
    assert shares.loc[0, "never"] == pytest.approx(0.1)  # pooled, not seed_1
    assert shares["0"].tolist()[1:] == pytest.approx([0.9, 0.8, 0.7, 0.6, 0.5])
    assert all(shares[b].dtype == float for b in BINS)


@pytest.mark.parametrize("value", [pf.WITHHELD, "0.4"])
def test_timing_shares_refuses_a_withheld_share_or_a_row_off_one(value):
    histogram = invented_histogram()
    histogram.loc[2, "+1"] = value  # the pooled row of C3 on the grid
    with pytest.raises(ValueError):
        pf.timing_shares(histogram, "grid")


def figure_shares(far_early):
    """Every row of both panels: 5% one early, `far_early` three early, 2% one late."""
    misses = {"-1": 0.05, "<=-3": far_early, "+1": 0.02, "never": 0.01}
    shares = {b: misses.get(b, 0.0) for b in BINS}
    shares["0"] = 1 - sum(shares.values())
    return pd.DataFrame(
        {"prompt_set": name, "row": row, **shares}
        for name in pf.FIGURE_PROMPT_SETS
        for row in [pf.ALL_EVENTS, "C1", "C2", "C3", "C4", "C5"]
    )


def test_plot_adherence_timing_stacks_misses_outward_and_refuses_to_clip():
    fig = pf.plot_adherence_timing(figure_shares(far_early=0.1))
    bars = fig.axes[1].patches  # panel (a): per bin in EARLY_BINS + LATE_BINS, 6 rows
    far_early, near_late = bars[2 * 6], bars[3 * 6]  # the "All" rows of <=-3 and +1
    assert (far_early.get_x(), far_early.get_width()) == pytest.approx((-0.05, -0.1))
    assert (near_late.get_x(), near_late.get_width()) == pytest.approx((0.0, 0.02))
    plt.close(fig)
    with pytest.raises(ValueError):  # 35% early is beyond the axis
        pf.plot_adherence_timing(figure_shares(far_early=0.3))


def contrast_row(metric, arm_b, delta, label="", p=float("nan"), **extra):
    return {
        "metric": metric,
        "arm_a": "unconditioned",
        "arm_b": arm_b,
        "delta": delta,
        "label": label,
        "p_two_sided_adj": p,
        **extra,
    }


@pytest.mark.parametrize(
    "row, mark",
    [
        (contrast_row("auroc", "real", 0.05, "superior"), "superior"),
        (contrast_row("auroc", "real", 0.01, "non-inferior"), "non-inferior"),
        (contrast_row("auroc", "real", 0.01, "inconclusive"), ""),
        (contrast_row("brier", "real", -0.02, p=0.01), "better"),
        (contrast_row("brier", "real", 0.02, p=0.01), "worse"),
        (contrast_row("auprc", "real", 0.02, p=0.01), "better"),
        (contrast_row("auprc", "real", 0.02, p=0.2), ""),
    ],
)
def test_figure_mark_follows_labels_and_direction(row, mark):
    assert pf.figure_mark(pd.Series(row)) == mark


def test_contrast_mark_between_synthetic_arms_is_two_sided():
    row = contrast_row("auroc", "conditioned_random", -0.05, p=0.01)
    assert pf.contrast_mark(pd.Series(row)) == pf.DIFFERS


def test_prognosis_points_mark_synthetic_cells_only():
    groups = pd.DataFrame(
        {
            "metric": "auroc",
            "task": 1,
            "arm": ["unconditioned", "real", "unconditioned"],
            "size": ["2000", "real", "1000"],
            "n_runs": [20, 10, 20],
            "mean": [0.7, 0.68, 0.64],
            "ci_low": [0.6, 0.6, 0.57],
            "ci_high": [0.8, 0.75, 0.7],
            "replicates": 1000,
        }
    )
    contrasts = pd.DataFrame(
        [
            contrast_row("auroc", "real", 0.02, "non-inferior", task=1, size=2000),
            contrast_row("auroc", "real", -0.04, "inconclusive", task=1, size=1000),
        ]
    )
    points = pf.prognosis_points(groups, contrasts)
    assert points["size"].tolist() == ["real", "1000", "2000"]
    assert points["mark"].tolist() == ["", "", "non-inferior"]


def test_cells_format_signs_marks_and_rounded_zero():
    assert pf.signed(-0.0042) == "-0.004"
    assert pf.signed(-0.0004) == "0.000"
    cell = pf.contrast_cell(0.0431, -0.0004, 0.0921, "superior", True)
    assert cell == (
        r"\makecell{$+0.043$\rlap{\,$\bullet$$^{\dagger}$} \\ $[0.000, +0.092]$}"
    )
    # A bracket right after \\ would be read as its optional argument.
    assert pf.contrast_cell(0.01, -0.02, 0.04, "", False, mean=0.7) == (
        r"\makecell{0.700, $+0.010$ \\ $[-0.020, +0.040]$}"
    )
    assert pf.marked("$+0.010$", "", boxed=True).endswith(r"\makebox[0.9em][l]{\,}")


def invented_family(metric="auroc", replicates=1000):
    """The 40 cells of one family vs real; C1 at 1K superior and borderline."""
    rows = []
    for size in pf.sp.SIZES:
        for task in pf.sp.TASKS:
            first = (size, task) == (pf.sp.SIZES[0], pf.sp.TASKS[0])
            rows.append(
                contrast_row(
                    metric,
                    "real",
                    0.01,
                    family="unconditioned vs real",
                    task=task,
                    size=size,
                    n_runs_a=20,
                    n_runs_b=10,
                    ci_low=-0.02,
                    ci_high=0.04,
                    mark="superior" if first else "",
                    borderline=first,
                    replicates=replicates,
                    seed=1,
                    margin=0.05,
                )
            )
    return pd.DataFrame(rows)


def test_contrast_table_states_its_procedure_and_marks():
    tex = pf.contrast_table(invented_family(), label="tab:s-test")
    assert tex.startswith(r"\begin{table}") and r"\label{tab:s-test}" in tex
    assert "Unconditioned vs real data" in tex
    for fact in ("1,000 replicates", "40 cells", "margin 0.05", "Borderline"):
        assert fact in tex
    assert tex.count(r"\bullet") == 2  # the marked cell and the caption
    assert tex.count(r"\makecell") == len(pf.sp.SIZES) * len(pf.sp.TASKS)


AUGMENT_RUNS = {  # folder -> (sizes of its run, arms compared with real)
    pf.AUGMENT_STATS[0]: ([1000, 10000, 100000], ["jitter", "oversample", "bootstrap"]),
    pf.AUGMENT_STATS[1]: ([2000, 10000], [a for a in pf.AUGMENT_ARMS if "plus" in a]),
}


def write_augment_stats(final_dir, skip=None, edit=None):
    """
    Invented ``contrasts_auroc.csv`` and ``provenance.json`` in each of
    `pf.AUGMENT_STATS`: every arm vs real (bootstrap superior on C5 at 10K), sizes
    written largest first, plus one contrast between arms; `skip` = (arm, size,
    task) leaves out that cell, and `edit(folder, frame)` changes a folder's rows.
    """
    provenance = {"replicates": 1000, "seed": 1, "margin": 0.05}
    for folder, (sizes, arms) in AUGMENT_RUNS.items():
        rows = [
            contrast_row(
                "auroc",
                "bootstrap",
                0.03,
                p=0.01,
                family="unconditioned vs bootstrap",
                task=1,
                size=1000,
                n_runs_a=20,
                n_runs_b=5,
                ci_low=0.0,
                ci_high=0.06,
                borderline=False,
                **provenance,
            )
        ]
        for arm in arms:
            runs = 10 if arm in pf.cp.REAL_SIZED_ARMS else 5
            for size in ["real"] if arm in pf.cp.REAL_SIZED_ARMS else sizes[::-1]:
                for task in pf.sp.TASKS:
                    if (arm, size, task) == skip:
                        continue
                    sup = (arm, size, task) == ("bootstrap", 10000, 5)
                    rows.append(
                        contrast_row(
                            "auroc",
                            "real",
                            0.1 if sup else 0.0,
                            "superior" if sup else "inconclusive",
                            arm_a=arm,
                            family=f"{arm} vs real",
                            task=task,
                            size=size,
                            n_runs_a=runs,
                            n_runs_b=10,
                            ci_low=-0.02,
                            ci_high=0.04,
                            borderline=False,
                            **provenance,
                        )
                    )
        stats_dir = final_dir / folder
        stats_dir.mkdir(parents=True)
        frame = pd.DataFrame(rows)
        if edit is not None:
            frame = edit(folder, frame)
        frame.to_csv(stats_dir / "contrasts_auroc.csv", index=False)
        (stats_dir / "provenance.json").write_text(
            json.dumps({**provenance, "family_sizes": sizes})
        )


def test_augment_data_orders_arms_and_counts_each_holm_family(tmp_path):
    write_augment_stats(tmp_path)
    cells = pf.augment_data(tmp_path)
    assert list(dict.fromkeys(cells["arm_a"])) == list(pf.AUGMENT_ARMS)
    assert (cells["arm_b"] == "real").all()  # the contrast between arms is left out
    cells_per_arm = cells.groupby("arm_a", sort=False)["family_cells"].first()
    assert cells_per_arm.tolist() == [5, 15, 15, 10, 10, 10]
    assert cells_per_arm.tolist() == cells["arm_a"].value_counts(sort=False).tolist()
    real_plus = cells[cells["arm_a"] == "real_plus_unconditioned"]
    assert real_plus["size"].tolist()[::5] == ["2000", "10000"]  # numeric order
    assert cells.loc[cells["mark"] == "superior", ["size", "task"]].values.tolist() == [
        ["10000", 5]
    ]


def test_augment_data_refuses_a_missing_cell(tmp_path):
    write_augment_stats(tmp_path, skip=("real_plus_unconditioned", 10000, 3))
    with pytest.raises(ValueError, match="real_plus_unconditioned"):
        pf.augment_data(tmp_path)


def without_oversample(folder, frame):
    return frame[frame["arm_a"] != "oversample"]


def mixed_bootstrap_runs(folder, frame):
    first = (frame["arm_a"] == "bootstrap") & (frame["size"].astype(str) == "1000")
    return frame.assign(
        n_runs_a=frame["n_runs_a"].mask(first & (frame["task"] == 1), 4)
    )


def other_real_seeds(folder, frame):
    return frame.assign(n_runs_b=9) if folder == pf.AUGMENT_STATS[1] else frame


def jitter_in_both_runs(folder, frame):
    if folder != pf.AUGMENT_STATS[1]:
        return frame
    copy = frame[frame["arm_a"] == "real_plus_unconditioned"]
    return pd.concat([frame, copy.assign(arm_a="jitter", family="jitter vs real")])


@pytest.mark.parametrize(
    "edit, message",
    [
        (without_oversample, "arms"),
        (mixed_bootstrap_runs, "run count"),
        (other_real_seeds, "n_runs_b"),
        (jitter_in_both_runs, "more than one run"),
    ],
)
def test_augment_data_refuses_inputs_the_table_cannot_state(tmp_path, edit, message):
    write_augment_stats(tmp_path, edit=edit)
    with pytest.raises(ValueError, match=message):
        pf.augment_data(tmp_path)


def test_augment_table_titles_each_arm_with_its_runs_and_holm_family(tmp_path):
    write_augment_stats(tmp_path)
    tex = pf.augment_table(pf.augment_data(tmp_path))
    assert r"\label{tab:s-augment}" in tex
    for fact in (
        "Oversampled positives vs real data (10 seeds; Holm over 5 cells)",
        "Patient bootstrap vs real data (5 datasets; Holm over 15 cells)",
        "(5 datasets; Holm over 10 cells)",
        "fewer than the 40 of Table",
        "1,000 replicates",
    ):
        assert fact in tex
    assert "\nReal & " in tex and "\n100K & " in tex
    assert tex.count(r"\bullet") == 2  # the superior cell and the caption


def visit_counts(patients, maxima):
    minima = list(range(1, len(patients) + 1))
    return pd.DataFrame(
        {
            "split": "train",
            "min_visits": minima,
            "max_visits": [m if keep else None for m, keep in zip(minima, maxima)],
            "patients": [str(p) for p in patients],
        }
    )


def test_visit_bins_pool_the_tail_into_one_open_bin():
    counts = visit_counts([40, 20, 9, 7, 6], [True, True, True, False, False])
    bins = pf.visit_bins(counts)
    assert bins["label"].tolist() == ["1", "2", "3", "≥4"]
    assert bins["patients"].tolist() == [40, 20, 9, 13]


def test_visit_bins_keep_a_withheld_count_withheld():
    counts = visit_counts([40, 20, pf.WITHHELD, 7, 6], [True] * 4 + [False])
    bins = pf.visit_bins(counts)
    assert bins["label"].tolist() == ["1", "2", "≥3"]
    assert bins["patients"].tolist()[-1] == pf.WITHHELD


def test_visit_bins_refuse_to_draw_fewer_than_min_patients():
    counts = visit_counts([40, 20, pf.MIN_PATIENTS - 1], [True, True, False])
    with pytest.raises(ValueError):
        pf.visit_bins(counts)


def test_plot_visits_marks_a_withheld_bin_and_draws_no_bar_for_it():
    bins = pf.visit_bins(visit_counts([40, pf.WITHHELD, 7], [True, True, False]))
    fig = pf.plot_visits(bins)
    ax = fig.axes[0]
    assert len(ax.patches) == 1  # the bar of 1 visit; "≥2" is withheld
    assert [t.get_text() for t in ax.texts] == [pf.WITHHELD]
    plt.close(fig)


def write_stats(folder, arms, provenance, extra=()):
    """
    Invented ``contrasts_auroc.csv``, ``groups_auroc.csv`` and ``provenance.json``
    in `folder`: each of `arms` vs real over the 40 cells (C1 superior at the first
    k sizes, k = 1 + the arm's index in `pf.ARM_ORDER`, so each family has its own
    counts), one group per arm, size and task (mean 0.7 + k / 100) plus the real
    arm's, and the `extra` contrast rows.
    """
    rows, groups = list(extra), []
    for arm in arms:
        k = 1 + pf.ARM_ORDER.index(arm)
        for size in pf.sp.SIZES:
            for task in pf.sp.TASKS:
                sup = task == 1 and pf.sp.SIZES.index(size) < k
                rows.append(
                    contrast_row(
                        "auroc",
                        "real",
                        0.02,
                        "superior" if sup else "inconclusive",
                        arm_a=arm,
                        family=f"{arm} vs real",
                        task=task,
                        size=size,
                        n_runs_a=20,
                        n_runs_b=10,
                        mean_a=0.7 + k / 100,
                        mean_b=0.68,
                        ci_low=-0.01,
                        ci_high=0.05,
                        borderline=False,
                        **provenance,
                    )
                )
                groups.append(
                    dict(
                        metric="auroc",
                        task=task,
                        arm=arm,
                        size=size,
                        n_runs=20,
                        mean=0.7 + k / 100,
                        ci_low=0.6,
                        ci_high=0.8,
                        replicates=provenance["replicates"],
                    )
                )
    for task in pf.sp.TASKS:
        groups.append(
            dict(
                metric="auroc",
                task=task,
                arm="real",
                size="real",
                n_runs=10,
                mean=0.68,
                ci_low=0.6,
                ci_high=0.75,
                replicates=provenance["replicates"],
            )
        )
    folder.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(folder / "contrasts_auroc.csv", index=False)
    pd.DataFrame(groups).to_csv(folder / "groups_auroc.csv", index=False)
    (folder / "provenance.json").write_text(json.dumps(provenance))


PROVENANCE = {"replicates": 1000, "seed": 1, "margin": 0.05}


def write_our_and_extra_stats(final_dir):
    """
    The stats run of our three arms and each run of `pf.EXTRA_STATS`, which also
    holds copies of other arms and a contrast with the random-prompt arm.
    """
    write_stats(final_dir / pf.STATS_DIR, pf.sp.SYNTHETIC_ARMS, PROVENANCE)
    for arm, folder in pf.EXTRA_STATS.items():
        other = contrast_row(
            "auroc",
            "conditioned_random",
            0.1,
            p=0.001,
            arm_a=arm,
            family=f"{arm} vs conditioned_random",
            task=1,
            size=1000,
            n_runs_a=20,
            n_runs_b=20,
            ci_low=0.05,
            ci_high=0.15,
            borderline=False,
            **PROVENANCE,
        )
        before = list(pf.OTHER_ARMS[: pf.OTHER_ARMS.index(arm)])
        write_stats(
            final_dir / folder,
            ["unconditioned", *before, arm],
            PROVENANCE,
            extra=[other],
        )


def test_extra_arms_add_their_own_rows_in_arm_order(tmp_path):
    write_our_and_extra_stats(tmp_path)
    ours = pf.contrast_data(tmp_path, "auroc")
    every = pf.contrast_data(tmp_path, "auroc", extra=pf.OTHER_ARMS, means=True)
    families = list(dict.fromkeys(every["family"]))
    assert families == [f"{arm} vs real" for arm in pf.ARM_ORDER[1:]]
    assert families[2] == f"{pf.G1_ARM} vs real"  # right after γ = 4
    # Our rows are unchanged; the copies of other arms in the extra runs and their
    # contrasts with the random-prompt arm are not read.
    mine = every[every["arm_a"].isin(pf.sp.SYNTHETIC_ARMS)].reset_index(drop=True)
    pd.testing.assert_frame_equal(mine.drop(columns=["mean_a", "mean_b"]), ours)
    assert (every["arm_b"] == "real").all()
    assert len(every) == len(pf.ARM_ORDER[1:]) * pf.cp.FAMILY_CELLS
    points = pf.prognosis_data(tmp_path, "auroc", extra=pf.BASELINE_ARMS)
    assert pf.synthetic_arms(points) == [*pf.sp.SYNTHETIC_ARMS, *pf.BASELINE_ARMS]
    assert (points["arm"] == "real").sum() == len(pf.sp.TASKS)
    plt.close(pf.plot_prognosis(points, "auroc"))


@pytest.mark.parametrize("arm", pf.OTHER_ARMS)
@pytest.mark.parametrize(
    "key, value", [("replicates", 500), ("seed", 2), ("margin", 0.1)]
)
def test_extra_arms_refuse_a_run_with_other_settings(tmp_path, arm, key, value):
    write_our_and_extra_stats(tmp_path)
    folder = tmp_path / pf.EXTRA_STATS[arm]
    (folder / "provenance.json").write_text(json.dumps({**PROVENANCE, key: value}))
    pf.contrast_data(tmp_path, "auroc")  # our arms alone do not read the extra runs
    for read in (
        lambda: pf.contrast_data(tmp_path, "auroc", extra=pf.OTHER_ARMS),
        lambda: pf.prognosis_data(tmp_path, "auroc", extra=pf.OTHER_ARMS),
    ):
        with pytest.raises(ValueError, match=f"{pf.EXTRA_STATS[arm]}: {key}"):
            read()


@pytest.mark.parametrize("arm", pf.OTHER_ARMS)
@pytest.mark.parametrize("column, change", [("mean", 0.01), ("n_runs", 1)])
def test_extra_arms_refuse_a_run_with_another_real_group(tmp_path, arm, column, change):
    write_our_and_extra_stats(tmp_path)
    path = tmp_path / pf.EXTRA_STATS[arm] / "groups_auroc.csv"
    groups = pd.read_csv(path)
    groups.loc[groups["arm"] == "real", column] += change
    groups.to_csv(path, index=False)
    with pytest.raises(ValueError, match="real group"):
        pf.prognosis_data(tmp_path, "auroc", extra=pf.OTHER_ARMS)
    if arm in pf.BASELINE_ARMS:
        with pytest.raises(ValueError, match="real group"):
            pf.main_contrast_data(tmp_path)
    else:
        pf.main_contrast_data(tmp_path)  # the main table does not read the γ = 1 run


def test_extra_arms_refuse_a_run_without_the_arm(tmp_path):
    write_our_and_extra_stats(tmp_path)
    path = tmp_path / pf.EXTRA_STATS[pf.G1_ARM] / "contrasts_auroc.csv"
    contrasts = pd.read_csv(path)
    contrasts[contrasts["arm_a"] != pf.G1_ARM].to_csv(path, index=False)
    with pytest.raises(ValueError, match=f"no rows of {pf.G1_ARM}"):
        pf.contrast_data(tmp_path, "auroc", extra=pf.OTHER_ARMS)


def test_main_contrast_table_names_each_arm_in_its_own_column(tmp_path):
    write_our_and_extra_stats(tmp_path)
    cells = pf.main_contrast_data(tmp_path)
    assert list(dict.fromkeys(cells["arm_a"])) == [
        *pf.sp.SYNTHETIC_ARMS,
        *pf.BASELINE_ARMS,
    ]  # the γ = 1 arm is not in the main table
    tex = pf.main_contrast_table(cells)
    assert tex.startswith("\\begin{table}[t]\n")
    assert "\\begin{tabular}{@{}llccccc@{}}\n\\toprule\nArm & Size & C1 &" in tex
    for line in (
        "\nUnconditioned & 1K & ",
        "\n & 10K & ",
        "\nConditioned & 1K & ",
        "\n(stratified) & 10K & ",
        "\nHealth Gym & 1K & ",
        "\n(random) & 10K & ",
    ):
        assert line in tex
    assert "\\textit" not in tex  # no block titles: the Arm column names the arms
    for arm in pf.ARM_CELLS:
        k = 1 + pf.ARM_ORDER.index(arm)
        assert f"{pf.name_in_text(arm)} {k} / 0 / {40 - k} / 0" in tex
    assert "TimeDiff, random prompts 6 / 0 / 34 / 0" in tex  # names kept capitalised
    assert "Each TimeDiff and Health Gym dataset uses the prompts" in tex


def test_auroc_means_table_puts_the_g1_arm_after_the_g4_arm(tmp_path):
    write_our_and_extra_stats(tmp_path)
    points = pf.prognosis_data(tmp_path, "auroc", extra=pf.OTHER_ARMS)
    tex = pf.auroc_means_table(points)
    titles = [
        line[line.index("textit{") + 7 : line.index("}}")]
        for line in tex.splitlines()
        if "textit" in line
    ]
    assert titles == [pf.ARM_NAMES[arm] for arm in pf.ARM_ORDER[1:]]
    assert "\\setlength{\\tabcolsep}{3pt}\\renewcommand{\\arraystretch}{0.95}" in tex
    assert "\nReal data & 0.680 [0.600, 0.750] & " in tex  # one line per cell
    assert "\\makecell" not in tex
    for fact in ("20 synthetic datasets; real data: 10 seeds", "1,000 replicates"):
        assert fact in tex
    assert "except the block marked $\\gamma = 1$" in tex
    assert "\\label{tab:s-auroc-means}" in tex


def test_auroc_means_table_refuses_arms_with_other_run_counts(tmp_path):
    write_our_and_extra_stats(tmp_path)
    points = pf.prognosis_data(tmp_path, "auroc", extra=pf.OTHER_ARMS)
    points.loc[points["arm"] == pf.G1_ARM, "n_runs"] = 19
    with pytest.raises(ValueError, match="synthetic runs"):
        pf.auroc_means_table(points)


def test_auroc_contrast_tables_split_our_arms_from_the_others(tmp_path):
    write_our_and_extra_stats(tmp_path)
    cells = pf.contrast_data(tmp_path, "auroc", extra=pf.OTHER_ARMS, means=True)
    cells.loc[0, "borderline"] = True  # unconditioned, C1 at 1K
    tex = pf.auroc_contrast_tables(cells)
    ours, others = tex.split("\\end{table}\n\n")
    assert tex.count("\\begin{table}") == 2
    assert "\\label{tab:s-contrasts-auroc}" in ours
    assert "\\label{tab:s-contrasts-auroc-baselines}" in others
    for arm in pf.sp.SYNTHETIC_ARMS:
        assert pf.family_title(arm, "real") in ours
    for arm in pf.OTHER_ARMS:
        assert pf.family_title(arm, "real") in others
        assert pf.family_title(arm, "real") not in ours
    assert (
        "Intervals are not adjusted, so one can exclude zero without a label." in ours
    )
    assert "Borderline" in ours
    # The others: the real arm's means, then each cell's mean, Δ and marks.
    assert "\nReal data & 0.680 & 0.680 & 0.680 & 0.680 & 0.680 \\\\" in others
    g1 = 0.7 + (1 + pf.ARM_ORDER.index(pf.G1_ARM)) / 100
    cell = f"\\makecell{{{g1:.3f}, $+0.020$\\rlap{{\\,$\\bullet$}} \\\\ $[-0.010, +0.050]$}}"
    assert f"\n1K & {cell} & " in others
    assert "mean over the 20 datasets" in others
    assert "Table~\\ref{tab:s-contrasts-auroc}" in others


def test_contrast_table_between_arms_keeps_the_short_interval_sentence(tmp_path):
    rows = invented_family().assign(
        arm_b="conditioned_random",
        family="unconditioned vs conditioned_random",
        mark="",
        borderline=False,
    )
    tex = pf.contrast_table(rows, label="tab:s-test")
    assert "Intervals are not adjusted.}" in tex
    assert "$\\ast$ two-sided p" in tex


def write_summaries(final_dir, g1_arms=(pf.G1_ARM,)):
    """Invented summaries of our arms and of the γ = 1 run, which also holds
    copies of other arms (TimeDiff included) and of the real arm."""
    columns = ["arm", "task", "size", "n_runs"]
    columns += ["train_prevalence_mean", "train_prevalence_std"]

    def rows(arms, share):
        out = []
        for arm in arms:
            sizes = ["real"] if arm == "real" else pf.sp.SIZES
            for size in sizes:
                for task in pf.sp.TASKS:
                    std = 0.0 if arm == "real" else 0.01
                    runs = 10 if arm == "real" else 20
                    out.append([arm, task, size, runs, share, std])
        return pd.DataFrame(out, columns=columns)

    for path, arms, share in (
        (pf.SUMMARY_FILE, pf.sp.ARMS, 0.2),
        (pf.G1_SUMMARY_FILE, ["real", "timediff_conditioned", *g1_arms], 0.3),
    ):
        (final_dir / path).parent.mkdir(parents=True, exist_ok=True)
        rows(arms, share).to_csv(final_dir / path, index=False)


def test_prevalence_adds_the_g1_arm_after_the_g4_arm(tmp_path):
    write_summaries(tmp_path)
    table = pf.prevalence_data(tmp_path)
    assert list(dict.fromkeys(table["arm"])) == [
        "real",
        "unconditioned",
        "conditioned_random",
        pf.G1_ARM,
        "conditioned_stratified",
    ]  # only the γ = 1 arm is read from its run, the real arm from ours
    assert set(table.loc[table["arm"] == pf.G1_ARM, "mean"]) == {0.3}
    assert set(table.loc[table["arm"] != pf.G1_ARM, "mean"]) == {0.2}
    tex = pf.prevalence_table(table)
    assert f"\\textit{{{pf.ARM_NAMES[pf.G1_ARM]}}}" in tex
    assert "\nReal data & 0.200 & " in tex and "\n1K & 0.300 (0.010) & " in tex
    assert "over the 20 datasets of each cell. Our conditioned arms use" in tex


def test_prevalence_refuses_a_g1_run_without_the_arm(tmp_path):
    write_summaries(tmp_path, g1_arms=())
    with pytest.raises(ValueError, match=pf.G1_ARM):
        pf.prevalence_data(tmp_path)


def test_calibration_table_names_our_arms_at_gamma_4():
    table = pd.DataFrame(
        [
            dict(task=task, arm=arm, size=size, n_runs=20, ece_mean=0.05)
            | dict(ece_std=0.01, citl_mean=0.01, citl_ci_low=-0.02, citl_ci_high=0.03)
            for arm, size in [("real", "real"), ("unconditioned", "1000")]
            for task in pf.sp.TASKS
        ]
    )
    tex = pf.calibration_table(table)
    assert "of the real arm and of each of our arms at $\\gamma = 4$ at 1K" in tex
    assert "\\textit{Unconditioned}" in tex


PAPER_ITEMS = {
    "fig_adherence_timing",
    "fig_visits",
    "fig_reliability",
    "fig_prognosis_auprc",
    "fig_prognosis_balanced_accuracy",
    "fig_prognosis_brier",
    "fig_prognosis_auroc_baselines",
    "tab_timing",
    "tab_auroc_means_g1",
    "tab_contrasts_auroc_baselines_g1",
    "tab_contrasts_auroc_arms",
    "tab_calibration",
    "tab_prevalence_g1",
    "tab_augment",
    "tab_contrasts_main_baselines",
}


def test_items_are_those_of_the_paper_and_all_are_built(tmp_path, monkeypatch):
    assert set(pf.ITEMS) == PAPER_ITEMS
    built = []
    monkeypatch.setattr(pf, "build", lambda name, *rest: built.append(name) or name)
    dirs = ["--out-dir", str(tmp_path / "out"), "--data-dir", str(tmp_path / "data")]
    pf.main(dirs)
    assert built == list(pf.ITEMS)
    built.clear()
    pf.main(dirs + ["--only", "tab_timing", "fig_visits"])
    assert built == ["tab_timing", "fig_visits"]


def test_directories_default_to_the_results_root(tmp_path):
    args = pf.parse_args([])
    assert args.final_dir == pf.RESULTS_DIR
    assert args.out_dir == pf.RESULTS_DIR / "paper"
    assert args.data_dir == pf.RESULTS_DIR / "paper_data"
    args = pf.parse_args(["--final-dir", str(tmp_path)])
    assert (args.out_dir, args.data_dir) == (
        tmp_path / "paper",
        tmp_path / "paper_data",
    )


needs_results = pytest.mark.skipif(
    not all(
        (pf.RESULTS_DIR / folder / "provenance.json").is_file()
        for folder in (pf.STATS_DIR, *pf.EXTRA_STATS.values())
    ),
    reason="the prognosis statistics are not in $CT_PFLOW_RESULTS",
)


@needs_results
def test_every_item_builds_from_the_stored_results(tmp_path):
    out_dir, data_dir = tmp_path / "paper", tmp_path / "paper_data"
    pf.main(
        [
            "--final-dir",
            str(pf.RESULTS_DIR),
            "--out-dir",
            str(out_dir),
            "--data-dir",
            str(data_dir),
        ]
    )
    plt.close("all")
    assert {p.stem for p in out_dir.iterdir()} == PAPER_ITEMS
    assert {p.stem for p in data_dir.iterdir()} == PAPER_ITEMS
    tex = (out_dir / "tab_contrasts_auroc_baselines_g1.tex").read_text()
    assert tex.count("\\begin{table}") == 2
    assert pf.family_title(pf.G1_ARM, "real") in tex
    means = pd.read_csv(data_dir / "tab_auroc_means_g1.csv")
    assert list(dict.fromkeys(means["arm"])) == list(pf.ARM_ORDER)
