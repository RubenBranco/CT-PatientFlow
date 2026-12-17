# Where the values of the paper's tables come from

The figures and the LaTeX tables that the paper inputs from files (`tab_*.tex`) are
written by `evaluation_notebooks/paper_figures.py`, with the values of each in
`paper_data/<item>.csv` (`scripts/12_paper.sh`). This file covers the tables typed by
hand, by their LaTeX label. Paths are relative to the results root
(`$CT_PFLOW_RESULTS`, see `ct_patientflow/paths.py`); the run scripts in `scripts/`
say which command writes each folder.

`evaluation_notebooks/paper_values.py` writes the values of the main tables, of
`tab:s-baseline-contrasts` and the counts of contrasts stated in the text to
`paper_values/`, each value as printed. The other tables are mapped below, with the
filter (`column=value`) and the column of each value.

Conventions: a share printed as a percent is the stored share times 100 with one
decimal; other values have 3 decimals unless stated; "mean ± sd" is the `mean` and
`sd` columns (or `<column>` and `<column>_sd`). Rounding is half up from the stored
value. The paper gives every value exactly: the run scripts call the analyses with
`--no-withhold`, without which a value that describes 1 to 4 real patients is stored as
a bound (`< 0.005`) or as `withheld` (`ct_patientflow/disclosure.py`), and
`paper_values.py` writes such a value as stored.

Short names of folders: `G<gamma>` = `adherence/detail/final_g<gamma>`, `RP4` =
`adherence/real_prompts_g4`, `NE4` = `adherence/no_event_g4` (all from
`run_adherence.py`, `scripts/05_adherence.sh`); `TD` = `timediff`, `HG` =
`healthgym`, `G1R` = `guidance1`. A grid table's pooled row is `run=pooled`, a
model's row `run=null_p0.1_s<seed>_g<gamma>`.

## Main text

- `tab:gamma` (Table 1): `paper_values/table1_adherence.csv`. From the grid tables
  `G1`, `G2`, `G3`, `G4`, `G6` (pooled rows; range over the three models' rows),
  `TD/adherence/tables_s42` (`run=grid_s42`) and
  `HG/adherence/tables_s42_stage1` (`run=grid_s42_stage1`): `timing.csv` `by=all`
  `on_time_requested` and `occurrence`, `by=event` `on_time_requested`;
  `prompts.csv` `by=all` `all_on_time`.
- `tab:fidelity` (Table 3): `paper_values/table3_fidelity.csv`. From
  `fidelity/fidelity_summary.csv` (`comparison=<arm>`, `size=10000`,
  `sample=150|1370`, `mean`; held-out patients `comparison=real_test`),
  `privacy/f6_prdc.csv` (`distance=full`, `recall`, `coverage`) and
  `detection/detection_summary.csv` (`matched_auroc_mean` at 150,
  `full_auroc_mean` at 1,370; held-out patients `arm=real`), and the same files under
  `TD/` and `HG/`.
- `tab:privacy` (Table 4): `paper_values/table4_privacy.csv`. From `privacy/`:
  `p2_attack.csv` (`component=total`, `auroc`), `p2_dcr.csv` (`component=total`,
  `closer_to_train`), `p2_matches.csv` (`near_exact_rate`), `p3_summary.csv`
  (`median_leakage`); rare timed sequences from `fidelity/fidelity_summary.csv`
  (`sample=all`, `metric=F4/timed_reproduced`), for TD and HG from
  `fidelity_reproduction/`. Reference row: constants (chance, the 1st-percentile
  definition of a near-exact match, no leakage) and `real_test` at `sample=150`.
- Counts of contrasts stated in the text (main text and supplement):
  `paper_values/contrast_counts.csv`,
  from the `contrasts_<metric>.csv` of `stats`, `augment/stats/baselines`,
  `TD/stats`, `HG/stats` and `G1R/stats`, and the means of `groups_auroc.csv`.
- `tab:contrasts` and the figures: `paper_figures.py`.

## Supplement

- `table:data.descriptive.statistics`: `data_summary/descriptive_statistics.csv`
  (`dataset_summary.py`, from the BRAINTEASER snapshot file, one row per patient).
- `tab:alsfrs.items`: definitions, no results.
- `tab:endpoint.counts`: `endpoint_counts.py` -> `counts/endpoint_counts.csv`,
  `build=backfill`, `task`, `split`: `snapshots_excl_censored`, `positives`,
  `prevalence_excl_censored`, `contributing_patients_excl_censored`,
  `item_never_observed`, `event_at_first_snapshot`, `censored_windows`,
  `patients_with_positive`.
- `tab:s-examples` (`scripts/08_full_trajectories.sh`): adherence from `G4` against
  `ablation/adherence/detail/full_g4` (grid, pooled, `by=all`: `timing.csv`
  `on_time_requested`, `prompts.csv` `all_on_time`, `unwanted.csv` `unwanted_rate`),
  `RP4` against `ablation/adherence/real_prompts_g4` (`prompt_set=train|test`,
  `on_time_requested`) and `NE4` against `ablation/adherence/no_event_g4`
  (`prompt_set=none`, `any_unwanted`, percent with 2 decimals); fidelity from
  `ablation/fidelity/fidelity_summary.csv` (`size=10000`, `sample=150|1370`,
  `F2/comissing_pcd`, `F2/temporal_pcd`, `F2/intervals_ks`, `mean`); AUROC from
  `ablation/stats/groups_auroc.csv` (`size=10000`, `mean`; real `size=real`).
- `tab:s-events`: `G4` pooled, `by=event` (row All: `by=all`): within one is the sum of
  bins `-1`, `0`, `+1` of `timing_histogram.csv`; `timing.csv` `occurrence`,
  `mean_bias`, `off_target_abs_error`; `unwanted.csv` `unwanted_rate`. Realistic
  prompts: `RP4` pooled, `prompt_set=train|test`, `timing.csv` `on_time_requested`,
  `unwanted.csv` `unwanted_rate`.
- `tab:s-joint`: `G4` and `G1` pooled, `by=n_requested` (All: `by=all`):
  `prompts.csv` `prompts` / 15 (3 models, 5 latents), `all_on_time`, `all_occurred`;
  `timing.csv` `on_time_requested`; `unwanted.csv` `unwanted_rate`. Realistic: `RP4`
  pooled, `prompts.csv` `all_on_time`.
- `tab:s-support`: `G4/support.csv` pooled, `by=support`: `requests`,
  `on_time_requested`, `on_time_occurred`, `occurrence`, `mean_bias`; the last column
  `by=n_requested+support`, `n_requested=4|5`, `on_time_requested`.
- `tab:s-seeds`: model rows of `G4` and `G1` (`by=all`, per event `by=event`), as
  `tab:s-events` and `tab:s-joint`; realistic prompts `RP4` `run=null_p0.1_s<seed>`;
  no-event prompts `NE4/unwanted.csv`, `prompt_set=none`, `any_unwanted`, percent with 2
  decimals.
- `tab:s-occurrence`: `fidelity/fidelity_summary.csv`, `metric=F4/occurrence/C<k>`
  (`mean`) and `F4/occurrence_gap` (mean ± sd), `size=10000`, `sample=150|1370`; real
  rows `comparison=real_train` (`sample=1370`) and `real_test` (`sample=150`).
- `tab:s-fidelity-150`, `tab:s-fidelity-1370` and `tab:s-g1-fidelity`:
  `<folder>fidelity/fidelity_summary.csv` (folder none, `TD/`, `HG/` or `G1R/`),
  `size=10000`, `sample=150|1370`, mean ± sd of `F1/ks_failing_share`,
  `F1/welch_failing_share`, `F1/g_failing_share`, `F2/static_pcd`, `F2/temporal_pcd`,
  `F2/lag1_gap`, `F2/subscore_gap`, `F3/R1_onset`, `F3/R2_recovery`,
  `F2/comissing_pcd`, `F4/occurrence_gap`, `F4/cooccurrence_gap`, `F4/order_gap`,
  `F4/simultaneous`, `F2/intervals_ks`, `F2/intervals_wasserstein` (2 decimals),
  `F2/visit_counts_ks`; `<folder>privacy/f6_prdc.csv` (`distance=full`; the static
  values of the caption `distance=static`); `<folder>detection/detection_summary.csv`
  (`matched_auroc_*` at 150, `full_auroc_*` at 1,370; the caption's differences
  `matched_delta_vs_reference`, `matched_delta_sd`). Real columns and caption values:
  `comparison=real_test` and `real_train`, `f6_prdc.csv` `arm=real_test`,
  `detection_summary.csv` `arm=real`.
- `tab:s-mia`: `<folder>privacy/p2_attack.csv` (`component=total|static|temporal`,
  `auroc`, `auroc_low`, `auroc_high`), `p2_dcr.csv` (`closer_to_train`, with
  `closer_to_train_sd` for `component=total`), `p2_matches.csv` (exact copies:
  `exact_count` times the 20 datasets; `near_exact_rate`).
- `tab:s-attr`: `<folder>privacy/p3_summary.csv` (`median_leakage`, `max_leakage`),
  `p1_risk.csv` (`sample=all`; `sample=150` at `size=10000`); rare combinations
  `fidelity/fidelity_summary.csv` (for TD, HG and G1R `fidelity_reproduction/`),
  `sample=all`, mean ± sd of `F4/timed_reproduced` and `F4/order_reproduced`; held-out
  row `comparison=real_test`, `sample=150`, and `p1_risk.csv` `arm=real_test`.
- `tab:s-baseline-settings`: the trainers' arguments in `scripts/02_train.sh`,
  `09_timediff.sh` and `10_healthgym.sh` and their defaults. Parameter counts:
  `paper_values/text_values.csv` (`parameters (M), ...`), from the saved networks of
  the conditioned model (`models/vae_final.pt`; `models/net_static_null_p0.1_s42.pt`,
  `net_temporal_null_p0.1_s42.pt` and `events_embeddings_null_p0.1_s42.pt`) and the
  `parameters` of `TD/models/config_s42.json` and `HG/models/config_s42_stage1.json`
  (generator `G`, critic `D`).
- `tab:s-baseline-adherence`: `by=all` rows of `RP4`, `G1R/adherence/real_prompts_g1`
  (pooled), `TD/adherence/real_prompts_s42` (`run=s42`) and
  `HG/adherence/real_prompts_s42_stage1` (`run=s42_stage1`): `timing.csv`
  `on_time_requested`, `prompts.csv` `all_on_time`, `unwanted.csv` `unwanted_rate`;
  any event: `any_unwanted` of `NE4` (2 decimals), `G1R/adherence/no_event_g1`,
  `TD/adherence/no_event_s42`, `HG/adherence/no_event_s42_stage1`
  (`prompt_set=none`); grid unwanted: `unwanted.csv` `unwanted_rate` of `G4`, `G1`,
  `TD/adherence/tables_s42`, `HG/adherence/tables_s42_stage1`.
- `tab:s-baseline-contrasts`: `paper_values/baseline_contrasts.csv`, from the AUROC
  contrasts of `TD/stats/<sizes>/paired`, `TD/stats/vs_unconditioned`,
  `HG/stats/<sizes>/paired`, `HG/stats/vs_unconditioned`, `G1R/stats/<sizes>` and the
  10K comparisons `TD/stats/<sizes>/full` and `HG/stats/<sizes>/full` (`<sizes>` =
  `1000_2000_5000_10000_25000_50000_75000_100000`).

## Numbers in the text

- Health Gym's divergence (Section S8.1): `paper_values/healthgym_divergence.csv`.
  The critic's median gradient penalty per block of 1,000 generator updates of the
  second stage comes from `HG/models/losses_s42.csv` (`train_healthgym.py`; `stage`,
  `step`, `GP`); the first-stage model's updates from
  `HG/models/config_s42_stage1.json` (`steps_done`, `Hyper003_G_iter`). On-time rates:
  `timing.csv` (`by=all`, `on_time_requested`) of
  `HG/adherence/sanity_tables_<v>` (the first 10,240 grid prompts:
  `run_adherence_healthgym.py --max-prompts 10240`, then `run_adherence.py --runs`) and
  of `HG/adherence/sanity_permuted_tables_<v>` (the same run scored against other
  prompts: `permute_adherence_run.py`, then `run_adherence.py --runs`), for `<v>` =
  `s42` (final generator) and `s42_stage1`. Repeated categorical values:
  `HG/checks/gens_<v>/healthgym_conditioned/generation_1000.json`
  (`generate_datasets_healthgym.py`, one dataset of 1,000 patients), `collapse`,
  `datasets`, `categorical_duplicate_share`.
- Other numbers: `paper_values/text_values.csv`.
  - Step budget (Section S5.3): passes over each labeled snapshot, `max_steps` times
    `batch_size` over `train_n` of each run's `run.json` (`run_prognosis.py`) in
    `runs/real` and, at 1K and 100K, in the three synthetic arms of `runs/`.
  - Budget check (Section S5.3): the real arm trained 1,024 epochs of its labeled
    snapshots (`runs_real_epochs/real`, steps 1,024 times `train_n` over
    `batch_size` rounded up) against the step budget (`runs/real`, `max_steps`); its
    AUROC gain, `groups_auroc.csv` of `stats_epochs` minus that of `stats` (`arm=real`);
    the labels with real data that change, `contrasts_auroc.csv` of the two.
  - Exact copies in one release (Sections 6.4 and S8.5): the largest `exact_max` of
    `privacy/p2_matches.csv` (TD, HG and the paper's arms; `G1R/privacy` for
    gamma 1).
