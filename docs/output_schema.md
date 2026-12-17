# Output schema of the prognosis runs

`evaluation_notebooks/run_prognosis.py` trains one prognostic classifier per run (an arm,
task, size, dataset and seed) and writes its predictions and records;
`summarize_prognosis.py` and `compare_prognosis.py` read them. This file describes that
contract. The root is `--out-dir` (default `$CT_PFLOW_RESULTS/runs`, see
`ct_patientflow/paths.py`).

## Layout

`<out_dir>/<arm>/task=<k>/size=<n>/ds=<j>/seed=<s>/`

- `arm`: the paper's main arms `real`, `unconditioned`, `conditioned_random`,
  `conditioned_stratified`, and the further arms of the paper (`FURTHER_ARMS` in
  `run_prognosis.py`; section "Further arms" below).
- `k` in 1..5: the endpoint (C1 to C5).
- `n`: the synthetic training set size (1000, 2000, 5000, 10000, 25000, 50000, 75000,
  100000). For the real-sized arms (`real`, `oversample`), `n` is the string `real` and
  `--sizes`/`--datasets` are ignored.
- `j`: the dataset index (0..19) within the generated pickle (for `bootstrap` and
  `jitter`, the index of the drawn cohort); 0 for the real-sized arms.
- `s`: the classifier's training seed (42 for synthetic arms; 42 and 1-9 for the
  real-sized arms).

Each run directory holds `predictions.parquet`, `run.json` and `classifier.pt`. A run is
complete only when `run.json` exists: it is written last, atomically (to `run.json.tmp`,
then renamed), and an interrupted run is redone on the next call.

## Generated datasets read by each arm

Relative to `--gens-dir` (default `$CT_PFLOW_RESULTS/gens/20_datasets`); `GENS_FILES` in
`run_prognosis.py`. Each pickle holds a list of 20 patient frames.

| Arm | Pickle (under the arm's generation folder) |
|---|---|
| `unconditioned` | `UNCONDITIONED_NUM_EXAMPLES={n}.pkl` |
| `conditioned_random`, `conditioned_random_full`, `conditioned_random_g1` | `conditioned_oversample/CONDITIONED_UNBIASED_NUM_EXAMPLES={n}.pkl` |
| `conditioned_stratified`, `conditioned_stratified_full` | `conditioned_strat_oversample/CONDITIONED_UNBIASED_NUM_EXAMPLES={n}.pkl` |
| `timediff_conditioned` | `timediff_conditioned/TIMEDIFF_NUM_EXAMPLES={n}.pkl` |
| `healthgym_conditioned` | `healthgym_conditioned/HEALTHGYM_NUM_EXAMPLES={n}.pkl` |

The generation folder of each arm is passed as `--gens-dir` (the run scripts in
`scripts/` give the paper's). Next to each pickle, `generation_{n}.json` records the
arguments, model, data build and code that made it.

## Further arms

Every classifier trains the task's step budget `max_steps` (`run_prognosis.py`), as the
main arms do. Random draws use `numpy.random.default_rng(key)`, and each key starts with
a constant per purpose, so no two purposes share a key.

- `real_plus_<X>` (X a synthetic main arm): the real arm's training snapshots, then those
  of dataset `j` of arm X, each built exactly as its arm builds it alone; temporal tensors
  zero-padded to the longer of the two. `n` = X's size. Batch size
  clip((1,370 + n) // 50, 64, 1024).
- `bootstrap`: `n` training patients drawn uniformly with replacement from the 1,370
  training patients, key `[1, n, j]` (the same cohort for every task); the training set is
  each drawn patient's snapshots of the real arm's training set, with multiplicity. Batch
  size clip(n // 50, 64, 1024).
- `jitter`: the `bootstrap` set of the same (`n`, `j`), with label-preserving noise on each
  snapshot's inputs, key `[2, n, j, k]`. Within each prefix, each item code strictly
  between the bounds (scores 1-3) moves one point down or up with probability 0.1 each;
  items at a bound and missing items stay as they are; each gap in days but the first
  visit's is multiplied by exp(e), e ~ N(0, 0.1^2); each static continuous feature (scaled
  to [0, 1]) gets N(0, (0.1 x its SD over the training patients)^2), clipped to its range.
  Categoricals and padding are unchanged. Batch size as `bootstrap`.
- `oversample` (real-sized): the real arm's training snapshots, then positive snapshots
  drawn with replacement until positives equal negatives, key `[3, k, s]`. Batch size 64.
  The class prior changes, so its probabilities are not calibrated.
- `conditioned_{random,stratified}_full`: as the parent arm, from the conditioned model
  trained on full trajectories (Section S2.6 of the paper).
- `conditioned_random_g1`: as `conditioned_random`, sampled with guidance scale 1 (the same
  prompts and noise as the scale-4 datasets).
- `timediff_conditioned`, `healthgym_conditioned`: the datasets of the conditioned
  baselines (`docs/timediff_baseline.md`, `docs/healthgym_baseline.md`). Dataset `j` of
  size `n` has the prompts of `conditioned_random`'s dataset `j`. Built as
  `conditioned_random`, batch size as the conditioned arms.

The step-budget check of the paper (Section S5.3) trains the `real` arm for a fixed number
of epochs instead (`--real-epochs 1024`, real arm only): `run.json` then records `epochs`
and a null `max_steps`. Its runs go to their own folder (`runs_real_epochs`), never to the
default one.

## `predictions.parquet`

One row per snapshot of the test set of task k (`BrainteaserDataModule`), in dataset
order.

| column | dtype | meaning |
|---|---|---|
| `patient_ref` | int64 | the patient's `REF` in `test.csv` |
| `prefix_len` | int64 | number of snapshots in the prefix window |
| `label` | int8 | 0/1: endpoint within 180 days |
| `prob` | float64 | the classifier's predicted probability |
| `in_unified` | bool | True if the patient is in the `BrainteaserDataModuleWithEvents` test set of task k (False for a patient whose endpoint item is missing at every snapshot) |

Views:
- **unified**: the rows with `in_unified`, for every arm (the paper's test set);
- **original**: the test set each arm used in the submitted version: `real` the rows with
  `in_unified`, synthetic arms all rows.

## `classifier.pt`

The trained classifier's `state_dict`, saved from the CPU. To reload it, build
`PrognosticNetwork(n_temporal, num_static_features=n_static)` (`ct_patientflow/metrics.py`,
hidden size 256) with both counts taken from the task's test set as
`run_prognosis.build_test_set` builds it (same data and switches as the run), then
`load_state_dict`. Scored with `predict_proba(model, test_ds, batch_size, device="cuda")`
at the run's `batch_size`, its probabilities equal `prob` exactly; on the CPU or at
another batch size they differ by up to about 1e-4 (floating-point rounding).

## `run.json`

```json
{
  "arm": "conditioned_random", "task": 1, "size": 1000, "dataset": 0, "seed": 42,
  "epochs": null, "max_steps": 73728, "batch_size": 64,
  "train_n": 2333, "train_pos": 456, "train_prevalence": 0.195,
  "n_train_all_missing_item": 6,
  "test_n_legacy": 395, "test_n_unified": 395,
  "gens_file": ".../conditioned_oversample/CONDITIONED_UNBIASED_NUM_EXAMPLES=1000.pkl",
  "exclude_static_features": ["NIV", "PEG", "Tracheostomy"], "exclude_censored": true,
  "data_dir": ".../builds/backfill", "data_build_sha1": "...",
  "wall_time_convert_s": 4.3, "wall_time_train_s": 684.8, "wall_time_predict_s": 0.1,
  "started_at": "...", "finished_at": "...",
  "git_commit": "...", "git_dirty": false,
  "code_sha1": {"evaluation_notebooks/run_prognosis.py": "...", "ct_patientflow/metrics.py": "...",
                "ct_patientflow/data.py": "...", "ct_patientflow/augmentation.py": "..."},
  "versions": {"python": "...", "torch": "...", "lightning": "...", "sklearn": "...", "cuda": "...", "cudnn": 0}
}
```

- `real`: `size` = `"real"`, `dataset` = 0, `gens_file` = null,
  `n_train_all_missing_item` = null; it trains the same step budget as every arm.
- `data_dir`, `data_build_sha1`: the resolved data folder and the SHA-1 of its
  `build.json` (null for data without one).
- `code_sha1`: SHA-1 of the files that produce a run (`CODE_FILES` in `run_prognosis.py`),
  so a run made from a working tree with uncommitted changes still names its code.
- `n_train_all_missing_item` (synthetic arms): the number of training snapshots from
  synthetic patients whose endpoint item is missing at every snapshot; the legacy data
  module keeps them, `WithEvents` would drop them. For `real_plus_<X>`, the synthetic
  part's count; null for `bootstrap`, `jitter` and `oversample`.
- Further arms add: `real_plus_<X>`: `n_real_patients` (1,370), `train_n_real`,
  `train_n_synthetic` (their sum is `train_n`); `bootstrap`: `n_real_patients`,
  `bootstrap_key`; `jitter`: those of `bootstrap`, plus `jitter_key` and
  `jitter_magnitudes` (`{"item_step_p": 0.1, "gap_log_sd": 0.1, "static_sd_fraction": 0.1}`);
  `oversample`: `train_n_real` and `oversample_key` (`train_prevalence` = 0.5).

## `train_counts.csv` (`--counts-only`)

`<out_dir>/<arm>/train_counts.csv`, one row per (task, size, dataset), without training:
`arm`, `task`, `size`, `dataset`, `train_n`, `train_pos`, `n_train_all_missing_item`,
`data_dir`, `gens_file`, `exclude_static_features` (space-separated), `exclude_censored`,
and the further arms' fields above. For `oversample` the row is the first seed's draw,
whose counts every seed's draw shares.

## Results of the submitted version (`summarize_prognosis.py --check-against`)

The folder of the submitted version's stored results holds:
- `real_prognostic_metrics.pkl`: `{task (1..5): [5 floats]}`, arm `real`;
- `prognostic_metrics_unconditioned.pkl`, `prognostic_metrics_conditioned_oversample.pkl`,
  `prognostic_metrics_conditioned_oversample_stratified.pkl`: arms `unconditioned`,
  `conditioned_random`, `conditioned_stratified`; float32 arrays of shape (5 tasks,
  8 sizes, 20 datasets), sizes in increasing order.

The values are balanced accuracy at threshold 0.5 on the original view, which the
submitted version reported as AUROC.
