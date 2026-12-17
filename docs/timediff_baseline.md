# TimeDiff baseline: changes to the reference implementation

TimeDiff ([Tian et al., 2024](https://doi.org/10.1093/jamia/ocae229), JAMIA,
doi 10.1093/jamia/ocae229; code at
[MuhangTian/TimeDiff](https://github.com/MuhangTian/TimeDiff), where the model is
called ETDiff) is a diffusion model for mixed-type EHR time series. It runs
Gaussian diffusion on the numerical channels and multinomial diffusion on the
categorical ones, with a bidirectional LSTM denoiser (their `RNN`), and trains with
Accelerate, Adam and an EMA copy of the weights. We use it as a conditioned
baseline. This document lists every change we made to it, why, and its effect.

TimeDiff's repository has no licence, so none of its code is in ours.
`third_party/fetch_timediff.sh` clones it at commit `811e22d` into
`third_party/TimeDiff/`, which git ignores. The adapter,
`ct_patientflow/timediff.py`, checks four core files of the clone by SHA-256
(`models/ETDiff/mixed_diffusion.py`, `blocks.py`, `et_diff.py`, `utils.py`) and
imports from them. Their files are never edited, copied or patched: their loss,
sampler and trainer run unchanged.

TimeDiff generates fixed-length series with no conditioning and no static
features. Our ALS cohort has static and temporal features, patients have between
1 and 31 visits, and the comparison needs event conditioning. Most changes below
follow from that, or from putting both models on the same data and the same
training budget.

The hyperparameters are not among the changes. The baseline runs at TimeDiff's
own values: those its paper reports, and its script's where the paper gives none.
We did no tuning.

## Files

| File | Role |
|---|---|
| `third_party/fetch_timediff.sh` | Clones TimeDiff at the pinned commit; run again, it checks the clone |
| `ct_patientflow/timediff.py` | The adapter: source check, data layout, condition channels, model, loading and sampling |
| `train_notebooks/train_timediff.py` | Trains the model with their `ETDiff` trainer |
| `evaluation_notebooks/generate_datasets_timediff.py` | Generates the datasets of the arm `timediff_conditioned` |
| `evaluation_notebooks/run_adherence_timediff.py` | Adherence on the event-prompt grid and the prompt sets, scored by `run_adherence.py` |
| `tests/test_timediff.py`, `tests/test_generate_timediff.py` | The checks below, with TimeDiff cases in four other test files |

## Data layout

Each patient is one tensor of 41 channels by 31 visits, the longest trajectory in
the data:

- the 28 static features (3 continuous, 25 categorical with 3 to 8 classes), each
  repeated at every visit;
- the 13 temporal features: the items P1-P12 (6 classes each) and the visit date
  `medianDate`.

Values are those of our data module: class codes, and continuous values scaled to
[0, 1]. Visits past a patient's length are zero, which is class 0 for the items.
Their `MixedDiffusion` gets `channels` = 78 (41 data channels + 37 categorical
ones). The denoiser outputs 172 columns (4 continuous channels + 168 one-hot
columns) and reads 178 (those plus the 6 condition channels). Its hidden size is
312 per direction, and the model has 4,081,196 parameters.

## Changes that affect the comparison

The effect column says which way the change moves the baseline's own results, so
changes that favour it can be told apart from changes that constrain it.

| # | Component | Change | Why | Effect |
|---|---|---|---|---|
| 1 | Conditioning | 6 condition channels are appended to the denoiser's input at every diffusion step: per event (C1-C5), a channel that is 1 at the visit where the event first occurs, and a channel that is 1 at each visit that exists. They are never noised, predicted or in the loss; their loss and sampler run unchanged. Sampling is direct conditional sampling | TimeDiff has no conditioning, and adherence needs it. The channels carry what our model is given: the events at their visits, and the length | Required |
| 2 | Sequence length | Every patient is padded to 31 visits with the data module's zeros (class 0 for the items). No loss mask, as in their method | Their model needs one fixed length: `forward` asserts it | Constrains |
| 3 | Static features | Repeated at every visit, and read back as the mean over the visits (continuous) or the most frequent class (categorical, ties to the smallest code) | TimeDiff has no static input. Their supplement (B.7) adds age this way, a repeated channel read back as its mean, built by their preprocessing | Constrains |
| 4 | Channel arithmetic | The one-hot width is the sum of the class counts, and `channels` is the data channels + the categorical ones. Their `reverse_normalize` is applied to the continuous channels only | Their script's widths, `channels + len(categorical_cols)`, equal the one-hot width only when every categorical is binary, as all of theirs are. Their `reverse_normalize` would rescale class codes; on binary codes it is the identity | Required |
| 5 | Training length | 132,000 steps of 2 batches of 32 patients, our conditioned model's step count (3,000 epochs of 44 batches of 64). That is about 6,140 passes over the 1,370 training patients | Their paper gives no step count, and their script defaults to 700,000. Matched to our model | Neutral |
| 6 | Data | Our data module's encoding, split, patients and codes; generated patients are decoded by the same module | Both models read the same build, and their output goes through the same evaluation code | Required |
| 7 | Training examples | All 1,370 full trajectories of the training split, single-visit patients included: the same pool the prompts are drawn from. Our conditioned model trains on the prefixes of 1,034 of them, since a single-visit patient gives no prefix | TimeDiff's way of training: one series per patient | Helps |

Item 1 is the only change to TimeDiff's method. A small module wraps their `RNN`
and appends the current condition to its input; a subclass of their
`MixedDiffusion` overrides only `forward`, which splits the condition from the
data, and `sample`, which takes the condition. Both hand it to the wrapper and
call their own methods. The condition
is a plain attribute, set for one call and cleared after it, so it is in no
checkpoint and no EMA copy. With no condition channel the model is TimeDiff bit
for bit (V2 below). TimeDiff has no guidance, so its samples come from the
condition alone.

Item 3 lets generated statics drift over the visits. Each generated dataset
records the drift in its `generation_{n}.json`: the share of patients with a
categorical static that is not constant over the visits, and the mean
within-patient standard deviation of each continuous static.

## Smaller changes

These are choices among TimeDiff's own settings, ports and guards. None of them
favours either model.

- **Their paper's values over their script's.** Where TimeDiff's paper (A.4.2)
  and their `etdiff_train.py` differ, we use the paper's: λ 0.01 (script 0.8),
  2 layers (script 3), a bidirectional LSTM (script off). The rest are the same in both:
  learning rate 8e-5, Adam β (0.9, 0.99), batch 32, gradient accumulation 2, EMA
  decay 0.995 updated every 10 steps, 1,000 diffusion steps, cosine schedule,
  embedding 64, time embedding 256, no dropout, no mixed precision.
- **Hidden size.** 312: the expression `(channels + number of categoricals) * 4`
  that their training script (`etdiff_train.py`) uses for the mixed model on
  MIMIC-III, MIMIC-IV and its other datasets but eICU, evaluated on our data
  (78 × 4). Their paper states the same
  four-times rule for its baselines (supplement A.4.3).
- **Checkpoints.** Their trainer saves every `sample_every` steps, which their
  script sets to 10. Ours saves every 10,000 steps and at the end, each save
  overwriting the last. Sampling uses the EMA weights, as theirs does.
- **Loss log.** Their trainer logs the loss through `wandb.log`, at most once a
  minute. A small logger passed in its place writes those values to
  `losses_{name}.csv` with the trainer's step, so `et_diff.py` runs unchanged.
- **Dataset.** Our own `Dataset` replaces their `TimeSeriesDataset`, which caches
  to `data/datasets/<name>` under the working directory and reuses that cache
  when present, so it can read stale data. Ours normalises with their
  `replace_nan_with_mean` and `normalize_data` and writes nothing to disk.
- **Seeding.** As their `seed_everything` (Python, NumPy, torch, cuDNN
  deterministic and no benchmark), through Lightning's `seed_everything` plus the
  two cuDNN flags. Their sampler draws from torch's global generators; we seed
  them per batch inside `torch.random.fork_rng`, from seeds recorded with each
  output.
- **Dependencies.** Their `requirements.txt` pins torch 2.0.1 but neither
  `ema-pytorch` nor `accelerate`. We pin `ema-pytorch==0.2.3`, the last release
  before their pinned stack. Its EMA warm-up applies: the EMA copy follows the
  weights for the first 100 steps, and its decay then rises to 0.995 within about
  3,000 steps. We pin `accelerate==1.4.0`, which runs their `Accelerator` call.
- **NaN guard.** Their `normalize_data` divides by max − min, so a constant
  continuous channel would become NaN. Our dataset refuses one. None of ours is
  constant.
- **Input guards.** Encoding refuses a category code outside the feature's
  classes, a length outside 1-31, and non-zero values past a patient's length.
- **Source pinning.** The clone is checked by SHA-256 and appended to
  `sys.path`, never put first, where its top-level `models`, `data`, `evaluate`
  and `helpers` would shadow other packages. Each imported module must lie inside
  the clone. `TIMEDIFF_DIR` points the adapter at a clone elsewhere.

## How to read the results

- **Guidance.** TimeDiff samples from its condition alone. Compare its adherence
  with our model's both without guidance (γ 1) and at γ 4, the guidance strength
  of the conditioned datasets. In prognosis, its datasets are compared with the
  `conditioned_random` datasets, which were generated at γ 4.
- **Grid latents.** The adherence grid samples each prompt 5 times. For our
  model the 5 "latents" are latent pairs shared by all the prompts; for TimeDiff
  they are 5 independent noise draws per prompt. Per-latent tables mean different
  things for the two models.
- **Support bins.** The grid tables of `run_adherence.py --runs` bin each request
  by its support in our conditioned model's training examples (prefixes), not in
  TimeDiff's (full trajectories).
- **Training examples (item 7).** TimeDiff trains on the very trajectories the
  prompts are drawn from, while our model trains on the prefixes of 1,034 of
  them. This matters most for the prompt set of training patients and for
  utility. The arm `conditioned_random_full`, our conditioned model trained on
  full trajectories, compares the two on the same kind of training examples.
- **Paired prompts.** Dataset j of size n of `timediff_conditioned` has the same
  prompts (events, visits and lengths) as dataset j of `conditioned_random`, so
  the two arms can be compared dataset by dataset.

## Reproduction

`scripts/09_timediff.sh` runs every step below with the paper's settings, after
`scripts/01_build_data.sh` to `04_prognosis.sh` and `08_full_trajectories.sh`
(whose arms the contrasts compare with); `DRY_RUN=1` prints its commands. In the
steps, `$BUILD` is the data build (`$CT_PFLOW_DATA/builds/backfill`), `$T` the
baseline's folder (`$CT_PFLOW_RESULTS/timediff`) and `$GENS` the folder of the
paper's generated datasets (`$CT_PFLOW_RESULTS/gens/20_datasets`).

1. Fetch TimeDiff, and install the package with its dependencies:

   ```bash
   bash third_party/fetch_timediff.sh
   pip install -e ".[experiments,timediff]"
   ```

2. Train for 132,000 steps, our conditioned model's step count. The script refuses
   to overwrite its outputs: `timediff_s42.pt` (their trainer's checkpoint),
   `config_s42.json` (the settings, the channel layout, the data's `min` and `max`,
   the TimeDiff commit and the SHA-1 of the code) and `losses_s42.csv`. The paper
   uses seed 42; other seeds train the same way (`--name s1 --seed 1`).

   ```bash
   python train_notebooks/train_timediff.py --seed 42 --steps 132000 \
       --data-dir $BUILD --out-dir $T/models --name s42
   ```

3. Generate 20 datasets per size from the prompts of `conditioned_random` (the
   script makes one call per size). They go to
   `$GENS/timediff/timediff_conditioned/TIMEDIFF_NUM_EXAMPLES={n}.pkl`, with
   `generation_{n}.json` (provenance, noise seeds, static drift). Each patient is
   decoded by the data module of the build the model trained on.

   ```bash
   python evaluation_notebooks/generate_datasets_timediff.py --models-dir $T/models \
       --version s42 --sizes 1000 2000 5000 10000 25000 50000 75000 100000 \
       --num-datasets 20 --seed 42 --batch-size 4096 --gens-dir $GENS/timediff
   ```

4. Adherence on the grid of 161,050 prompts (805,250 trajectories), then its tables with the unchanged
   `run_adherence.py --runs` (given several runs, it also writes pooled tables);
   then the prompt sets: the real training and test patients (50 draws each) and
   the no-event prompt (10,000 draws), with the seed of our model's runs:

   ```bash
   A="--models-dir $T/models --version s42 --batch-size 4096 --detector event_definition"
   python evaluation_notebooks/run_adherence_timediff.py $A --seed 42 \
       --out-dir $T/adherence/grid_s42
   python evaluation_notebooks/run_adherence.py --runs $T/adherence/grid_s42 \
       --detector event_definition --data-dir $BUILD \
       --tables-dir $T/adherence/tables_s42
   python evaluation_notebooks/run_adherence_timediff.py $A --prompts train test \
       --latents 50 --seed 20261124 --tables-dir $T/adherence/real_prompts_s42
   python evaluation_notebooks/run_adherence_timediff.py $A --prompts none \
       --latents 10000 --seed 20261124 --tables-dir $T/adherence/no_event_s42
   ```

5. Prognosis at the eight sizes, with the switches and step budget of our paper's
   runs (the defaults of `run_prognosis.py`), then the summary and the paired
   contrasts. `compare_prognosis.py` needs the runs of the arms it compares in its
   `--out-dir`: the script links `real`, `unconditioned`, `conditioned_random`,
   `conditioned_stratified` and `conditioned_random_full` into `$T/runs`. The
   contrasts with `real` and `conditioned_random` are Holm-adjusted over the 5 tasks
   × 8 sizes; the one with `conditioned_random_full` (10K only) and the one with
   `unconditioned` go to their own `--stats-dir`, since every call writes the same
   file names. Every call takes the bootstrap settings of `scripts/common.sh`
   (200,000 replicates and seed 20261124, the defaults).

   ```bash
   python evaluation_notebooks/run_prognosis.py --arm timediff_conditioned \
       --sizes 1000 2000 5000 10000 25000 50000 75000 100000 --seeds 42 \
       --data-dir $BUILD --gens-dir $GENS/timediff --out-dir $T/runs --n-jobs 5
   python evaluation_notebooks/summarize_prognosis.py --out-dir $T/runs \
       --view original --threshold 0.5
   python evaluation_notebooks/compare_prognosis.py --out-dir $T/runs \
       --stats-dir $T/stats/1000_2000_5000_10000_25000_50000_75000_100000/paired \
       --families timediff_conditioned:real timediff_conditioned:conditioned_random \
       --family-sizes 1000 2000 5000 10000 25000 50000 75000 100000
   python evaluation_notebooks/compare_prognosis.py --out-dir $T/runs \
       --stats-dir $T/stats/1000_2000_5000_10000_25000_50000_75000_100000/full \
       --families timediff_conditioned:conditioned_random_full --family-sizes 10000
   python evaluation_notebooks/compare_prognosis.py --out-dir $T/runs \
       --stats-dir $T/stats/vs_unconditioned \
       --families timediff_conditioned:unconditioned \
       --family-sizes 1000 2000 5000 10000 25000 50000 75000 100000
   ```

6. Fidelity of the 10K datasets, the share of rare sequences reproduced at 1K, 10K
   and 100K (`fidelity_reproduction`), privacy at the same sizes (every listed
   size's file must exist, or the script stops with "not found") and detection (on
   the GPU, with `real` and `unconditioned` beside the arm). `--no-withhold`
   publishes the values of 1 to 4 real patients that the paper prints; without it
   they are bounded or withheld.

   ```bash
   F="--data-dir $BUILD --gens-dir $GENS --arms timediff_conditioned --size 10000
      --n-permutations 999 --seed 42 --n-jobs 8 --no-withhold"
   python evaluation_notebooks/evaluate_fidelity.py $F --reproduction-sizes 10000 \
       --out-dir $T/fidelity
   python evaluation_notebooks/evaluate_fidelity.py $F \
       --reproduction-sizes 1000 10000 100000 --out-dir $T/fidelity_reproduction
   python evaluation_notebooks/evaluate_privacy.py --data-dir $BUILD --gens-dir $GENS \
       --out-dir $T/privacy --arms timediff_conditioned --size 10000 \
       --whole-sizes 1000 10000 100000 --seed 42 --n-jobs 4 --no-withhold
   python evaluation_notebooks/detection_score.py --data-dir $BUILD --gens-dir $GENS \
       --out-dir $T/detection --arms real unconditioned timediff_conditioned \
       --datasets 0 1 2 3 4 --folds 5 --seed 42 --epochs 200 --batch-size 128 \
       --device cuda
   ```

Sampling runs TimeDiff's 1,000 denoising steps for every patient; timings depend
on the hardware (the script's header gives the paper's).

## Verification

Twelve checks pin the behaviour the changes above depend on:

| Check | What it guards | Tests |
|---|---|---|
| V1 Pinned source | The clone at `811e22d` is accepted; a changed byte in any core file, a missing clone, or a module imported from outside the clone is refused | `test_timediff.py` |
| V2 TimeDiff untouched | With no condition channel, the adapter's loss, gradients and samples equal plain `MixedDiffusion`'s bit for bit, for the same seed and weights | `test_timediff.py` |
| V3 Layout round trip | On the real data, encoding, normalising, reversing and reading back give the original tensors (codes exact, continuous values within 1e-6) and the same decoded frame; the widths are 41, 78 and 172 and the hidden size 312; an untrained model samples 41 channels by 31 visits | `test_timediff.py` |
| V4 Conditions agree | For every training patient, the condition channels from the data module's events equal those from the prompts of `train.csv`, and the event detector finds each event at the same visit | `test_timediff.py` |
| V5 Paired prompts | The prompt draws equal those of `conditioned_random`, and every generated dataset has the lengths of the file that our paper's matching run read | `test_generate_timediff.py` |
| V6 Condition reaches the denoiser only | Changing the condition changes the denoiser's output, but not the noised input, the noise or the categorical target | `test_timediff.py` |
| V7 A condition can be learnt | On invented data (GPU, about half a minute), at least 95% of samples put the event at the requested visit; with the condition shifted by one visit, at most 20% do | `test_timediff.py` |
| V8 Read-back rules | Mean, most frequent class with ties to the smallest code, the drift report; encoding refuses what the model cannot read | `test_timediff.py` |
| V9 Output contract | Existing outputs are refused; generated frames pass the re-encoding of the prognosis code, have the columns the fidelity code reads, and are generated again from the recorded noise seeds; `run_prognosis.py --counts-only` reads them; the arm is registered in the prognosis and fidelity scripts | `test_generate_timediff.py`, `test_run_prognosis.py`, `test_fidelity.py` |
| V10 Checkpoint reload | Reloaded EMA weights sample as the in-memory EMA model for a fixed seed; sampling leaves the caller's random state as it was; a model trained on another TimeDiff commit is refused | `test_timediff.py` |
| V11 Training budget | Training ends at exactly the requested step, in batches of 32 and the remainder at the end of each pass; the code and data are recorded before training; the settings and the loss log with its steps are written; existing outputs are refused | `test_training_scripts.py` |
| V12 No condition in checkpoints | The state-dict keys are TimeDiff's (the denoiser under the wrapper's `rnn`), no tensor is sized by a batch, and the condition is cleared after training, sampling and a failed call | `test_timediff.py` |

The adherence script's tests (`test_adherence.py`) check that the grid's
conditions follow the grid in order with one seed per batch, that the unchanged
`run_adherence.py --runs` scores each sample against its own prompt, that the
prompt sets keep each prompt with its draw, and that both modes run on the data
build.

Each check fails when the fault it exists to catch is introduced. To run them:

```bash
python -m pytest tests -k "timediff or arm_registry or paper_arms_stay" --tb=no
```

Tests that need the clone skip without it. Those that read the data build read it
in place, assert aggregates only and skip without it; `--tb=no` keeps tracebacks,
which can show values, out of the output. V7 skips without a GPU.
