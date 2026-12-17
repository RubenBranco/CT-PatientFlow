# Health Gym baseline: changes to the reference implementation

Health Gym v1 ([Kuo et al., 2022](https://doi.org/10.1038/s41597-022-01784-7),
Scientific Data, doi 10.1038/s41597-022-01784-7; code at
[NicKuo-ResearchStuff/Health_Gym_AI](https://github.com/NicKuo-ResearchStuff/Health_Gym_AI))
is a Wasserstein GAN with gradient penalty (WGAN-GP) for mixed-type clinical time
series. Its generator turns uniform noise at every step into the data through two
hand-written LSTMs (their `MyLSTM`, a Python loop over the steps), one reading
forward and one reversed, and three linear layers, with a sigmoid on the continuous
columns and a softmax on each categorical block. Its critic reads the continuous
values and a soft embedding of each categorical block (2 dimensions for a binary
feature, 4 otherwise) through two linear layers and a forward and a reversed LSTM,
whose last states give one score. The generator's loss adds a correlation loss: the
distance between the correlation matrix of a fake batch and that of the real data
(`correlation_real`). It trains on a curriculum of increasing lengths: per epoch, per
length, per batch, 5 critic updates on one real batch, then one generator update. We
use it as a conditioned GAN baseline. This document lists every change we made to
it, why, and its effect.

Health Gym's repository is under the MIT licence, and its model is in one notebook,
`Blogs/Blogs003_HandsOn(HealthGymV1)/2025_09_23_WganGp_Example.ipynb`. In its
authors' words, the notebook is an updated version (23 September 2025) of the code
that accompanied the paper. `ct_patientflow/healthgym_v1.py` is a port of the Health
Gym v1 notebook at commit `c538dc9`: its cells 1, 7, 16, 21, 26, 30 and 31 (indices
in the notebook's JSON, from 0), with their names, under their MIT notice. It
leaves out the `seed_all()` calls of those cells, the plotting imports, the
back-transform and schema of their ART data and the module-level
`correlation_real`. The file is pinned by its SHA-256, which a test checks and every
training config records, and is never edited; `ct_patientflow/healthgym.py` adapts
it. The port carries four changes, each tagged inline:

- **PORT-A**: `_gradient_penalty` sizes its interpolation weights and gradients by
  the batch it is given, not by `self.batch_size` (theirs fails on a partial batch).
  Inert here: every batch has 256 patients.
- **PORT-B**: `train` takes an optional budget of generator updates, counts them and
  returns the count.
- **PORT-C**: their `Execute_D004` takes a `device`; theirs calls `.cuda()` at seven
  sites.
- **PORT-D**: `train` reports every `max(1, round(len(loader) / 5))` batches; theirs
  takes `np.mod` by zero for a loader of one or two batches.

`third_party/fetch_healthgym.sh` clones their repository at the same commit into
`third_party/Health_Gym_AI/`, which git ignores. Only check V1b reads it.

Health Gym generates fixed-length series with no conditioning and no static input
(their ART data's Gender and Ethnicity are columns at every step); their notebook's
ART patients all have 60 steps. Our ALS cohort has
static and temporal features, patients have between 1 and 31 visits, and the
comparison needs event conditioning. Most changes below follow from that, or from
putting all models on the same data and the same training budget.

The hyperparameters are not among the changes. The baseline runs at their
notebook's values (cell 35): batch 256, 5 critic updates per generator update,
gradient-penalty weight 10, correlation-loss weight 10, noise width 128, hidden size
128, Adam with learning rate 1e-3 and β (0.9, 0.99). We did no tuning.

## Files

| File | Role |
|---|---|
| `ct_patientflow/healthgym_v1.py` | The port of their notebook, pinned by SHA-256, never edited |
| `ct_patientflow/healthgym.py` | The adapter: design matrix, curriculum loaders, conditioned model, loading and sampling |
| `third_party/fetch_healthgym.sh` | Clones Health Gym at the pinned commit for check V1b; run again, it checks the clone |
| `train_notebooks/train_healthgym.py` | Trains the model with their `train`, in two stages |
| `evaluation_notebooks/generate_datasets_healthgym.py` | Generates the datasets of the arm `healthgym_conditioned` |
| `evaluation_notebooks/run_adherence_healthgym.py` | Adherence on the event-prompt grid and the prompt sets, scored by `run_adherence.py` |
| `evaluation_notebooks/permute_adherence_run.py` | The no-control reference of any saved grid run |
| `tests/test_healthgym.py`, `tests/test_generate_healthgym.py` | The checks below, with Health Gym cases in `test_training_scripts.py` and `test_adherence.py` |

## Data layout

Each patient is TimeDiff's patient tensor (see `docs/timediff_baseline.md`): 41
channels by 31 visits, the 28 static features repeated at every visit, then the 13
temporal ones, with the data module's class codes and continuous values in [0, 1].
The adapter reuses TimeDiff's code for it (`ChannelLayout`, `condition_channels`), so
both baselines read the same tensors and the same conditions.

Each visit is written as a row of their design matrix: the 4 continuous channels,
then a one-hot block per categorical channel (their `build_dtype` order), 172 columns
of which 168 are one-hot. A visit past a patient's length holds the data module's
zeros: `medianDate` 0, the statics repeated, each item block one-hot at class 0, so
no row is all zeros. Each loader row adds the 6 condition channels (item 1): 178
columns.

The generator reads 128 noise channels and the 6 condition channels per visit (134)
and outputs 172 columns. All 37 categoricals have 3 to 8 classes, so each has a
4-dimensional soft embedding in the critic, whose first linear reads 4 + 37 × 4 = 152
columns and the 6 condition channels (158). The generator has 341,932 parameters, the
critic 301,985, and the correlation target is 172 × 172.

## Changes that affect the comparison

The effect column says which way the change moves the baseline's own results, so
changes that favour it can be told apart from changes that constrain it.

| # | Component | Change | Why | Effect |
|---|---|---|---|---|
| 1 | Conditioning | TimeDiff's 6 condition channels per visit (per event C1-C5, a channel that is 1 at the visit where the event first occurs, and one that is 1 at each visit that exists) are appended to their noise at the generator's input, and after the soft embeddings at the critic's first linear. The gradient penalty interpolates the data only, with the batch's condition fixed. The fakes of each critic and generator update take the real batch's conditions (256 each); there is no mismatched-pair term. Sampling is direct conditional sampling | No conditional Health Gym exists, and adherence needs one. A standard conditional GAN ([Mirza & Osindero, 2014](https://arxiv.org/abs/1411.1784)): both networks read the condition, or the generator has no reason to follow it. The condition sits where CA-GAN ([Marchesi et al., 2022](https://arxiv.org/abs/2210.13958)) puts its static label: with the noise, and before the critic's first dense layer | Required |
| 2 | Sequence length | Every patient is padded to 31 visits, the visit-exists channel marking the real ones. Their curriculum of 10, 20, ..., 60 steps is rescaled to 5, 10, 16, 21, 26 and 31 visits (31·k/6). Of the 1,370 training patients, 596, 216, 73 and 28 have at least 5, 10, 16 and 21 visits, fewer than 5 have 26 or more; padded visits are 33% to 83% of a rung's rows | Our longest record has 31 visits, so their 60-step curriculum cannot run. As each of their patients has 60 steps, each of ours has 31: their loader cuts the rows into patients without splicing any | Constrains |
| 3 | Static features | Repeated at every visit, and read back as the mean over the visits (continuous) or the most frequent class (categorical, ties to the smallest code) | Health Gym has no static input; repeating them is how their notebook treats ART's Gender and Ethnicity. TimeDiff's rule, from the same code, so both baselines read statics alike | Constrains |
| 4 | Continuous values | The data module's [0, 1] values; no Box-Cox | They are already scaled to [0, 1], where their Box-Cox and min-max put theirs. A Box-Cox fit here would mostly see padding: 82.9% of the `medianDate` rows (35,205 of 42,470) are padded visits. Not measured: their sigmoid output must fit gaps that are 0 at 18.9% of the real visits, which a Box-Cox might make easier | Neutral |
| 5 | Training length | 132,000 generator updates, as our conditioned model's and TimeDiff's 132,000 steps, in two stages of 66,000 (2,200 epochs of 30 updates). Stage 2 is built through their `LoadPreTrain` from stage 1's checkpoint, with new Adam optimisers, as their 100 + 100 epochs. Each update uses a batch of 256 and follows Health Gym's 5 critic updates on one real batch: 660,000 critic updates, and 33.8M samples generated for the generator updates. Our model and TimeDiff use 64 examples per step. Their own schedule is 200 epochs: 1,200 generator updates on their data | Matched to our conditioned model's step count, as TimeDiff's. A step is a generator update, as in WGAN-GP's algorithm ([Gulrajani et al., 2017](https://arxiv.org/abs/1704.00028)), whose critic updates run inside each iteration. Their 200 epochs would be 6,000 updates here | Helps |
| 6 | Data | Our data module's encoding, split, patients and codes, from the build every model reads (missing Height and Weight take the training patients' mean); generated patients are decoded by the same module | All models read the same build, and their output goes through the same evaluation code | Required |
| 7 | Training examples | All 1,370 full trajectories of the training split, single-visit patients included: the same pool the prompts are drawn from. Our conditioned model trains on the prefixes of 1,034 of them | Their way of training, one series per patient, as TimeDiff's (its item 7) | Helps |
| 8 | Correlation target | As theirs, `correlation_real` is that of the full-length training data and is used at every rung. It is computed once, on the 172 design columns of all 1,370 patients, the padded visits included (82.9% of the rows) and the condition columns not. Theirs is computed on one `drop_last` pass of a shuffled loader, which also advances the shuffle generator | Their target, on our padded patients. All patients, so that the target does not depend on a shuffle | Constrains |
| 9 | Condition per rung | At rung L the condition is cut with the data, to the first L visits: an event that first occurs later is in neither. Of the 3,208 first occurrences of events among the training patients, 77.0%, 95.3% and 99.0% fall within the first 5, 10 and 16 visits | The critic must read a condition that describes the visits it scores | Neutral |

Item 1 is the only change to Health Gym's method. A subclass of their critic
replaces its first linear with one that reads the condition after its input. A
subclass of their `Execute_D004` overrides `__init__` (a generator input of 134, the
conditioned critic, then their `LoadPreTrain` and Adam), `generate_data` (their
noise, then the condition; a condition not shaped (samples, visits, 6) is refused),
`_critic_train_iteration` (splits the condition from the loader's rows, sets it and
calls theirs) and `_generator_train_iteration` (calls theirs and records the losses).
Their `train`, losses, gradient penalty, `Generator` and `MyLSTM` run unchanged. The
condition is a plain attribute of the critic's first linear, so it is in no
checkpoint, and it is cleared however `train` ends. With no condition channel the
model is Health Gym bit for bit from the same weights (V2). Health Gym has no
guidance, so its samples come from the condition alone.

Item 8 leaves a floor at the short rungs: there, even a generator that matches the
data pays a correlation loss against the full-length target, 0.023 at 5 visits,
0.013 at 10 and 0.007 at 16, where a generator with no correlation at all pays 0.072
(each weighted 10). Item 3 lets generated statics drift over the visits; each
generated dataset records the drift in its `generation_{n}.json`, as TimeDiff's do.

## Smaller changes

These are ports, guards and bookkeeping, and their own settings where our data meets
them. None of them favours either model.

- **Curriculum on tensors.** Their `slice_by_len` and design-matrix builder
  (notebook cell 22) work on a dataframe with a `Timestep` column and are not in the
  port. The adapter does the same on tensors: the first L visits of each patient
  (visits < L), one-hot blocks, then their `Execute_C003` loader, unchanged. The
  column layout comes from their `build_dtype`, with the features and class counts
  of the data module in place of their ART schema.
- **Dropped patients.** Their loader drops the last partial batch, so 90 of the 1,370
  patients, a new random set each epoch, are left out of each rung (their notebook:
  44 of 300).
- **Batch order.** All rungs' loaders shuffle from one generator seeded with their
  literal 42, whatever `--seed`: models of other seeds see the same batch order.
- **Seeding.** Once, before anything is built, with their `seed_all` settings
  (Python, NumPy and torch seeded, cuDNN deterministic and no benchmark, TF32 off).
  Their notebook reseeds at the start of 17 of its 53 code cells, among them the one
  that sets up stage 2 (cell 49).
- **Initialisation.** The critic's first linear is replaced after their critic is
  built, so its weights are drawn last: the same seed alone does not give their
  initialisation.
- **Checkpoints.** As their notebook, the generator and critic state dicts are saved
  as two files, which their `LoadPreTrain` reads. Stage 1 is kept as a model of its
  own, `{name}_stage1`, with its own config and loss log, so it can be sampled and
  stage 2 resumed from it.
- **Loss log and prints.** Their `train` only prints. Each generator update also
  writes a row to `losses_{name}.csv`: its stage, step and rung length, the losses
  of the last critic update (D_loss, GP, D_real, D_fake), then G_loss and Corr.
  With 5 batches per rung their `train` prints at every update; the script keeps
  the lines of every `--report-every`-th update. A non-finite loss stops training,
  after its row is written.
- **Resuming.** With `--resume-stage1`, stage 2 starts in a new process from stage
  1's files. Seeded and built as stage 1 was, it replays stage 1's batch order and
  random draws (noise, interpolation weights, correlation-loss thresholds) where an
  unbroken run continues them; the config's `stage2_loaders` says which. Used only if
  a run dies in stage 2.
- **Loading.** The sampling scripts read the generator with `torch.load(...,
  weights_only=True)`. Stage 2 reads stage 1 through their `LoadPreTrain`, a plain
  `torch.load` without `map_location`, so a stage-1 checkpoint saved from CUDA
  reloads only where CUDA is available.
- **Sampling.** The generator is reloaded alone, in eval mode (their networks have
  no dropout or normalisation, so this changes nothing), and samples under
  `no_grad`. Their uniform noise is drawn on the CPU from torch's global generator,
  seeded per batch inside `torch.random.fork_rng` from seeds recorded with each
  output, then moved to the generator's device. Batches of 4,096 prompts.
  Categoricals are read by argmax, as theirs, ties to the first class.
- **Collapse report.** Our addition; it changes nothing generated. Each
  `generation_{n}.json` gives, per dataset and for the real training patients, the
  share of duplicate patients bit for bit and on the categorical features alone (a
  generator's continuous values rarely repeat bit for bit, so the first alone would
  miss a collapse), the classes seen of each categorical feature, the categorical
  duplicate share of a dataset's first 1,370 patients (as many as the training
  set), and the number of distinct prompts. It also samples 1,000 prompts 10 times
  each and gives the share of prompts whose 10 draws are the same patient: a
  conditional GAN can learn to ignore its noise
  ([Isola et al., 2017](https://arxiv.org/abs/1611.07004)).
- **Input guards.** Encoding refuses what TimeDiff's refuses (shared code): a
  category code outside the feature's classes, a length outside 1-31, non-zero
  values past a patient's length. Generation refuses a model whose channel layout
  differs from that of the build it records.

## How to read the results

- **Guidance.** Health Gym samples from its condition alone. Compare its adherence
  with our model's both without guidance (γ 1) and at γ 4, the guidance strength of
  the conditioned datasets. In prognosis, its datasets are compared with the
  `conditioned_random` datasets, which were generated at γ 4.
- **Grid latents.** The adherence grid samples each prompt 5 times. For our model the
  5 "latents" are latent pairs shared by all the prompts; for Health Gym, as for
  TimeDiff, they are 5 independent noise draws per prompt. Per-latent tables mean
  different things for the two models.
- **Support bins.** The grid tables of `run_adherence.py --runs` bin each request by
  its support in our conditioned model's training examples (prefixes), not in
  Health Gym's (full trajectories).
- **Training examples (item 7).** As for TimeDiff, the arm
  `conditioned_random_full`, our conditioned model trained on full trajectories,
  compares the models on the same kind of training examples. This matters most for
  the prompt set of training patients and for utility.
- **Paired prompts.** Dataset j of size n of `healthgym_conditioned` has the same
  prompts (events, visits and lengths) as dataset j of `conditioned_random` and of
  `timediff_conditioned`, so the three arms can be compared dataset by dataset.
- **No-control reference.** `permute_adherence_run.py` copies a saved grid run with
  its trajectories moved among the prompts by a derangement (a permutation that
  moves every one, drawn from a seed), and the unchanged `run_adherence.py --runs`
  scores the copy: each trajectory against another prompt's request. That is the
  adherence of a model that generates as the run's model does but ignores its
  prompts. It applies to any saved grid run, ours, TimeDiff's or Health Gym's; the
  paper's are those of the checks in step 5 of the reproduction. The informative
  measure is on-time, the event at the requested visit. Occurrence, the event
  anywhere, stays near the grid's event base rate (about 0.61, more for a model
  that adds unrequested events), since a trajectory made for another prompt usually
  holds the requested event. In the copy's tables, `latent` is that of the prompt,
  not of the trajectory scored against it.
- **Visit gaps.** `medianDate`, the gap since the previous visit, is exactly 0 at
  each patient's first visit (18.9% of the real visits). Their generator's sigmoid
  never outputs exactly 0, which may show in the fidelity of the intervals.

## Reproduction

`scripts/10_healthgym.sh` runs every step below with the paper's settings, after
`scripts/09_timediff.sh` (whose arm the contrasts compare with); `DRY_RUN=1` prints
its commands. In the steps, `$BUILD` is the data build
(`$CT_PFLOW_DATA/builds/backfill`), `$H` the baseline's folder
(`$CT_PFLOW_RESULTS/healthgym`) and `$GENS` the folder of the paper's generated
datasets (`$CT_PFLOW_RESULTS/gens/20_datasets`).

1. Install the package with its experiment dependencies (the port imports SciPy).
   Fetching Health Gym is needed only for check V1b:

   ```bash
   pip install -e ".[experiments]"
   bash third_party/fetch_healthgym.sh
   ```

2. Train for 132,000 generator updates in two stages of 66,000. The script writes
   two models, `s42_stage1` after stage 1 and `s42` after stage 2, each as four
   files: `healthgym_s42_G.pt` and `healthgym_s42_D.pt` (their generator and critic
   state dicts), `config_s42.json` (the settings, the layout, the loaders, the
   Health Gym commit, the port's SHA-256, the build's SHA-1, the SHA-1 of the code,
   the device and the times; the final one holds stage 1's) and `losses_s42.csv`. It
   refuses to start if any of the eight files exists. If the run dies in stage 2,
   delete the files of `s42` it left (the script names them), then run the same
   command with `--resume-stage1`.

   ```bash
   python train_notebooks/train_healthgym.py --seed 42 --generator-steps 132000 \
       --data-dir $BUILD --out-dir $H/models --name s42 --device cuda \
       --progress-every 100 --report-every 1000
   ```

   In a 200-update smoke on an RTX 3090 Ti, an update took about 0.46 s (0.25 s to
   0.73 s by rung, the longer rungs slower): about 17 hours for 132,000. The smoke
   shared the GPU, so these are upper bounds. Their LSTMs loop over the visits in
   Python, which keeps the GPU busy with small kernels: beside the smoke, TimeDiff's
   sampling batches took 101 s instead of 56 s. Train it on a GPU of its own.

3. The paper's model is `s42_stage1`, the last model saved before the second stage
   diverged: late in stage 2 the critic's gradient penalty jumps by three orders of
   magnitude (`losses_s42.csv`), and the checks of step 5 show what this does to
   the generator (the paper's supplement gives the numbers). Generate 20 datasets
   per size from it, with the prompts of `conditioned_random` (the script makes one
   call per size). They go to
   `$GENS/healthgym/healthgym_conditioned/HEALTHGYM_NUM_EXAMPLES={n}.pkl`, with
   `generation_{n}.json` (provenance, noise seeds, static drift, collapse report).
   Each patient is decoded by the data module of the build the model trained on.

   ```bash
   python evaluation_notebooks/generate_datasets_healthgym.py --models-dir $H/models \
       --version s42_stage1 --sizes 1000 2000 5000 10000 25000 50000 75000 100000 \
       --num-datasets 20 --seed 42 --batch-size 4096 --gens-dir $GENS/healthgym
   ```

   Sampling is one generator pass per batch. Decoding, about 3 ms per patient in the
   data module, dominates: about 4-5 hours for the 5.36M patients of all eight
   sizes.

4. Adherence of `s42_stage1` on the grid of 161,050 prompts (805,250 trajectories), its tables with the
   unchanged `run_adherence.py --runs`, and the prompt sets: the real training and
   test patients (50 draws each) and the no-event prompt (10,000 draws), with the
   seed of our model's runs:

   ```bash
   A="--models-dir $H/models --version s42_stage1 --batch-size 4096
      --detector event_definition"
   python evaluation_notebooks/run_adherence_healthgym.py $A --seed 42 \
       --out-dir $H/adherence/grid_s42_stage1
   python evaluation_notebooks/run_adherence.py --runs $H/adherence/grid_s42_stage1 \
       --detector event_definition --data-dir $BUILD \
       --tables-dir $H/adherence/tables_s42_stage1
   python evaluation_notebooks/run_adherence_healthgym.py $A --prompts train test \
       --latents 50 --seed 20261124 --tables-dir $H/adherence/real_prompts_s42_stage1
   python evaluation_notebooks/run_adherence_healthgym.py $A --prompts none \
       --latents 10000 --seed 20261124 --tables-dir $H/adherence/no_event_s42_stage1
   ```

5. The checks of the generator after each stage, behind the supplement's account of
   the divergence, for `M` = `s42` and `s42_stage1`: adherence on the first 10,240
   grid prompts (`sanity_M`) and its tables; the no-control reference of that run,
   its trajectories moved among the prompts by a derangement drawn from seed 42
   (`permute_adherence_run.py`), so that each is scored against another prompt's
   request (`sanity_permuted_M`), and its tables; and 1,000 patients generated on
   the CPU, whose `generation_1000.json` holds the collapse report (the share of
   patients that repeat another's categorical values). The CPU run gives the
   recorded patients: the sampler's noise differs between devices.

   ```bash
   for M in s42 s42_stage1; do
     python evaluation_notebooks/run_adherence_healthgym.py --models-dir $H/models \
         --version $M --batch-size 4096 --detector event_definition --seed 42 \
         --max-prompts 10240 --out-dir $H/adherence/sanity_$M
     python evaluation_notebooks/permute_adherence_run.py \
         --run $H/adherence/sanity_$M --seed 42 --max-prompts 10240 \
         --out-dir $H/adherence/sanity_permuted_$M
     for run in sanity sanity_permuted; do
       python evaluation_notebooks/run_adherence.py --runs $H/adherence/${run}_$M \
           --detector event_definition --data-dir $BUILD \
           --tables-dir $H/adherence/${run}_tables_$M
     done
     CUDA_VISIBLE_DEVICES= python evaluation_notebooks/generate_datasets_healthgym.py \
         --models-dir $H/models --version $M --sizes 1000 --num-datasets 1 \
         --seed 42 --batch-size 4096 --gens-dir $H/checks/gens_$M
   done
   ```

6. Prognosis, its summary and paired contrasts, fidelity, privacy and detection run
   as steps 5 and 6 of `docs/timediff_baseline.md`, with the arm
   `healthgym_conditioned`, prognosis `--gens-dir $GENS/healthgym` and `$H` in place
   of `$T`. The script also links `timediff_conditioned` into `$H/runs`, and the
   paired call computes the families `healthgym_conditioned:real`,
   `healthgym_conditioned:conditioned_random` and
   `healthgym_conditioned:timediff_conditioned`, Holm over the 5 tasks × 8 sizes.

## Verification

Fourteen checks pin the behaviour the changes above depend on:

| Check | What it guards | Tests |
|---|---|---|
| V1 Pinned source | The port's SHA-256. V1b, with the clone: at commit `c538dc9` and the notebook's SHA-256, the port's code is their cells but for the lines left out and the PORT-tagged lines, each listed | `test_healthgym.py` |
| V2 Health Gym untouched | With no condition channel, the critic and generator losses, the gradients, the samples and 9 updates of their `train` equal plain `Execute_D004`'s bit for bit, for the same seed and weights | `test_healthgym.py` |
| V3 Layout round trip | On the real data, design matrix, read-back and decoding give the original tensors (codes exact, continuous values within 1e-6) and the same frame; widths 31 × 172, 158 (152 + 6) at the critic's first linear and 6 condition channels; 341,932 and 301,985 parameters; every block one-hot, padded visits at class 0 | `test_healthgym.py` |
| V4 TimeDiff's inputs | On the real data, every training patient's condition channels equal TimeDiff's, the one-hot blocks its codes and the continuous columns its values; each rung's batches are 256 whole patients | `test_healthgym.py` |
| V5 Paired prompts | a) The prompt draws and noise seeds are TimeDiff's own functions; each dataset is sampled from its draw, batch b with its seed; b) every generated dataset has the lengths of the file that our paper's matching run read | `test_generate_healthgym.py` |
| V6 Condition reaches both networks | Changing the condition changes the generator's output and the critic's score; the gradient penalty is taken with respect to the data alone, the condition fixed; the correlation loss reads the 172 data columns; a misshaped or missing condition is refused | `test_healthgym.py` |
| V7 A condition can be learnt | On invented data, at small widths, on the CPU (about a minute and a half), at least 90% of samples put the event at the requested visit; with the condition shifted by one visit, at most 20% do | `test_healthgym.py` |
| V8 Read-back rules | TimeDiff's rules (mean, most frequent class with ties to the smallest code); within a block, equally likely classes read as the first | `test_healthgym.py` |
| V9 Output contract | a) Existing outputs are refused; generated frames pass the re-encoding of the prognosis code (a frame that fails stops the run before anything is written), have the columns the fidelity code reads, and are generated again from the recorded noise seeds; b) `run_prognosis.py --counts-only` reads them; the arm is registered in the prognosis, summary and fidelity scripts | `test_generate_healthgym.py`, `test_run_prognosis.py`, `test_compare_prognosis.py`, `test_fidelity.py` |
| V10 Checkpoint reload | The reloaded generator samples as the in-memory one for a fixed seed; sampling leaves the caller's random state as it was | `test_healthgym.py` |
| V11 Training budget | Two stages of half the requested updates, 5 critic updates before each generator update, new Adam optimisers at stage 2 through their `LoadPreTrain`; at the defaults, 30 updates per epoch and 2,200 epochs per stage; one loss row per update; code and data recorded and the seed set once, before anything is built; existing outputs refused; a resumed stage 2 replays stage 1's batches and draws and refuses a stage 1 of other settings; a 20-update smoke on the build writes what `load_trained` reads | `test_training_scripts.py` |
| V12 No condition in checkpoints | The state-dict keys and shapes are their networks' (the generator's input and the critic's first linear 6 wider); the condition is cleared after training, sampling and a failed call | `test_healthgym.py` |
| V13 GAN health | A non-finite loss stops training; the gradient penalty and the critic's scores are read from the loss log of the GPU runs | `test_training_scripts.py` |
| V14 Collapse report | Duplicates bit for bit and on categorical codes, classes seen, distinct prompts, the size-matched duplicate share and the noise-use draws are those recorded in `generation_{n}.json` | `test_generate_healthgym.py` |

V13's thresholds are read from the runs, not tested. The adherence tests
(`test_adherence.py`) check that the grid's conditions follow the grid in order with
one seed per batch, that the unchanged `run_adherence.py --runs` scores each sample
against its own prompt, that the prompt sets keep each prompt with its draw, and
that both modes run on the data build. For the no-control reference, they check that
every trajectory moves once, by a derangement drawn uniformly from the seed, that
the identity permutation gives the run's tables byte for byte, and that a
permutation scores each request against another prompt's trajectory.

Each tested check fails when the fault it exists to catch is introduced. To run
them:

```bash
python -m pytest tests -k "healthgym or permuted or derangement or identity_reproduces or arm_registry or arm_tuples or paper_arms_stay" --tb=no
```

V1b skips without the Health Gym clone and V4 without TimeDiff's. Tests that read
the data build read it in place, assert aggregates only and skip without it; V5b
skips until Health Gym's datasets exist. `--tb=no` keeps tracebacks, which can show
values, out of the output.
