# CT-PatientFlow: Event-Conditioned Generation of Mixed-Type Longitudinal Clinical Data with Flow Matching

<p align="center">
  <img src="docs/assets/ct_pflow_overview.png" alt="CT-PatientFlow Architecture" width="700"/>
</p>

<p align="center">
  <strong>Ruben Branco¹, Marta Gromicho², Mamede de Carvalho², Piero Fariselli³, Sara C. Madeira²</strong>
</p>
<p align="center">
  <sup>1</sup>LASIGE, Faculdade de Ciências, Universidade de Lisboa, Campo Grande, Lisboa, 1749-016, Portugal<br>
  <sup>2</sup>Faculdade de Medicina, Universidade de Lisboa, Av. Prof. Egas Moniz, Lisboa, 1649-028, Portugal<br>
  <sup>3</sup>Department of Medical Sciences, University of Torino, Corso Dogliotti 14, Turin, 10126, Italy
</p>
<p align="center">
  📧 rmbranco [at] fc.ul.pt
</p>

---

## Abstract

Synthetic data could enlarge the small cohorts used to train prognostic models in rare diseases such as Amyotrophic Lateral Sclerosis (ALS). However, generators of mixed-type longitudinal clinical data give little control over when events occur. CT-PatientFlow, a flow matching approach built on PatientFlow, generates static features and visit sequences jointly under events requested at chosen snapshots, using event embeddings and classifier-free guidance. We evaluate control, prognostic utility, fidelity and privacy on 1,520 of 1,560 ALS patients left after preprocessing. Control is precise for prompts copied from real patients (96 to 98% on time) and weaker over all event-snapshot combinations (88%), most of which no patient has. On these, adapted diffusion and GAN baselines place 48 and 59% on time. From 5,000 patients, every CT-PatientFlow cohort has a higher mean AUROC than real-data training on all five endpoints, and none is significantly worse at any size. Unconditioned cohorts gain 0.05 to 0.17 at 100,000 patients (73× the 1,370 training patients), significantly on four endpoints. At that size, the diffusion baseline gains 0.09 to 0.18, not significantly more than unconditioned cohorts. Conditioned cohorts gain significantly on at most one endpoint, or two without guidance, with fewer requests on time. They are closer to real patients than unconditioned cohorts on most fidelity measures but disclose more about training patients, and their membership-inference risk grows with release size. Large synthetic cohorts can improve the AUROC of prognostic models when real patients are few, and whether precise control can add to that gain remains open.

## Overview

CT-PatientFlow generates synthetic patients with mixed-type static features and longitudinal visits, as [PatientFlow](https://github.com/RubenBranco/PatientFlow) does, and lets you request clinical events at chosen visits. It keeps PatientFlow's two variational autoencoders, which map patients to a static and a temporal latent space, and generates in those spaces with two flow matching vector fields trained together.

### Event Conditioning

1. **Prompt**: a sequence of (event type, visit index) pairs, the visit at which each event should first occur, and the number of visits.
2. **Event embedding**: a learned embedding table, shared by both vector fields, maps each event type to a token (with padding, no-event and null tokens).
3. **Static vector field**: adds a sinusoidal encoding of each event's visit to its token, relates the events by multi-head attention and pools them.
4. **Temporal vector field**: a Transformer reads the event tokens, the completed static latent, the ODE time and the visit latents, with rotary positions and a causal attention mask.
5. **Training examples**: the conditioned model trains on event prefixes, each ending just before a visit where a new event is first reached.
6. **Classifier-free guidance**: during training, a patient's events are replaced by a learned null token with probability 0.1, so the same networks learn the conditional and the unconditional velocity. Sampling moves from the unconditional towards the conditional velocity by a guidance scale γ, on the events only (γ = 4 in the paper; γ = 1 is plain conditional sampling).

The paper also trains an unconditioned model (same architecture, no event input, full trajectories, sampled without guidance) and compares both with two baselines adapted to the same event conditions: TimeDiff, a diffusion model, and Health Gym, a Wasserstein GAN.

### What the Paper Evaluates

- **Control**: how often requested events occur at the requested visit, over all event-visit combinations and for prompts copied from real patients, and how often events appear that were not requested.
- **Prognostic utility**: classifiers for five ALS endpoints trained on synthetic cohorts of 1K to 100K patients and tested on 150 held-out real patients (Train on Synthetic, Test on Real), compared with real-data training by a paired patient-level bootstrap with Holm correction.
- **Fidelity**: marginals, correlations, progression, clinical rules, missingness, events, diversity and a detection test.
- **Privacy**: distances to the closest record, near-exact matches, membership and attribute inference, and the reproduction of rare event sequences.

## Installation

The results of the paper were produced with Python 3.11 and the package versions pinned in `setup.py`, on an NVIDIA RTX 3090 Ti with CUDA 12.

```bash
git clone https://github.com/RubenBranco/CT-PatientFlow.git
cd CT-PatientFlow

# The package (models, data modules, analysis code)
pip install -e .

# Everything the experiments need (training, generation, evaluation, figures)
pip install -e ".[experiments]"

# The TimeDiff baseline, and the tests
pip install -e ".[experiments,timediff,dev]"
```

The package installs our extension of the Multi-Sequence Aggregate Similarity ([msas-pytorch](https://github.com/RubenBranco/msas-pytorch)) from GitHub, used by the fidelity analysis.

## Data

The Lisbon ALS Clinic dataset is available under restricted access to ensure patients' rights to privacy and anonymity; access may be obtained by contacting Prof. Mamede de Carvalho (Faculdade de Medicina, Universidade de Lisboa). No patient data is in this repository.

The scripts find the data and write their outputs through three environment variables (`ct_patientflow/paths.py`), so no machine path is written in the code:

| Variable | What it points to | Default |
|---|---|---|
| `CT_PFLOW_DATA` | The restricted data folder: the patient split (`train.csv`, `test.csv`, `train_events.csv`, `test_events.csv`) and the data builds under `builds/` | `data` |
| `CT_PFLOW_SNAPSHOTS` | The BRAINTEASER snapshot file the data builds are made from | `$CT_PFLOW_DATA/snapshots_critical_C1.csv` |
| `CT_PFLOW_RESULTS` | The root of every output: models, generated datasets, prognosis runs, statistics, analyses, figures | `results` |

Relative paths are taken from the current directory, so run everything from the root of the repository. `data/` and `results/` are ignored by git.

`preprocessing_notebooks/build_dataset.py` builds the data the paper uses (`builds/backfill`) from the snapshot file: Height and Weight missing values take the mean of the training patients, and missing ALSFRS-R items are filled forward, then backward, within each patient. The patients of each split are those of the split files in `$CT_PFLOW_DATA`, so the split does not depend on the scikit-learn version.

## Data Format and Custom DataModules

CT-PatientFlow is designed to be flexible regarding data input formats. While the provided implementation uses CSV files, the framework can be adapted to work with various data sources by creating custom DataModules following the structure in `ct_patientflow/data.py`.

### Input Data Structure for Models

The `PatientEmbeddedAE` autoencoder and flow matching models expect data to be structured as follows:

1. **Static Data**: A tensor of shape `(batch_size, static_features)` where each row represents a patient and each column represents a static feature (e.g., Gender, Age, Onset type)
2. **Temporal Data**: A tensor of shape `(batch_size, sequence_length, temporal_features)` where:
   - Each patient has a sequence of observations over time
   - `sequence_length` is the maximum number of timepoints (padded if necessary)
   - `temporal_features` are measurements that change over time (e.g., P1-P12 functional scores, time deltas)
3. **Clinical Events** (optional): Additional tensors for event-conditioned generation:
   - **Events tensor**: Shape `(batch_size, max_events)` containing event type indices
   - **Events index tensor**: Shape `(batch_size, max_events)` indicating at which timepoint each event occurred

Creating a custom DataModule that produces these tensor formats allows CT-PatientFlow to work with any type of longitudinal clinical data.

### Custom DataModule Implementation

To implement a custom DataModule:

1. Extend the `LightningDataModule` class as shown in `BrainteaserDataModuleWithEvents` (`ct_patientflow/data.py`). Ensure it has the necessary properties:
   - `.features` property of type `FeatureList` - defines all features with their types (categorical/continuous) and temporality (static/temporal)
   - `.max_visits` - maximum sequence length in the dataset
   - `.NO_EVENT_CLASS` and `.PADDING_EVENT_CLASS` - special event classes for padding and no-event scenarios (if using events)
2. Implement the required methods:
   - `encode_features()` - Convert raw data to encoded tensors with proper scaling
   - `patient_dfs_to_tensors()` - Transform patient dataframes to PyTorch tensors
   - `setup()` - Load and prepare train/val/test datasets
   - Standard PyTorch Lightning dataloaders
3. Ensure your data is formatted into the expected static, temporal, and optionally event tensors

### Experimental Dataset

In our paper, we used a dataset of Amyotrophic Lateral Sclerosis (ALS) patients, collected at the Lisbon ALS clinic (Centro Hospitalar Lisboa Norte), consisting of a longitudinal cohort of 1,560 patients regularly followed at the clinic (1,520 after preprocessing: 1,370 for training and 150 held out). It is structured as a CSV file with each row representing an observation for a patient at a specific timepoint. The static columns (Gender, Age, NIV, ...) all have the same value across the referenced patient, while the temporal ones may change (P1 through P12).

**Extension for Event Conditioning**: For this work, we augmented the dataset with clinical event annotations. Each observation can be associated with one or more clinical events that occurred at that timepoint, stored in an `events` column as a list of event identifiers. This enables the model to condition generation on specific clinical events.

Below is an example of this data format (synthetic example):

| REF | medianDate  | P1 | P2 | P3 | P4 | P5 | P6 | P7 | P8 | P9 | P10 | P11 | P12 | Gender | Age | NIV | Onset | Ethnicity | events |
|-----|-------------|----|----|----|----|----|----|----|----|----|----|-----|-----|--------|-----|-----|-------|----------|--------|
| 001 | 2022-01-15  | 4  | 3  | 3  | 4  | 3  | 4  | 2  | 3  | 4  | 3  | 3   | 4   | M      | 65  | 0   | Limb  | White    | []     |
| 001 | 2022-04-20  | 3  | 3  | 3  | 3  | 3  | 3  | 2  | 2  | 3  | 3  | 3   | 3   | M      | 65  | 0   | Limb  | White    | ['E1'] |
| 001 | 2022-07-10  | 2  | 2  | 2  | 3  | 2  | 2  | 1  | 1  | 2  | 2  | 2   | 2   | M      | 65  | 0   | Limb  | White    | []     |
| 002 | 2023-02-05  | 4  | 4  | 4  | 4  | 4  | 4  | 4  | 4  | 4  | 4  | 4   | 4   | F      | 58  | 0   | Bulbar| Asian    | []     |
| 002 | 2023-05-15  | 3  | 4  | 3  | 4  | 3  | 3  | 3  | 3  | 3  | 3  | 3   | 3   | F      | 58  | 0   | Bulbar| Asian    | ['E2', 'E5'] |

Where:

- `REF`: Patient identifier
- `medianDate`: Date of the observation
- `P1`-`P12`: Temporal clinical evaluations (ALS Functional Rating Scale subscores)
- Static features: Features that remain constant for each patient (e.g., Gender, Ethnicity, Onset type)
- `events`: List of clinical events that occurred at this timepoint (e.g., ['E1'] for a single event, [] for no events)

## Project Structure

```
CT-PatientFlow/
├── ct_patientflow/                # The package
│   ├── models/                    # VAE, vector fields, Transformer
│   ├── data.py                    # Data modules
│   ├── metrics.py                 # Prognostic classifier, event detector
│   ├── guidance.py                # Classifier-free guidance and the ODE sampler
│   ├── adherence.py               # Event control measures
│   ├── bootstrap.py               # Paired patient-level bootstrap
│   ├── augmentation.py            # Bootstrap, jitter and oversampling baselines
│   ├── fidelity.py, privacy.py    # Fidelity and privacy measures
│   ├── patient_frames.py, disclosure.py, provenance.py, paths.py
│   ├── timediff.py                # Adapter for the TimeDiff baseline
│   └── healthgym.py, healthgym_v1.py  # The Health Gym baseline
├── preprocessing_notebooks/
│   └── build_dataset.py           # Data builds
├── train_notebooks/               # Training scripts: VAE, flows, TimeDiff, Health Gym
├── evaluation_notebooks/          # Generation, prognosis, statistics, adherence, fidelity,
│                                  # privacy, detection, counts, figures and table values
├── scripts/                       # The paper's experiments, in order (see below)
├── third_party/                   # Fetch scripts of the baselines' reference code
├── tests/
└── docs/                          # Baseline changes, output schema, sources of the tables
```

## Model Architecture

CT-PatientFlow consists of two main components trained sequentially:

### 1. Variational Autoencoder (VAE)

**Module**: `ct_patientflow.models.ae.PatientEmbeddedAE`

### 2. Flow Matching Models

**Modules**:
- Conditioned: `ct_patientflow.models.vec_fields.MLP` and `ct_patientflow.models.vec_fields.TransformerVecField`
- Unconditioned: `ct_patientflow.models.vec_fields.UnconditionedMLP` and `ct_patientflow.models.vec_fields.UnconditionedTransformerVecField`

## Reproducing the Paper

The numbered scripts in `scripts/` run every experiment of the paper with its exact arguments, from the data build to the figures. Set the three variables above, then run them in order. `DRY_RUN=1` prints each script's commands without running them.

```bash
export CT_PFLOW_DATA=/path/to/restricted/data
export CT_PFLOW_SNAPSHOTS=/path/to/snapshots_critical_C1.csv
export CT_PFLOW_RESULTS=/path/to/results

DRY_RUN=1 bash scripts/04_prognosis.sh   # see what a script runs
bash scripts/01_build_data.sh
```

| Script | What it produces | Cost (one RTX 3090 Ti) |
|---|---|---|
| `01_build_data.sh` | The data builds (`builds/backfill`, and `builds/forward` for the endpoint counts) | minutes, CPU |
| `02_train.sh` | The VAE, the conditioned model (3 seeds) and the unconditioned model | 1.5 GPU h |
| `03_generate.sh` | 20 datasets of each of 8 sizes (1K to 100K) for the three arms | 30 GPU h |
| `04_prognosis.sh` | The prognostic classifiers of the real and synthetic arms, their statistics, and the step-budget check (the real arm trained for 1,024 epochs) | 110 h |
| `05_adherence.sh` | Event control over all event-visit combinations (guidance scales 1, 2, 3, 4, 6; 3 seeds), real-patient prompts and no-event prompts | 3.5 GPU h |
| `06_analyses.sh` | Fidelity, privacy, detection, endpoint counts and the data summary | under 1 h |
| `07_augmentation.sh` | The augmentation arms (real plus synthetic; bootstrap, jitter and oversampling) | 10 h |
| `08_full_trajectories.sh` | The conditioned model trained on full trajectories | 4.5 h |
| `09_timediff.sh` | The TimeDiff baseline: training, generation, control, prognosis and analyses | 85 h |
| `10_healthgym.sh` | The Health Gym baseline, the same, and the checks of its second-stage divergence | 50 h |
| `11_guidance1.sh` | The conditioned cohorts sampled with guidance scale 1 | 55 h |
| `12_paper.sh` | The figures and generated tables (`paper_figures.py`), and the values of the hand-typed tables and of numbers stated in the text (`paper_values.py`) | minutes, CPU |

Script 08 needs 04, 09 needs 08, 10 needs 09, and 11 needs 05 and 09. Prognosis runs whose `run.json` exists are skipped, so an interrupted prognosis call can be repeated; training and generation refuse to overwrite their outputs. Every output records the arguments, data build and code (SHA-1) that made it.

By default, the scripts that describe real patients (`evaluate_fidelity.py`, `evaluate_privacy.py` and `endpoint_counts.py`) withhold a value that describes 1 to 4 patients, or give it as a bound (`ct_patientflow/disclosure.py`). The paper gives these values exactly, so the run scripts pass `--no-withhold`. `docs/output_schema.md` describes the prognosis runs, and `docs/paper_tables.md` names the output behind each table of the paper.

## Baselines

TimeDiff ([Tian et al., 2024](https://doi.org/10.1093/jamia/ocae229)) and Health Gym v1 ([Kuo et al., 2022](https://doi.org/10.1038/s41597-022-01784-7)) are given the same event conditions as CT-PatientFlow and keep their published settings.

- **TimeDiff** has no licence, so none of its code is in this repository. `third_party/fetch_timediff.sh` clones it at the commit we used into `third_party/TimeDiff` (ignored by git), and the adapter `ct_patientflow/timediff.py` checks its core files by SHA-256 and imports them unchanged. [docs/timediff_baseline.md](docs/timediff_baseline.md) lists every change we made and why.
- **Health Gym**: `ct_patientflow/healthgym_v1.py` is a port of the Health Gym v1 notebook under its MIT licence, pinned by SHA-256 and never edited; `ct_patientflow/healthgym.py` adds the conditioning. `third_party/fetch_healthgym.sh` clones the notebook for the test that compares the port with it. The paper uses the checkpoint at the end of the first training stage. [docs/healthgym_baseline.md](docs/healthgym_baseline.md) lists every change we made and why.

## Tests

```bash
pytest
```

Tests that need the restricted data, the stored results or the baselines' clones skip when they are not found; set the variables above to run them.

A few tests compare with the stored outputs of the submitted version (its trained VAE and adherence result): set `CT_PFLOW_SUBMITTED` to a working copy of commit c7d4e0a that holds them.

## Submitted Version

The code of the version first submitted to the journal is at commit [`c7d4e0a`](https://github.com/RubenBranco/CT-PatientFlow/tree/c7d4e0afe2085ba07b92b5556e74f988f0fe4dc3). The revised version corrects its evaluation: AUROC from predicted probabilities (the submitted code thresholded them first), training seeds for the real-data classifiers, one test set for every arm, the NIV, PEG and Tracheostomy flags left out of the prognostic inputs, training-only imputation, and an event detector that applies each event's thresholds consistently.

## Citation

Citation coming soon.
