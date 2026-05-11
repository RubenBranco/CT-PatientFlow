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

Developing effective deep learning models for rare diseases can be constrained by limited access to high-quality, diverse clinical data. In neurodegenerative diseases like Amyotrophic Lateral Sclerosis (ALS), accurate prognostic models can guide intervention timing and extend patient survival. Synthetic data generation offers a potential solution to data scarcity, but existing methods for mixed-type longitudinal electronic health records (EHR) lack the fine-grained controllability needed to generate patient trajectories with specific clinical endpoints at specified times. We introduce CT-PatientFlow, a flow matching approach for generating mixed static and longitudinal EHR conditioned on clinical events at specific timesteps, built on the foundations of PatientFlow. CT-PatientFlow injects event and timing information through learned embeddings and strengthens adherence at sampling time via classifier-free guidance. We systematically evaluate conditioning adherence on a cohort of 1,560 ALS patients across event types, timing combinations, and latent initializations. Requested events occur in 98.5\% of generated trajectories, with 58\% achieving exact temporal accuracy; most deviations fall within one timestep of the target. To assess downstream utility, we scale generation to 100,000 samples ($\sim$73$\times$ the real dataset size) and train prognostic models under a Train-on-Synthetic, Test-on-Real protocol. Synthetic training consistently matches or exceeds real-data baselines across both unconditioned and conditioned variants. We find that downstream utility depends on the choice of conditioning events. These results show that while precise event control is achievable, converting controllability into improved utility depends on how conditioning events are selected.

## Overview

CT-PatientFlow is a generative framework for modeling longitudinal patient data using flow matching and variational autoencoder techniques. The framework is designed to generate realistic synthetic patient trajectories while preserving the statistical properties of the original data. This approach enables researchers to share synthetic datasets, and augment existing ones, that still maintain the utility of real patient data without compromising privacy. This package is a follow up paper from [PatientFlow](https://github.com/RubenBranco/PatientFlow), which extends PatientFlow to have clinical event conditioning.

### Key Contribution: Event-Conditioned Generation

The primary extension in CT-PatientFlow is the integration of **clinical event conditioning** into the generative process. Unlike the original PatientFlow which generates unconditional patient trajectories, CT-PatientFlow allows conditioning the generation on specific clinical events that occur at particular timepoints during a patient's trajectory.

**How Event Conditioning Works:**

1. **Event Representation**: Clinical events are represented as discrete tokens (e.g., E1, E2, ...) associated with specific timepoints in a patient's trajectory
2. **Event Embedding**: Events are embedded using learnable embeddings and combined with temporal position information
3. **Attention-Based Integration**: Event embeddings are incorporated into the flow matching vector fields via attention pooling mechanisms for the Static Vector Field, and incorporated into the sequence processed by the Transformer in the Temporal Vector Field
4. **Conditional Generation**: The flow matching model learns to generate patient trajectories conditioned on:
   - The types of events that will occur
   - When these events occur in the trajectory
   - The clinical context surrounding these events

**Benefits:**

- **Targeted Synthesis**: Generate synthetic patients with specific clinical characteristics or event profiles
- **Stratified Sampling**: Control the distribution of clinical events in synthetic cohorts
- **Scenario Testing**: Evaluate clinical models under different event conditions
- **Enhanced Realism**: Better capture the relationship between clinical events and disease progression

## Installation

### Basic Installation

```bash
# Clone the repository
git clone https://github.com/RubenBranco/CT-PatientFlow.git
cd CT-PatientFlow

# Install the basic package
pip install -e .
```

### Installation with Experiment Dependencies

To run the notebooks and experiments, additional dependencies are required:

```bash
# Install with extra dependencies for experiments
pip install -e ".[experiments]"
```

### Additional Dependencies

Our extension of the Multi-Sequence Aggregate Similarity, used for quantitative analysis, can be found and installed [here](https://github.com/RubenBranco/msas-pytorch).

```bash
# Install eMSAS for advanced similarity metrics
pip install git+https://github.com/RubenBranco/msas-pytorch.git
```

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

1. Extend the `LightningDataModule` class as shown in `BrainteaserDataModuleWithEvents` (ct_patientflow/data.py:330-996). Ensure it has the necessary properties:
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

In our paper, we used a dataset of Amyotrophic Lateral Sclerosis (ALS) patients, collected at the Lisbon ALS clinic (Centro Hospitalar Lisboa Norte), consisting of a longitudinal cohort of 1560 patients regularly followed at the clinic. It is structured as a CSV file with each row representing an observation for a patient at a specific timepoint. The static columns (Gender, Age, NIV, ...) all have the same value across the referenced patient, while the temporal ones may change (P1 through P12).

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

The repository is organized as follows:

```
CT-PatientFlow/
├── docs/
│   └── assets/                     # Documentation assets (architecture diagrams, etc.)
├── ct_patientflow/                 # Core package
│   ├── models/                     # Model implementations
│   │   ├── ae.py                   # Variational autoencoder (PatientEmbeddedAE)
│   │   ├── vec_fields.py           # Vector field models for flow matching
│   │   └── transformer.py          # Transformer components with RoPE
│   ├── data.py                     # Data handling utilities and DataModules
│   └── metrics.py                  # Evaluation metrics (DetectorModule)
├── preprocessing_notebooks/        # Data preprocessing scripts
├── train_notebooks/                # Model training notebooks
│   ├── train_autoencoder.ipynb     # VAE training
│   ├── train_flow_matching.ipynb   # Event-conditioned flow matching
│   └── train_unconditioned_flow_matching.ipynb  # Baseline unconditioned flow
├── evaluation_notebooks/           # Evaluation scripts and notebooks
│   ├── events_eval.ipynb           # Event-conditioned model evaluation
│   ├── unconditioned_eval.ipynb    # Unconditioned model evaluation
│   ├── generate_datasets_*.py      # Synthetic data generation scripts
│   ├── run_metrics_*.py            # Metric computation scripts
│   └── metrics_plots.py            # Visualization of metric comparisons
└── setup.py                        # Package installation script
```

## Model Architecture

CT-PatientFlow consists of two main components trained sequentially:

### 1. Variational Autoencoder (VAE)

**Module**: `ct_patientflow.models.ae.PatientEmbeddedAE`

### 2. Flow Matching Models

**Modules**:
- Conditioned: `ct_patientflow.models.vec_fields.MLP` and `ct_patientflow.models.vec_fields.TransformerVecField`
- Unconditioned: `ct_patientflow.models.vec_fields.UnconditionedMLP` and `ct_patientflow.models.vec_fields.UnconditionedTransformerVecField`

## Reproducing Experiments

### Preprocessing

The data preprocessing pipeline prepares raw clinical data with event annotations:

- **preprocessing_notebooks/events_preprocessing.ipynb**: Processes raw clinical event data and integrates it with patient trajectories

### Training

The training pipeline consists of two main stages:

1. **train_notebooks/train_autoencoder.ipynb**
   - Trains the variational autoencoder (`PatientEmbeddedAE`) for patient data compression

2. **train_notebooks/train_flow_matching.ipynb**
   - Trains event-conditioned flow matching models for mixed-type longitudinal clinical synthetic data generation

3. **train_notebooks/train_unconditioned_flow_matching.ipynb**
   - Trains baseline flow matching models without event conditioning

### Evaluation

The evaluation pipeline generates synthetic datasets and computes metrics:

#### Synthetic Data Generation Scripts

Generate synthetic datasets under different conditioning strategies:

- **generate_datasets_unconditioned.py**: Generate datasets without event conditioning
- **generate_datasets_conditioned_random.py**: Generate datasets with conditional model using random strategy
- **generate_datasets_conditioned_random_stratified.py**: Generate datasets with conditional model using random stratified strategy

#### Metric Computation Scripts

Compute quantitative metrics comparing prognostic models trained on real and synthetic data:

- **run_metrics_unconditioned.py**: Evaluate prognostic models trained with synthetic data from an unconditioned model
- **run_metrics_conditioned_random.py**: Evaluate prognostic models trained with synthetic data from a conditioned model using random strategy (event prompting)
- **run_metrics_conditioned_random_stratified.py**: Evaluate prognostic models trained with synthetic data from a conditioned model using random stratified strategy (event prompting)
- **run_metrics_real.py**: Evaluate prognostic models trained with the real data

Metric used:
- Prognostic metrics: Evaluate clinical utility preservation via outcome prediction tasks

#### Analysis and Visualization

- **events_eval.ipynb**: Comprehensive analysis of event-conditioned model performance
- **unconditioned_eval.ipynb**: Analysis of baseline unconditioned model performance
- **metrics_plots.py**: Visualization and comparison of metrics across different generation strategies

## Citation

Citation coming soon.