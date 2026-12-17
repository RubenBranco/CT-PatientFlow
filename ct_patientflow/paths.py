"""
Default locations of the data and of the experiment outputs, read from environment
variables so that no machine path is written in the code:

- ``CT_PFLOW_DATA``: the restricted data folder, which holds the patient split
  (``train.csv``, ``test.csv``, ``train_events.csv``, ``test_events.csv``) and the data
  builds of ``preprocessing_notebooks/build_dataset.py`` under ``builds/`` (the paper uses
  ``builds/backfill``). Default: ``data``.
- ``CT_PFLOW_SNAPSHOTS``: the BRAINTEASER snapshot file that
  ``preprocessing_notebooks/build_dataset.py`` builds the data from. Default:
  ``snapshots_critical_C1.csv`` in ``CT_PFLOW_DATA``.
- ``CT_PFLOW_RESULTS``: the root of every experiment output (generated datasets, trained
  models, prognosis runs, statistics, analyses, figures). Default: ``results``.

Relative paths are taken from the current directory, so run the scripts from the root of
the repository, or set the variables to absolute paths.
"""

import os
from pathlib import Path

DATA_DIR = Path(os.environ.get("CT_PFLOW_DATA", "data"))
SNAPSHOTS = Path(
    os.environ.get("CT_PFLOW_SNAPSHOTS", DATA_DIR / "snapshots_critical_C1.csv")
)
RESULTS_DIR = Path(os.environ.get("CT_PFLOW_RESULTS", "results"))

# The data build of the paper: train-only Height/Weight means, ALSFRS-R items filled
# forward then backward within each patient.
BUILD_DIR = DATA_DIR / "builds" / "backfill"
