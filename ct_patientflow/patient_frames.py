"""
Real and generated patients in one schema, for the fidelity, privacy and detection
analyses.

Both sides are visit frames with the generators' 42 columns: ``REF`` (a patient
number, not the registry's), the static columns repeated on every visit, the ALSFRS-R
items P1-P12 in {-1, 0..4} (-1 = missing) and ``medianDate``, the days since the
previous visit. The real side is the legacy data module's ``sample_to_df`` round trip
of the train and test patients, as every producer script sees them; the module drops
patients whose items are missing at every visit.

`harmonise` puts both sides on the real data's precision: Age_onset in whole years,
Height to 0.01 m, Weight in whole kg, ``medianDate`` in whole days (0 at the first
visit). The build fills a missing Age_onset with 0 and a missing Height or Weight with
the train mean (``preprocessing_notebooks/build_dataset.py``). A value within float
error of its column's sentinel is the sentinel; `static_frame` turns the sentinels
into missing values plus indicators. The generators smear the imputed-mean spike over
nearby values, which then count as recorded values, not as missing ones.

The real categorical values are the build's own: the legacy module encodes a test
level that train lacks as -1, which ``sample_to_df`` would turn into the last train
level.

Events C1-C5 follow from the items as ``build_dataset.EVENTS`` defines them
(`event_visits`); `combination_keys` gives each patient's event combination as an
opaque key, which must never be written or printed (a rare combination is
near-identifying).
"""

import importlib.util
import pickle
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from ct_patientflow.data import BrainteaserDataModule

_BUILD_DATASET = (
    Path(__file__).resolve().parent.parent
    / "preprocessing_notebooks"
    / "build_dataset.py"
)
_spec = importlib.util.spec_from_file_location("build_dataset", _BUILD_DATASET)
build_dataset = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build_dataset)

SEED = 42  # data-module seed of every producer script (`run_prognosis.SEED`)
NUMERIC = ("Age_onset", "Height (m)", "Weight")
CATEGORICAL = build_dataset.UNKNOWN_FILLED
ITEMS = build_dataset.ITEMS
INTERVAL = "medianDate"
EVENTS = tuple(build_dataset.EVENTS)
COLUMNS = frozenset(("REF", *NUMERIC, *CATEGORICAL, *ITEMS, INTERVAL))
# Decimals the comparisons use: the real precision, sentinels aside. Every real
# Age_onset is in whole years, nearly all real weights are whole kilograms (all are at
# 0.1 kg), and every real height is at 0.01 m (most not at 0.1 m).
DECIMALS = {"Age_onset": 0, "Height (m)": 2, "Weight": 0, INTERVAL: 0}
# The finest precision the build records Height and Weight at; their fill value (the
# train mean) is the one value off it.
RECORDED_DECIMALS = {"Height (m)": 2, "Weight": 1}
LEVELS = ("set", "order", "timed")
Seed = Union[int, Sequence[int]]


@dataclass(frozen=True)
class RealData:
    """Harmonised real visit frames, the missing sentinel of each numeric column, and
    the legacy data module (its encoders turn a frame back into tensors)."""

    train: pd.DataFrame
    test: pd.DataFrame
    sentinels: Dict[str, float]
    module: BrainteaserDataModule


def harmonise(frame: pd.DataFrame, sentinels: Dict[str, float]) -> pd.DataFrame:
    """
    Returns a copy of `frame` on the real data's precision (`DECIMALS`): each numeric
    value within `_tolerance` of its column's sentinel becomes the sentinel, any other
    is rounded; ``medianDate`` is rounded and set to 0 at each patient's first visit.
    Columns missing from `frame` are skipped.
    """
    out = frame.copy()
    for column, decimals in DECIMALS.items():
        if column not in out:
            continue
        values = out[column].astype(float)
        rounded = values.round(decimals)
        if column in sentinels:
            on_sentinel = (values - sentinels[column]).abs() < _tolerance(column)
            rounded = rounded.mask(on_sentinel, sentinels[column])
        out[column] = rounded
    if INTERVAL in out:
        first = ~out["REF"].duplicated()
        out.loc[first, INTERVAL] = 0.0
    return out


def _tolerance(column: str) -> float:
    """Distance within which a value is its column's sentinel: well above the float32
    round-trip error, well below the recorded precision."""
    return 1e-3 * 10.0 ** -RECORDED_DECIMALS.get(column, DECIMALS[column])


def _sentinels(data_dir: Path) -> Dict[str, float]:
    """
    The value that fills a missing Height and Weight: in the build's CSVs, the one
    value off the `RECORDED_DECIMALS` grid, shared by both splits. Raises if there is
    more than one such value or a recorded value lies within `_tolerance` of it.
    """
    sentinels = {"Age_onset": float(build_dataset.CONSTANT_FILLS["Age_onset"])}
    columns = list(build_dataset.MEAN_FILLED)
    splits = [
        pd.read_csv(data_dir / f"{s}.csv", usecols=columns) for s in ("train", "test")
    ]
    for column in columns:
        values = pd.concat([split[column] for split in splits]).to_numpy(float)
        decimals = RECORDED_DECIMALS[column]
        off_grid = np.unique(values[np.abs(values - values.round(decimals)) > 1e-9])
        if len(off_grid) > 1:
            raise ValueError(
                f"{column}: more than one value off the recorded precision"
            )
        if len(off_grid) == 1:
            sentinel = float(off_grid[0])
            if abs(sentinel - round(sentinel, decimals)) < _tolerance(column):
                raise ValueError(f"{column}: the fill value is too close to the grid")
            sentinels[column] = sentinel
    return sentinels


def _from_build(
    frame: pd.DataFrame, raw: pd.DataFrame, refs: List[int], sentinels
) -> pd.DataFrame:
    """
    The harmonised round trip `frame` of the patients `refs` (in tensor order) with
    the categorical columns of the build's CSV rows `raw`. Raises if a numeric column
    or an item differs from the harmonised `raw`.
    """
    raw = raw.set_index("REF").loc[refs].reset_index(drop=True)
    if len(raw) != len(frame):
        raise ValueError("the round trip changed the number of visits")
    expected = harmonise(raw[list(NUMERIC + ITEMS)], sentinels)
    for column in NUMERIC + ITEMS:
        if not np.allclose(expected[column], frame[column], rtol=0, atol=1e-9):
            raise ValueError(f"{column} differs from the build after the round trip")
    frame = frame.copy()
    frame[list(CATEGORICAL)] = raw[list(CATEGORICAL)].to_numpy()
    return frame


def load_real(data_dir: Union[str, Path]) -> RealData:
    """
    Loads the real train and test patients of the build in `data_dir` through the
    legacy data module (as ``run_prognosis.load_data_modules``), converts them back
    with ``sample_to_df`` and harmonises them; checks that the numeric columns and
    items then equal the harmonised CSVs, and takes the categorical values from them.
    """
    data_dir = Path(data_dir)
    sentinels = _sentinels(data_dir)
    with warnings.catch_warnings():
        # Raised once per visit by `encode_features`; its message holds data values.
        warnings.filterwarnings(
            "ignore", "Setting an item of incompatible dtype", FutureWarning
        )
        module = BrainteaserDataModule(SEED, 32, data_dir)
        module.setup("fit")
    frames = {}
    for split in ("train", "test"):
        tensors = getattr(module, f"{split}_dataset")[:]
        frame = harmonise(module.sample_to_df(*tensors), sentinels)
        raw = pd.read_csv(data_dir / f"{split}.csv")
        refs = getattr(module, f"{split}_refs")
        frames[split] = _from_build(frame, raw, refs, sentinels)
    return RealData(frames["train"], frames["test"], sentinels, module)


def load_generated(
    path: Union[str, Path],
    sentinels: Dict[str, float],
    columns: Optional[Sequence[str]] = None,
) -> List[pd.DataFrame]:
    """
    Loads a generated file (a pickled list of visit frames) and harmonises each
    frame; `columns` (with ``REF``) keeps only those columns, to save memory.
    """
    with open(path, "rb") as f:
        datasets = pickle.load(f)
    if not isinstance(datasets, list) or not all(
        isinstance(d, pd.DataFrame) and set(d.columns) == COLUMNS for d in datasets
    ):
        raise ValueError(f"{path} is not a list of frames with the generated columns")
    for j, dataset in enumerate(datasets):
        if columns is not None:
            dataset = dataset[["REF", *[c for c in columns if c != "REF"]]]
        datasets[j] = harmonise(dataset, sentinels)
    return datasets


def to_tensors(module: BrainteaserDataModule, frame: pd.DataFrame):
    """The patient tensors (static, visits, visit counts) of the visit frame `frame`,
    in ``REF`` order, by the legacy `module`'s encoders as fit on real train (none is
    refit; `module` is left unchanged)."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", "Setting an item of incompatible dtype", FutureWarning
        )
        dfs = module.encode_features(
            frame.copy(),
            reassign_seq_lengths_weights=False,
            requires_median_delta_calc=False,
        )
    return module.patient_dfs_to_tensors(dfs)


def drop_all_missing(frame: pd.DataFrame) -> pd.DataFrame:
    """`frame` without the patients whose items are -1 at every visit (the real
    reference has none: the data module drops them)."""
    observed = (
        frame[list(ITEMS)].ne(-1).any(axis=1).groupby(frame["REF"]).transform("any")
    )
    return frame[observed].reset_index(drop=True)


def subsample_patients(frame: pd.DataFrame, n: int, seed: Seed) -> pd.DataFrame:
    """
    `n` patients of `frame` drawn at random without replacement (``REF`` and visit
    order kept) after `drop_all_missing`; raises if fewer remain.
    """
    frame = drop_all_missing(frame)
    refs = frame["REF"].unique()
    if n > len(refs):
        raise ValueError(f"cannot draw {n} of {len(refs)} patients")
    chosen = np.random.default_rng(seed).choice(refs, size=n, replace=False)
    return frame[frame["REF"].isin(chosen)].reset_index(drop=True)


def static_frame(frame: pd.DataFrame, sentinels: Dict[str, float]) -> pd.DataFrame:
    """
    One row per patient (index ``REF``, first visit): the numeric columns with their
    sentinel as NaN, a boolean ``"<column> missing"`` per numeric column, and the
    categorical columns.
    """
    static = frame.groupby("REF", sort=False)[list(NUMERIC + CATEGORICAL)].first()
    for column in NUMERIC:
        missing = static[column] == sentinels.get(column, np.nan)
        static[f"{column} missing"] = missing
        static[column] = static[column].mask(missing)
    return static


def event_visits(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Per patient (index ``REF``), the visit index (0-based) at which each event of
    `EVENTS` first occurs, NaN if it never does; rows of a patient in visit order.
    """
    flagged = build_dataset.add_events(frame[["REF", *ITEMS]])
    long = pd.DataFrame(
        {
            "REF": flagged["REF"],
            "visit": flagged.groupby("REF").cumcount(),
            "event": flagged["events"],
        }
    ).explode("event")
    long = long.dropna(subset=["event"])
    visits = long.pivot(index="REF", columns="event", values="visit")
    refs = pd.Index(frame["REF"].unique(), name="REF")
    return visits.reindex(index=refs, columns=list(EVENTS)).astype(float)


def combination_keys(visits: pd.DataFrame, level: str) -> pd.Series:
    """
    Each patient's event combination (index ``REF``) as an opaque hashable key, from
    `event_visits`: the events that occur (`level` "set"), their order with events of
    one visit tied ("order"), or their visit indices ("timed"). Never write or print
    a key.
    """
    if level == "set":
        codes = visits.notna().to_numpy(int)
    elif level == "order":
        codes = visits.rank(axis=1, method="dense").fillna(0).to_numpy(int)
    elif level == "timed":
        codes = visits.fillna(-1).to_numpy(int)
    else:
        raise ValueError(f"level must be one of {LEVELS}")
    return pd.Series(list(map(tuple, codes)), index=visits.index, name=level)
