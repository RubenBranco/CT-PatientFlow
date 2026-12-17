"""
Adherence of generated patients to the events they were asked for (the paper's RQ1).

A prompt requests clinical events C1-C5 (event classes 0-4) at given steps. For
each request, the detector gives the first step at which the event occurs minus
the requested step (negative = early, 0 = on time, positive = late), or NaN if
it never occurs. The per-prompt frame keeps, for each event ``Ck``, the
requested step in ``Ck`` and that difference in ``Ck_Diff`` (both NaN when the
event was not requested), plus the prompt's ``latent``. Frames made by
`prompt_frame` also keep the first step at which each event occurs, requested
or not, in ``Ck_First`` (NaN if never), and may keep the ``prompt``, an ordinal
(one per patient for prompts taken from real patients).

The tables group the requests (`summarize`, `timing_histogram`, `by_support`),
the prompts (`summarize_prompts`) or the events that prompts did not request
(`unwanted_events`). Over a frame with ``prompt``, they count the distinct
prompts in ``patients``; a table over prompts taken from real patients is
published through `disclose`.
"""

import pickle
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch
from torch import Tensor

from ct_patientflow.disclosure import MIN_PATIENTS, WITHHELD, Mean, shown

EVENTS = ("C1", "C2", "C3", "C4", "C5")
DETECTORS = ("paper", "event_definition")
DEFAULT_DETECTOR = "event_definition"
# Steps from the request, by `timing_histogram`; NaN (never) first.
TIMING_BINS = ("never", "<=-3", "-2", "-1", "0", "+1", "+2", ">=+3")
# Patients with the requested event at the requested step, by `by_support`.
SUPPORT_BINS = ("0", "1-4", "5-19", ">=20")
# Requested steps from here on are pooled (the grid's steps are 0-9).
STEP_CAP = 10

By = Union[None, str, Sequence[str]]


def first_occurrences(x_t_hat: Tensor, detector: str = DEFAULT_DETECTOR) -> Tensor:
    """
    First step at which each event occurs; its difference from a request is the
    timing error (negative = early, 0 = on time, positive = late).

    A decoded class k is the ALSFRS-R score k - 1 (class 0: no score). The
    ``"event_definition"`` detector counts an event when the score meets the
    event definition (``events_preprocessing.ipynb`` of the submitted version, commit
    c7d4e0a): C1 P12 <= 3, C2 P1 <= 1, C3 P3 <= 2, C4 P5 <= 1 or P6 <= 1, C5 P8 <= 1.
    The ``"paper"`` detector is that of the submitted paper's evaluation notebook
    (``ConditioningTest`` in ``events_eval.ipynb`` of the submitted version), with its
    thresholds unchanged: the upper bounds of C1, C2, C3 and C5 apply to the decoded
    class, one score level stricter than the definition, those of C4 to the class
    minus 1.

    Args:
        x_t_hat: decoded temporal features without the last column (``medianDate``),
            shape (batch, steps, 12): ALSFRS items P1-P12 as decoded classes.
        detector: one of `DETECTORS`.

    Returns:
        Float tensor of shape (batch, 5) on ``x_t_hat``'s device, events in
        `EVENTS` order: the first step, or NaN if the event never occurs.
    """
    x_t_hat_adj = x_t_hat - 1.0
    # What the upper bounds of C1, C2, C3 and C5 apply to.
    upper = {"paper": x_t_hat, "event_definition": x_t_hat_adj}[detector]
    occurs = torch.stack(
        [
            (0 <= x_t_hat_adj[..., -1]) & (upper[..., -1] <= 3),  # C1: P12
            (0 <= x_t_hat_adj[..., 0]) & (upper[..., 0] <= 1),  # C2: P1
            (0 <= x_t_hat_adj[..., 2]) & (upper[..., 2] <= 2),  # C3: P3
            ((0 <= x_t_hat_adj[..., 4]) & (x_t_hat_adj[..., 4] <= 1))
            | ((0 <= x_t_hat_adj[..., 5]) & (x_t_hat_adj[..., 5] <= 1)),  # C4: P5/P6
            (0 <= x_t_hat_adj[..., 7]) & (upper[..., 7] <= 1),  # C5: P8
        ],
        dim=1,
    )  # (batch, event class, steps)
    first = occurs.int().argmax(dim=-1).float()  # index of the first True
    return torch.where(occurs.any(dim=-1), first, torch.nan)


def prompt_frame(
    requested: np.ndarray,
    first: np.ndarray,
    latent: np.ndarray,
    prompt: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """
    Per-prompt frame of generated patients.

    Args:
        requested: the requested step of each event, NaN when not requested,
            shape (patients, 5).
        first: the first step at which each event occurs, NaN if never (as
            `first_occurrences`), shape (patients, 5).
        latent: the latent of each patient, shape (patients,).
        prompt: the prompt of each patient, shape (patients,), or None.
    """
    columns = {"latent": np.asarray(latent)}
    if prompt is not None:
        columns["prompt"] = np.asarray(prompt)
    diffs = first - requested
    for k, event in enumerate(EVENTS):
        columns[event] = requested[:, k]
        columns[f"{event}_Diff"] = diffs[:, k]
    for k, event in enumerate(EVENTS):
        columns[f"{event}_First"] = first[:, k]
    return pd.DataFrame(columns)


def load_adherence(path: Union[str, Path]) -> pd.DataFrame:
    """
    Per-prompt frame of a stored adherence result.

    Reads a pickled DataFrame or a tuple whose first element is the DataFrame
    (the submitted version's notebooks stored ``(adherence, events_counts_for_corr)``), and casts
    the requested-step columns ``C1``-``C5`` to numbers (NaN when not requested).
    """
    with open(path, "rb") as f:
        stored = pickle.load(f)
    frame = stored[0] if isinstance(stored, tuple) else stored
    for event in EVENTS:
        frame[event] = pd.to_numeric(frame[event])
    return frame


def requests(frame: pd.DataFrame) -> pd.DataFrame:
    """
    One row per requested event of the per-prompt `frame`: the prompt's
    ``latent`` (and ``prompt``), the ``event``, the requested ``step`` (steps
    from `STEP_CAP` on pooled as `STEP_CAP`, a group that tables label
    ``>=10``), the ``diff`` from the request and the prompt's number of
    requested events, ``n_requested``.
    """
    n_requested = frame[list(EVENTS)].notna().sum(axis=1)
    ids = [c for c in ("latent", "prompt") if c in frame]
    parts = []
    for event in EVENTS:
        asked = frame[event].notna()
        parts.append(
            pd.DataFrame(
                {
                    **{c: frame.loc[asked, c] for c in ids},
                    "event": event,
                    "step": frame.loc[asked, event].clip(upper=STEP_CAP).astype(int),
                    "diff": frame.loc[asked, f"{event}_Diff"].astype(float),
                    "n_requested": n_requested[asked],
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def _grouping(table: pd.DataFrame, by: By) -> Tuple[pd.DataFrame, list]:
    """`table` and the columns to group it by: `by`, or ``group`` (``all``) if None."""
    if by is None:
        return table.assign(group="all"), ["group"]
    return table, [by] if isinstance(by, str) else list(by)


def _with_patients(out: pd.DataFrame, grouped, table: pd.DataFrame) -> pd.DataFrame:
    """`out` with ``patients``, the distinct prompts of each group, after its
    first column, when `table` has ``prompt``."""
    if "prompt" in table:
        out.insert(1, "patients", grouped["prompt"].nunique())
    return out


def _summary(table: pd.DataFrame, by: By) -> pd.DataFrame:
    """`summarize` of the requests `table` (as `requests`)."""
    diff = table["diff"]
    off = diff.notna() & diff.ne(0)
    table, keys = _grouping(table, by)
    flags = table.assign(
        occurred=diff.notna(),
        on_time=diff.eq(0),
        early=diff.lt(0),
        late=diff.gt(0),
        off_target=off,
        abs_diff=diff.abs(),
        off_abs=diff.abs().where(off),
        off_within_1=diff.abs().eq(1).astype(float).where(off),
    )
    grouped = flags.groupby(keys, observed=True)
    counts = grouped[["occurred", "on_time", "early", "late", "off_target"]].sum()
    n = grouped.size()

    out = _with_patients(pd.DataFrame({"requests": n}), grouped, table)
    out["occurrence"] = counts["occurred"] / n
    for timing in ("on_time", "early", "late"):
        out[f"{timing}_occurred"] = counts[timing] / counts["occurred"]
    for timing in ("on_time", "early", "late"):
        out[f"{timing}_requested"] = counts[timing] / n
    out["mean_bias"] = grouped["diff"].mean()
    out["abs_error"] = grouped["abs_diff"].mean()
    out["q25"] = grouped["diff"].quantile(0.25)
    out["median"] = grouped["diff"].median()
    out["q75"] = grouped["diff"].quantile(0.75)
    out["off_target"] = counts["off_target"]
    out["off_target_abs_error"] = grouped["off_abs"].mean()
    out["off_target_within_1"] = grouped["off_within_1"].mean()
    return out


def summarize(frame: pd.DataFrame, by: By = None) -> pd.DataFrame:
    """
    Adherence per request, overall (one row, ``all``) or per group.

    Args:
        frame: per-prompt frame.
        by: None, or columns of `requests`: ``latent`` (the spread over the
            latents), ``event`` (the paper's RQ1.2), ``n_requested`` (RQ1.3 timing;
            RQ1.3 occurrence is per prompt, see `summarize_prompts`), ``step``.

    Returns:
        One row per group with
        - ``requests``: number of requested events (and ``patients``);
        - ``occurrence``: share of requests whose event occurs at any step;
        - ``on_time_occurred``, ``early_occurred``, ``late_occurred``: timing
          over the events that occurred (the paper's percentages);
        - ``on_time_requested``, ``early_requested``, ``late_requested``: the
          same over all requests (an event that never occurs is in none);
        - ``mean_bias``, ``abs_error``, ``q25``, ``median``, ``q75``: mean, mean
          absolute value and quartiles of the difference in steps, over the
          events that occurred;
        - ``off_target``: events that occurred, not on time; over them, the
          mean absolute difference, ``off_target_abs_error``, and the share one
          step away, ``off_target_within_1``.
    """
    return _summary(requests(frame), by)


def timing_histogram(frame: pd.DataFrame, by: By = None) -> pd.DataFrame:
    """
    Timing errors of the requests, overall (one row, ``all``) or per group (`by`
    as in `summarize`): ``requests`` (and ``patients``), then the share of the
    requests in each of `TIMING_BINS`, the steps from the request (``never``:
    the event never occurs).
    """
    table = requests(frame)
    labels = dict(zip(range(-3, 4), TIMING_BINS[1:]))
    table["timing"] = table["diff"].clip(-3, 3).map(labels).fillna(TIMING_BINS[0])
    table, keys = _grouping(table, by)
    grouped = table.groupby(keys, observed=True)
    n = grouped.size()
    counts = (
        table.groupby([*keys, "timing"], observed=True)
        .size()
        .unstack("timing", fill_value=0)
        .reindex(columns=list(TIMING_BINS), fill_value=0)
    )
    out = _with_patients(pd.DataFrame({"requests": n}), grouped, table)
    return out.join(counts.div(n, axis=0))


def summarize_prompts(frame: pd.DataFrame, by: By = None) -> pd.DataFrame:
    """
    Adherence per prompt, overall (one row, ``all``) or per group.

    Args:
        frame: per-prompt frame.
        by: None, ``latent`` or ``n_requested`` (the paper's RQ1.3 occurrence).

    Returns:
        One row per group with ``prompts``, the number of prompts that request
        an event (and ``patients``), and the shares of them in which every
        requested event occurred (``all_occurred``) and every requested event
        was on time (``all_on_time``, joint exact timing).
    """
    requested = frame[list(EVENTS)].notna().to_numpy()
    diffs = frame[[f"{event}_Diff" for event in EVENTS]].to_numpy(dtype=float)
    table = pd.DataFrame(
        {
            "latent": frame["latent"].to_numpy(),
            "n_requested": requested.sum(axis=1),
            "all_occurred": (~np.isnan(diffs) | ~requested).all(axis=1),
            "all_on_time": ((diffs == 0) | ~requested).all(axis=1),
        }
    )
    if "prompt" in frame:
        table["prompt"] = frame["prompt"].to_numpy()
    table, keys = _grouping(table[requested.any(axis=1)], by)
    grouped = table.groupby(keys, observed=True)
    out = _with_patients(pd.DataFrame({"prompts": grouped.size()}), grouped, table)
    return out.join(grouped[["all_occurred", "all_on_time"]].mean())


def unwanted_events(frame: pd.DataFrame, by: By = None) -> pd.DataFrame:
    """
    Events that occur although the prompt did not request them, overall (one
    row, ``all``) or per group.

    Each event a prompt does not request is a slot: a prompt of 5 requested
    events has none and is left out, a prompt of none (no-event prompt) has 5,
    whose rates are those of the events with no request.

    Args:
        frame: per-prompt frame with ``Ck_First`` (`prompt_frame`).
        by: None, or any of ``event`` (the event not requested),
            ``n_requested`` and ``latent``.

    Returns:
        One row per group with ``prompts`` (that have a slot in the group) and
        the share of them with an unwanted event in the group's slots,
        ``any_unwanted``; ``slots`` (and ``patients``) and the share of the
        slots whose event occurs, ``unwanted_rate``.
    """
    requested = frame[list(EVENTS)].notna().to_numpy()
    occurs = frame[[f"{event}_First" for event in EVENTS]].notna().to_numpy()
    rows, cols = np.nonzero(~requested)
    table = pd.DataFrame(
        {
            "row": rows,
            "latent": frame["latent"].to_numpy()[rows],
            "event": np.asarray(EVENTS)[cols],
            "n_requested": requested.sum(axis=1)[rows],
            "unwanted": occurs[rows, cols],
        }
    )
    if "prompt" in frame:
        table["prompt"] = frame["prompt"].to_numpy()[rows]
    table, keys = _grouping(table, by)
    any_unwanted = table.groupby([*keys, "row"])["unwanted"].any().groupby(level=keys)
    grouped = table.groupby(keys)
    out = pd.DataFrame(
        {"prompts": any_unwanted.size(), "any_unwanted": any_unwanted.mean()}
    )
    out["slots"] = grouped.size()
    if "prompt" in table:
        out["patients"] = grouped["prompt"].nunique()
    out["unwanted_rate"] = grouped["unwanted"].mean()
    return out


def pair_support(
    events: np.ndarray, steps: np.ndarray, patients: Sequence
) -> pd.DataFrame:
    """
    The distinct (``event``, ``step``, ``patient``) of training examples.

    Args:
        events: the event class of each condition token, shape (examples,
            tokens); classes past the events (no event, padding) are left out.
        steps: the step of each token, same shape.
        patients: the patient of each example. Never write or print them.
    """
    events, steps = np.asarray(events), np.asarray(steps)
    rows, cols = np.nonzero(events < len(EVENTS))
    pairs = pd.DataFrame(
        {
            "event": np.asarray(EVENTS)[events[rows, cols]],
            "step": steps[rows, cols],
            "patient": np.asarray(patients)[rows],
        }
    )
    return pairs.drop_duplicates(ignore_index=True)


def support_bin(patients: pd.Series) -> pd.Series:
    """The `SUPPORT_BINS` label of each number of `patients`."""
    return pd.cut(patients, [-np.inf, 0, 4, 19, np.inf], labels=list(SUPPORT_BINS))


def by_support(
    frame: pd.DataFrame, pairs: pd.DataFrame, by: Optional[str] = None
) -> pd.DataFrame:
    """
    `summarize` per support of the requests, overall or within the groups of the
    column `by`.

    A request's support is the number of patients in `pairs` (`pair_support`)
    with its event at its step, in `SUPPORT_BINS`. Each row also has
    ``support_patients``, the distinct patients over the requested (event,
    step) pairs of its bin. Never write a request's or a pair's support.
    """
    counts = pairs.groupby(["event", "step"])["patient"].nunique()
    table = requests(frame)
    keys = pd.MultiIndex.from_frame(table[["event", "step"]])
    table["support"] = support_bin(
        pd.Series(counts.reindex(keys, fill_value=0).to_numpy(), index=table.index)
    )
    out = _summary(table, ["support"] if by is None else [by, "support"])

    asked = pairs.merge(table[["event", "step"]].drop_duplicates())
    asked = asked.join(support_bin(counts).rename("support"), on=["event", "step"])
    patients = asked.groupby("support", observed=True)["patient"].nunique()
    bins = out.index.get_level_values("support")
    out.insert(1, "support_patients", bins.map(patients).fillna(0).astype(int))
    return out


def disclose(
    table: pd.DataFrame,
    population: Union[None, int, np.ndarray] = None,
    partitions: Sequence[Sequence[str]] = (),
) -> pd.DataFrame:
    """
    `table` as published when each row rests on the real patients counted in its
    column ``patients``.

    A row over 1 to `MIN_PATIENTS` - 1 patients, or over all but 1 to
    `MIN_PATIENTS` - 1 of its `population` (one number, or one per row), is
    withheld whole. `partitions` names groups of rows that split a total
    published elsewhere, each by index levels (none: the whole table); while a
    group has a lone withheld row, or withheld rows each over fewer than
    `MIN_PATIENTS` patients, the shown row with the fewest patients is withheld
    too, so that neither a withheld row nor their sum follows from the total
    (rows may share patients, so only a row of `MIN_PATIENTS` or more makes
    their union that large). The other rows keep their counts (integer columns)
    and give their rates and means through `shown`.
    """
    n = table["patients"].astype(int)

    def small(c):
        return (c > 0) & (c < MIN_PATIENTS)

    hidden = small(n)
    if population is not None:
        hidden |= small(population - n)
    changed = True
    while changed:
        changed = False
        for levels in partitions:
            level = levels[0] if len(levels) == 1 else list(levels)
            groups = hidden.groupby(level=level) if len(levels) else [(0, hidden)]
            exposed = [
                g.index
                for _, g in groups
                if (g.sum() == 1 or 0 < n.loc[g.index][g].max() < MIN_PATIENTS)
                and (~g).any()
            ]
            for index in exposed:
                rest = n.loc[index][~hidden.loc[index]]
                hidden.loc[rest.idxmin()] = True
                changed = True

    out = table.astype(object)
    for column in table:
        if not pd.api.types.is_integer_dtype(table[column]):
            values = [shown(Mean(v, k), real=k > 0) for v, k in zip(table[column], n)]
            out[column] = pd.Series(values, index=table.index, dtype=object)
    out.loc[hidden.to_numpy()] = WITHHELD
    return out
