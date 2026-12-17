"""
Helpers shared by the tests of the patient frames and of the metrics on them.

Every patient here is invented. Tests that read the restricted data or the stored
results skip when the variables of ct_patientflow/paths.py do not point to them.
"""

import numpy as np
import pandas as pd

from ct_patientflow import patient_frames as pf

SENTINELS = {"Age_onset": 0.0, "Height (m)": 1.6634, "Weight": 71.2345}


def visits_frame(patients) -> pd.DataFrame:
    """
    Visit frame in the generated schema from (static overrides, item rows) per
    patient: each item row is 12 scores for P1-P12, and the days since the previous
    visit are 30 at every visit but the first.
    """
    rows = []
    for ref, (static, items) in enumerate(patients):
        base = {"Age_onset": 60.0, "Height (m)": 1.7, "Weight": 70.0}
        base.update({c: "no" for c in pf.CATEGORICAL})
        base.update(static)
        for visit, scores in enumerate(items):
            rows.append(
                {
                    "REF": ref,
                    **base,
                    **dict(zip(pf.ITEMS, map(float, scores))),
                    "medianDate": 0.0 if visit == 0 else 30.0,
                }
            )
    return pd.DataFrame(rows)


def full(score):
    return [score] * 12


def scores(**items):
    """P1-P12 at 4 except `items` (e.g. P12=3)."""
    row = {item: 4 for item in pf.ITEMS}
    row.update(items)
    return [row[item] for item in pf.ITEMS]


UNSEEN = "variant only in test"


def invented_build(tmp_path, n_train=12, n_test=5):
    """Writes an invented build (train.csv and test.csv as `build_dataset.py` writes
    them, with Height and Weight sentinels, an all-missing patient, and a test patient
    whose FUS mutation level train lacks)."""
    rng = np.random.default_rng(0)
    for split, n, offset in (("train", n_train, 0), ("test", n_test, 1000)):
        rows = []
        for i in range(n):
            ref = offset + i
            static = {
                "Age_onset": 0.0 if i == 1 else float(rng.integers(30, 80)),
                "Height (m)": SENTINELS["Height (m)"] if i == 2 else 1.6 + i / 100,
                "Weight": SENTINELS["Weight"] if i == 3 else 60.0 + i + 0.5,
                **{
                    c: ["no", "yes", "Unknown"][(i + k) % 3]
                    for k, c in enumerate(pf.CATEGORICAL)
                },
            }
            if split == "test" and i == 0:
                static["FUS mutation"] = UNSEEN
            dates = pd.date_range("2020-01-01", periods=3, freq=f"{30 + i}D")
            for visit, date in enumerate(dates):
                items = (
                    full(-1)
                    if i == 4
                    else [float(rng.integers(0, 5)) for _ in range(12)]
                )
                rows.append(
                    {
                        "REF": ref,
                        **static,
                        **dict(zip(pf.ITEMS, items)),
                        "medianDate": date.strftime("%Y-%m-%d"),
                    }
                )
        frame = pd.DataFrame(rows)
        order = [
            "REF",
            "Age_onset",
            *pf.CATEGORICAL[:10],
            "Height (m)",
            "Weight",
            *pf.CATEGORICAL[10:],
            *pf.ITEMS,
            "medianDate",
        ]
        frame[order].to_csv(tmp_path / f"{split}.csv", index=False)
