"""
Publishing aggregates of real patients without disclosing small counts.

A rate is a `Rate` (count, total, and the counts it gives away together with other
published rates) and a group mean a `Mean` (value and patients). `shown` is the value
a table publishes: a number, a bound as a fraction, or `WITHHELD`; `small_count` is
the rule for a count. Both take `withhold`: False publishes every value as it is (the
scripts' ``--no-withhold``), with no bound and nothing withheld.
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple, Union

MIN_PATIENTS = 5
WITHHELD = "withheld"


@dataclass(frozen=True)
class Rate:
    """`count` of `total` patients (a mean over datasets may be fractional).
    `linked`: counts of patients that this rate gives away with other published ones
    (one event only, given the occurrence and co-occurrence rates), which `shown`
    protects as it does `count`."""

    count: float
    total: int
    linked: Tuple[float, ...] = field(default=(), compare=False)

    @property
    def value(self) -> float:
        return self.count / self.total if self.total else float("nan")


@dataclass(frozen=True)
class Mean:
    value: float
    n: int


Metric = Union[float, Rate, Mean]


def value(metric: Metric) -> float:
    return metric.value if isinstance(metric, (Rate, Mean)) else float(metric)


def _verdict(rate: Rate, real: bool, population: Optional[int]) -> Optional[str]:
    """`WITHHELD`, "<" or ">" (a bound) for a rate that `shown` does not publish as
    its value, else None."""
    if not real:
        return None
    short = population - rate.total if population is not None else 0
    if any(0 < c < MIN_PATIENTS for c in (rate.total, short, *rate.linked)):
        return WITHHELD
    if 0 < rate.count < MIN_PATIENTS:
        return "<"
    if 0 < rate.total - rate.count < MIN_PATIENTS:
        return ">"
    return None


def shown(
    metric: Metric,
    real: bool = True,
    decimals: int = 3,
    population: Optional[int] = None,
    withhold: bool = True,
) -> Union[float, str]:
    """
    `metric` as a table publishes it. For real patients (`real`), a rate over 1 to
    `MIN_PATIENTS` - 1 patients, or over all but 1 to `MIN_PATIENTS` - 1 of the
    `population` (the total would give that count away), or with a linked count of
    1 to `MIN_PATIENTS` - 1, and a mean over fewer than `MIN_PATIENTS` patients are
    `WITHHELD`; a rate whose count or complement is 1 to `MIN_PATIENTS` - 1 becomes a
    bound as a fraction ("< 0.0333" of 150). Otherwise a rate or a mean is rounded to
    `decimals` and any other number to 4 significant digits (a guard against
    recovering counts from the digits). With `withhold` False, a rate or a mean is
    always rounded to `decimals`.
    """
    if isinstance(metric, Rate):
        verdict = _verdict(metric, real and withhold, population)
        if verdict == WITHHELD:
            return WITHHELD
        if verdict == "<":
            return f"< {MIN_PATIENTS / metric.total:.3g}"
        if verdict == ">":
            return f"> {1 - MIN_PATIENTS / metric.total:.3g}"
        return round(metric.value, decimals)
    if isinstance(metric, Mean):
        if real and withhold and metric.n < MIN_PATIENTS:
            return WITHHELD
        return round(metric.value, decimals)
    return float(f"{metric:.4g}")


def small_count(count: float, withhold: bool = True) -> Union[float, str]:
    """`count` as published: "<5" if above 0 and under `MIN_PATIENTS` (and
    `withhold`)."""
    return f"<{MIN_PATIENTS}" if withhold and 0 < count < MIN_PATIENTS else count
