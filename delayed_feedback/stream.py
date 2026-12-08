"""Event-arrival bookkeeping shared by the streaming replays.

The rule everywhere is *predict first, then receive feedback*: at a batch
boundary ``t`` a model may only use feedback that arrived at or before ``t``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import HORIZON_S, SECONDS_A_DAY


@dataclass
class View:
    """What is knowable about every click at a given instant."""

    now: int
    age: np.ndarray            # seconds since the click
    arrived: np.ndarray        # the true feedback is already visible
    positive: np.ndarray       # conversion arrived and is inside the horizon
    matured: np.ndarray        # the 30-day label is final

    @classmethod
    def at(cls, dataset, now: int) -> "View":
        age = now - dataset.click_ts
        arrived = dataset.arrival_ts <= now
        positive = arrived & (dataset.labels == 1)
        matured = age >= HORIZON_S
        return cls(now=now, age=age, arrived=arrived, positive=positive, matured=matured)

    def window_label(self, dataset, window_s: int) -> np.ndarray:
        """Label under a shorter observation window (fake negatives included)."""
        return ((dataset.labels == 1) & (dataset.delay_s <= window_s)).astype(np.int8)


def batches(start_ts: int, end_ts: int, step_s: int):
    for left in range(start_ts, end_ts, step_s):
        yield left, min(left + step_s, end_ts)


def mean_age_hours(click_ts: np.ndarray, now: int) -> float:
    if len(click_ts) == 0:
        return float("nan")
    return float(np.mean(now - click_ts)) / 3600.0


def median_age_hours(ages_s: np.ndarray) -> float:
    """Median age of a training pool, in hours.

    This is a pool statistic, not actual sampled-batch mean age. Cumulative
    pools retain old cohorts, so this statistic cannot establish real-time
    superiority. Duplicate events count separately when present.
    """
    if len(ages_s) == 0:
        return float("nan")
    return float(np.median(ages_s)) / 3600.0


def day_of(ts: int) -> int:
    return int(ts // SECONDS_A_DAY)
