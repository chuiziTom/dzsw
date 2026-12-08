"""Synthetic click stream, drift scenarios, and the streaming feedback state.

Every click carries a group id, a true conversion probability and a latent
delay.  ``delay == horizon + 1`` encodes "no conversion within the label
horizon H".  The simulator is the only place where the latent truth is known;
the replay sees nothing but the arriving feedback.
"""

from dataclasses import dataclass

import numpy as np

GROUPS = 6

BASE_MIX = np.array([.26, .19, .17, .14, .13, .11])
SHIFT_MIX = np.array([.13, .16, .16, .17, .18, .20])
BASE_CVR = np.array([.035, .055, .078, .105, .145, .20])
SHIFT_CVR = np.array([.045, .078, .115, .145, .19, .265])

# ``mix``/``cvr``/``delay`` select which components the drift touches; the
# pattern controls how the regime weight moves between 0 (base) and 1 (shift).
#
# Every drift starts at or after the test start (125) so that the transition
# happens *inside* the evaluation window: the validation period stays
# stationary for threshold selection, and the replay actually has to recover
# from the change instead of being scored on a fully shifted regime.
DRIFT_SCENARIOS = {
    "stable": {"pattern": "none", "mix": 0, "cvr": 0, "delay": 0},
    "abrupt": {"pattern": "abrupt", "start": 130, "mix": 1, "cvr": 1, "delay": 1},
    "gradual": {"pattern": "gradual", "start": 130, "ramp": 30, "mix": 1, "cvr": 1, "delay": 1},
    "periodic": {"pattern": "periodic", "start": 125, "period": 32, "mix": 1, "cvr": 1, "delay": 1},
    "mix_only": {"pattern": "abrupt", "start": 130, "mix": 1, "cvr": 0, "delay": 0},
    "cvr_only": {"pattern": "abrupt", "start": 130, "mix": 0, "cvr": 1, "delay": 0},
    "delay_only": {"pattern": "abrupt", "start": 130, "mix": 0, "cvr": 0, "delay": 1},
    "combined": {"pattern": "gradual", "start": 125, "ramp": 45, "mix": 1, "cvr": 1, "delay": 1},
}

SCENARIO_ORDER = tuple(DRIFT_SCENARIOS)


@dataclass
class Clicks:
    day: np.ndarray
    group: np.ndarray
    delay: np.ndarray   # H + 1 represents no conversion by H.
    probability: np.ndarray | None
    last_day: int

    def converted(self, horizon):
        return self.delay <= horizon

    def events(self, horizon):
        """Yield the click and feedback batches available at each tick."""
        arrival = self.day + self.delay
        observed = (self.delay <= horizon) & (arrival <= self.last_day)
        converters = np.flatnonzero(observed)
        order = converters[np.argsort(arrival[converters], kind="stable")]
        ticks = np.arange(self.last_day + 2)
        click_offsets = np.searchsorted(self.day, ticks)
        sale_offsets = np.searchsorted(arrival[order], ticks)
        for day in range(self.last_day + 1):
            clicks = slice(click_offsets[day], click_offsets[day + 1])
            sales = order[sale_offsets[day]:sale_offsets[day + 1]]
            yield clicks, (self.day[sales], self.group[sales], self.delay[sales]), sales


def delay_pmf(horizon, scale):
    edges = np.arange(horizon + 1)
    survival = np.exp(-edges / scale)
    return -np.diff(survival) / (1 - survival[-1])


def regime_weight(day, spec):
    """Fraction of the shifted regime at each calendar day, in [0, 1]."""
    pattern = spec["pattern"]
    if pattern == "none":
        return np.zeros(len(day))
    start = spec["start"]
    if pattern == "abrupt":
        return (day >= start).astype(float)
    if pattern == "gradual":
        return np.clip((day - start + 1) / float(spec["ramp"]), 0.0, 1.0)
    if pattern == "periodic":
        phase = 2 * np.pi * (day - start) / float(spec["period"])
        return np.where(day >= start, .5 * (1 - np.cos(phase)), 0.0)
    raise ValueError(f"Unknown drift pattern: {pattern}")


def drift_periods(spec, calendar_days, threshold=.02):
    """Contiguous calendar intervals where the shifted regime is active."""
    day = np.arange(calendar_days)
    active = regime_weight(day, spec) > threshold
    if not active.any():
        return []
    edges = np.flatnonzero(np.diff(np.r_[0, active.astype(int), 0]))
    return [[int(a), int(b)] for a, b in zip(edges[::2], edges[1::2])]


def simulate(config, scenario="stable"):
    """Draw independent clicks, with a conditional delay for positive clicks.

    Scenarios share the uniform draws of a given seed (common random numbers),
    so paired contrasts between scenarios are less noisy than independent runs.
    """
    spec = DRIFT_SCENARIOS[scenario]
    rng = np.random.default_rng(config["seed"])
    horizon = config["horizon_days"]
    day = np.repeat(np.arange(config["calendar_days"]), config["clicks_per_day"])
    weight = regime_weight(day, spec)
    distance = len(day)

    # Traffic mix, conversion probability and delay components each follow a
    # linear interpolation between the base and the shifted regime.
    w_mix = weight * spec["mix"]
    w_cvr = weight * spec["cvr"]
    w_delay = weight * spec["delay"]

    mix = (1 - w_mix)[:, None] * BASE_MIX + w_mix[:, None] * SHIFT_MIX
    sample = rng.random(distance)
    group = (sample[:, None] > mix.cumsum(axis=1)).sum(axis=1).clip(0, GROUPS - 1)

    probability = (1 - w_cvr) * BASE_CVR[group] + w_cvr * SHIFT_CVR[group]
    positive = rng.random(distance) < probability

    fast = np.stack([delay_pmf(horizon, 2.2 + .48 * g) for g in range(GROUPS)])
    start = min(5, horizon - 1)
    # The shifted regime keeps a fast component and adds a slower tail that
    # starts on day six; interpolating *towards* that mixture (rather than
    # towards the tail alone) keeps the drift continuous and realistic.
    tail = np.stack([
        np.pad(delay_pmf(horizon - start, 5.0), (start, 0)) for _ in range(GROUPS)
    ])
    shifted = .40 * fast + .60 * tail
    pmf = (1 - w_delay)[:, None] * fast[group] + w_delay[:, None] * shifted[group]
    quantile = rng.random(distance)
    delay = (quantile[:, None] > pmf.cumsum(axis=1)).sum(axis=1).clip(0, horizon - 1) + 1
    delay = np.where(positive, delay, horizon + 1)

    return Clicks(day, group, delay, probability, config["calendar_days"] - 1)


def scenario_details(name):
    spec = DRIFT_SCENARIOS[name]
    parts = [key for key in ("mix", "cvr", "delay") if spec.get(key)]
    return {"scenario": name, "drift_pattern": spec["pattern"],
            "drift_components": "+".join(parts) if parts else "none"}


class History:
    """Sufficient statistics updated only by arrived events."""

    def __init__(self, days, horizon):
        self.horizon = horizon
        self.day = -1
        self.clicks = np.zeros((days, GROUPS), dtype=int)
        self.sales = np.zeros((days, GROUPS, horizon), dtype=int)

    def ingest(self, day, groups, arrivals):
        cohort, group, delay = arrivals
        if day != self.day + 1 or np.any(cohort + delay != day):
            raise ValueError("Feedback must be ingested at its arrival tick.")
        self.clicks[day] = np.bincount(groups, minlength=GROUPS)
        np.add.at(self.sales, (cohort, group, delay - 1), 1)
        self.day = day

    def cohort(self, min_age, max_age):
        """Cohorts with age in [min_age, min(max_age, last complete day)]."""
        last = min(max_age, self.day)
        if last < min_age:
            return (np.zeros(0, dtype=int), np.zeros((0, GROUPS), dtype=int),
                    np.zeros((0, GROUPS, self.horizon), dtype=int))
        ages = np.arange(min_age, last + 1)
        index = self.day - ages
        return ages, self.clicks[index], self.sales[index]


def mature_mask(clicks, start, end, horizon, as_of):
    return ((clicks.day >= start) & (clicks.day < end)
            & (clicks.day + horizon <= as_of))
