from dataclasses import dataclass

import numpy as np


GROUPS = 6


@dataclass
class Clicks:
    day: np.ndarray
    group: np.ndarray
    delay: np.ndarray   # H+1 represents no conversion by H.
    probability: np.ndarray | None
    last_day: int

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


def simulate(config, scenario):
    """Draw independent clicks, with a conditional delay for positive clicks."""
    rng = np.random.default_rng(config["seed"])
    horizon = config["horizon_days"]
    day = np.repeat(np.arange(config["calendar_days"]), config["clicks_per_day"])
    shifted = np.zeros(len(day), dtype=bool)
    if scenario == "drift":
        for lower, upper in config["drift_periods"]:
            shifted |= (day >= lower) & (day < upper)

    base_mix = np.array([.26, .19, .17, .14, .13, .11])
    shift_mix = np.array([.13, .16, .16, .17, .18, .20])
    sample = rng.random(len(day))
    group = np.where(shifted, np.searchsorted(shift_mix.cumsum(), sample),
                     np.searchsorted(base_mix.cumsum(), sample)).clip(0, GROUPS - 1)
    base_p = np.array([.035, .055, .078, .105, .145, .20])
    shift_p = np.array([.045, .078, .115, .145, .19, .265])
    probability = np.where(shifted, shift_p[group], base_p[group])
    positive = rng.random(len(day)) < probability
    quantile = rng.random(len(day))
    delay = np.full(len(day), horizon + 1, dtype=int)
    for regime in (False, True):
        for g in range(GROUPS):
            mask = positive & (shifted == regime) & (group == g)
            pmf = delay_pmf(horizon, 2.2 + .48 * g)
            if regime:
                # A fast component and a slower tail beginning on day six.
                start = min(5, horizon - 1)
                slow = np.pad(delay_pmf(horizon - start, 5.0), (start, 0))
                pmf = .40 * pmf + .60 * slow
            delay[mask] = np.searchsorted(pmf.cumsum(), quantile[mask]) + 1
    return Clicks(day, group, delay, probability, config["calendar_days"] - 1)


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
        ages = np.arange(min_age, min(max_age, self.day) + 1)
        index = self.day - ages
        return ages, self.clicks[index], self.sales[index]


def mature_mask(clicks, start, end, horizon, as_of):
    return ((clicks.day >= start) & (clicks.day < end)
            & (clicks.day + horizon <= as_of))
