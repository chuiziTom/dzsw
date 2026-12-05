import numpy as np


def rate(events, total):
    """Jeffreys smoothing for cell-wise Bernoulli models."""
    return (events + 0.5) / (total + 1)


def view(cohort, window):
    """Cap as-of ages and mask arrivals beyond the observation window."""
    ages, counts, sales = cohort
    caps = np.minimum(ages, window)
    bins = np.arange(1, sales.shape[-1] + 1)
    visible = sales * (bins <= caps[:, None, None])
    return caps, counts, visible


def hazards(caps, counts, sales):
    bins = np.arange(1, sales.shape[-1] + 1)
    events = sales.sum(axis=0)
    prior_events = sales.cumsum(axis=-1) - sales
    risk = ((counts[..., None] - prior_events) *
            (bins <= caps[:, None, None])).sum(axis=0)
    return events, risk


def fit_mature(history, lookback):
    _, counts, events = history.cohort(history.horizon, history.horizon + lookback - 1)
    return rate(events.sum(axis=(0, 2)), counts.sum(axis=0))


class DelayedModels:
    def __init__(self, history, lookback):
        horizon = history.horizon
        self.recent = history.cohort(1, lookback)
        anchor_age = max(lookback + 1, horizon)
        anchor = history.cohort(anchor_age, anchor_age + lookback - 1)
        anchor_events, anchor_risk = hazards(*view(anchor, horizon))
        self.tail = rate(anchor_events, anchor_risk)
        mass = anchor_events + .5
        self.cdf = np.pad(mass.cumsum(axis=1) / mass.sum(axis=1, keepdims=True),
                          ((0, 0), (1, 0)))
        self.cdf[:, -1] = 1.0

    def fit(self, window):
        caps, counts, sales = view(self.recent, window)
        events_by_age = sales.sum(axis=-1)
        events = events_by_age.sum(axis=0)
        naive = rate(events, counts.sum(axis=0))
        events_by_delay, risk = hazards(caps, counts, sales)
        hazard = np.where(risk > 0, rate(events_by_delay, risk), self.tail)
        survival = 1 - np.prod(1 - hazard, axis=-1)

        # Conditional on the historical delay law, the log likelihood in p
        # is concave. Include half a Bernoulli event and non-event for smoothing.
        f = self.cdf[:, caps].T
        censored = counts - events_by_age
        low, high = np.zeros_like(events, dtype=float), np.ones_like(events, dtype=float)
        for _ in range(32):
            p = (low + high) / 2
            score = ((events + .5) / p - .5 / (1 - p)
                     - (censored * f / (1 - p * f)).sum(axis=0))
            low = np.where(score > 0, p, low)
            high = np.where(score > 0, high, p)
        decomposition = (low + high) / 2
        waits = counts.sum() or 1
        # No-event observations contribute their censoring age, events their delay.
        information_age = ((censored * caps[:, None]).sum() +
                           (sales * np.arange(1, sales.shape[-1] + 1)).sum()) / waits
        return {"naive": naive, "survival": survival, "decomposition": decomposition}, {
            "train_n": int(counts.sum()),
            "observed_positives": int(events.sum()),
            "mean_training_age_days": float((counts * self.recent[0][:, None]).sum() / waits),
            "mean_observed_duration_days": float(information_age),
        }


def coverage(history, lookback, windows):
    """Share of positives seen by W among recently matured historical cohorts."""
    _, _, events = history.cohort(history.horizon, history.horizon + lookback - 1)
    counts = events.sum(axis=(0, 1))
    # Half-count in each bin avoids a zero denominator in sparse histories.
    counts = counts + .5
    return counts.cumsum()[np.asarray(windows) - 1] / counts.sum()


def choose_window(windows, fractions, target):
    return next(w for w, fraction in zip(windows, fractions) if fraction >= target)
