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


def fit_exponential_delay(events_by_delay, censored_by_age):
    """Fit a finite-horizon truncated-exponential delayed-feedback model.

    This is a Chapelle-style parametric baseline: p is the conversion mass by H,
    while lambda controls the conditional delay distribution. Both are estimated
    from event and right-censoring likelihood contributions.
    """
    groups, horizon = events_by_delay.shape
    lambdas = np.geomspace(5e-3, 5.0, 61)
    delays = np.arange(1, horizon + 1, dtype=float)
    denominator = -np.expm1(-lambdas * horizon)
    pmf = (
        np.exp(-lambdas[:, None] * (delays[None, :] - 1))
        - np.exp(-lambdas[:, None] * delays[None, :])
    ) / denominator[:, None]
    cdf = -np.expm1(-lambdas[:, None] * delays[None, :]) / denominator[:, None]
    cdf = np.clip(cdf, 0.0, 1.0)

    estimates = np.zeros(groups, dtype=float)
    rates = np.zeros(groups, dtype=float)
    for group in range(groups):
        events = events_by_delay[group].astype(float)
        censored = censored_by_age[group].astype(float)
        event_count = events.sum()
        low = np.full(len(lambdas), 1e-9)
        high = np.full(len(lambdas), 1.0 - 1e-9)

        for _ in range(40):
            p = (low + high) / 2
            denominator_censor = np.maximum(1.0 - p[:, None] * cdf, 1e-15)
            score = (
                (event_count + 0.5) / p
                - 0.5 / (1.0 - p)
                - np.sum(censored[None, :] * cdf / denominator_censor, axis=1)
            )
            low = np.where(score > 0, p, low)
            high = np.where(score > 0, high, p)
        p = (low + high) / 2

        objective = (
            (event_count + 0.5) * np.log(p)
            + 0.5 * np.log1p(-p)
            + np.sum(events[None, :] * np.log(np.maximum(pmf, 1e-300)), axis=1)
            + np.sum(
                censored[None, :] * np.log(np.maximum(1.0 - p[:, None] * cdf, 1e-300)),
                axis=1,
            )
        )
        best = int(np.argmax(objective))
        estimates[group] = p[best]
        rates[group] = lambdas[best]
    return estimates, rates


class DelayedModels:
    def __init__(self, history, lookback):
        horizon = history.horizon
        self.recent = history.cohort(1, lookback)
        anchor_age = max(lookback + 1, horizon)
        anchor = history.cohort(anchor_age, anchor_age + lookback - 1)
        anchor_events, anchor_risk = hazards(*view(anchor, horizon))
        self.tail = rate(anchor_events, anchor_risk)
        mass = anchor_events + 0.5
        self.cdf = np.pad(
            mass.cumsum(axis=1) / mass.sum(axis=1, keepdims=True),
            ((0, 0), (1, 0)),
        )
        self.cdf[:, -1] = 1.0

    def fit(self, window):
        caps, counts, sales = view(self.recent, window)
        events_by_age = sales.sum(axis=-1)
        events = events_by_age.sum(axis=0)
        naive = rate(events, counts.sum(axis=0))
        events_by_delay, risk = hazards(caps, counts, sales)
        hazard = np.where(risk > 0, rate(events_by_delay, risk), self.tail)
        survival = 1 - np.prod(1 - hazard, axis=-1)

        f = self.cdf[:, caps].T
        censored = counts - events_by_age
        low = np.zeros_like(events, dtype=float)
        high = np.ones_like(events, dtype=float)
        for _ in range(32):
            p = (low + high) / 2
            score = (
                (events + 0.5) / p
                - 0.5 / (1 - p)
                - (censored * f / (1 - p * f)).sum(axis=0)
            )
            low = np.where(score > 0, p, low)
            high = np.where(score > 0, high, p)
        decomposition = (low + high) / 2

        censored_by_age = np.zeros((counts.shape[1], sales.shape[-1]), dtype=float)
        for cohort_index, age in enumerate(caps):
            censored_by_age[:, age - 1] += censored[cohort_index]
        chapelle_exp, exp_rate = fit_exponential_delay(events_by_delay, censored_by_age)

        waits = counts.sum() or 1
        information_age = (
            (censored * caps[:, None]).sum()
            + (sales * np.arange(1, sales.shape[-1] + 1)).sum()
        ) / waits
        return {
            "naive": naive,
            "survival": survival,
            "decomposition": decomposition,
            "chapelle_exp": chapelle_exp,
        }, {
            "train_n": int(counts.sum()),
            "observed_positives": int(events.sum()),
            "mean_training_age_days": float(
                (counts * self.recent[0][:, None]).sum() / waits
            ),
            "mean_observed_duration_days": float(information_age),
            "mean_exponential_rate": float(exp_rate.mean()),
        }


def coverage_pooled(history, lookback, windows):
    """Pooled historical delay coverage, retained as an ablation."""
    _, _, events = history.cohort(history.horizon, history.horizon + lookback - 1)
    counts = events.sum(axis=(0, 1)) + 0.5
    return counts.cumsum()[np.asarray(windows) - 1] / counts.sum()


def coverage(history, lookback, windows):
    """Estimate delay coverage for the recent click mix.

    Group delay PMFs shrink toward the pooled PMF with 20 prior conversions;
    group CVRs shrink toward pooled CVR with 50 prior clicks. Positive-mass
    weights are then computed from recent group traffic.
    """
    _, mature_counts, mature_events = history.cohort(
        history.horizon, history.horizon + lookback - 1
    )
    _, recent_counts, _ = history.cohort(1, lookback)
    events_by_group = mature_events.sum(axis=0)
    mature_clicks = mature_counts.sum(axis=0)
    current_clicks = recent_counts.sum(axis=0)
    horizon = history.horizon

    pooled_events = events_by_group.sum(axis=0)
    pooled_pmf = (pooled_events + 0.5) / (pooled_events.sum() + 0.5 * horizon)
    delay_prior = 20.0
    group_pmf = (
        events_by_group + delay_prior * pooled_pmf[None, :]
    ) / (events_by_group.sum(axis=1, keepdims=True) + delay_prior)
    group_cdf = group_pmf.cumsum(axis=1)

    pooled_cvr = (pooled_events.sum() + 0.5) / (mature_clicks.sum() + 1)
    cvr_prior = 50.0
    group_cvr = (
        events_by_group.sum(axis=1) + cvr_prior * pooled_cvr
    ) / (mature_clicks + cvr_prior)
    positive_mass = current_clicks * group_cvr
    if positive_mass.sum() <= 0:
        return coverage_pooled(history, lookback, windows)
    return (group_cdf[:, np.asarray(windows) - 1].T @ positive_mass) / positive_mass.sum()


def choose_window(windows, fractions, target):
    return next(w for w, fraction in zip(windows, fractions) if fraction >= target)
