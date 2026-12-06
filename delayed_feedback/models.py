"""Delayed-feedback estimators.

All estimators share the same click-level feature (the traffic group) and
answer the same question at a fixed observation window ``W``: what is
``p = P(T <= H | x)``?  The difference is what they do with clicks that have
not converted yet.

Notation
--------
``T``        latent delay of a click that converts within ``H``; ``delay <= H``.
``f``        ``F(min(a, W))``, the delay CDF at the as-of age (delay coverage).
``events``   clicks converted inside the window.
``censored`` clicks whose as-of age was reached without an observed conversion.
``g``        ``P(T = d | T <= H)``, the truncated delay distribution.

The censored CVR likelihood for one click is ``p * g(d)`` when a conversion is
observed at delay ``d`` and ``1 - p * F(a)`` when the click is right-censored
at age ``a``.  Because ``g`` is estimated from matured history rather than
jointly, the CVR term reduces to ``events * log p`` plus the censoring
complement.
"""

import numpy as np

from .data import GROUPS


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
    """Discrete-time event counts and at-risk counts per delay bin."""
    bins = np.arange(1, sales.shape[-1] + 1)
    events = sales.sum(axis=0)
    prior_events = sales.cumsum(axis=-1) - sales
    risk = ((counts[..., None] - prior_events) *
            (bins <= caps[:, None, None])).sum(axis=0)
    return events, risk


def fit_mature(history, lookback):
    """Label-only CVR on clicks that have been observed for the full horizon."""
    _, counts, events = history.cohort(history.horizon, history.horizon + lookback - 1)
    if counts.size == 0:
        return np.full(GROUPS, 0.5)
    return rate(events.sum(axis=(0, 2)), counts.sum(axis=0))


def delay_distribution(cohort, horizon, group_delay=True):
    """Truncated delay distribution estimated from a mature cohort.

    Returns ``(cdf, hazard)`` with shape ``(GROUPS, H + 1)`` and
    ``(GROUPS, H)``.  The hazard is the discrete-time Kaplan-Meier estimate of
    ``P(T = d | T >= d)``; the distribution is renormalised so that
    ``P(T <= H) = 1``, i.e. it is the distribution *conditional* on converting
    inside the label horizon.  This is exactly ``g(d) = P(T = d | T <= H)``.
    """
    caps, counts, sales = view(cohort, horizon)
    if counts.size == 0 or counts.sum() == 0:
        return None
    heads = 1 if not group_delay else GROUPS
    if not group_delay:
        counts = counts.sum(axis=1, keepdims=True)
        sales = sales.sum(axis=1, keepdims=True)
    events, risk = hazards(caps, counts, sales)
    safe = np.maximum(risk, 1e-12)
    hazard = np.where(risk > 0, rate(events, safe), 0.0)
    empty = risk.sum(axis=1) <= 0
    if empty.any():
        pooled = rate(events.sum(axis=0), safe.sum(axis=0))
        hazard = np.where(empty[:, None], pooled[None, :], hazard)
    hazard = np.clip(hazard, 1e-6, 1 - 1e-6)
    survival = np.concatenate(
        [np.ones((hazard.shape[0], 1)), np.cumprod(1 - hazard, axis=1)[:, :-1]],
        axis=1,
    )
    pmf = hazard * survival
    pmf = pmf / pmf.sum(axis=1, keepdims=True)
    cdf = np.pad(pmf.cumsum(axis=1), ((0, 0), (1, 0)))
    cdf[:, -1] = 1.0
    if heads == 1:
        hazard, cdf = np.repeat(hazard, GROUPS, axis=0), np.repeat(cdf, GROUPS, axis=0)
    return cdf, hazard


def censored_cvr(events, censored, cdf_at):
    """MLE of ``p = P(T <= H)`` with a known delay CDF and right censoring.

    Maximises ``sum events * log p + sum censored * log(1 - p * F(a))``.  The
    score ``events / p - sum censored * F / (1 - p * F)`` is strictly
    decreasing in ``p``, so a bisection is exact.  A flat prior is used: the
    smoothing comes from pooling every cohort inside the lookback window.
    """
    low = np.zeros_like(events, dtype=float)
    high = np.ones_like(events, dtype=float)
    for _ in range(64):
        p = .5 * (low + high)
        denominator = np.maximum(1 - p[None, :] * cdf_at, 1e-15)
        score = events / p - np.sum(censored * cdf_at / denominator, axis=0)
        low = np.where(score > 0, p, low)
        high = np.where(score > 0, high, p)
    return np.clip(.5 * (low + high), 1e-6, 1 - 1e-6)


def exp_delay_fit(events_by_delay):
    """Profile-free MLE of a truncated exponential delay law, per group.

    ``g(d) = (e^{-l(d-1)} - e^{-ld}) / (1 - e^{-lH})`` for ``d = 1..H``.  The
    rate is fitted on the matured delay histogram (events only), which is where
    the horizon is fully observed and ``l`` is identified; with a short window
    the joint ``(p, l)`` problem only identifies the product ``p * F(1)``.
    """
    groups, horizon = events_by_delay.shape
    lambdas = np.geomspace(2e-3, 6.0, 120)
    delays = np.arange(1, horizon + 1, dtype=float)
    denominator = np.maximum(-np.expm1(-lambdas * horizon), 1e-12)
    pmf = (np.exp(-lambdas[:, None] * (delays[None, :] - 1))
           - np.exp(-lambdas[:, None] * delays[None, :])) / denominator[:, None]
    cdf = np.clip(-np.expm1(-lambdas[:, None] * delays[None, :]) / denominator[:, None],
                  0.0, 1.0)
    log_pmf = np.log(np.maximum(pmf, 1e-300))
    rates = np.zeros(groups)
    curves = np.zeros((groups, horizon))
    events = events_by_delay.astype(float)
    for group in range(groups):
        objective = events[group] @ log_pmf.T
        if not np.isfinite(objective).any() or objective.max() <= -np.inf:
            rates[group], curves[group] = lambdas[0], cdf[0]
            continue
        best = int(np.argmax(objective))
        rates[group], curves[group] = lambdas[best], cdf[best]
    return rates, curves


def joint_exp_fit(events_by_delay, censored_by_age, alpha=.5, beta=.5):
    """Literal joint ``(p, lambda)`` profile likelihood, kept for diagnostics.

    This is the direct reading of Chapelle (2014): one likelihood over the
    conversion mass ``p`` and the exponential rate ``l``.  With a window short
    enough that only the product ``p * F(W)`` is identified the profile is flat
    in ``l`` and the answer is driven by the weak ``p`` prior, which is why the
    main baseline borrows ``l`` from matured history instead.
    """
    groups, horizon = events_by_delay.shape
    lambdas = np.geomspace(5e-3, 5.0, 61)
    delays = np.arange(1, horizon + 1, dtype=float)
    denominator = np.maximum(-np.expm1(-lambdas * horizon), 1e-12)
    pmf = (np.exp(-lambdas[:, None] * (delays[None, :] - 1))
           - np.exp(-lambdas[:, None] * delays[None, :])) / denominator[:, None]
    cdf = np.clip(-np.expm1(-lambdas[:, None] * delays[None, :]) / denominator[:, None],
                  0.0, 1.0)
    log_pmf = np.log(np.maximum(pmf, 1e-300))
    censored = censored_by_age.astype(float)

    estimates = np.zeros(groups)
    rates = np.zeros(groups)
    profile = np.zeros((groups, len(lambdas)))
    for group in range(groups):
        events = events_by_delay[group].astype(float)
        censored = censored_by_age[group].astype(float)
        count = events.sum()
        low = np.full(len(lambdas), 1e-9)
        high = np.full(len(lambdas), 1.0 - 1e-9)
        for _ in range(48):
            p = .5 * (low + high)
            denominator_censor = np.maximum(1.0 - p[:, None] * cdf, 1e-15)
            score = ((count + alpha - 1) / p + (1 - beta) / (1 - p)
                     - np.sum(censored[None, :] * cdf / denominator_censor, axis=1))
            low = np.where(score > 0, p, low)
            high = np.where(score > 0, high, p)
        p = .5 * (low + high)
        objective = ((count + alpha - 1) * np.log(p)
                     + (beta - 1) * np.log1p(-p)
                     + events[None, :] @ log_pmf.T
                     + np.sum(censored[None, :] * np.log(
                         np.maximum(1.0 - p[:, None] * cdf, 1e-300)), axis=1))
        best = int(np.argmax(objective))
        estimates[group] = p[best]
        rates[group] = lambdas[best]
        profile[group] = objective
    return estimates, rates, profile


class DelayedModels:
    """Fit every estimator on the same recent clicks for one window ``W``."""

    def __init__(self, history, lookback, group_delay=True):
        self.horizon = history.horizon
        self.lookback = lookback
        self.group_delay = group_delay
        self.recent = history.cohort(1, lookback)
        anchor_age = max(lookback + 1, self.horizon)
        self.anchor = history.cohort(anchor_age, anchor_age + lookback - 1)
        borrowed = delay_distribution(self.anchor, self.horizon, group_delay)
        self.cdf, self.hazard = borrowed if borrowed else (None, None)
        local = delay_distribution(history.cohort(self.horizon, lookback),
                                   self.horizon, group_delay)
        self.local_cdf = local[0] if local else None
        # The exponential rate is a *delay* parameter: it is fitted on the
        # matured anchor, where the horizon is fully observed.  Fitting it on
        # the window would make it degenerate (all visible mass at d <= W).
        anchor_caps, anchor_counts, anchor_sales = view(self.anchor, self.horizon)
        anchor_events, _ = hazards(anchor_caps, anchor_counts, anchor_sales)
        if anchor_events.sum() > 0:
            self.exp_rates, self.exp_cdf = exp_delay_fit(anchor_events)
        else:
            self.exp_rates, self.exp_cdf = None, None
        self._pooled_cdf = None

    def _fallback_cdf(self, cdf):
        if cdf is not None:
            return cdf
        uniform = np.ones((GROUPS, self.horizon + 1)) / self.horizon
        return np.pad(uniform.cumsum(axis=1), ((0, 0), (1, 0)))

    @property
    def pooled_cdf(self):
        if self._pooled_cdf is None:
            shared = delay_distribution(self.anchor, self.horizon, False)
            self._pooled_cdf = shared[0] if shared else self._fallback_cdf(self.cdf)
        return self._pooled_cdf

    def fit(self, window, variants=()):
        horizon = self.horizon
        caps, counts, sales = view(self.recent, window)
        clicks = counts.sum(axis=0)
        events_by_age = sales.sum(axis=-1)
        events = events_by_age.sum(axis=0)
        naive = rate(events, clicks)

        events_by_delay, risk = hazards(caps, counts, sales)
        hazard = np.where(risk > 0, rate(events_by_delay, np.maximum(risk, 1e-12)),
                          self.hazard if self.hazard is not None else .5)
        survival = np.clip(1 - np.prod(1 - hazard, axis=-1), 0.0, 1.0)

        censored = counts - events_by_age
        cdf = self._fallback_cdf(self.cdf)
        decomposition = censored_cvr(events, censored, cdf[:, caps].T)

        rates = self.exp_rates
        curves = self.exp_cdf
        if curves is None:
            curves = cdf[:, 1:]
            rates = np.zeros(GROUPS)
        # ``curves[:, j]`` is F(j + 1), so the capped age indexes it at ``age - 1``.
        chapelle = censored_cvr(events, censored, curves[:, caps - 1].T)
        esdfm = self._esdfm(events_by_age, censored, cdf[:, caps].T, naive)

        fits = {
            "naive": naive,
            "survival": survival,
            "decomposition": decomposition,
            "chapelle_exp": chapelle,
            "esdfm_weighted": esdfm,
        }
        if "local" in variants:
            local = self._fallback_cdf(self.local_cdf)
            fits["decomposition_local"] = censored_cvr(events, censored, local[:, caps].T)
        if "windowed" in variants:
            # No matured data at all: the delay histogram of the visible window
            # is treated as the whole distribution, so only p * G(W) is
            # identifiable and the estimate collapses towards the naive rate.
            mass = events_by_delay + .5
            mass[:, window:] = 0.0
            pmf = mass / mass.sum(axis=1, keepdims=True)
            cdf_windowed = np.pad(pmf.cumsum(axis=1), ((0, 0), (1, 0)))
            cdf_windowed[:, window:] = 1.0
            fits["decomposition_windowed"] = censored_cvr(
                events, censored, cdf_windowed[:, caps].T)
        if "pooled_delay" in variants:
            fits["decomposition_pooled_delay"] = censored_cvr(
                events, censored, self.pooled_cdf[:, caps].T)
        if "joint_exp" in variants:
            censored_by_age = np.zeros((GROUPS, horizon), dtype=float)
            for index, age in enumerate(caps):
                censored_by_age[:, age - 1] += censored[index]
            fits["chapelle_joint"], _, _ = joint_exp_fit(events_by_delay, censored_by_age)

        waits = clicks.sum() or 1
        information_age = (
            (censored * caps[:, None]).sum()
            + (sales * np.arange(1, sales.shape[-1] + 1)).sum()
        ) / waits
        details = {
            "train_n": int(clicks.sum()),
            "observed_positives": int(events.sum()),
            "mean_training_age_days": float((counts * self.recent[0][:, None]).sum() / waits),
            "mean_observed_duration_days": float(information_age),
            "mean_exponential_rate": float(np.mean(rates)),
        }
        return fits, details

    @staticmethod
    def _esdfm(events_by_age, censored, cdf_at, start, iterations=48):
        """ES-DFM importance weighting without duplicate insertion.

        With one row per click, ES-DFM's weights reduce to ``1 / F(a)`` for an
        observed conversion and ``prn = P(y=0 | no conversion by a)`` for a
        censored click; both are derived from the same delay CDF.  The CVR is
        the fixed point of the weighted log-loss, which is unbiased when the
        delay CDF is correct.
        """
        coverage = np.maximum(cdf_at, 1e-3)
        p = np.clip(start, 1e-4, 1 - 1e-4)
        for _ in range(iterations):
            prn = (1 - p[None, :]) / np.maximum(1 - p[None, :] * coverage, 1e-9)
            positive = np.sum(events_by_age / coverage, axis=0)
            negative = np.sum(censored * prn, axis=0)
            update = positive / np.maximum(positive + negative, 1e-12)
            p = .5 * (p + update)
        return np.clip(p, 1e-6, 1 - 1e-6)


def coverage_pooled(history, lookback, windows, halflife=None):
    """Pooled historical delay coverage, retained as an ablation."""
    ages, _, events = history.cohort(history.horizon, history.horizon + lookback - 1)
    if events.size == 0:
        return np.ones(len(windows))
    weights = _age_weights(ages, history.horizon, halflife)
    mass = (events * weights[:, None, None]).sum(axis=(0, 1)) + 0.5
    return np.clip(mass.cumsum()[np.asarray(windows) - 1] / mass.sum(), 0, 1)


def _age_weights(ages, horizon, halflife):
    """Optional recency weighting of matured cohorts, oldest cohorts last."""
    if halflife is None or len(ages) == 0:
        return np.ones(len(ages))
    return .5 ** ((ages - horizon) / float(halflife))


def coverage(history, lookback, windows, halflife=None, delay_prior=20.0,
             cvr_prior=50.0):
    r"""Delay coverage of the current traffic mix.

    ``G_hat(W) = sum_g n_g p_g G_g(W) / sum_g n_g p_g`` where ``n_g`` is the
    recent click count of group ``g``, ``p_g`` the matured group CVR and
    ``G_g`` the group delay CDF.  Group delay PMFs shrink toward the pooled PMF
    (``delay_prior`` pseudo conversions) and group CVRs toward the pooled CVR
    (``cvr_prior`` pseudo clicks) so that small groups cannot dominate.
    """
    ages, mature_counts, mature_events = history.cohort(
        history.horizon, history.horizon + lookback - 1
    )
    _, recent_counts, _ = history.cohort(1, lookback)
    if mature_events.size == 0 or recent_counts.size == 0:
        return np.ones(len(windows))

    weights = _age_weights(ages, history.horizon, halflife)
    events_by_group = (mature_events * weights[:, None, None]).sum(axis=0)
    mature_clicks = (mature_counts * weights[:, None]).sum(axis=0)
    current_clicks = recent_counts.sum(axis=0)
    horizon = history.horizon

    pooled_events = events_by_group.sum(axis=0)
    pooled_pmf = (pooled_events + 0.5) / (pooled_events.sum() + 0.5 * horizon)
    group_pmf = (
        events_by_group + delay_prior * pooled_pmf[None, :]
    ) / (events_by_group.sum(axis=1, keepdims=True) + delay_prior)
    group_cdf = np.clip(group_pmf.cumsum(axis=1), 0, 1)

    pooled_cvr = (pooled_events.sum() + 0.5) / (mature_clicks.sum() + 1)
    group_cvr = (
        events_by_group.sum(axis=1) + cvr_prior * pooled_cvr
    ) / (mature_clicks + cvr_prior)
    positive_mass = current_clicks * group_cvr
    if positive_mass.sum() <= 0:
        return coverage_pooled(history, lookback, windows, halflife)
    return np.clip(
        (group_cdf[:, np.asarray(windows) - 1].T @ positive_mass) / positive_mass.sum(),
        0, 1,
    )


def choose_window(windows, fractions, target):
    """Shortest window whose coverage reaches ``target``.

    Falls back to the longest window when no candidate reaches the target: under
    drift the historical delay CDF can understate current coverage, and a policy
    that raised ``StopIteration`` there would silently stop the replay.
    """
    for window, fraction in zip(windows, fractions):
        if fraction >= target:
            return window
    return windows[-1]
