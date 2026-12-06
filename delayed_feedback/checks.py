import numpy as np

from .data import Clicks, History, delay_pmf, mature_mask
from .metrics import metrics
from .models import (
    DelayedModels,
    censored_cvr,
    choose_window,
    coverage,
    coverage_pooled,
    exp_delay_fit,
    hazards,
    view,
)


def verify_boundaries():
    """Hand-built arrivals that pin down the three feedback boundaries."""
    h, w = 8, 3
    # Clicks at day zero include a conversion on day 2 and one on day 7.
    # The positive click on day 7 arrives by day 8 but is not mature then.
    clicks = Clicks(np.array([0, 0, 7]), np.zeros(3, dtype=int),
                    np.array([2, 7, 1]), np.array([.5, .5, .5]), 8)
    history = History(9, h)
    for t, (batch, arrivals, _) in enumerate(clicks.events(h)):
        if t == 2:
            assert view(history.cohort(1, 8), w)[2].sum() == 0
        history.ingest(t, clicks.group[batch], arrivals)
        if t == 2:
            assert view(history.cohort(1, 8), w)[2].sum() == 1
        if t == 7:
            caps, counts, visible = view(history.cohort(7, 7), w)
            events, risk = hazards(caps, counts, visible)
            assert caps.tolist() == [3] and counts.sum() - visible.sum() == 1
            assert history.sales[0].sum() == 2 and events.sum() == 1
            assert risk[0].tolist() == [2, 2, 1, 0, 0, 0, 0, 0]
            assert view(history.cohort(7, 7), h)[2].sum() == 2
    assert history.sales[7].sum() == 1
    assert mature_mask(clicks, 0, 9, h, 8).tolist() == [True, True, False]
    return {"feedback_visible_only_after_arrival": True,
            "late_feedback_right_censored_at_W": True,
            "tail_excluded_even_if_positive_already_visible": True}


def _synthetic_counts(cvr, coverage_by_age, counts_by_age):
    """Expected events and censored counts for a known CVR and delay CDF."""
    cvr = np.asarray(cvr, dtype=float)[None, :]
    counts = np.asarray(counts_by_age, dtype=float)[:, None] * np.ones((1, len(cvr)))
    covered = np.asarray(coverage_by_age, dtype=float)[:, None]
    events = counts * cvr * covered
    return events, counts - events, covered * np.ones((1, len(cvr)))


def verify_models():
    """Statistical sanity checks that the estimators recover known parameters."""
    horizon = 14
    pmf = delay_pmf(horizon, 3.0)
    cdf = np.r_[0.0, pmf.cumsum()]
    ages = np.array([1, 3, 7, 14])
    truth = np.array([.03, .09, .20])
    counts_by_age = np.array([400, 400, 400, 400])
    events_flat, censored_flat, covered = _synthetic_counts(
        truth, cdf[ages], counts_by_age)
    events = events_flat.sum(axis=0)
    estimate = censored_cvr(events, censored_flat, covered)
    assert np.allclose(estimate, truth, atol=2e-3), estimate

    # The MLE must be stationary: the score vanishes at the reported p.
    score = events / estimate - np.sum(censored_flat * covered /
                                       (1 - estimate[None, :] * covered), axis=0)
    assert np.all(np.abs(score) < 1e-2), score

    # ES-DFM importance weights must invert the censoring bias.
    naive = (events / counts_by_age.sum()).mean()
    esdfm = DelayedModels._esdfm(events_flat, censored_flat, covered,
                                 np.full(len(truth), naive))
    assert np.allclose(esdfm, truth, atol=5e-3), esdfm
    assert abs(naive - truth.mean()) > 1e-2

    # A truncated exponential rate is recovered from its own histogram.
    rates = np.array([.1, .3, .6])
    grid = np.arange(1, horizon + 1)
    for rate in rates:
        mass = np.exp(-rate * (grid - 1)) - np.exp(-rate * grid)
        expected = 5000 * mass / mass.sum()
        fitted, curve = exp_delay_fit(expected[None, :])
        assert abs(fitted[0] - rate) / rate < .08, (rate, fitted[0])
        assert curve[0, -1] > .99

    # Window selection never stalls when coverage stays below the target.
    assert choose_window([1, 2, 3], [.1, .2, .3], .9) == 3
    assert choose_window([1, 2, 3], [.6, .9, 1.0], .8) == 2
    return {"censored_likelihood_recovers_cvr": True,
            "censored_likelihood_stationary": True,
            "esdfm_weights_remove_censoring_bias": True,
            "exponential_delay_recovery": True,
            "adaptive_window_has_fallback": True}


def verify_coverage(history, lookback, windows, horizon):
    """Coverage is a monotone CDF in W and reaches one at the label horizon."""
    fractions = coverage(history, lookback, windows)
    assert np.all(np.diff(fractions) >= -1e-12), fractions
    assert np.all((fractions >= 0) & (fractions <= 1 + 1e-12)), fractions
    assert np.isclose(fractions[windows.index(horizon)], 1.0, atol=1e-6), fractions
    pooled = coverage_pooled(history, lookback, windows)
    assert np.all(np.diff(pooled) >= -1e-12), pooled
    return True


def verify_results(clicks, config, results, bias, daily, tuning, selected, scored):
    h, test = config["horizon_days"], config["test_start"]
    tail = (clicks.day >= test) & ~scored
    assert np.all(clicks.day[scored] + h <= clicks.last_day)
    assert np.all(clicks.day[tail] + h > clicks.last_day)
    assert all(r["n"] == scored.sum() for r in results + bias)
    assert all(r["last_maturity_day"] < test for r in tuning)
    assert selected == min(tuning, key=lambda r: (r["objective"], r["threshold"]))["threshold"]
    assert all(r["as_of"] == r["day"] - 1 for r in daily)
    assert all(r["w_days"] in config["windows_days"] for r in daily)
    for aggregate in results:
        trace = [r for r in daily if r["scored_n"] and r["model"] == aggregate["model"]
                 and r["policy"] == aggregate["policy"]]
        assert sum(r["scored_n"] for r in trace) == aggregate["n"]
        for field in ("log_loss", "bias", "cvr", "mean_prediction"):
            weighted = sum(r[field] * r["scored_n"] for r in trace) / aggregate["n"]
            assert np.isclose(weighted, aggregate[field], atol=1e-12)
    for r in bias:
        assert np.isclose(r["mean_prediction"] - r["cvr"], r["label_bias"])
        if "truth_cvr" in r:
            assert np.isclose(r["mean_prediction"] - r["truth_cvr"], r["truth_bias"])
        assert np.isclose(abs(r["label_bias"]), r["label_abs"])
    assert metrics(np.array([True, False]), np.array([.5, .5]))["pr_auc_ap"] == .5


def verify_policy(daily, config):
    """The adaptive window must be the shortest one whose historical coverage passes.

    ``historical_coverage`` is computed from the state that ends on ``day - 1``.
    Requiring it to reach the frozen threshold (or to fall back to the longest
    window) proves the policy is a deterministic function of past feedback: no
    row could have been produced with knowledge of a future conversion.
    """
    longest = max(config["windows_days"])
    for row in daily:
        if row["policy"] not in ("adaptive", "adaptive_pooled"):
            continue
        if row["selected_threshold"] is None:
            continue
        assert row["historical_coverage"] >= row["selected_threshold"] - 1e-12 \
            or row["w_days"] == longest, (row["day"], row["w_days"],
                                          row["historical_coverage"])
        assert row["as_of"] == row["day"] - 1
    return True
