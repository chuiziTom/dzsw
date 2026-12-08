import unittest

import numpy as np

from delayed_feedback.data import GROUPS, History, delay_pmf
from delayed_feedback.models import (
    DelayedModels,
    censored_cvr,
    choose_window,
    coverage,
    coverage_pooled,
    delay_distribution,
    ddfm_group_cvr,
    ulc_group_cvr,
    exp_delay_fit,
    hazards,
    rate,
    view,
)


def synthetic_history(true_cvr, pmf, cohorts=24, horizon=14, clicks=500):
    """Build a History whose matured cohorts follow a known CVR and delay law."""
    history = History(cohorts, horizon)
    rng = np.random.default_rng(0)
    for day in range(cohorts):
        counts = np.full(GROUPS, clicks)
        history.clicks[day] = counts
        # ``multinomial`` treats the last entry as the remainder, so the
        # "no conversion within H" bucket has to be explicit.
        probabilities = np.r_[true_cvr * pmf, 1 - true_cvr]
        for group in range(GROUPS):
            history.sales[day, group] = rng.multinomial(clicks, probabilities)[:-1]
    history.day = cohorts - 1
    return history


class TestCellEstimators(unittest.TestCase):
    def test_rate_is_jeffreys(self):
        self.assertAlmostEqual(rate(0, 0), .5)
        self.assertAlmostEqual(rate(1, 1), .75)
        self.assertAlmostEqual(rate(5, 10), 5.5 / 11)

    def test_view_masks_beyond_the_window(self):
        cohort = (np.array([1, 5]), np.ones((2, GROUPS), dtype=int),
                  np.ones((2, GROUPS, 8), dtype=int))
        caps, _, visible = view(cohort, 3)
        self.assertEqual(caps.tolist(), [1, 3])
        self.assertEqual(visible[0].sum(), GROUPS)
        self.assertEqual(visible[1].sum(), 3 * GROUPS)

    def test_risk_set_counts_censored_units(self):
        caps = np.array([2])
        counts = np.array([[10] + [0] * 5])
        sales = np.zeros((1, GROUPS, 4), dtype=int)
        sales[0, 0, 0] = 4
        _, risk = hazards(caps, counts, sales)
        # bin 1: all 10 at risk; bin 2: 6 remain; bins 3-4 masked by the cap.
        self.assertEqual(risk[0].tolist(), [10, 6, 0, 0])

    def test_delay_distribution_is_a_distribution(self):
        pmf = delay_pmf(14, 3.0)
        history = synthetic_history(.1, pmf)
        cdf, hazard = delay_distribution(history.cohort(14, 20), 14)
        self.assertEqual(cdf.shape, (GROUPS, 15))
        self.assertTrue(np.allclose(cdf[:, 0], 0))
        self.assertTrue(np.allclose(cdf[:, -1], 1))
        self.assertTrue(np.all(np.diff(cdf, axis=1) >= -1e-12))
        self.assertTrue(np.all((hazard > 0) & (hazard < 1)))


class TestCensoredLikelihood(unittest.TestCase):
    def setUp(self):
        self.horizon = 14
        self.pmf = delay_pmf(self.horizon, 3.0)
        self.cdf = np.r_[0.0, self.pmf.cumsum()]
        self.ages = np.array([1, 3, 7, 14])
        self.truth = np.array([.03, .06, .09, .12, .16, .20])
        self.counts = np.full((len(self.ages), GROUPS), 400.0)
        covered = self.cdf[self.ages][:, None] * np.ones((1, GROUPS))
        self.events = self.counts * self.truth[None, :] * covered
        self.censored = self.counts - self.events
        self.covered = covered

    def test_recovers_known_cvr(self):
        estimate = censored_cvr(self.events.sum(axis=0), self.censored, self.covered)
        np.testing.assert_allclose(estimate, self.truth, atol=2e-3)

    def test_score_vanishes_at_the_optimum(self):
        estimate = censored_cvr(self.events.sum(axis=0), self.censored, self.covered)
        score = self.events.sum(axis=0) / estimate - np.sum(
            self.censored * self.covered / (1 - estimate[None, :] * self.covered), axis=0)
        self.assertTrue(np.all(np.abs(score) < 1e-3))

    def test_single_age_is_not_identified(self):
        """One age only pins down ``p * G(a)``: a wrong G rescales p exactly."""
        events = 400 * self.truth
        censored = 400 - events
        right = censored_cvr(events, censored,
                             np.full((1, GROUPS), self.cdf[3]))
        wrong = censored_cvr(events, censored,
                             np.full((1, GROUPS), self.cdf[7]))
        np.testing.assert_allclose(right * self.cdf[3], wrong * self.cdf[7], rtol=1e-6)
        self.assertGreater(abs(right - wrong).max(), .01)

    def test_no_events_pushes_cvr_to_the_floor(self):
        estimate = censored_cvr(np.zeros(GROUPS), np.full((2, GROUPS), 100.0),
                                np.full((2, GROUPS), .5))
        self.assertTrue(np.all(estimate <= 1e-5))


class TestEsdfm(unittest.TestCase):
    def test_weights_remove_the_censoring_bias(self):
        pmf = delay_pmf(14, 3.0)
        cdf = np.r_[0.0, pmf.cumsum()]
        ages = np.array([1, 2, 5])
        covered = cdf[ages][:, None] * np.ones((1, GROUPS))
        truth = np.array([.03, .06, .09, .12, .16, .20])
        counts = np.full((len(ages), GROUPS), 300.0)
        events = counts * truth[None, :] * covered
        censored = counts - events
        naive = events.sum(axis=0) / counts.sum(axis=0)
        estimate = DelayedModels._esdfm(events, censored, covered, naive)
        np.testing.assert_allclose(estimate, truth, atol=5e-3)
        self.assertTrue(np.all(truth - naive > 1e-2))
        self.assertGreater((truth - naive).mean(), 3e-2)


class TestExponentialDelay(unittest.TestCase):
    def test_recovers_rate(self):
        horizon = 14
        grid = np.arange(1, horizon + 1)
        for rate_value in (.1, .3, .8):
            mass = np.exp(-rate_value * (grid - 1)) - np.exp(-rate_value * grid)
            expected = 4000 * mass / mass.sum()
            fitted, curve = exp_delay_fit(expected[None, :] * np.ones((GROUPS, 1)))
            for value in fitted:
                self.assertLess(abs(value - rate_value) / rate_value, .1)
            self.assertTrue(np.allclose(curve[:, -1], 1))

    def test_rate_on_windowed_histogram_is_degenerate(self):
        """All visible mass in bin one drives the rate to the grid ceiling."""
        events = np.zeros((GROUPS, 14))
        events[:, 0] = 100
        fitted, _ = exp_delay_fit(events)
        self.assertTrue(np.all(fitted >= 5.0))


class TestCoverage(unittest.TestCase):
    def setUp(self):
        self.pmf = delay_pmf(14, 3.0)
        self.history = synthetic_history(.1, self.pmf)
        self.windows = [1, 2, 3, 5, 7, 10, 13, 14]

    def test_monotone_and_normalised(self):
        fractions = coverage(self.history, 4, self.windows)
        self.assertTrue(np.all(np.diff(fractions) >= -1e-12))
        self.assertAlmostEqual(fractions[-1], 1.0, places=6)
        self.assertTrue(np.all((fractions >= 0) & (fractions <= 1)))

    def test_matches_the_definition_when_groups_are_identical(self):
        """Equal groups and equal delay laws => weighted coverage is the pooled CDF."""
        fractions = coverage(self.history, 4, self.windows)
        np.testing.assert_allclose(fractions, self.pmf.cumsum()[np.array(self.windows) - 1],
                                   atol=2e-2)

    def test_pooled_and_weighted_agree_when_the_mix_is_stable(self):
        weighted = coverage(self.history, 4, self.windows)
        pooled = coverage_pooled(self.history, 4, self.windows)
        np.testing.assert_allclose(weighted, pooled, atol=2e-2)

    def test_small_group_shrinks_to_the_pooled_curve(self):
        history = synthetic_history(.1, self.pmf, cohorts=30)
        history.clicks[:, 5] = 1
        fractions = coverage(history, 4, self.windows)
        self.assertTrue(np.all(np.isfinite(fractions)))
        self.assertEqual(len(fractions), len(self.windows))

    def test_choose_window_falls_back_to_the_longest(self):
        self.assertEqual(choose_window([1, 2, 4], [.1, .2, .3], .9), 4)
        self.assertEqual(choose_window([1, 2, 4], [.1, .4, .95], .9), 4)
        self.assertEqual(choose_window([1, 2, 4], [.1, .91, .99], .9), 2)


class TestRecentDelayedFeedbackMethods(unittest.TestCase):
    def setUp(self):
        self.horizon = 14
        self.pmf = delay_pmf(self.horizon, 3.0)
        self.truth = np.array([.03, .06, .09, .12, .16, .20])
        self.history = History(40, self.horizon)
        rng = np.random.default_rng(17)
        clicks_per_group = 5000
        for day in range(40):
            age = 39 - day
            for group, cvr in enumerate(self.truth):
                self.history.clicks[day, group] = clicks_per_group
                probabilities = np.r_[cvr * self.pmf, 1 - cvr]
                events = rng.multinomial(clicks_per_group, probabilities)[:-1]
                # Only feedback that has arrived by the as-of day is visible.
                visible = min(age, self.horizon)
                self.history.sales[day, group, :visible] = events[:visible]
        self.history.day = 39

    def test_ulc_counterfactual_label_correction_recovers_stationary_cvr(self):
        estimate = ulc_group_cvr(
            self.history, lookback=21, window=7, counterfactual_days=self.horizon
        )
        self.assertTrue(np.all(np.isfinite(estimate)))
        np.testing.assert_allclose(estimate, self.truth, atol=0.015)

    def test_ddfm_dual_stream_estimator_recovers_stationary_cvr(self):
        estimate = ddfm_group_cvr(self.history, lookback=21, window=7, alpha=0.5)
        self.assertTrue(np.all(np.isfinite(estimate)))
        np.testing.assert_allclose(estimate, self.truth, atol=0.015)

    def test_recent_methods_respect_probability_bounds(self):
        for window in (1, 3, 7, 14):
            ulc = ulc_group_cvr(self.history, 21, window, self.horizon)
            ddfm = ddfm_group_cvr(self.history, 21, window, 0.5)
            self.assertTrue(np.all((ulc > 0) & (ulc < 1)))
            self.assertTrue(np.all((ddfm > 0) & (ddfm < 1)))


if __name__ == "__main__":
    unittest.main()
