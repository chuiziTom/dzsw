import unittest

import numpy as np

from delayed_feedback.data import (
    BASE_CVR,
    Clicks,
    DRIFT_SCENARIOS,
    History,
    drift_periods,
    mature_mask,
    regime_weight,
    simulate,
)


CONFIG = {
    "seed": 7, "horizon_days": 4, "windows_days": [1, 2, 4], "lookback_days": 4,
    "calendar_days": 30, "clicks_per_day": 50, "validation_start": 12, "test_start": 20,
    "drift_periods": [], "coverage_thresholds": [.7, .9],
    "wait_penalty_per_day": .0004, "bootstrap_draws": 40, "bootstrap_block_days": 2,
}


class TestSimulation(unittest.TestCase):
    def test_same_seed_is_reproducible(self):
        first = simulate(CONFIG, "stable")
        second = simulate(CONFIG, "stable")
        np.testing.assert_array_equal(first.delay, second.delay)
        np.testing.assert_array_equal(first.group, second.group)

    def test_different_seed_changes_draws(self):
        other = simulate({**CONFIG, "seed": 8}, "stable")
        self.assertFalse(np.array_equal(simulate(CONFIG, "stable").group, other.group))

    def test_negative_delays_only_outside_horizon(self):
        clicks = simulate(CONFIG, "stable")
        self.assertTrue(np.all(clicks.delay >= 1))
        self.assertTrue(np.all(clicks.delay[clicks.converted(4)] <= 4))
        self.assertTrue(np.all(clicks.delay[~clicks.converted(4)] == 5))

    def test_true_probability_matches_base_regime(self):
        clicks = simulate(CONFIG, "stable")
        for group in range(6):
            mask = clicks.group == group
            self.assertAlmostEqual(clicks.probability[mask][0], BASE_CVR[group])


class TestRegime(unittest.TestCase):
    """The regime weight is checked against the scenario spec, not against
    hard-coded days, so moving a drift start does not silently break the test.
    """

    def test_stable_has_no_drift(self):
        day = np.arange(30)
        self.assertTrue(np.all(regime_weight(day, DRIFT_SCENARIOS["stable"]) == 0))
        self.assertEqual(drift_periods(DRIFT_SCENARIOS["stable"], 30), [])

    def test_abrupt_is_a_step(self):
        spec = DRIFT_SCENARIOS["abrupt"]
        start = spec["start"]
        day = np.arange(start + 20)
        weight = regime_weight(day, spec)
        self.assertTrue(np.all(weight[:start] == 0))
        self.assertTrue(np.all(weight[start:] == 1))
        self.assertEqual(drift_periods(spec, start + 20), [[start, start + 20]])

    def test_gradual_ramps_between_zero_and_one(self):
        spec = DRIFT_SCENARIOS["gradual"]
        start, ramp = spec["start"], spec["ramp"]
        day = np.arange(start + ramp + 10)
        weight = regime_weight(day, spec)
        self.assertAlmostEqual(weight[start - 1], 0)
        self.assertAlmostEqual(weight[start + ramp - 1], 1)
        self.assertTrue(np.all((weight >= 0) & (weight <= 1)))
        self.assertTrue(np.all(np.diff(weight[start - 1:start + ramp]) >= 0))

    def test_periodic_oscillates(self):
        spec = DRIFT_SCENARIOS["periodic"]
        start, period = spec["start"], spec["period"]
        day = np.arange(start + 2 * period)
        weight = regime_weight(day, spec)
        self.assertAlmostEqual(weight[start], 0)
        self.assertAlmostEqual(weight[start + period // 2], 1)
        self.assertGreater(weight.max(), .99)
        self.assertLess(weight.min(), .01)

    def test_component_flags_isolate_the_drift(self):
        """Each flag switches on exactly one drifted component."""
        start = DRIFT_SCENARIOS["abrupt"]["start"]
        long = {**CONFIG, "calendar_days": start + 40, "clicks_per_day": 40,
                "horizon_days": 7, "lookback_days": 7, "windows_days": [1, 7],
                "test_start": start + 20, "validation_start": start - 20}
        stable = simulate(long, "stable")

        delay_only = simulate(long, "delay_only")
        np.testing.assert_array_equal(delay_only.group, stable.group)
        np.testing.assert_allclose(delay_only.probability, stable.probability)
        self.assertFalse(np.array_equal(delay_only.delay, stable.delay))

        cvr_only = simulate(long, "cvr_only")
        np.testing.assert_array_equal(cvr_only.group, stable.group)
        self.assertFalse(np.allclose(cvr_only.probability, stable.probability))
        both = (cvr_only.delay <= 7) & (stable.delay <= 7)
        np.testing.assert_array_equal(cvr_only.delay[both], stable.delay[both])
        self.assertFalse(np.array_equal(cvr_only.delay, stable.delay))

        mix_only = simulate(long, "mix_only")
        self.assertFalse(np.array_equal(mix_only.group, stable.group))
        np.testing.assert_allclose(mix_only.probability, BASE_CVR[mix_only.group])


class TestStream(unittest.TestCase):
    def setUp(self):
        self.clicks = simulate(CONFIG, "stable")

    def test_feedback_arrives_exactly_on_its_tick(self):
        for tick, (_, arrivals, _) in enumerate(self.clicks.events(4)):
            cohort, _, delay = arrivals
            np.testing.assert_array_equal(cohort + delay, tick)

    def test_no_feedback_before_arrival(self):
        seen = set()
        for tick, (batch, arrivals, _) in enumerate(self.clicks.events(4)):
            for index in range(batch.start, batch.stop):
                self.assertNotIn(index, seen)
            seen.update(int(i) for i in np.flatnonzero(
                (self.clicks.day + self.clicks.delay) == tick))
            for cohort, group, delay in zip(*arrivals):
                self.assertEqual(cohort + delay, tick)

    def test_history_rejects_early_feedback(self):
        history = History(self.clicks.last_day + 1, 4)
        history.ingest(0, self.clicks.group[:5], (np.zeros(0, int), np.zeros(0, int),
                                                  np.zeros(0, int)))
        with self.assertRaises(ValueError):
            history.ingest(2, self.clicks.group[:1],
                           (np.array([0]), np.array([0]), np.array([2])))

    def test_empty_cohort_before_enough_days(self):
        history = History(self.clicks.last_day + 1, 4)
        for tick, (batch, arrivals, _) in enumerate(self.clicks.events(4)):
            if tick == 2:
                ages, counts, sales = history.cohort(4, 8)
                self.assertEqual(len(ages), 0)
                self.assertEqual(counts.shape, (0, 6))
            history.ingest(tick, self.clicks.group[batch], arrivals)

    def test_mature_mask_requires_full_horizon(self):
        mask = mature_mask(self.clicks, 0, 10, 4, 9)
        self.assertTrue(np.all(self.clicks.day[mask] + 4 <= 9))
        self.assertFalse(np.any(mask & (self.clicks.day > 5)))


if __name__ == "__main__":
    unittest.main()
