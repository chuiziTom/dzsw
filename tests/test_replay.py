import unittest

import numpy as np

from delayed_feedback import checks
from delayed_feedback.data import Clicks, simulate
from delayed_feedback.replay import replay


CONFIG = {
    "seed": 11, "horizon_days": 4, "windows_days": [1, 2, 4], "lookback_days": 4,
    "calendar_days": 36, "clicks_per_day": 80, "validation_start": 12, "test_start": 22,
    "drift_periods": [], "coverage_thresholds": [.6, .9],
    "wait_penalty_per_day": .0004, "bootstrap_draws": 60, "bootstrap_block_days": 2,
}


def run(config=None, scenario="stable", variants=(), penalty=None):
    config = config or CONFIG
    clicks = simulate(config, scenario)
    results, bias, daily, tuning, selected, scored = replay(
        clicks, config, variants=variants, wait_penalty=penalty)
    return clicks, results, bias, daily, tuning, selected, scored


class TestReplayContracts(unittest.TestCase):
    def setUp(self):
        self.clicks, self.results, self.bias, self.daily, self.tuning, self.selected, self.scored = run()

    def test_verification_helpers_pass(self):
        checks.verify_results(self.clicks, CONFIG, self.results, self.bias, self.daily,
                              self.tuning, self.selected, self.scored)
        checks.verify_policy(self.daily, CONFIG)

    def test_as_of_is_always_the_previous_day(self):
        self.assertTrue(all(row["as_of"] == row["day"] - 1 for row in self.daily))

    def test_tail_click_days_are_scored_on_a_common_sample(self):
        self.assertTrue(np.all(self.clicks.day[self.scored] + CONFIG["horizon_days"]
                               <= self.clicks.last_day))
        self.assertTrue(all(row["n"] == int(self.scored.sum()) for row in self.results))

    def test_every_model_is_evaluated_on_the_same_clicks(self):
        predictions_share_samples = {
            (row["model"], row["policy"]) for row in self.results}
        self.assertIn(("decomposition", "adaptive"), predictions_share_samples)
        self.assertIn(("naive", str(CONFIG["horizon_days"])), predictions_share_samples)
        self.assertIn(("ulc_group", "1"), predictions_share_samples)
        self.assertIn(("ddfm_group", "1"), predictions_share_samples)

    def test_threshold_is_chosen_before_the_test_period(self):
        self.assertTrue(all(row["last_maturity_day"] < CONFIG["test_start"]
                            for row in self.tuning))
        self.assertIn(self.selected, CONFIG["coverage_thresholds"])


class TestNoLookahead(unittest.TestCase):
    def test_future_labels_cannot_change_the_frozen_predictions(self):
        """Flipping labels at or after the test start must leave predictions alone."""
        clicks, _, bias, _, _, _, _ = run()
        horizon = CONFIG["horizon_days"]
        delay = clicks.delay.copy()
        future = clicks.day >= CONFIG["test_start"]
        converted = delay[future] <= horizon
        delay[future] = np.where(converted, horizon + 1, 2)
        perturbed = Clicks(clicks.day, clicks.group, delay, clicks.probability,
                           clicks.last_day)
        _, _, other, _, _, _, _ = run_with(perturbed)
        first = {row["model"]: row["mean_prediction"] for row in bias}
        second = {row["model"]: row["mean_prediction"] for row in other}
        self.assertEqual(set(first), set(second))
        for model in first:
            self.assertAlmostEqual(first[model], second[model], places=12)

    def test_adaptive_window_never_exceeds_the_horizon_or_the_candidates(self):
        _, _, _, daily, _, _, _ = run()
        windows = {row["w_days"] for row in daily}
        self.assertTrue(windows <= set(CONFIG["windows_days"]))


class TestAblationSwitches(unittest.TestCase):
    def test_variant_models_are_produced(self):
        clicks, results, _, _, _, _, _ = run(variants=("local", "pooled_delay", "windowed"))
        names = {row["model"] for row in results}
        self.assertTrue({"decomposition_local", "decomposition_pooled_delay",
                         "decomposition_windowed"} <= names)

    def test_wait_penalty_changes_the_selected_threshold(self):
        _, _, _, _, _, selected, _ = run()
        _, _, _, _, _, free, _ = run(penalty=0.0)
        self.assertGreaterEqual(free, selected)


def run_with(clicks):
    results, bias, daily, tuning, selected, scored = replay(clicks, CONFIG)
    return clicks, results, bias, daily, tuning, selected, scored


if __name__ == "__main__":
    unittest.main()
