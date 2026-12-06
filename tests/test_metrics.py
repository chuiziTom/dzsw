import unittest

import numpy as np

from delayed_feedback.metrics import (
    BlockBootstrap,
    average_precision,
    expected_calibration_error,
    exponential_decay,
    log_loss,
    metrics,
    summarize,
)


class TestPointMetrics(unittest.TestCase):
    def test_log_loss_matches_the_definition(self):
        y = np.array([1, 0])
        p = np.array([.8, .3])
        self.assertAlmostEqual(log_loss(y, p), -(np.log(.8) + np.log(.7)) / 2)

    def test_ap_perfect_and_reversed(self):
        y = np.array([1, 1, 0, 0])
        self.assertAlmostEqual(average_precision(y, np.array([.9, .8, .2, .1])), 1.0)
        self.assertAlmostEqual(average_precision(y, np.array([.1, .2, .8, .9])), 5 / 12)

    def test_ap_constant_score_is_the_base_rate(self):
        y = np.array([1, 0, 0, 0])
        self.assertAlmostEqual(average_precision(y, np.full(4, .5)), .25)

    def test_ap_handles_ties_without_double_counting(self):
        y = np.array([1, 0, 0, 1])
        p = np.array([.6, .6, .6, .6])
        self.assertAlmostEqual(average_precision(y, p), .5)

    def test_ece_is_zero_for_a_calibrated_binary_prediction(self):
        y = np.array([1, 0, 1, 0])
        self.assertAlmostEqual(expected_calibration_error(y, np.full(4, .5)), 0.0)
        self.assertAlmostEqual(expected_calibration_error(np.zeros(4), np.full(4, .25)), .25)

    def test_metrics_bundle(self):
        y = np.array([1, 0, 0, 1])
        p = np.array([.9, .1, .2, .8])
        bundle = metrics(y, p)
        self.assertAlmostEqual(bundle["cvr"], .5)
        self.assertAlmostEqual(bundle["bias"], (p - y).mean())
        self.assertAlmostEqual(bundle["mean_prediction"], .5)
        self.assertIsNotNone(bundle["pr_auc_ap"])

    def test_metrics_clip_extreme_probabilities(self):
        bundle = metrics(np.array([1, 0]), np.array([0.0, 1.0]))
        self.assertTrue(np.isfinite(bundle["log_loss"]))


class TestBootstrap(unittest.TestCase):
    def config(self):
        return {"seed": 3, "bootstrap_draws": 200, "bootstrap_block_days": 2}

    def test_interval_has_roughly_nominal_coverage(self):
        rng = np.random.default_rng(0)
        day = np.repeat(np.arange(20), 50)
        hits = 0
        for _ in range(40):
            residual = rng.normal(.5, .2, size=len(day))
            summary = BlockBootstrap(day, self.config()).summary(residual, "label")
            hits += summary["label_lo"] <= .5 <= summary["label_hi"]
        self.assertGreater(hits / 40, .8)
        self.assertAlmostEqual(summary["label_abs"], abs(summary["label_bias"]))

    def test_absolute_interval_excludes_zero_when_the_sign_is_clear(self):
        day = np.repeat(np.arange(20), 30)
        residual = np.full(len(day), .3) + np.random.default_rng(1).normal(0, .01, len(day))
        summary = BlockBootstrap(day, self.config()).summary(residual, "truth")
        self.assertGreater(summary["truth_abs_lo"], 0)

    def test_absolute_interval_includes_zero_when_the_sign_flips(self):
        day = np.repeat(np.arange(20), 30)
        residual = np.repeat([.3, -.3], len(day) // 2)
        summary = BlockBootstrap(day, self.config()).summary(residual, "label")
        self.assertEqual(summary["label_abs_lo"], 0)


class TestSummaries(unittest.TestCase):
    def test_summarize_reports_std_and_interval(self):
        stats = summarize([1, 2, 3, 4, 5])
        self.assertAlmostEqual(stats["mean"], 3)
        self.assertAlmostEqual(stats["std"], np.std([1, 2, 3, 4, 5], ddof=1))
        self.assertLess(stats["lo"], stats["mean"])
        self.assertGreater(stats["hi"], stats["mean"])

    def test_summarize_ignores_missing_values(self):
        stats = summarize([1, None, 3])
        self.assertAlmostEqual(stats["mean"], 2)
        self.assertEqual(stats["n"], 2)

    def test_exponential_decay_recovers_the_rate(self):
        window = np.arange(1, 11)
        bias = -.2 * np.exp(-.3 * window)
        fit = exponential_decay(window, bias)
        self.assertAlmostEqual(fit["slope"], -.3, places=6)
        self.assertGreater(fit["r2"], .999)

    def test_exponential_decay_refuses_a_non_monotone_curve(self):
        self.assertIsNone(exponential_decay([1, 2, 3], [-.1, -.2, -.15]))
        self.assertIsNone(exponential_decay([1, 2], [-.1, -.05]))


if __name__ == "__main__":
    unittest.main()
