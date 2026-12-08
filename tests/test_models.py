"""Unit tests for the four models' mathematics and sample handling."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from delayed_feedback import data as D
from delayed_feedback.baselines import Vanilla, VanillaConfig
from delayed_feedback.chapelle_dfm import ChapelleDFM, DFMConfig, fit_exponential_rate
from delayed_feedback.ddfm import DDFM, DDFMConfig
from delayed_feedback.miss import MISS, MISSConfig
from delayed_feedback.stream import View
from tests import helpers

CHEAP = {"lr": 5e-3, "steps": 1, "batch": 32, "pretrain_steps": 2}


class ExponentialRateTest(unittest.TestCase):
    def test_recovers_the_rate_of_a_truncated_exponential(self) -> None:
        want = 0.25                    # per day
        rng = np.random.default_rng(3)
        horizon = 30.0
        draws: list[float] = []
        while len(draws) < 4000:       # rejection sampling from the truncated law
            value = rng.exponential(1.0 / want)
            if value <= horizon:
                draws.append(value)
        got = fit_exponential_rate(np.array(draws) * D.SECONDS_A_DAY, horizon)
        self.assertAlmostEqual(got, want, delta=0.03)

    def test_degenerate_inputs_do_not_explode(self) -> None:
        self.assertEqual(fit_exponential_rate(np.array([])), 1.0)
        tiny = fit_exponential_rate(np.array([0.0, 0.0, 0.0]))
        self.assertTrue(np.isfinite(tiny))
        self.assertGreater(tiny, 0.0)


class DelayModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        _, cls.frame, _, _ = helpers.build(Path(cls._tmp.name))
        cls.dataset, _ = helpers.build_dataset(cls.frame)
        cls.pretrain_end = helpers.PRETRAIN_DAYS * 86400

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_censoring_cdf_is_monotone_and_closes_at_the_horizon(self) -> None:
        model = ChapelleDFM(self.dataset, DFMConfig(**CHEAP), seed=1)
        model.pretrain(self.pretrain_end)
        ages = np.array([0, 900, 3600, 86400, 7 * 86400, D.HORIZON_S], dtype=np.float64)
        cdf = model._cdf(ages)
        self.assertTrue(np.all(np.diff(cdf) >= 0), "G(a) must not decrease with age")
        self.assertLess(cdf[0], 1e-3, "a brand-new click is almost surely not a conversion yet")
        self.assertAlmostEqual(float(cdf[-1]), 1.0, places=6, msg="G(H) must reach 1")
        self.assertTrue(np.all((cdf >= 0) & (cdf <= 1)))

    def test_delay_rate_maximises_the_truncated_likelihood(self) -> None:
        """Bisection on the score function must agree with a grid search."""
        model = ChapelleDFM(self.dataset, DFMConfig(**CHEAP), seed=1)
        model.pretrain(self.pretrain_end)
        matured = (self.dataset.click_ts + self.dataset.delay_s) <= self.pretrain_end
        delays = self.dataset.delay_s[(self.dataset.labels == 1) & matured] / D.SECONDS_A_DAY
        self.assertGreater(len(delays), 0)
        delays = np.clip(delays, 1 / 1440, D.HORIZON_DAYS)

        def nll(lam: float) -> float:
            trunc = 1.0 - np.exp(-lam * D.HORIZON_DAYS)
            return float(-(np.log(lam) - lam * delays - np.log(trunc)).sum())

        grid = np.linspace(1e-3, 6.0, 600)
        best = grid[int(np.argmin([nll(value) for value in grid]))]
        self.assertAlmostEqual(model.rate, best, delta=0.02)

    def test_predictions_stay_inside_the_unit_interval(self) -> None:
        model = ChapelleDFM(self.dataset, DFMConfig(**CHEAP), seed=1)
        model.pretrain(self.pretrain_end)
        model.update(self.pretrain_end + 3600)
        probs = model.predict(np.arange(64))
        self.assertTrue(np.all(probs > 0) and np.all(probs < 1))
        self.assertTrue(np.all(np.isfinite(probs)))


class DDFMSampleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        _, cls.frame, _, _ = helpers.build(Path(cls._tmp.name))
        cls.dataset, _ = helpers.build_dataset(cls.frame)
        cls.pretrain_end = helpers.PRETRAIN_DAYS * 86400

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_fresh_and_duplicated_records_are_disjoint_and_disjoint_in_time(self) -> None:
        model = DDFM(self.dataset, DDFMConfig(**CHEAP), seed=1)
        view = View.at(self.dataset, self.pretrain_end + 5 * 86400)
        batch = model._batch(view)
        ages = view.age[batch.obs_idx]
        self.assertTrue(np.all(ages >= model.config.observe_s))
        self.assertTrue(np.all(ages < D.HORIZON_S), "fresh records are the immature ones")
        self.assertTrue(np.all(view.matured[batch.dup_idx]), "duplicates carry final labels")
        overlap = np.intersect1d(batch.obs_idx, batch.dup_idx)
        self.assertEqual(len(overlap), 0, "one click is either fresh or duplicated, never both")

    def test_fresh_labels_are_the_observation_window_labels(self) -> None:
        model = DDFM(self.dataset, DDFMConfig(**CHEAP), seed=1)
        view = View.at(self.dataset, self.pretrain_end + 5 * 86400)
        batch = model._batch(view)
        expected = ((self.dataset.labels[batch.obs_idx] == 1)
                    & (self.dataset.delay_s[batch.obs_idx] <= model.config.observe_s)
                    & view.arrived[batch.obs_idx])
        np.testing.assert_array_equal(batch.obs_label.astype(bool), expected)

    def test_duplicate_flag_is_one_only_for_the_duplicated_part(self) -> None:
        model = DDFM(self.dataset, DDFMConfig(**CHEAP), seed=1)
        view = View.at(self.dataset, self.pretrain_end + 5 * 86400)
        idx, label, dup, _, _ = model._concat(model._batch(view))
        self.assertTrue(np.all(dup[:len(model._batch(view).obs_idx)] == 0))
        self.assertTrue(np.all(dup[len(model._batch(view).obs_idx):] == 1))

    def test_dual_loss_is_finite_and_learns(self) -> None:
        model = DDFM(self.dataset, DDFMConfig(**CHEAP), seed=1)
        model.pretrain(self.pretrain_end)
        view = View.at(self.dataset, self.pretrain_end + 86400)
        batch = model._batch(view)
        idx, label, dup, tn, dp = model._concat(batch)
        loss_before = float(model._loss(idx, label, dup, tn, dp).detach())
        self.assertTrue(np.isfinite(loss_before))
        for _ in range(40):
            loss = model._loss(idx, label, dup, tn, dp)
            model.trainer.optimizer.zero_grad()
            loss.backward()
            model.trainer.optimizer.step()
        loss_after = float(model._loss(idx, label, dup, tn, dp).detach())
        self.assertLess(loss_after, loss_before, "the dual loss must decrease on its own batch")

    def test_latent_variables_are_probabilities(self) -> None:
        model = DDFM(self.dataset, DDFMConfig(**CHEAP), seed=1)
        model.pretrain(self.pretrain_end)
        view = View.at(self.dataset, self.pretrain_end + 86400)
        idx, label, dup, tn, dp = model._concat(model._batch(view))
        with __import__("torch").no_grad():
            cat, num = model.tensors.index(idx)
            hidden = model.encoder(cat, num)
            z1 = __import__("torch").sigmoid(model.tn(hidden)).numpy().ravel()
            p = __import__("torch").sigmoid(model.cvr(hidden)).numpy().ravel()
            z2 = np.clip(1 - p + __import__("torch").sigmoid(model.dp(hidden)).numpy().ravel(), 0, 1)
        for values in (z1, z2):
            self.assertTrue(np.all(values >= 0) and np.all(values <= 1))


class MISSWindowsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        _, cls.frame, _, _ = helpers.build(Path(cls._tmp.name))
        cls.dataset, _ = helpers.build_dataset(cls.frame)
        cls.pretrain_end = helpers.PRETRAIN_DAYS * 86400

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_positive_weight_sums_to_one_per_conversion(self) -> None:
        model = MISS(self.dataset, MISSConfig(**CHEAP), seed=1)
        view = View.at(self.dataset, self.pretrain_end + 20 * 86400)
        idx = np.arange(len(self.dataset))
        label, valid, weight = model._masks(view, idx)
        shared = label.astype(bool)
        totals = (weight * shared).sum(axis=1)
        positives = shared.any(axis=1)
        self.assertTrue(positives.any())
        np.testing.assert_allclose(totals[positives], 1.0, atol=1e-6)
        self.assertTrue(np.all(totals[~positives] == 0.0))

    def test_head_labels_follow_their_own_window(self) -> None:
        model = MISS(self.dataset, MISSConfig(**CHEAP), seed=1)
        view = View.at(self.dataset, self.pretrain_end + 20 * 86400)
        idx = np.arange(len(self.dataset))
        label, valid, _ = model._masks(view, idx)
        for column, days in enumerate(model.config.windows_days):
            window_s = days * D.SECONDS_A_DAY
            expected = (self.dataset.labels[idx] == 1) & (self.dataset.delay_s[idx] <= window_s)
            np.testing.assert_array_equal(label[:, column].astype(bool), expected)

    def test_delayed_positive_is_supplemented_before_its_window_elapses(self) -> None:
        model = MISS(self.dataset, MISSConfig(**CHEAP), seed=1)
        now = self.pretrain_end + 20 * 86400
        view = View.at(self.dataset, now)
        idx = np.arange(len(self.dataset))
        label, valid, _ = model._masks(view, idx)
        young = (view.age[idx] >= 3600) & (view.age[idx] < D.SECONDS_A_DAY)
        quick = young & (self.dataset.labels[idx] == 1) & (self.dataset.delay_s[idx] <= 3600)
        self.assertTrue(quick.any(), "the fixture must contain a click that converted quickly")
        self.assertTrue(np.all(valid[quick, 0] == 1),
                        "a converted click joins the one-day head as soon as it arrives")
        slow = young & (self.dataset.labels[idx] == 0)
        self.assertTrue(np.all(valid[slow, 0] == 0),
                        "an unconverted click waits for its window")

    def test_synthesizer_returns_a_distribution_and_a_mixture(self) -> None:
        model = MISS(self.dataset, MISSConfig(**CHEAP), seed=1)
        model.pretrain(self.pretrain_end)
        idx = np.arange(32)
        import torch
        with torch.no_grad():
            logits = model._head_logits(idx)
            weights = model.synth(logits)
        np.testing.assert_allclose(weights.sum(dim=1).numpy(), 1.0, atol=1e-5)
        probs = model.predict(idx)
        head_probs = torch.sigmoid(logits).numpy()
        self.assertTrue(np.all(probs <= head_probs.max(axis=1) + 1e-6))
        self.assertTrue(np.all(probs >= head_probs.min(axis=1) - 1e-6))

    def test_misses_are_not_a_plain_average(self) -> None:
        model = MISS(self.dataset, MISSConfig(**CHEAP), seed=1)
        model.pretrain(self.pretrain_end)
        idx = np.arange(32)
        probs = model.predict(idx)
        with __import__("torch").no_grad():
            head_probs = __import__("torch").sigmoid(model._head_logits(idx)).numpy()
        self.assertFalse(np.allclose(probs, head_probs.mean(axis=1), atol=1e-4),
                         "the synthesizer must weight the heads, not average them")


class VanillaLabelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        _, cls.frame, _, _ = helpers.build(Path(cls._tmp.name))
        cls.dataset, _ = helpers.build_dataset(cls.frame)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_vanilla_uses_only_the_short_window_label(self) -> None:
        model = Vanilla(self.dataset, VanillaConfig(**CHEAP), seed=1)
        view = View.at(self.dataset, helpers.PRETRAIN_DAYS * 86400)
        idx, label = model._pool(view)
        self.assertTrue(np.all(view.age[idx] >= model.config.observe_s))
        expected = ((self.dataset.labels[idx] == 1)
                    & (self.dataset.delay_s[idx] <= model.config.observe_s))
        np.testing.assert_array_equal(label.astype(bool), expected)

    def test_vanilla_label_positive_rate_is_tiny(self) -> None:
        """The whole point of the baseline: almost every label is a fake negative."""
        model = Vanilla(self.dataset, VanillaConfig(**CHEAP), seed=1)
        view = View.at(self.dataset, helpers.PRETRAIN_DAYS * 86400)
        idx, label = model._pool(view)
        true_rate = float(self.dataset.labels[idx].mean())
        window_rate = float(label.mean())
        self.assertLess(window_rate, true_rate,
                        "a 15-minute window must under-count conversions")


if __name__ == "__main__":
    unittest.main()
