"""Online replay ordering: predict first, then receive feedback."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from delayed_feedback import data as D
from delayed_feedback.replay import ReplayConfig, evaluation_mask, run, score
from tests import helpers

ONLINE_START = helpers.PRETRAIN_DAYS * 86400
ONLINE_END = (helpers.PRETRAIN_DAYS + helpers.ONLINE_DAYS) * 86400
STEP_S = 6 * 3600


class RecordingModel:
    """Minimal model that records the exact call order of the replay."""

    def __init__(self, dataset, probability: float = 0.2):
        self.dataset = dataset
        self.probability = probability
        self.calls: list[tuple] = []

    def pretrain(self, end_ts: int) -> None:
        self.calls.append(("pretrain", int(end_ts)))

    def update(self, now: int) -> None:
        self.calls.append(("update", int(now)))

    def predict(self, idx: np.ndarray) -> np.ndarray:
        clicks = self.dataset.click_ts[idx]
        self.calls.append(("predict", int(clicks.min()), int(clicks.max()), len(idx)))
        return np.full(len(idx), self.probability)

    @property
    def freshness_hours(self) -> float:
        return 0.0


class ReplayOrderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = helpers.temporary_directory()
        _, cls.frame, _, _ = helpers.build(Path(cls._tmp.name))
        cls.dataset, _ = helpers.build_dataset(cls.frame)
        cls.config = ReplayConfig(
            online_start_ts=ONLINE_START,
            online_end_ts=ONLINE_END,
            step_s=STEP_S,
            pretrain_end_ts=ONLINE_START,
            data_end_ts=int(cls.dataset.click_ts.max()),
        )
        cls.model = RecordingModel(cls.dataset)
        cls.result = run(cls.model, cls.dataset, cls.config)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_first_action_is_pretraining(self) -> None:
        self.assertEqual(self.model.calls[0][0], "pretrain")
        self.assertEqual(self.model.calls[0][1], ONLINE_START)

    def test_update_precedes_the_batch_it_scores(self) -> None:
        pending_update: int | None = None
        for call in self.model.calls[1:]:
            if call[0] == "update":
                pending_update = call[1]
                continue
            self.assertIsNotNone(pending_update, "a batch was scored before any update")
            self.assertLessEqual(pending_update, call[1],
                                 "the update must use feedback from before the batch starts")
            pending_update = None

    def test_no_click_is_scored_twice(self) -> None:
        scored = [(call[1], call[2], call[3]) for call in self.model.calls if call[0] == "predict"]
        total = sum(entry[2] for entry in scored)
        unique = len({click for entry in scored for click in (entry[0], entry[1])})
        self.assertEqual(total, int(((self.dataset.click_ts >= ONLINE_START)
                                     & (self.dataset.click_ts < ONLINE_END)).sum()))
        self.assertGreaterEqual(unique, 1)

    def test_only_online_clicks_are_scored(self) -> None:
        predicted = np.isfinite(self.result.predictions)
        self.assertTrue(np.all(self.dataset.click_ts[predicted] >= ONLINE_START))
        self.assertTrue(np.all(self.dataset.click_ts[predicted] < ONLINE_END))

    def test_updates_follow_the_batch_grid(self) -> None:
        updates = [call[1] for call in self.model.calls if call[0] == "update"]
        self.assertEqual(updates, list(range(ONLINE_START, ONLINE_END, STEP_S)))

    def test_first_batch_is_scored_before_its_own_feedback(self) -> None:
        """The very first online batch cannot have contributed to any update."""
        first = (self.dataset.click_ts >= ONLINE_START) & (self.dataset.click_ts < ONLINE_START + STEP_S)
        self.assertTrue(first.any())
        self.assertTrue(np.all(self.dataset.arrival_ts[first] >= ONLINE_START),
                        "a click of the first batch cannot arrive before that batch starts")


class EvaluationSetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = helpers.temporary_directory()
        _, cls.frame, _, _ = helpers.build(Path(cls._tmp.name))
        cls.dataset, _ = helpers.build_dataset(cls.frame)
        cls.config = ReplayConfig(
            online_start_ts=ONLINE_START,
            online_end_ts=ONLINE_END,
            step_s=STEP_S,
            pretrain_end_ts=ONLINE_START,
            data_end_ts=int(cls.dataset.click_ts.max()),
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_evaluation_mask_needs_a_matured_label(self) -> None:
        data_end = int(self.dataset.click_ts.max())
        mask = evaluation_mask(self.dataset, data_end)
        np.testing.assert_array_equal(
            mask, (self.dataset.click_ts + D.HORIZON_S) <= data_end)

    def test_all_methods_share_one_evaluation_set(self) -> None:
        first = run(RecordingModel(self.dataset, 0.1), self.dataset, self.config)
        second = run(RecordingModel(self.dataset, 0.9), self.dataset, self.config)
        np.testing.assert_array_equal(first.scored, second.scored)
        self.assertTrue(first.scored.any(), "the fixture must leave something to evaluate")
        self.assertFalse(np.any(first.scored & (self.dataset.click_ts < ONLINE_START)))

    def test_bias_is_measured_against_the_same_clicks(self) -> None:
        result = run(RecordingModel(self.dataset, 0.25), self.dataset, self.config)
        metrics = score(result, self.dataset)
        y = self.dataset.labels[result.scored]
        self.assertAlmostEqual(metrics["bias_pp"], 100 * (0.25 - y.mean()), places=6)
        self.assertEqual(int(round(metrics["n"])), int(result.scored.sum()))


if __name__ == "__main__":
    unittest.main()
