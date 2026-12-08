"""Right-censoring boundaries and feedback arrival times."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from delayed_feedback import data as D
from delayed_feedback.stream import View
from tests import helpers


class CensoringTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        _, cls.frame, _, _ = helpers.build(Path(cls._tmp.name))
        cls.dataset, _ = helpers.build_dataset(cls.frame)
        cls.click = cls.dataset.click_ts
        cls.delay = cls.dataset.delay_s
        cls.converted = cls.dataset.converted

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_label_is_conversion_inside_the_horizon(self) -> None:
        expected = self.converted & (self.delay <= D.HORIZON_S)
        np.testing.assert_array_equal(self.dataset.labels.astype(bool), expected)

    def test_conversion_beyond_the_horizon_is_a_negative(self) -> None:
        beyond = self.converted & (self.delay > D.HORIZON_S)
        self.assertTrue(beyond.any(), "the fixture must contain a conversion past H")
        self.assertTrue(np.all(self.dataset.labels[beyond] == 0))

    def test_conversion_exactly_at_the_horizon_is_a_positive(self) -> None:
        at = self.converted & (self.delay == D.HORIZON_S)
        self.assertTrue(at.any(), "the fixture must contain a conversion at exactly H")
        self.assertTrue(np.all(self.dataset.labels[at] == 1))

    def test_arrival_time_is_click_plus_delay(self) -> None:
        positive = self.dataset.labels == 1
        np.testing.assert_array_equal(
            self.dataset.arrival_ts[positive], (self.click + self.delay)[positive])
        np.testing.assert_array_equal(
            self.dataset.arrival_ts[~positive], (self.click + D.HORIZON_S)[~positive])

    def test_view_matures_only_after_the_window(self) -> None:
        now = int(self.click.max())
        view = View.at(self.dataset, now)
        np.testing.assert_array_equal(view.matured, (now - self.click) >= D.HORIZON_S)
        np.testing.assert_array_equal(view.arrived, self.dataset.arrival_ts <= now)

    def test_positive_is_invisible_before_it_arrives(self) -> None:
        """No positive may be used earlier than its own arrival time."""
        candidates = np.flatnonzero(self.dataset.labels == 1)
        late = candidates[np.argsort(self.delay[candidates])[-1]]
        arrival = int(self.dataset.arrival_ts[late])
        before = View.at(self.dataset, arrival - 1)
        after = View.at(self.dataset, arrival)
        self.assertFalse(before.arrived[late])
        self.assertFalse(before.positive[late])
        self.assertTrue(after.arrived[late])
        self.assertTrue(after.positive[late])

    def test_window_labels_follow_their_own_definition(self) -> None:
        for days in D.MISS_WINDOWS_DAYS:
            label = View.at(self.dataset, int(self.click.max())).window_label(
                self.dataset, days * D.SECONDS_A_DAY)
            expected = self.converted & (self.delay <= days * D.SECONDS_A_DAY)
            np.testing.assert_array_equal(label.astype(bool), expected)

    def test_trained_positive_always_arrived(self) -> None:
        """Anything a short-window method can call positive is already known."""
        now = int(self.click.max())
        view = View.at(self.dataset, now)
        in_pool = view.age >= D.OBSERVE_WINDOW_S
        labelled = (self.dataset.labels == 1) & (self.delay <= D.OBSERVE_WINDOW_S)
        self.assertTrue(np.all(view.arrived[in_pool & labelled]),
                        "a short-window positive must have arrived before it is used")


class BoundaryNumbersTest(unittest.TestCase):
    def test_horizon_constants(self) -> None:
        self.assertEqual(D.HORIZON_S, D.HORIZON_DAYS * D.SECONDS_A_DAY)
        self.assertEqual(D.OBSERVE_WINDOW_S, 900)
        self.assertEqual(D.MISS_WINDOWS_DAYS, (1, 7, 14, 21, 30))

    def test_observation_window_is_inside_the_horizon(self) -> None:
        self.assertLess(D.OBSERVE_WINDOW_S, D.HORIZON_S)
        self.assertLess(D.MISS_WINDOWS_DAYS[0] * D.SECONDS_A_DAY, D.HORIZON_S)


if __name__ == "__main__":
    unittest.main()
