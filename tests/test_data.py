"""Reading, auditing and encoding the raw dump."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from delayed_feedback import data as D
from tests import helpers


class RawReadingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.path, cls.frame, cls.audit, cls.expected = helpers.build(Path(cls._tmp.name))

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_rows_survive_audit_exactly(self) -> None:
        self.assertEqual(self.audit.rows_raw, self.expected["rows_in_file"])
        self.assertEqual(self.audit.duplicate_rows, self.expected["duplicates"])
        self.assertEqual(self.audit.sale_without_delay, self.expected["broken"])
        self.assertEqual(len(self.frame), self.expected["kept"])
        self.assertEqual(self.audit.rows_unique, self.expected["kept"])

    def test_chunked_reading_sees_every_row_once(self) -> None:
        chunks = list(D.read_raw(self.path, chunksize=97))
        self.assertGreater(len(chunks), 1, "chunked reading must not load the dump in one go")
        self.assertEqual(sum(len(chunk) for chunk in chunks), self.expected["rows_in_file"])

    def test_frame_is_sorted_and_rebased(self) -> None:
        clicks = self.frame["click_ts"].to_numpy()
        self.assertTrue(np.all(np.diff(clicks) >= 0), "clicks must be in time order")
        self.assertEqual(int(clicks[0]), 0, "click_ts is rebased to start at zero")
        self.assertEqual(self.frame.attrs["t0_epoch"], helpers.BASE_TS)

    def test_delay_unit_is_seconds(self) -> None:
        delay = self.frame.loc[self.frame["converted"] == 1, "delay_s"].to_numpy()
        self.assertEqual(int(delay.max()), D.HORIZON_S + 1)
        self.assertLess(delay.max() / D.SECONDS_A_DAY, D.HORIZON_DAYS + 0.1,
                        "a delay of days would be 86400x larger and break the window")

    def test_label_columns_are_legal(self) -> None:
        converted = self.frame["converted"].to_numpy().astype(bool)
        delay = self.frame["delay_s"].to_numpy()
        self.assertTrue(np.all(delay[converted] >= 0), "converted rows must carry a delay")
        self.assertTrue(np.all(delay[~converted] == -1), "negatives must carry -1")

    def test_label_fields_never_become_features(self) -> None:
        features = set(D.CAT_LOW) | set(D.CAT_HASH) | set(D.NUMERIC)
        self.assertFalse(features & set(D.LABEL_FIELDS))
        self.assertNotIn("product_price", features, "price is a label artefact in this dump")
        self.assertNotIn("SalesAmountInEuro", features)
        self.assertNotIn("click_timestamp", features)


class EncodingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        _, cls.frame, _, cls.expected = helpers.build(Path(cls._tmp.name))
        cls.dataset, cls.vocab = helpers.build_dataset(cls.frame)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_vocabulary_is_fitted_on_the_pretrain_window_only(self) -> None:
        """A category that only appears after the cut-off must map to OOV."""
        cutoff = helpers.PRETRAIN_DAYS * 86400
        late = self.frame["click_ts"] >= cutoff
        seen_before = set(self.frame.loc[~late, "product_brand"])
        unseen = sorted(set(self.frame.loc[late, "product_brand"]) - seen_before)
        if not unseen:
            self.skipTest("the fixture happened to reuse every brand after the cut-off")
        index = self.vocab.names.index("product_brand")
        rows = self.frame.loc[self.frame["product_brand"] == unseen[0]]
        self.assertTrue((rows["click_ts"] >= cutoff).all())
        codes = self.vocab.transform(rows)[:, index]
        self.assertTrue(np.all(codes == 0), "unseen categories must fall back to the OOV slot")

    def test_encoding_is_stable_across_calls(self) -> None:
        first = self.vocab.transform(self.frame)
        second = self.vocab.transform(self.frame)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.shape[0], len(self.frame))

    def test_numeric_standardisation_uses_pretrain_stats(self) -> None:
        cutoff = helpers.PRETRAIN_DAYS * 86400
        train = self.dataset.num[self.frame["click_ts"].to_numpy() < cutoff, 0]
        self.assertAlmostEqual(float(np.nanmean(train)), 0.0, places=4)


if __name__ == "__main__":
    unittest.main()
