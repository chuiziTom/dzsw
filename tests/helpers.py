"""Fixtures for the unit tests.

The real Criteo dump is not in the repository (``data/`` is git-ignored), so the
tests build a small TSV with the exact column set, delimiter and units of the
published file.  Everything downstream of ``load_raw`` is then exercised on
data whose every label the test knows by construction.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from delayed_feedback import data as D

BASE_TS = 1_600_000_000
DAYS = 75
PER_DAY = 20
DUPLICATED = 5
BROKEN = 2
# Delays that matter for the boundaries: inside w_o, just outside it, in the
# tail, and exactly at the horizon.
DELAYS_S = (0, 300, 900, 3600, 86400, 7 * 86400, 29 * 86400, D.HORIZON_S)
CONVERSION_RATE = 0.25


def _row(rng, click_ts: int, converted: int, delay: int) -> dict:
    row = {
        "Sale": str(converted),
        "SalesAmountInEuro": str(int(rng.integers(0, 100))),
        "time_delay_for_conversion": str(delay),
        "click_timestamp": str(click_ts),
        "nb_clicks_1week": str(int(rng.integers(0, 5))),
        "product_price": "0",
        "product_age_group": str(int(rng.integers(0, 6))),
        "device_type": str(int(rng.integers(1, 3))),
        "audience_id": str(int(rng.integers(0, 40))),
        "product_gender": str(int(rng.integers(0, 3))),
        "product_brand": f"b{int(rng.integers(0, 60))}",
        "product_category(1)": str(int(rng.integers(0, 8))),
        "product_category(2)": str(int(rng.integers(0, 12))),
        "product_category(3)": str(int(rng.integers(0, 9))),
        "product_category(4)": str(int(rng.integers(0, 9))),
        "product_category(5)": str(int(rng.integers(0, 5))),
        "product_category(6)": str(int(rng.integers(0, 2))),
        "product_category(7)": "0",
        "product_country": "0",
        "product_id": f"p{int(rng.integers(0, 300))}",
        "product_title": f"t{int(rng.integers(0, 200))}",
        "partner_id": "0",
        "user_id": f"u{int(rng.integers(0, 500))}",
    }
    return row


def write_raw(path: Path, seed: int = 7) -> dict:
    """Write a raw TSV and return what the test should expect from it."""
    rng = np.random.default_rng(seed)
    rows = []
    for day in range(DAYS):
        for slot in range(PER_DAY):
            click = BASE_TS + day * 86400 + slot * 3600
            converted = int(rng.random() < CONVERSION_RATE)
            delay = int(rng.choice(DELAYS_S)) if converted else -1
            row = _row(rng, click, converted, delay)
            if day >= 60 and slot == 0:
                # A category that never appears before the cut-off: the OOV test
                # needs something the pre-training vocabulary cannot have seen.
                row["product_brand"] = "zz-late-only"
            rows.append(row)

    # A conversion exactly at the horizon (positive) and one just past it
    # (censored to a negative): both are legal rows, only the label differs.
    rows.append(_row(rng, BASE_TS + 70 * 86400, 1, D.HORIZON_S))
    rows.append(_row(rng, BASE_TS + 70 * 86400 + 60, 1, D.HORIZON_S + 1))

    # Rows the audit must reject: converted but with the negative sentinel.
    for index in range(BROKEN):
        rows.append(_row(rng, BASE_TS + 71 * 86400 + index, 1, -1))

    unique = len(rows)
    rows += [dict(rows[index]) for index in range(DUPLICATED)]

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=D.COLUMNS, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    return {
        "rows_in_file": len(rows),
        "unique": unique,
        "duplicates": DUPLICATED,
        "broken": BROKEN,
        "kept": unique - BROKEN,
    }


def build(tmp_path: Path) -> tuple[Path, object, object, dict]:
    """Return ``(raw_path, frame, audit, expected)``."""
    path = tmp_path / "raw.tsv"
    expected = write_raw(path)
    frame, audit = D.load_raw(path)
    return path, frame, audit, expected


PRETRAIN_DAYS = 30
ONLINE_DAYS = 30


def build_dataset(frame) -> tuple[object, object]:
    """Dataset split exactly like the experiment: 30 days in, 30 days online."""
    cutoff = PRETRAIN_DAYS * 86400
    dataset, vocab = D.build_dataset(frame, cutoff)
    return dataset, vocab


class temporary_directory:
    """Portable fixture directory: inherit ACLs on restricted Windows runners.

    Python 3.13's TemporaryDirectory uses mode 0700 on Windows, which can
    exclude a sandbox's restricted token from the newly created directory.
    """
    def __init__(self):
        import uuid
        self.path = Path(__file__).resolve().parents[1] / '.test-tmp' / uuid.uuid4().hex
        self.path.mkdir(parents=True, mode=0o777)
        self.name = str(self.path)
    def cleanup(self):
        import shutil
        shutil.rmtree(self.path)
    def __enter__(self):
        return self.name
    def __exit__(self, *args):
        self.cleanup()
