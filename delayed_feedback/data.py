"""Criteo Sponsored Search Conversion Logs: loading, encoding, and time splits.

Every row is one click.  Only ``click_timestamp`` and the label fields are used
to build the feedback stream; the features that reach a model are the ones that
were already known when the click happened.

Units
-----
``time_delay_for_conversion`` is recorded in **seconds**.  The evidence is in
``experiments/audit_data.py``: the maximum delay is 2,566,603, which is 29.7
days, i.e. just under the documented 30-day attribution window, while the same
field interpreted as hours would be 293 years.  ``click_timestamp`` is a Unix
epoch in seconds (1.596e9 .. 1.604e9 ~ 2019-08 .. 2019-12).

Splits follow the DDFM/CIKM protocol: the first 30 days are used to pre-train,
the next 30 days are the online evaluation window, and the remaining days only
exist so that the tail of the evaluation window can mature.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import tarfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

SECONDS_A_DAY = 86400
HORIZON_DAYS = 30
HORIZON_S = HORIZON_DAYS * SECONDS_A_DAY
# DDFM's observation window on Criteo: a quarter of an hour.
OBSERVE_WINDOW_S = 900
# MISS uses the five observation windows of the paper, in days.
MISS_WINDOWS_DAYS = (1, 7, 14, 21, 30)

LABEL_FIELDS = ("Sale", "SalesAmountInEuro", "time_delay_for_conversion", "click_timestamp")

# Low-cardinality features get a vocabulary fitted on the pre-training period
# only (plus a reserved OOV index).  High-cardinality anonymised ids are bucketed
# with a stable hash, which uses no test statistic at all.
CAT_LOW = (
    "product_age_group", "device_type", "product_gender", "audience_id",
    "product_brand", "product_category(1)", "product_category(2)",
    "product_category(3)", "product_category(4)", "product_category(5)",
    "product_category(6)",
)
CAT_HASH = {"product_id": 4096, "product_title": 2048, "user_id": 8192}
NUMERIC = ("nb_clicks_1week",)   # product_price is dropped, see below
CONSTANT = ("product_category(7)", "product_country", "partner_id")
# ``product_price`` is *not* a usable feature in this dump: ``price > 0`` holds
# for every converted click and ``price == 0`` for every non-converted one, i.e.
# the column is a label artefact (AUC 1.000 on its own).  Keeping it would leak
# the label, so it is excluded and only mentioned in the data audit.
COLUMNS = [
    "Sale", "SalesAmountInEuro", "time_delay_for_conversion", "click_timestamp",
    "nb_clicks_1week", "product_price", "product_age_group", "device_type",
    "audience_id", "product_gender", "product_brand",
    "product_category(1)", "product_category(2)", "product_category(3)",
    "product_category(4)", "product_category(5)", "product_category(6)",
    "product_category(7)", "product_country", "product_id", "product_title",
    "partner_id", "user_id",
]


def _open_raw(path: Path) -> tuple[io.TextIOBase, str]:
    """Open a plain, gzipped, zipped or tarred Criteo dump as text."""
    name = path.name.lower()
    if name.endswith(".tar.gz") or name.endswith(".tgz"):
        archive = tarfile.open(path, "r:gz")
        member = next(m for m in archive.getmembers()
                      if m.isfile() and "README" not in m.name.upper())
        return io.TextIOWrapper(archive.extractfile(member), encoding="utf-8", errors="replace"), member.name
    if name.endswith(".zip"):
        archive = zipfile.ZipFile(path)
        member = next(m for m in archive.namelist() if not m.upper().endswith("README.MD"))
        return io.TextIOWrapper(archive.open(member), encoding="utf-8", errors="replace"), member
    if name.endswith(".gz"):
        return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8", errors="replace"), path.name
    return path.open("r", encoding="utf-8", errors="replace", newline=""), path.name


def _delimiter(handle: io.TextIOBase) -> str:
    sample = handle.read(1 << 16)
    handle.seek(0)
    return "\t" if sample.count("\t") >= sample.count(",") else ","


def read_raw(path: Path, chunksize: int = 500_000) -> Iterator[pd.DataFrame]:
    """Yield raw chunks.  Never loads a multi-gigabyte dump into memory at once."""
    handle, _ = _open_raw(path)
    with handle:
        sep = _delimiter(handle)
        first = handle.readline()
        handle.seek(0)
        has_header = first.split(sep)[0].strip().lower().startswith("sale")
        for chunk in pd.read_csv(
            handle, sep=sep, names=None if has_header else COLUMNS,
            header=0 if has_header else None, chunksize=chunksize,
            dtype=str, keep_default_na=False, na_filter=False, engine="c",
        ):
            yield chunk


@dataclass
class Audit:
    rows_raw: int = 0
    duplicate_rows: int = 0
    rows_unique: int = 0
    sale_without_delay: int = 0
    delay_beyond_horizon: int = 0
    negative_with_delay: int = 0
    rows_dropped: int = 0
    span_days: float = 0.0
    notes: list[str] = field(default_factory=list)

    def as_rows(self) -> list[dict]:
        rows = [{"item": key, "value": value} for key, value in self.__dict__.items() if key != "notes"]
        rows += [{"item": "note", "value": note} for note in self.notes]
        return rows


def to_canonical(chunk: pd.DataFrame, audit: Audit) -> pd.DataFrame:
    """Validate one chunk and convert it to the canonical column set."""
    sale = pd.to_numeric(chunk["Sale"], errors="coerce").fillna(0).astype(np.int8)
    delay = pd.to_numeric(chunk["time_delay_for_conversion"], errors="coerce").fillna(-1).astype(np.int64)
    click = pd.to_numeric(chunk["click_timestamp"], errors="coerce").fillna(-1).astype(np.int64)

    bad_delay = (sale == 1) & (delay < 0)
    beyond = (sale == 1) & (delay > HORIZON_S)
    negative_with_delay = (sale == 0) & (delay >= 0)
    keep = (click >= 0) & ~bad_delay

    audit.rows_raw += len(chunk)
    audit.sale_without_delay += int(bad_delay.sum())
    audit.delay_beyond_horizon += int(beyond.sum())
    audit.negative_with_delay += int(negative_with_delay.sum())
    audit.rows_dropped += int((~keep).sum())
    if beyond[keep].any():
        audit.notes.append("delays beyond 30 days were kept and censored at H")
    if negative_with_delay[keep].any():
        audit.notes.append("negative rows carry a delay value; it is ignored")

    chunk = chunk.loc[keep]
    out = pd.DataFrame({
        "click_ts": click[keep].to_numpy(np.int64),
        "converted": sale[keep].to_numpy(np.int8),
        "delay_s": np.where(sale[keep].to_numpy() == 1, delay[keep].to_numpy(), -1).astype(np.int64),
        "nb_clicks_1week": pd.to_numeric(chunk["nb_clicks_1week"], errors="coerce").fillna(-1).to_numpy(np.float32),
        "product_price": pd.to_numeric(chunk["product_price"], errors="coerce").fillna(-1).to_numpy(np.float32),
    })
    for name in CAT_LOW + tuple(CAT_HASH):
        out[name] = chunk[name].astype(str).to_numpy()
    return out


def load_raw(path: Path) -> tuple[pd.DataFrame, Audit]:
    """Read, validate and de-duplicate the whole dump, chunk by chunk."""
    audit = Audit()
    parts = [to_canonical(chunk, audit) for chunk in read_raw(path)]
    frame = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["click_ts"])
    before = len(frame)
    frame = frame.drop_duplicates()
    audit.duplicate_rows = before - len(frame)
    if audit.duplicate_rows:
        audit.notes.append(
            f"{audit.duplicate_rows} byte-identical rows removed; this dump stores every click twice"
        )
    frame = frame.sort_values("click_ts", kind="stable").reset_index(drop=True)
    offset = int(frame["click_ts"].min())
    frame["click_ts"] = (frame["click_ts"] - offset).astype(np.int64)
    frame.attrs["t0_epoch"] = offset
    audit.rows_unique = len(frame)
    audit.span_days = float(frame["click_ts"].max()) / SECONDS_A_DAY
    return frame, audit


class Vocab:
    """Category -> index map fitted on a fixed cut-off only."""

    def __init__(self, codes: dict[str, dict[str, int]]):
        self.codes = codes

    @classmethod
    def fit(cls, frame: pd.DataFrame, cutoff_ts: int, min_count: int = 2) -> "Vocab":
        train = frame.loc[frame["click_ts"] < cutoff_ts]
        codes = {}
        for name in CAT_LOW:
            counts = train[name].value_counts()
            kept = sorted(counts[counts >= min_count].index)
            codes[name] = {value: index + 1 for index, value in enumerate(kept)}
        return cls(codes)

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        columns = []
        for name in CAT_LOW:
            mapping = self.codes[name]
            columns.append(frame[name].map(mapping).fillna(0).to_numpy(np.int32))
        for name, buckets in CAT_HASH.items():
            hashed = np.fromiter(
                (int(hashlib.blake2b(value.encode(), digest_size=8).hexdigest(), 16) % buckets
                 for value in frame[name].to_numpy()),
                dtype=np.int32, count=len(frame),
            )
            columns.append(hashed)
        return np.stack(columns, axis=1)

    @property
    def cardinalities(self) -> list[int]:
        return [len(self.codes[name]) + 1 for name in CAT_LOW] + list(CAT_HASH.values())

    @property
    def names(self) -> list[str]:
        return list(CAT_LOW) + list(CAT_HASH)


def numeric_matrix(frame: pd.DataFrame, cutoff_ts: int) -> np.ndarray:
    """Standardise numerics with pre-training statistics only, plus missing flags."""
    train = frame.loc[frame["click_ts"] < cutoff_ts]
    columns = []
    for name in NUMERIC:
        values = frame[name].to_numpy(np.float32)
        missing = (values < 0).astype(np.float32)
        clean = np.where(values < 0, np.nan, values)
        if name == "nb_clicks_1week":
            clean = np.log1p(np.clip(clean, 0, None))
        train_values = train[name].to_numpy(np.float32)
        train_clean = np.where(train_values < 0, np.nan, train_values)
        if name == "nb_clicks_1week":
            train_clean = np.log1p(np.clip(train_clean, 0, None))
        mean = float(np.nanmean(train_clean)) if np.isfinite(np.nanmean(train_clean)) else 0.0
        std = float(np.nanstd(train_clean)) if np.isfinite(np.nanstd(train_clean)) else 1.0
        std = std or 1.0
        columns.append(((np.where(np.isnan(clean), mean, clean) - mean) / std).astype(np.float32))
        columns.append(missing)
    return np.stack(columns, axis=1)


@dataclass
class Dataset:
    """Encoded arrays plus the time structure the replay needs."""

    cat: np.ndarray
    num: np.ndarray
    click_ts: np.ndarray
    converted: np.ndarray
    delay_s: np.ndarray
    labels: np.ndarray          # final 30-day label
    arrival_ts: np.ndarray      # when the true feedback becomes available
    cardinalities: list[int]
    cat_names: list[str]
    horizon_s: int = HORIZON_S
    observe_window_s: int = OBSERVE_WINDOW_S
    meta: dict = field(default_factory=dict)

    def __len__(self) -> int:
        return int(len(self.click_ts))

    def batches(self, start_ts: int, end_ts: int, step_s: int) -> Iterator[tuple[int, np.ndarray]]:
        """Yield ``(batch_start_ts, indices)`` for clicks in ``[start, end)``."""
        for left in range(start_ts, end_ts, step_s):
            right = min(left + step_s, end_ts)
            lo = int(np.searchsorted(self.click_ts, left, "left"))
            hi = int(np.searchsorted(self.click_ts, right, "left"))
            yield left, np.arange(lo, hi)


def build_dataset(frame: pd.DataFrame, cutoff_ts: int) -> tuple[Dataset, Vocab]:
    vocab = Vocab.fit(frame, cutoff_ts)
    cat = vocab.transform(frame)
    num = numeric_matrix(frame, cutoff_ts)
    converted = frame["converted"].to_numpy(np.int8).astype(bool)
    delay = frame["delay_s"].to_numpy(np.int64)
    clicks = frame["click_ts"].to_numpy(np.int64)
    labels = (converted & (delay <= HORIZON_S)).astype(np.int8)
    arrival = np.where(labels == 1, clicks + np.clip(delay, 0, HORIZON_S), clicks + HORIZON_S).astype(np.int64)
    dataset = Dataset(
        cat=cat, num=num, click_ts=clicks, converted=converted, delay_s=delay,
        labels=labels, arrival_ts=arrival, cardinalities=vocab.cardinalities,
        cat_names=vocab.names, meta={"t0_epoch": frame.attrs.get("t0_epoch")},
    )
    return dataset, vocab


def load_or_build(raw: Path, root: Path, cutoff_ts: int) -> tuple[Dataset, pd.DataFrame, Audit]:
    """Parse the dump once and cache the canonical frame as Parquet."""
    cache = root / "data" / "processed" / (raw.stem.replace(".", "_") + ".parquet")
    if cache.exists():
        frame = pd.read_parquet(cache)
        audit = Audit(notes=[f"loaded the canonical frame cache {cache.name}"])
        audit.rows_unique = len(frame)
        audit.span_days = float(frame["click_ts"].max()) / SECONDS_A_DAY
    else:
        frame, audit = load_raw(raw)
        cache.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(cache, index=False)
    dataset, _ = build_dataset(frame, cutoff_ts)
    return dataset, frame, audit
