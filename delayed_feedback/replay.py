"""Predict-then-ingest streaming replay over one real click stream.

Every method walks the same batches in the same order:

1. at batch start ``t`` the model is updated with feedback that arrived at or
   before ``t`` (this is the "receive feedback" step of the previous batch);
2. the model scores every click of ``[t, t + step)``;
3. only after scoring does the clock advance, so no label can leak backwards.

The evaluation set is every click of the online window whose 30-day label has
matured inside the data, so all four methods are scored on the *same* clicks.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .data import HORIZON_S, SECONDS_A_DAY
from .metrics import auc, average_precision, bias_pp, nll, summarize
from .stream import batches


@dataclass
class ReplayConfig:
    online_start_ts: int
    online_end_ts: int
    step_s: int = 6 * 3600
    pretrain_end_ts: int | None = None
    data_end_ts: int | None = None   # last instant present in the dump


@dataclass
class ReplayResult:
    predictions: np.ndarray
    scored: np.ndarray
    curve: list[dict] = field(default_factory=list)
    freshness: float = float("nan")


def evaluation_mask(dataset, end_ts: int) -> np.ndarray:
    """Clicks whose 30-day label is final inside the dump."""
    return (dataset.click_ts + HORIZON_S) <= end_ts


def run(model, dataset, config: ReplayConfig) -> ReplayResult:
    pretrain_end = config.pretrain_end_ts if config.pretrain_end_ts is not None else config.online_start_ts
    data_end = config.data_end_ts if config.data_end_ts is not None else config.online_end_ts
    model.pretrain(pretrain_end)

    predictions = np.full(len(dataset), np.nan)
    curve: list[dict] = []
    freshness: list[float] = []

    for start, end in batches(config.online_start_ts, config.online_end_ts, config.step_s):
        model.update(start)                      # feedback that arrived at or before ``start``
        idx = np.flatnonzero((dataset.click_ts >= start) & (dataset.click_ts < end))
        if len(idx):
            predictions[idx] = model.predict(idx)
        freshness.append(model.freshness_hours)
        if len(idx):
            mature = (dataset.click_ts[idx] + HORIZON_S) <= data_end
            if mature.sum() >= 20:
                y = dataset.labels[idx][mature]
                p = predictions[idx][mature]
                curve.append({
                    "batch_ts": start,
                    "n": int(mature.sum()),
                    "nll": nll(y, p),
                    "bias_pp": bias_pp(y, p),
                    "auc": auc(y, p),
                })

    scored = evaluation_mask(dataset, data_end) & (dataset.click_ts >= config.online_start_ts)
    finite_freshness = [f for f in freshness if np.isfinite(f)]
    return ReplayResult(
        predictions=predictions, scored=scored, curve=curve,
        freshness=float(np.mean(finite_freshness)) if finite_freshness else float("nan"),
    )


def score(result: ReplayResult, dataset) -> dict:
    mask = result.scored & np.isfinite(result.predictions)
    y = dataset.labels[mask]
    p = result.predictions[mask]
    metrics = summarize(y, p)
    metrics["freshness_hours"] = result.freshness
    metrics["ap"] = average_precision(y, p)
    return metrics


def online_stability(curve: list[dict]) -> dict:
    """How stable the online curve is: mean and worst-batch NLL."""
    if not curve:
        return {"batches": 0, "nll_mean": float("nan"), "nll_worst": float("nan"), "bias_mean": float("nan")}
    values = np.array([row["nll"] for row in curve], dtype=np.float64)
    return {
        "batches": len(curve),
        "nll_mean": float(values.mean()),
        "nll_worst": float(np.percentile(values, 95)),
        "bias_mean": float(np.mean([row["bias_pp"] for row in curve])),
    }
