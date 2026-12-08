"""The four metrics the report keeps, and nothing else.

* AUC      -- can the model rank a buyer above a non-buyer?
* AP       -- the same question under a 8% positive rate.
* NLL      -- is the probability itself right (log loss)?
* Bias     -- mean(p) - mean(y), in percentage points.
* Freshness-- mean age (hours) of the training pool at the last update; it is
  reported next to accuracy because every method pays for label quality with
  staleness.
"""

from __future__ import annotations

import numpy as np


def _rank(values: np.ndarray) -> np.ndarray:
    """Average ranks, so ties contribute 0.5 exactly."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_values = values[order]
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and sorted_values[j + 1] == sorted_values[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def auc(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y).astype(bool)
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _rank(np.asarray(p, dtype=np.float64))
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y).astype(bool)
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-np.asarray(p, dtype=np.float64), kind="mergesort")
    sorted_y = y[order]
    sorted_p = np.asarray(p, dtype=np.float64)[order]
    tp = np.cumsum(sorted_y)
    precision = tp / np.arange(1, len(y) + 1)
    # collapse ties so that AP is not an artefact of the sort order
    boundary = np.r_[np.flatnonzero(np.diff(sorted_p)), len(y) - 1]
    ap = 0.0
    prev = -1
    for b in boundary:
        if sorted_y[b]:
            ap += (tp[b] - (tp[prev] if prev >= 0 else 0)) * precision[b]
        prev = b
    return float(ap / y.sum())


def nll(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    y = np.asarray(y).astype(np.float64)
    return float(-(y * np.log(p) + (1 - y) * np.log1p(-p)).mean())


def bias_pp(y: np.ndarray, p: np.ndarray) -> float:
    return float(100.0 * (np.asarray(p, dtype=np.float64).mean() - np.asarray(y, dtype=np.float64).mean()))


def ece(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    p = np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(y, dtype=np.float64)
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        mask = which == b
        if not mask.any():
            continue
        total += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return float(total)


def summarize(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "n": int(len(y)),
        "positives": int(np.asarray(y).sum()),
        "auc": auc(y, p),
        "ap": average_precision(y, p),
        "nll": nll(y, p),
        "bias_pp": bias_pp(y, p),
        "cvr": float(np.asarray(y, dtype=np.float64).mean()),
    }


def mean_std(values) -> tuple[float, float]:
    array = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
    if array.size == 0:
        return float("nan"), float("nan")
    return float(array.mean()), float(array.std(ddof=1)) if array.size > 1 else 0.0
