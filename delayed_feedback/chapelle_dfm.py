"""Chapelle (2014) delayed-feedback model, adapted to a streaming replay.

The published DFM models the conversion probability ``p(x)`` with a logistic
model and the delay ``T`` with an exponential distribution, then fits both by
maximising the right-censored likelihood.  Two implementation choices are worth
stating up front:

* the delay distribution is fitted once on the matured pre-training positives
  and then frozen (the paper also fits it jointly; a frozen rate keeps the
  comparison with the online methods about the feedback mechanism, and the
  fitted value is reported);
* the censoring time of a sample is its current age, clipped at ``H``.  That is
  the natural streaming form of the same likelihood and it uses only feedback
  that has already arrived.

This is therefore a *Chapelle-style DFM adaptation*, not a byte-for-byte
reproduction of the KDD paper.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .data import HORIZON_DAYS
from .net import Encoder, EncoderConfig, Head, Tensors, Trainer, log1pexp, seed_everything
from .stream import View, median_age_hours

SECONDS_A_DAY = 86400


def fit_exponential_rate(delays_s: np.ndarray, horizon_days: float = HORIZON_DAYS) -> float:
    """MLE of a truncated exponential rate (per day) on matured conversions."""
    if len(delays_s) == 0:
        return 1.0
    t = np.clip(np.asarray(delays_s, dtype=np.float64) / SECONDS_A_DAY, 1 / 1440, horizon_days)
    n = len(t)
    total = float(t.sum())

    def score(lam: float) -> float:
        x = lam * horizon_days
        tail = np.exp(-x) / max(1e-12, 1 - np.exp(-x))
        return n / lam - total - n * horizon_days * tail

    lo, hi = 1e-5, 20.0
    if score(lo) < 0:
        return lo
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if score(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@dataclass
class DFMConfig:
    observe_s: int = 900
    lr: float = 3e-3
    steps: int = 12
    batch: int = 256
    pretrain_steps: int = 400
    warmup_days: float = 0.0


class ChapelleDFM:
    """Logistic CVR with an exponential delay and a censored likelihood."""

    name = "chapelle_dfm"

    def __init__(self, dataset, config: DFMConfig | None = None, seed: int = 0):
        seed_everything(seed)
        self.config = config or DFMConfig()
        self.dataset = dataset
        self.tensors = Tensors(dataset)
        self.encoder = Encoder(dataset.cardinalities, dataset.num.shape[1], EncoderConfig(seed=seed))
        self.head = Head(self.encoder.width)
        self.trainer = Trainer(
            list(self.encoder.parameters()) + list(self.head.parameters()),
            lr=self.config.lr, steps=self.config.steps, batch=self.config.batch, seed=seed,
        )
        self.rate = 1.0
        self._freshness = float("nan")
        self._mature_share = float("nan")

    # -- delay distribution -------------------------------------------------
    def fit_delay(self, end_ts: int) -> float:
        ds = self.dataset
        matured = (ds.click_ts + ds.delay_s <= end_ts) & (ds.labels == 1)
        self.rate = fit_exponential_rate(ds.delay_s[matured])
        return self.rate

    def _cdf(self, ages_s: np.ndarray) -> np.ndarray:
        a = np.clip(ages_s / SECONDS_A_DAY, 1e-6, HORIZON_DAYS)
        x = self.rate * a
        top = 1.0 - np.exp(-x)
        full = 1.0 - np.exp(-self.rate * HORIZON_DAYS)
        return np.clip(top / full, 1e-6, 1.0)

    # -- training -----------------------------------------------------------
    def _pool(self, view: View) -> np.ndarray:
        keep = view.age >= self.config.observe_s
        return np.flatnonzero(keep)

    def _loss(self, idx: np.ndarray, view: View):
        cat, num = self.tensors.index(idx)
        logit = self.head(self.encoder(cat, num)).squeeze(1)
        p = torch.sigmoid(logit)
        ds = self.dataset
        event = torch.from_numpy(((ds.labels[idx] == 1) & view.arrived[idx]).astype(np.float32))
        surv = torch.from_numpy(self._cdf(view.age[idx]).astype(np.float32))
        observed = p * surv
        nll = -(event * torch.log(p.clamp_min(1e-6))
                + (1 - event) * torch.log((1 - observed).clamp_min(1e-6)))
        return nll.mean()

    def pretrain(self, end_ts: int) -> None:
        self.fit_delay(end_ts)
        view = View.at(self.dataset, end_ts)
        pool = self._pool(view)
        if len(pool) == 0:
            return
        for _ in range(self.config.pretrain_steps // self.config.steps):
            self.trainer.run(lambda idx: self._loss(pool[idx], view), len(pool))

    def update(self, now: int) -> None:
        view = View.at(self.dataset, now)
        pool = self._pool(view)
        if len(pool) == 0:
            return
        self.trainer.run(lambda idx: self._loss(pool[idx], view), len(pool))
        self._freshness = median_age_hours(view.age[pool])
        self._mature_share = float(np.mean(view.matured[pool]))

    # -- inference ----------------------------------------------------------
    @torch.no_grad()
    def predict(self, idx: np.ndarray) -> np.ndarray:
        if len(idx) == 0:
            return np.zeros(0)
        cat, num = self.tensors.index(idx)
        return torch.sigmoid(self.head(self.encoder(cat, num)).squeeze(1)).numpy()

    @property
    def freshness_hours(self) -> float:
        return self._freshness

    @property
    def mature_share(self) -> float:
        return self._mature_share

    @property
    def label_wait_hours(self) -> float:
        """Hours a click waits before this method first trains on it."""
        return self.config.observe_s / 3600.0
