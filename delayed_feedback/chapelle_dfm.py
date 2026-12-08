"""Chapelle-style DFM: joint event/censoring likelihood, neural CVR and
one positive scalar delay rate. Unlike Eq. (15) of Chapelle (2014), this
adaptation conditions delays on the finite 30-day attribution window.
All likelihood times and the rate use days; input timestamps use seconds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .data import HORIZON_DAYS
from .net import Encoder, EncoderConfig, Head, Tensors, Trainer, seed_everything
from .stream import View, median_age_hours

SECONDS_A_DAY = 86400


def joint_nll(logit, rate, event, age_days, delay_days, horizon_days=HORIZON_DAYS):
    """Only observed events may supply delays; censored delay entries are ignored.

    logaddexp evaluates 1-pG(a) = (1-p) + p(1-G(a)) without clipping p.
    expm1 avoids cancellation for small rate*age and rate*horizon.
    """
    age = age_days.clamp(0, horizon_days)
    norm = -torch.expm1(-rate * horizon_days)
    cdf = -torch.expm1(-rate * age) / norm
    # At H the survival term is exactly zero. Bound its logarithm before
    # logaddexp to avoid undefined gradients from log(0).
    log_survival = torch.log((1 - cdf).clamp_min(torch.finfo(logit.dtype).tiny))
    censored = -torch.logaddexp(F.logsigmoid(-logit), F.logsigmoid(logit) + log_survival)
    safe_delay = torch.where(event, delay_days, torch.zeros_like(delay_days))
    observed = -F.logsigmoid(logit) - torch.log(rate) + rate * safe_delay + torch.log(norm)
    return torch.where(event, observed, censored).mean()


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
        # Fixed initial rate, independent of observed or future outcomes.
        self.raw_rate = torch.nn.Parameter(torch.tensor(float(np.log(np.expm1(0.2)))))
        self.trainer = Trainer(
            list(self.encoder.parameters()) + list(self.head.parameters()) + [self.raw_rate],
            lr=self.config.lr, steps=self.config.steps, batch=self.config.batch, seed=seed,
        )
        self._freshness = float("nan")
        self._mature_share = float("nan")

    # -- delay distribution -------------------------------------------------
    @property
    def rate(self) -> float:
        return float((F.softplus(self.raw_rate) + 1e-6).detach())

    def _cdf(self, ages_s: np.ndarray) -> np.ndarray:
        a = np.clip(np.asarray(ages_s) / SECONDS_A_DAY, 0, HORIZON_DAYS)
        return -np.expm1(-self.rate * a) / -np.expm1(-self.rate * HORIZON_DAYS)

    # -- training -----------------------------------------------------------
    def _pool(self, view: View) -> np.ndarray:
        keep = view.age >= self.config.observe_s
        return np.flatnonzero(keep)

    def _loss(self, idx: np.ndarray, view: View):
        cat, num = self.tensors.index(idx)
        logit = self.head(self.encoder(cat, num)).squeeze(1)
        event_np = view.positive[idx]
        # Never read delay_s for unarrived conversions, including future positives.
        delays = np.zeros(len(idx), dtype=np.float32)
        delays[event_np] = self.dataset.delay_s[idx[event_np]] / SECONDS_A_DAY
        return joint_nll(logit, F.softplus(self.raw_rate) + 1e-6,
                         torch.from_numpy(event_np),
                         torch.from_numpy((view.age[idx] / SECONDS_A_DAY).astype(np.float32)),
                         torch.from_numpy(delays))

    def pretrain(self, end_ts: int) -> None:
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
