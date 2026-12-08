"""Vanilla: treat every click that has not converted yet as a negative.

This is not a paper method.  It is the reference point that shows what the
delayed-feedback problem costs when it is ignored, using DDFM's observation
window (``w_o = 0.25 h``) for the label.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .net import Encoder, EncoderConfig, Head, Tensors, Trainer, seed_everything
from .stream import View, median_age_hours


@dataclass
class VanillaConfig:
    observe_s: int = 900
    lr: float = 3e-3
    steps: int = 12
    batch: int = 256
    pretrain_steps: int = 400


class Vanilla:
    name = "vanilla"

    def __init__(self, dataset, config: VanillaConfig | None = None, seed: int = 0):
        seed_everything(seed)
        self.config = config or VanillaConfig()
        self.dataset = dataset
        self.tensors = Tensors(dataset)
        self.encoder = Encoder(dataset.cardinalities, dataset.num.shape[1], EncoderConfig(seed=seed))
        self.head = Head(self.encoder.width)
        self.trainer = Trainer(
            list(self.encoder.parameters()) + list(self.head.parameters()),
            lr=self.config.lr, steps=self.config.steps, batch=self.config.batch, seed=seed,
        )
        self._freshness = float("nan")
        self._mature_share = float("nan")

    def _pool(self, view: View) -> tuple[np.ndarray, np.ndarray]:
        keep = view.age >= self.config.observe_s
        idx = np.flatnonzero(keep)
        label = ((self.dataset.labels[idx] == 1)
                 & (self.dataset.delay_s[idx] <= self.config.observe_s)).astype(np.float32)
        return idx, label

    def _loss(self, idx: np.ndarray, label: np.ndarray):
        cat, num = self.tensors.index(idx)
        logit = self.head(self.encoder(cat, num)).squeeze(1)
        return F.binary_cross_entropy_with_logits(logit, torch.from_numpy(label))

    def pretrain(self, end_ts: int) -> None:
        view = View.at(self.dataset, end_ts)
        idx, label = self._pool(view)
        if len(idx) == 0:
            return
        for _ in range(max(1, self.config.pretrain_steps // self.config.steps)):
            self.trainer.run(lambda sel: self._loss(idx[sel], label[sel]), len(idx))

    def update(self, now: int) -> None:
        view = View.at(self.dataset, now)
        idx, label = self._pool(view)
        if len(idx) == 0:
            return
        self.trainer.run(lambda sel: self._loss(idx[sel], label[sel]), len(idx))
        self._freshness = median_age_hours(view.age[idx])
        self._mature_share = float(np.mean(view.matured[idx]))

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
