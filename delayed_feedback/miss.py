"""MISS (Liu et al., AAAI 2024): multi-interval screening and synthesizing.

Implemented from the paper, because the authors' TensorFlow repository is marked
"to be continued".  The pieces that are kept:

* one prediction head per observation window ``W = {1, 7, 14, 21, 30}`` days,
  each with its own label definition and training pipeline;
* delayed-positive supplementation: a conversion joins a head as soon as it
  arrives, even before that head's window has elapsed;
* an assembled pipeline of *latest positives + real negatives*;
* global positive weighting so that a conversion is not counted once per head;
* a lightweight synthesizer that turns the head outputs into a softmax mixture.

All heads are updated in a single joint step (one shared encoder, one backward
pass), which is how the paper trains the shared bottom.  Simplifications are
recorded in the report: the synthesizer consumes only the head outputs, and the
encoder is a small tabular MLP rather than the paper's network.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import MISS_WINDOWS_DAYS, SECONDS_A_DAY
from .net import Encoder, EncoderConfig, Head, Tensors, seed_everything
from .stream import View, median_age_hours


@dataclass
class MISSConfig:
    windows_days: tuple[int, ...] = MISS_WINDOWS_DAYS
    lr: float = 2e-3
    steps: int = 12
    batch: int = 256
    pretrain_steps: int = 400
    synth_steps: int = 40


class Synthesizer(nn.Module):
    """Softmax mixture over the head logits."""

    def __init__(self, n_heads: int, hidden: int = 16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_heads, hidden), nn.ReLU(), nn.Linear(hidden, n_heads))

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.net(logits), dim=1)


class MISS:
    name = "miss"

    def __init__(self, dataset, config: MISSConfig | None = None, seed: int = 0):
        seed_everything(seed)
        self.config = config or MISSConfig()
        self.dataset = dataset
        self.windows_s = np.array([int(day * SECONDS_A_DAY) for day in self.config.windows_days])
        self.tensors = Tensors(dataset)
        self.encoder = Encoder(dataset.cardinalities, dataset.num.shape[1], EncoderConfig(seed=seed))
        self.heads = nn.ModuleList([Head(self.encoder.width) for _ in self.windows_s])
        self.synth = Synthesizer(len(self.windows_s))
        self.optimizer = torch.optim.Adam(
            list(self.encoder.parameters()) + list(self.heads.parameters()), lr=self.config.lr)
        self.synth_optimizer = torch.optim.Adam(self.synth.parameters(), lr=1e-2)
        self.rng = np.random.default_rng(seed)
        self.head_training_counts = np.zeros(len(self.windows_s), dtype=np.int64)
        self.synth_training_steps = 0
        self.diagnostics = []
        self._freshness = float("nan")
        self._mature_share = float("nan")
        self._label_wait_hours = float("nan")

    # -- pipelines ----------------------------------------------------------
    def _masks(self, view: View, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Label, validity mask and positive weight for every head on ``idx``.

        Head ``i`` sees a click once its window has elapsed, or earlier if the
        click has already converted inside that window (delayed-positive
        supplementation).  A conversion shared by several heads carries ``1/k``.
        """
        ds = self.dataset
        delay = ds.delay_s[idx]
        labelled = (ds.labels[idx] == 1)
        age = view.age[idx]
        label = np.stack([labelled & (delay <= w) for w in self.windows_s], axis=1)
        valid = np.stack([(age >= w) for w in self.windows_s], axis=1) | (label & view.arrived[idx][:, None])
        shared = np.maximum(1, (self.windows_s[None, :] >= delay[:, None]).sum(axis=1))
        weight = np.where(label, 1.0 / shared[:, None], 1.0)
        return label.astype(np.float32), valid.astype(np.float32), weight.astype(np.float32)

    def _head_logits(self, idx: np.ndarray) -> torch.Tensor:
        cat, num = self.tensors.index(idx)
        hidden = self.encoder(cat, num)
        return torch.cat([head(hidden) for head in self.heads], dim=1)

    def _batch_loss(self, idx: np.ndarray, view: View) -> torch.Tensor:
        label, valid, weight = self._masks(view, idx)
        logits = self._head_logits(idx)
        loss = F.binary_cross_entropy_with_logits(logits, torch.from_numpy(label), reduction="none")
        loss = loss * torch.from_numpy(weight) * torch.from_numpy(valid)
        return loss.sum() / (torch.from_numpy(weight) * torch.from_numpy(valid)).sum().clamp_min(1e-6)

    # -- training -----------------------------------------------------------
    def _train(self, view: View, rounds: int) -> None:
        pool = np.flatnonzero((view.age >= self.windows_s.min()) | view.positive)
        if len(pool) < 16:
            return
        for _ in range(rounds):
            sel = pool[self.rng.integers(0, len(pool), size=min(self.config.batch, len(pool)))]
            _, valid, _ = self._masks(view, sel)
            self.head_training_counts += valid.sum(axis=0).astype(np.int64)
            loss = self._batch_loss(sel, view)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

    def _train_synth(self, view: View, rounds: int) -> None:
        pool = np.flatnonzero(view.matured)
        if len(pool) < 64:
            return
        label = torch.from_numpy(self.dataset.labels[pool].astype(np.float32))
        for _ in range(rounds):
            sel = self.rng.integers(0, len(pool), size=min(512, len(pool)))
            logits = self._head_logits(pool[sel]).detach()
            weights = self.synth(logits)
            probs = (weights * torch.sigmoid(logits)).sum(dim=1).clamp(1e-6, 1 - 1e-6)
            loss = F.binary_cross_entropy(probs, label[sel])
            self.synth_optimizer.zero_grad()
            loss.backward()
            self.synth_optimizer.step()
            self.synth_training_steps += 1

    def pretrain(self, end_ts: int) -> None:
        view = View.at(self.dataset, end_ts)
        self._train(view, max(1, self.config.pretrain_steps))
        self._train_synth(view, 30)
        self._record_diagnostics(view)

    def update(self, now: int) -> None:
        view = View.at(self.dataset, now)
        self._train(view, self.config.steps)
        self._train_synth(view, 2)
        self._record_diagnostics(view)
        pool = np.flatnonzero((view.age >= self.windows_s.min()) | view.positive)
        if len(pool):
            self._freshness = median_age_hours(view.age[pool])
            self._mature_share = float(np.mean(view.matured[pool]))
            counts = np.array([float(np.mean((view.age[pool] >= w) | view.positive[pool])) for w in self.windows_s])
            self._label_wait_hours = float(np.average(self.windows_s / 3600.0, weights=counts))

    def _record_diagnostics(self, view):
        if len(self.diagnostics) >= 9:
            return
        idx = np.flatnonzero(view.age >= 0)
        _, valid, _ = self._masks(view, idx)
        self.diagnostics.append({
            'now': view.now, 'mature_pool': int(view.matured.sum()),
            'synth_steps': self.synth_training_steps,
            'head_eligible': valid.sum(axis=0).astype(int).tolist(),
            'head_train_counts': self.head_training_counts.tolist(),
            'head_mature_negatives': [int(((view.age >= w) & ~view.positive).sum()) for w in self.windows_s],
        })

    # -- inference ----------------------------------------------------------
    @torch.no_grad()
    def predict(self, idx: np.ndarray) -> np.ndarray:
        if len(idx) == 0:
            return np.zeros(0)
        logits = self._head_logits(idx)
        weights = self.synth(logits)
        return (weights * torch.sigmoid(logits)).sum(dim=1).numpy()

    @property
    def freshness_hours(self) -> float:
        return self._freshness

    @property
    def mature_share(self) -> float:
        return self._mature_share

    @property
    def label_wait_hours(self) -> float:
        return self._label_wait_hours
