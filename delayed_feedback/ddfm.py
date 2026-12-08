"""DDFM (Dai et al., CIKM 2023): dually enhanced delayed feedback modelling.

Mechanism (following the official implementation in ``KID-22/DDFM``):

* at click time a record is stored with the label that is known inside the
  observation window ``w_o`` (0.25 h on Criteo); a conversion that arrives later
  is inserted *again* as a duplicated positive when it actually happens;
* two auxiliary heads estimate ``p_rn`` (this negative is a real negative) and
  ``p_fn`` (this click will convert after ``w_o``);
* the loss mixes the positive and negative terms with
  ``z1 = p_rn`` for fresh records and ``z2 = 1 - f(x) + p_fn`` for duplicates.

This is a re-implementation of the published mechanism on a shared tabular
encoder, not a run of the authors' code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from .net import Encoder, EncoderConfig, Head, Tensors, Trainer, log1pexp, seed_everything
from .stream import View, median_age_hours


class DDFMBatch(NamedTuple):
    obs_idx: np.ndarray
    obs_label: np.ndarray
    obs_dup: np.ndarray
    obs_tn: np.ndarray
    obs_dp: np.ndarray
    dup_idx: np.ndarray
    dup_tn: np.ndarray
    dup_dp: np.ndarray
    dup_label: np.ndarray


@dataclass
class DDFMConfig:
    observe_s: int = 900
    lr: float = 3e-3
    steps: int = 12
    batch: int = 256
    pretrain_steps: int = 400


class DDFM:
    name = "ddfm"

    def __init__(self, dataset, config: DDFMConfig | None = None, seed: int = 0):
        seed_everything(seed)
        self.config = config or DDFMConfig()
        self.dataset = dataset
        self.tensors = Tensors(dataset)
        self.encoder = Encoder(dataset.cardinalities, dataset.num.shape[1], EncoderConfig(seed=seed))
        self.cvr = Head(self.encoder.width)
        self.tn = Head(self.encoder.width)   # p(real negative)
        self.dp = Head(self.encoder.width)   # p(converts after w_o)
        self.trainer = Trainer(
            list(self.encoder.parameters()) + list(self.cvr.parameters())
            + list(self.tn.parameters()) + list(self.dp.parameters()),
            lr=self.config.lr, steps=self.config.steps, batch=self.config.batch, seed=seed,
        )
        self._aux = Trainer(
            list(self.encoder.parameters()) + list(self.tn.parameters()) + list(self.dp.parameters()),
            lr=self.config.lr, steps=self.config.steps, batch=self.config.batch, seed=seed,
        )
        self._freshness = float("nan")
        self._mature_share = float("nan")

    # -- data ---------------------------------------------------------------
    def _batch(self, view: View) -> DDFMBatch:
        """Fresh records while a click is immature, duplicated records after.

        A click first appears with the only label that is knowable inside
        ``w_o`` (an IP if it converted immediately, a fake negative otherwise).
        When its 30-day window matures the record is *replaced* by a duplicated
        one carrying the final label (DP if it converted, DN otherwise).  This
        is the assembled-pipeline rule of the paper: one mature record per click,
        with ``d = 1`` marking the duplicated stage.
        """
        ds = self.dataset
        w_o = self.config.observe_s
        seen = (view.age >= w_o) & (view.age < ds.horizon_s)
        mature = view.matured

        obs_idx = np.flatnonzero(seen)
        obs_label = ((ds.labels[obs_idx] == 1) & (ds.delay_s[obs_idx] <= w_o)
                     & view.arrived[obs_idx]).astype(np.float32)

        real_negative = ds.labels == 0
        delayed_positive = (ds.labels == 1) & (ds.delay_s > w_o) & view.arrived

        dup_idx = np.flatnonzero(mature)
        return DDFMBatch(
            obs_idx=obs_idx,
            obs_label=obs_label,
            obs_dup=np.zeros(len(obs_idx), dtype=np.float32),
            obs_tn=real_negative[obs_idx].astype(np.float32),
            obs_dp=delayed_positive[obs_idx].astype(np.float32),
            dup_idx=dup_idx,
            dup_tn=real_negative[dup_idx].astype(np.float32),
            dup_dp=delayed_positive[dup_idx].astype(np.float32),
            dup_label=ds.labels[dup_idx].astype(np.float32),
        )

    @staticmethod
    def _concat(batch: DDFMBatch) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        idx = np.concatenate([batch.obs_idx, batch.dup_idx])
        label = np.concatenate([batch.obs_label, batch.dup_label])
        dup = np.concatenate([batch.obs_dup, np.ones(len(batch.dup_idx), np.float32)])
        tn = np.concatenate([batch.obs_tn, batch.dup_tn])
        dp = np.concatenate([batch.obs_dp, batch.dup_dp])
        return idx, label, dup, tn, dp

    # -- losses -------------------------------------------------------------
    def _aux_loss(self, idx, tn, dp, pos):
        """``delay_tn_dp`` loss of the official code.

        ``p_rn`` is trained on ``(1 - pos) + dp``: a click that converted inside
        the observation window says nothing about "is this a real negative", so
        it is masked out.  ``p_fn`` is a plain BCE over all records.
        """
        cat, num = self.tensors.index(idx)
        hidden = self.encoder(cat, num)
        tn_logit = self.tn(hidden).squeeze(1)
        dp_logit = self.dp(hidden).squeeze(1)
        mask = torch.from_numpy((1.0 - pos) + dp)
        tn = torch.from_numpy(tn)
        raw = F.binary_cross_entropy_with_logits(tn_logit, tn, reduction="none")
        tn_loss = (raw * mask).sum() / mask.sum().clamp_min(1e-6)
        return tn_loss + F.binary_cross_entropy_with_logits(dp_logit, torch.from_numpy(dp))

    def _cvr_bce(self, idx, label):
        cat, num = self.tensors.index(idx)
        logit = self.cvr(self.encoder(cat, num)).squeeze(1)
        return F.binary_cross_entropy_with_logits(logit, torch.from_numpy(label))

    def _loss(self, idx, label, dup, tn, dp):
        cat, num = self.tensors.index(idx)
        hidden = self.encoder(cat, num)
        logit = self.cvr(hidden).squeeze(1)
        tn_logit = self.tn(hidden).squeeze(1)
        dp_logit = self.dp(hidden).squeeze(1)

        z = torch.from_numpy(label)
        d = torch.from_numpy(dup)
        p = torch.sigmoid(logit).detach()
        z1 = torch.sigmoid(tn_logit).detach()
        # z2 estimates P(y = 0) + P(y = 1, d > w_o); early in training the two
        # heads are not yet calibrated and the sum can leave [0, 1], which would
        # make the loss unbounded below, so it is clipped to the simplex.
        z2 = torch.clamp(1 - p + torch.sigmoid(dp_logit).detach(), 0.0, 1.0)

        # -log sigma(x) and -log(1 - sigma(x)); the official code implements the
        # same pair as softplus(-x) and x + softplus(-x).
        pos_loss = log1pexp(-logit)
        neg_loss = log1pexp(logit)
        obs = z * pos_loss + (1 - z) * ((1 - z1) * pos_loss + z1 * neg_loss)
        dup_term = z * pos_loss + (1 - z) * ((1 - z2) * pos_loss + z2 * neg_loss)
        return torch.mean((1 - d) * obs + d * dup_term)

    # -- training -----------------------------------------------------------
    def pretrain(self, end_ts: int) -> None:
        """Offline warm-up, mirroring the two pre-training stages of the paper.

        Stage 1 is the ``baseline_prtrain`` job: the CVR head is fitted with
        plain cross-entropy on the pre-training window, where a conversion that
        happens *after* the window counts as 0.  Stage 2 is the ``tn_dp`` job:
        the two auxiliary heads are fitted on the same slice, ``p_rn`` with an
        indicator of "did not convert inside the window" and ``p_fn`` with an
        indicator of "converted later than ``w_o``".  Neither stage looks past
        ``end_ts``; the streaming phase then only uses arrived feedback.

        The official repository trains these as two separate jobs and loads both
        checkpoints before streaming; doing them in one object is equivalent and
        keeps the shared encoder in one place.
        """
        ds = self.dataset
        idx = np.flatnonzero(ds.click_ts < end_ts)
        if len(idx) == 0:
            return
        converted = (ds.labels[idx] == 1) & (ds.arrival_ts[idx] <= end_ts)
        label = converted.astype(np.float32)
        tn = (~converted).astype(np.float32)
        dp = (converted & (ds.delay_s[idx] > self.config.observe_s)).astype(np.float32)
        pos = converted.astype(np.float32)
        for _ in range(max(1, self.config.pretrain_steps // self.config.steps)):
            self._aux.run(lambda sel: self._aux_loss(idx[sel], tn[sel], dp[sel], pos[sel]), len(idx))
            self.trainer.run(lambda sel: self._cvr_bce(idx[sel], label[sel]), len(idx))

    def update(self, now: int) -> None:
        view = View.at(self.dataset, now)
        batch = self._batch(view)
        if len(batch.obs_idx) == 0:
            return
        idx, label, dup, tn, dp = self._concat(batch)
        self.trainer.run(lambda sel: self._loss(idx[sel], label[sel], dup[sel], tn[sel], dp[sel]), len(idx))
        self._freshness = median_age_hours(np.concatenate([view.age[batch.obs_idx], view.age[batch.dup_idx]]))
        self._mature_share = float(len(batch.dup_idx)) / max(1, len(idx))

    # -- inference ----------------------------------------------------------
    @torch.no_grad()
    def predict(self, idx: np.ndarray) -> np.ndarray:
        if len(idx) == 0:
            return np.zeros(0)
        cat, num = self.tensors.index(idx)
        return torch.sigmoid(self.cvr(self.encoder(cat, num)).squeeze(1)).numpy()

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
