"""DDFM event-time reimplementation with independent frozen auxiliary model.

Follows KID-22/DDFM src/{data,loss,pretrain,stream_train_test}.py.
Uses cumulative arrived-event replay and the common project MLP/budget;
this is not a run of the authors' full-data/hourly code.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F
from .net import Encoder, EncoderConfig, Head, Tensors, Trainer, seed_everything
from .stream import View, median_age_hours

@dataclass
class DDFMEvents:
    click_id: np.ndarray
    sample_ts: np.ndarray
    label: np.ndarray
    is_duplicate: np.ndarray
    event_type: np.ndarray

@dataclass
class DDFMConfig:
    observe_s: int = 900
    lr: float = 3e-3
    steps: int = 12
    batch: int = 256
    pretrain_steps: int = 400


def ddfm_loss(logit, label, duplicate, tn_logit, dp_logit):
    """Official ddfm_loss, including detached, UNCLIPPED z2."""
    z1 = torch.sigmoid(tn_logit.detach())
    z2 = 1 - torch.sigmoid(logit.detach()) + torch.sigmoid(dp_logit.detach())
    pos, neg = F.softplus(-logit), F.softplus(logit)
    obs = label * pos + (1-label) * ((1-z1)*pos + z1*neg)
    dup = label * pos + (1-label) * ((1-z2)*pos + z2*neg)
    return ((1-duplicate)*obs + duplicate*dup).mean()


class DDFM:
    name = 'ddfm'

    def __init__(self, dataset, config=None, seed=0):
        seed_everything(seed)
        self.config = config or DDFMConfig()
        self.dataset = dataset
        self.tensors = Tensors(dataset)
        self.encoder = Encoder(dataset.cardinalities, dataset.num.shape[1], EncoderConfig(seed=seed))
        self.cvr = Head(self.encoder.width)
        self.aux_encoder = Encoder(dataset.cardinalities, dataset.num.shape[1], EncoderConfig(seed=seed))
        self.tn, self.dp = Head(self.aux_encoder.width), Head(self.aux_encoder.width)
        self.trainer = Trainer(list(self.encoder.parameters()) + list(self.cvr.parameters()),
            lr=self.config.lr, steps=self.config.steps, batch=self.config.batch, seed=seed)
        self.aux_parameters = (list(self.aux_encoder.parameters()) + list(self.tn.parameters())
                               + list(self.dp.parameters()))
        self._aux = Trainer(self.aux_parameters, lr=self.config.lr, steps=self.config.steps,
                            batch=self.config.batch, seed=seed)
        self._freshness = self._mature_share = float('nan')

    def events_at(self, now: int) -> DDFMEvents:
        """Immutable historical originals plus each arrived duplicate exactly once.

        Construct a snapshot, not an append-on-update queue, so replaying a
        timestamp cannot create duplicate events. Unarrived delays are not read.
        """
        ds, wait = self.dataset, self.config.observe_s
        view = View.at(ds, now)
        original = np.flatnonzero(view.age >= wait)
        arrived = np.flatnonzero(view.positive)
        early = np.zeros(len(ds), dtype=bool)
        early[arrived] = ds.delay_s[arrived] <= wait
        positive = arrived[~early[arrived]]
        negative = np.flatnonzero(view.matured & ~view.positive)
        ids = np.concatenate([original, positive, negative])
        stamps = np.concatenate([ds.click_ts[original] + wait,
                                  ds.arrival_ts[positive], ds.click_ts[negative] + ds.horizon_s])
        labels = np.concatenate([early[original], np.ones(len(positive)), np.zeros(len(negative))]).astype(np.float32)
        dup = np.concatenate([np.zeros(len(original)), np.ones(len(positive)+len(negative))]).astype(np.float32)
        kind = np.array(['original']*len(original) + ['duplicated_positive']*len(positive)
                        + ['duplicated_negative']*len(negative))
        order = np.argsort(stamps, kind='stable')
        return DDFMEvents(ids[order], stamps[order], labels[order], dup[order], kind[order])

    def _aux_logits(self, idx):
        cat, num = self.tensors.index(idx)
        hidden = self.aux_encoder(cat, num)
        return self.tn(hidden).squeeze(1), self.dp(hidden).squeeze(1)

    def _aux_loss(self, idx, tn, dp, pos):
        tn_logit, dp_logit = self._aux_logits(idx)
        mask = torch.from_numpy((1-pos)+dp)
        raw = F.binary_cross_entropy_with_logits(tn_logit, torch.from_numpy(tn), reduction='none')
        return ((raw*mask).sum()/mask.sum().clamp_min(1e-6)
                + F.binary_cross_entropy_with_logits(dp_logit, torch.from_numpy(dp)))

    def _cvr_bce(self, idx, label):
        cat, num = self.tensors.index(idx)
        return F.binary_cross_entropy_with_logits(self.cvr(self.encoder(cat,num)).squeeze(1), torch.from_numpy(label))

    def _loss(self, idx, label, dup):
        cat, num = self.tensors.index(idx)
        logit = self.cvr(self.encoder(cat,num)).squeeze(1)
        with torch.no_grad():
            tn, dp = self._aux_logits(idx)
        return ddfm_loss(logit, torch.from_numpy(label), torch.from_numpy(dup), tn, dp)

    def pretrain(self, end_ts):
        ds = self.dataset
        idx = np.flatnonzero(ds.click_ts < end_ts)
        if not len(idx):
            return
        converted = View.at(ds, end_ts).positive[idx]
        label = converted.astype(np.float32)
        tn = (~converted).astype(np.float32)
        dp = np.zeros(len(idx), dtype=np.float32)
        dp[converted] = (ds.delay_s[idx[converted]] > self.config.observe_s).astype(np.float32)
        for parameter in self.aux_parameters:
            parameter.requires_grad_(True)
        for _ in range(max(1, self.config.pretrain_steps // self.config.steps)):
            self._aux.run(lambda sel: self._aux_loss(idx[sel],tn[sel],dp[sel],label[sel]),len(idx))
            self.trainer.run(lambda sel: self._cvr_bce(idx[sel],label[sel]),len(idx))
        for parameter in self.aux_parameters:
            parameter.requires_grad_(False)
        self.aux_encoder.eval()
        self.tn.eval()
        self.dp.eval()

    def update(self, now):
        events = self.events_at(now)
        if not len(events.click_id):
            return
        self.trainer.run(lambda sel: self._loss(events.click_id[sel],events.label[sel],
                                               events.is_duplicate[sel]),len(events.click_id))
        age = now-self.dataset.click_ts[events.click_id]
        self._freshness = median_age_hours(age)
        self._mature_share = float(np.mean(age >= self.dataset.horizon_s))

    @torch.no_grad()
    def predict(self, idx):
        if not len(idx):
            return np.zeros(0)
        cat,num = self.tensors.index(idx)
        return torch.sigmoid(self.cvr(self.encoder(cat,num)).squeeze(1)).numpy()

    @property
    def freshness_hours(self):
        return self._freshness

    @property
    def mature_share(self):
        return self._mature_share

    @property
    def label_wait_hours(self):
        return self.config.observe_s/3600
