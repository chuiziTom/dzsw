"""Shared neural encoder and small training utilities.

All four CVR models use the same encoder architecture with separate parameters.
DDFM additionally maintains an independent frozen auxiliary encoder.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass
class EncoderConfig:
    emb_dim: int = 8
    hidden: int = 64
    depth: int = 2
    seed: int = 0


class Encoder(nn.Module):
    """Embeddings for categorical ids, standardised numerics, shared trunk."""

    def __init__(self, cardinalities: list[int], n_numeric: int, config: EncoderConfig):
        super().__init__()
        self.embeddings = nn.ModuleList([
            nn.Embedding(card, min(config.emb_dim, max(2, card // 2)))
            for card in cardinalities
        ])
        width = sum(emb.embedding_dim for emb in self.embeddings) + n_numeric
        layers = []
        for _ in range(config.depth):
            layers += [nn.Linear(width, config.hidden), nn.ReLU()]
            width = config.hidden
        self.trunk = nn.Sequential(*layers)
        self.width = config.hidden

    def forward(self, cat: torch.Tensor, num: torch.Tensor) -> torch.Tensor:
        parts = [emb(cat[:, i]) for i, emb in enumerate(self.embeddings)]
        return self.trunk(torch.cat(parts + [num], dim=1))

    def trainable_parameters(self):
        return self.parameters()


class Head(nn.Module):
    """One linear output layer on top of the shared representation."""

    def __init__(self, width: int, out: int = 1):
        super().__init__()
        self.linear = nn.Linear(width, out)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.linear(hidden)


class Tensors:
    """Feature tensors for the whole dump, indexed per batch."""

    def __init__(self, dataset, device: str = "cpu"):
        self.cat = torch.from_numpy(np.ascontiguousarray(dataset.cat, dtype=np.int64)).to(device)
        self.num = torch.from_numpy(np.ascontiguousarray(dataset.num, dtype=np.float32)).to(device)
        self.device = device

    def index(self, idx: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        if len(idx) == 0:
            return self.cat[:0], self.num[:0]
        sel = torch.from_numpy(np.asarray(idx, dtype=np.int64))
        return self.cat.index_select(0, sel), self.num.index_select(0, sel)


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def log1pexp(x: torch.Tensor) -> torch.Tensor:
    """Numerically stable softplus."""
    return torch.log1p(torch.exp(-torch.abs(x))) + torch.clamp_min(x, 0)


class Trainer:
    """Fixed-budget mini-batch updates, identical for every method."""

    def __init__(self, parameters, lr: float = 3e-3, steps: int = 12, batch: int = 256, seed: int = 0):
        self.optimizer = torch.optim.Adam(parameters, lr=lr)
        self.steps = steps
        self.batch = batch
        self.rng = np.random.default_rng(seed)

    def run(self, loss_fn, pool_size: int) -> float:
        if pool_size == 0:
            return float("nan")
        last = float("nan")
        for _ in range(self.steps):
            idx = self.rng.integers(0, pool_size, size=min(self.batch, pool_size))
            loss = loss_fn(idx)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training likelihood")
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.optimizer.param_groups[0]["params"], 5.0)
            self.optimizer.step()
            last = float(loss.detach())
        return last
