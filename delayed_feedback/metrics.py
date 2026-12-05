import numpy as np


def metrics(y, predicted):
    p = np.clip(predicted, 1e-12, 1 - 1e-12)
    order = np.argsort(-p, kind="stable")
    # Evaluate precision once at the end of each score tie.
    endpoints = np.r_[np.flatnonzero(np.diff(p[order])), len(p) - 1]
    tp = y[order].cumsum()[endpoints]
    ap = np.dot(np.diff(tp, prepend=0), tp / (endpoints + 1)) / tp[-1] if tp[-1] else None
    bins = np.minimum((p * 10).astype(int), 9)
    ece = np.abs(np.bincount(bins, weights=p - y, minlength=10)).sum() / len(y)
    return {
        "log_loss": float(-np.where(y, np.log(p), np.log1p(-p)).mean()),
        "pr_auc_ap": float(ap) if ap is not None else None,
        "ece_10": float(ece),
        "bias": float((p - y).mean()),
        "cvr": float(y.mean()),
        "mean_prediction": float(p.mean()),
    }


class BlockBootstrap:
    """Moving blocks of consecutive evaluation days, paired across methods."""

    def __init__(self, day, config):
        unique, self.index = np.unique(day, return_inverse=True)
        self.counts = np.bincount(self.index)
        block = min(len(unique), config["bootstrap_block_days"])
        rng = np.random.default_rng(config["seed"] + 1)
        shape = (config["bootstrap_draws"], int(np.ceil(len(unique) / block)))
        starts = rng.integers(0, len(unique) - block + 1, size=shape)
        self.samples = (starts[..., None] + np.arange(block)).reshape(shape[0], -1)[:, :len(unique)]
        self.size = self.counts[self.samples].sum(axis=1)

    def means(self, values):
        totals = np.bincount(self.index, weights=values)
        return totals[self.samples].sum(axis=1) / self.size

    def summary(self, residual, label):
        draws = self.means(residual)
        mean = residual.mean()
        lo, hi = np.quantile(draws, [.025, .975])
        # Map the signed interval to the absolute scale. This includes zero
        # whenever the signed interval crosses zero.
        return {f"{label}_bias": float(mean), f"{label}_lo": float(lo),
                f"{label}_hi": float(hi), f"{label}_abs": float(abs(mean)),
                f"{label}_abs_lo": float(0 if lo <= 0 <= hi else min(abs(lo), abs(hi))),
                f"{label}_abs_hi": float(max(abs(lo), abs(hi)))}
