import numpy as np


def log_loss(y, p):
    return float(-np.where(y, np.log(p), np.log1p(-p)).mean())


def average_precision(y, p):
    """Average precision with ties collapsed into a single operating point."""
    order = np.argsort(-p, kind="stable")
    endpoints = np.r_[np.flatnonzero(np.diff(p[order])), len(p) - 1]
    tp = y[order].cumsum()[endpoints]
    if not tp[-1]:
        return None
    return float(np.dot(np.diff(tp, prepend=0), tp / (endpoints + 1)) / tp[-1])


def expected_calibration_error(y, p, bins=10):
    bucket = np.minimum((p * bins).astype(int), bins - 1)
    return float(np.abs(np.bincount(bucket, weights=p - y, minlength=bins)).sum() / len(y))


def metrics(y, predicted):
    p = np.clip(predicted, 1e-12, 1 - 1e-12)
    ap = average_precision(y, p)
    return {
        "log_loss": log_loss(y, p),
        "pr_auc_ap": ap,
        "ece_10": expected_calibration_error(y, p),
        "bias": float((p - y).mean()),
        "cvr": float(y.mean()),
        "mean_prediction": float(p.mean()),
    }


def summarize(values):
    """Mean, standard deviation and a normal 95% interval over repeated runs."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return {"mean": None, "std": None, "lo": None, "hi": None, "n": 0}
    mean = float(values.mean())
    std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    half = 1.96 * std / np.sqrt(len(values)) if len(values) > 1 else 0.0
    return {"mean": mean, "std": std, "lo": mean - half, "hi": mean + half,
            "n": int(len(values))}


def exponential_decay(window, bias):
    """Least-squares fit of ``log|bias| ~ a - lambda * W``.

    Only reported when the absolute bias is strictly decreasing and every
    point is significantly different from zero, so a flat or sign-changing
    curve is never described as exponential convergence.
    """
    window = np.asarray(window, dtype=float)
    bias = np.asarray(bias, dtype=float)
    order = np.argsort(window)
    window, bias = window[order], bias[order]
    magnitude = np.abs(bias)
    if len(window) < 3 or np.any(magnitude <= 0):
        return None
    if not np.all(np.diff(magnitude) < 0):
        return None
    y = np.log(magnitude)
    slope, intercept = np.polyfit(window, y, 1)
    residual = y - (intercept + slope * window)
    total = np.sum((y - y.mean()) ** 2)
    r2 = 1 - np.sum(residual ** 2) / total if total > 0 else 0.0
    return {"slope": float(slope), "intercept": float(intercept), "r2": float(r2),
            "daily_multiplier": float(np.exp(slope)), "n": int(len(window))}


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
