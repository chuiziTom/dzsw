"""Shared helpers for the experiment suite (results-review)."""

import json
from pathlib import Path

import numpy as np

from delayed_feedback.data import (
    DRIFT_SCENARIOS,
    History,
    drift_periods,
    scenario_details,
    simulate,
)

ROOT = Path(__file__).resolve().parents[1]


def load_config(name="config.json"):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def scenario_config(config, scenario, seed=None):
    """Copy of the config with the drift shading intervals of one scenario."""
    cfg = dict(config)
    if seed is not None:
        cfg["seed"] = seed
    cfg["drift_periods"] = drift_periods(DRIFT_SCENARIOS[scenario], cfg["calendar_days"])
    return cfg


def history_until(clicks, day, horizon):
    """Ingest the stream up to (but excluding) ``day``, without any lookahead."""
    history = History(clicks.last_day + 1, horizon)
    for tick, (batch, sales, _) in enumerate(clicks.events(horizon)):
        if tick >= day:
            break
        history.ingest(tick, clicks.group[batch], sales)
    return history


def write_csv(path, rows):
    from delayed_feedback.report import write_csv as write

    write(path, rows)


def mean_of(rows, key):
    values = [r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(values)) if values else None


def drift_start(config):
    windows = config.get("drift_periods") or []
    return windows[0][0] if windows else None
