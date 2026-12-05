import numpy as np

from .data import History, mature_mask
from .metrics import BlockBootstrap, metrics
from .models import DelayedModels, choose_window, coverage, fit_mature


def replay(clicks, config):
    h = config["horizon_days"]
    lookback = config["lookback_days"]
    windows = config["windows_days"]
    thresholds = config["coverage_thresholds"]
    test = config["test_start"]
    validation = config["validation_start"]
    history = History(clicks.last_day + 1, h)
    fixed = {(model, str(w)): np.full(len(clicks.day), np.nan)
             for model in ("naive", "survival", "decomposition") for w in windows}
    predictions = {**fixed, ("mature", str(h)): np.full(len(clicks.day), np.nan)}
    candidates = {threshold: np.full(len(clicks.day), np.nan) for threshold in thresholds}
    adaptive_key = ("decomposition", "adaptive")
    predictions[adaptive_key] = np.full(len(clicks.day), np.nan)
    candidate_wait = {threshold: [] for threshold in thresholds}
    val_mask = mature_mask(clicks, validation, test, h, test - 1)
    evaluations = mature_mask(clicks, test, clicks.last_day + 1, h, clicks.last_day)
    arrived = np.zeros(len(clicks.day), dtype=bool)
    daily = []
    tuning = []
    selected = None
    snapshot = {}
    for t, (batch, sales, sale_indices) in enumerate(clicks.events(h)):
        # State is through tick t-1. Predict the entire batch before ingest(t).
        if t >= validation:
            models = DelayedModels(history, lookback)
            by_window = {w: models.fit(w) for w in windows}
            mature = fit_mature(history, lookback)
            fractions = coverage(history, lookback, windows)
            policy = {threshold: choose_window(windows, fractions, threshold)
                      for threshold in thresholds}
            if t == test:
                validation_labels = arrived[val_mask]
                last_maturity_day = int(clicks.day[val_mask].max() + h)
                for threshold in thresholds:
                    loss = metrics(validation_labels, candidates[threshold][val_mask])["log_loss"]
                    mean_w = float(np.mean(candidate_wait[threshold]))
                    score = loss + config["wait_penalty_per_day"] * mean_w
                    tuning.append({"threshold": threshold, "validation_n": int(val_mask.sum()),
                                   "last_maturity_day": last_maturity_day,
                                   "validation_log_loss": loss, "mean_w_days": mean_w,
                                   "objective": score})
                selected = min(tuning, key=lambda row: (row["objective"], row["threshold"]))["threshold"]
                snapshot = {(model, w): p for w, (fits, _) in by_window.items()
                            for model, p in fits.items()}
                snapshot.update({("mature", w): mature for w in windows})
            group = clicks.group[batch]
            if t < test:
                for threshold, w in policy.items():
                    candidates[threshold][batch] = by_window[w][0]["decomposition"][group]
                    if t + h < test:
                        candidate_wait[threshold].append(w)
            else:
                mature_ages, mature_counts, mature_events = history.cohort(h, h + lookback - 1)
                mature_details = {
                    "train_n": int(mature_counts.sum()),
                    "observed_positives": int(mature_events.sum()),
                    "mean_training_age_days": float(
                        (mature_counts * mature_ages[:, None]).sum() / mature_counts.sum()),
                    "mean_observed_duration_days": float(
                        h - (mature_events * (h - np.arange(1, h + 1))).sum() / mature_counts.sum()),
                }
                fits_today = {("mature", str(h)): (mature, h, mature_details)}
                for w, (fits, details) in by_window.items():
                    for model, p in fits.items():
                        fits_today[model, str(w)] = (p, w, details)
                w = policy[selected]
                fits_today[adaptive_key] = (by_window[w][0]["decomposition"], w, by_window[w][1])
                for key, (p, current_w, details) in fits_today.items():
                    predictions[key][batch] = p[group]
                    daily.append({
                        "day": t, "as_of": history.day, "model": key[0], "policy": key[1],
                        "w_days": current_w, "clicks": len(group),
                        "historical_coverage": float(fractions[windows.index(current_w)]),
                        "selected_threshold": selected if key == adaptive_key else None, **details,
                    })
        history.ingest(t, clicks.group[batch], sales)
        arrived[sale_indices] = True

    # Read outcome labels for final scoring only after the replay.
    full = clicks.delay <= h
    assert np.array_equal(arrived[evaluations], full[evaluations])
    indices = np.r_[np.searchsorted(clicks.day, np.arange(clicks.last_day + 1)), len(clicks.day)]
    for row in daily:
        t = row["day"]
        batch = slice(indices[t], indices[t + 1])
        scored = evaluations[batch]
        row["scored_n"] = int(scored.sum())
        if row["scored_n"]:
            p = predictions[row["model"], row["policy"]][batch][scored]
            row.update(metrics(full[batch][scored], p))

    interval = BlockBootstrap(clicks.day[evaluations], config)
    results = []
    forecast_bias = []
    y, group = full[evaluations], clicks.group[evaluations]
    truth = None if clicks.probability is None else clicks.probability[evaluations]
    for key, predictions_by_click in predictions.items():
        trace = [r for r in daily if (r["model"], r["policy"]) == key and r["scored_n"]]
        p = predictions_by_click[evaluations]
        results.append({"model": key[0], "policy": key[1], "n": len(y), **metrics(y, p),
                        **({"truth_cvr": float(truth.mean()), "bias_vs_truth": float((p - truth).mean())}
                           if truth is not None else {}),
                        "mean_w_days": float(np.mean([r["w_days"] for r in trace])),
                        "mean_training_age_days": float(np.mean([r["mean_training_age_days"] for r in trace])),
                        "mean_observed_duration_days": float(
                            np.mean([r["mean_observed_duration_days"] for r in trace]))})
    for (model, w), p_group in snapshot.items():
        p = p_group[group]
        forecast_bias.append({"model": model, "w_days": w, "n": len(y),
                              "cvr": float(y.mean()), **({"truth_cvr": float(truth.mean())} if truth is not None else {}),
                              "mean_prediction": float(p.mean()),
                              **interval.summary(p - y, "label"),
                              **(interval.summary(p - truth, "truth") if truth is not None else {})})
    return results, forecast_bias, daily, tuning, selected, evaluations
