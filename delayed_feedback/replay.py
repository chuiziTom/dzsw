import numpy as np

from .data import History, mature_mask
from .metrics import BlockBootstrap, metrics
from .models import (
    DelayedModels,
    choose_window,
    coverage,
    coverage_pooled,
    fit_mature,
)

BASE_MODELS = ("naive", "survival", "decomposition", "chapelle_exp", "esdfm_weighted", "ulc_group", "ddfm_group")
VARIANT_MODELS = {
    "local": "decomposition_local",
    "pooled_delay": "decomposition_pooled_delay",
    "windowed": "decomposition_windowed",
    "joint_exp": "chapelle_joint",
}


def replay(clicks, config, variants=(), wait_penalty=None):
    """Streaming replay.

    Order of operations per tick: predict the clicks of day ``t`` from the state
    that ends at ``t - 1``, then ingest the feedback that arrives at ``t``.  No
    estimator can see a conversion before its arrival day, and the adaptive
    window is chosen from matured history only.
    """
    h = config["horizon_days"]
    lookback = config["lookback_days"]
    windows = config["windows_days"]
    thresholds = config["coverage_thresholds"]
    test = config["test_start"]
    validation = config["validation_start"]
    penalty = config["wait_penalty_per_day"] if wait_penalty is None else wait_penalty
    horizon = config["horizon_days"]
    history = History(clicks.last_day + 1, h)

    variant_names = tuple(VARIANT_MODELS[name] for name in variants)
    model_names = BASE_MODELS + variant_names
    predictions = {
        (model, str(window)): np.full(len(clicks.day), np.nan)
        for model in model_names
        for window in windows
    }
    predictions[("mature", str(h))] = np.full(len(clicks.day), np.nan)
    adaptive_key = ("decomposition", "adaptive")
    pooled_key = ("decomposition", "adaptive_pooled")
    predictions[adaptive_key] = np.full(len(clicks.day), np.nan)
    predictions[pooled_key] = np.full(len(clicks.day), np.nan)

    candidates = {threshold: np.full(len(clicks.day), np.nan) for threshold in thresholds}
    candidate_wait = {threshold: [] for threshold in thresholds}
    val_mask = mature_mask(clicks, validation, test, h, test - 1)
    evaluations = mature_mask(clicks, test, clicks.last_day + 1, h, clicks.last_day)
    arrived = np.zeros(len(clicks.day), dtype=bool)
    daily, tuning = [], []
    selected = None
    snapshot = {}

    for t, (batch, sales, sale_indices) in enumerate(clicks.events(horizon)):
        if t >= validation:
            models = DelayedModels(
                history, lookback,
                ulc_counterfactual_days=config.get("ulc_counterfactual_days"),
                ddfm_alpha=config.get("ddfm_alpha", 0.5),
            )
            by_window = {window: models.fit(window, variants) for window in windows}
            mature = fit_mature(history, lookback)
            fractions = coverage(history, lookback, windows)
            pooled_fractions = coverage_pooled(history, lookback, windows)
            policy = {th: choose_window(windows, fractions, th) for th in thresholds}
            pooled_policy = {th: choose_window(windows, pooled_fractions, th) for th in thresholds}

            if t == test:
                labels = arrived[val_mask]
                last_maturity_day = int(clicks.day[val_mask].max() + h)
                for threshold in thresholds:
                    loss = metrics(labels, candidates[threshold][val_mask])["log_loss"]
                    mean_w = float(np.mean(candidate_wait[threshold]))
                    tuning.append({
                        "threshold": threshold,
                        "validation_n": int(val_mask.sum()),
                        "last_maturity_day": last_maturity_day,
                        "validation_log_loss": loss,
                        "mean_w_days": mean_w,
                        "wait_penalty_per_day": penalty,
                        "objective": loss + penalty * mean_w,
                    })
                selected = min(tuning, key=lambda row: (row["objective"], row["threshold"]))["threshold"]
                snapshot = {
                    (model, str(window)): fits[model]
                    for window, (fits, _) in by_window.items()
                    for model in model_names
                }
                snapshot.update({("mature", str(window)): mature for window in windows})

            group = clicks.group[batch]
            if t < test:
                for threshold, window in policy.items():
                    candidates[threshold][batch] = by_window[window][0]["decomposition"][group]
                    if t + h < test:
                        candidate_wait[threshold].append(window)
            else:
                mature_ages, mature_counts, mature_events = history.cohort(h, h + lookback - 1)
                total = mature_counts.sum() or 1
                details = {
                    "train_n": int(mature_counts.sum()),
                    "observed_positives": int(mature_events.sum()),
                    "mean_training_age_days": float(
                        (mature_counts * mature_ages[:, None]).sum() / total),
                    "mean_observed_duration_days": float(
                        h - (mature_events * (h - np.arange(1, h + 1))).sum() / total),
                }
                fits_today = {("mature", str(h)): (mature, h, details)}
                for window, (fits, fitted) in by_window.items():
                    for model in model_names:
                        fits_today[model, str(window)] = (fits[model], window, fitted)

                window = policy[selected]
                fits_today[adaptive_key] = (
                    by_window[window][0]["decomposition"], window, by_window[window][1])
                pooled_window = pooled_policy[selected]
                fits_today[pooled_key] = (
                    by_window[pooled_window][0]["decomposition"], pooled_window,
                    by_window[pooled_window][1])

                for key, (prediction, current, fitted) in fits_today.items():
                    predictions[key][batch] = prediction[group]
                    if key == adaptive_key:
                        covered = fractions[windows.index(current)]
                    elif key == pooled_key:
                        covered = pooled_fractions[windows.index(current)]
                    else:
                        covered = fractions[windows.index(current)] if current in windows else 1.0
                    daily.append({
                        "day": t,
                        "as_of": history.day,
                        "model": key[0],
                        "policy": key[1],
                        "w_days": current,
                        "clicks": len(group),
                        "historical_coverage": float(covered),
                        "selected_threshold": (
                            selected if key in (adaptive_key, pooled_key) else None),
                        **fitted,
                    })

        history.ingest(t, clicks.group[batch], sales)
        arrived[sale_indices] = True

    # Read outcome labels for final scoring only after the replay is finished.
    full = clicks.converted(h)
    assert np.array_equal(arrived[evaluations], full[evaluations])
    offsets = np.r_[
        np.searchsorted(clicks.day, np.arange(clicks.last_day + 1)),
        len(clicks.day),
    ]
    for row in daily:
        batch = slice(offsets[row["day"]], offsets[row["day"] + 1])
        scored = evaluations[batch]
        row["scored_n"] = int(scored.sum())
        if row["scored_n"]:
            prediction = predictions[row["model"], row["policy"]][batch][scored]
            row.update(metrics(full[batch][scored], prediction))

    interval = BlockBootstrap(clicks.day[evaluations], config)
    results, forecast_bias = [], []
    y, group = full[evaluations], clicks.group[evaluations]
    truth = None if clicks.probability is None else clicks.probability[evaluations]

    for key, per_click in predictions.items():
        trace = [row for row in daily
                 if (row["model"], row["policy"]) == key and row["scored_n"]]
        prediction = per_click[evaluations]
        results.append({
            "model": key[0],
            "policy": key[1],
            "n": len(y),
            **metrics(y, prediction),
            **({"truth_cvr": float(truth.mean()),
                "bias_vs_truth": float((prediction - truth).mean())}
               if truth is not None else {}),
            "mean_w_days": float(np.mean([row["w_days"] for row in trace])),
            "mean_training_age_days": float(np.mean([
                row["mean_training_age_days"] for row in trace])),
            "mean_observed_duration_days": float(np.mean([
                row["mean_observed_duration_days"] for row in trace])),
        })

    for (model, window), per_group in snapshot.items():
        prediction = per_group[group]
        forecast_bias.append({
            "model": model,
            "w_days": int(window),
            "n": len(y),
            "cvr": float(y.mean()),
            **({"truth_cvr": float(truth.mean())} if truth is not None else {}),
            "mean_prediction": float(prediction.mean()),
            **interval.summary(prediction - y, "label"),
            **(interval.summary(prediction - truth, "truth") if truth is not None else {}),
        })
    return results, forecast_bias, daily, tuning, selected, evaluations
