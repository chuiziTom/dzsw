"""Drift study: eight data-generating regimes, frozen long window vs adaptive."""

import argparse
import json
from pathlib import Path

import numpy as np

from delayed_feedback.data import DRIFT_SCENARIOS, SCENARIO_ORDER, simulate, scenario_details
from delayed_feedback.plots import drift_figure, drift_recovery_figure
from delayed_feedback.replay import replay

from .common import ROOT, load_config, scenario_config, write_csv

MODELS = ("naive", "mature", "survival", "decomposition", "esdfm_weighted", "chapelle_exp", "ulc_group", "ddfm_group")


def rolling_bias(daily, model="decomposition", policy="adaptive", size=7):
    rows = sorted((r for r in daily if r["model"] == model and r["policy"] == policy
                   and r["scored_n"]), key=lambda r: r["day"])
    if len(rows) < size:
        return []
    residual = np.array([r["bias"] for r in rows], dtype=float)
    smoothed = np.convolve(residual, np.ones(size) / size, mode="valid")
    return list(zip([r["day"] for r in rows[size - 1:]], smoothed))


def recovery_days(daily, start, tolerance=.01, size=7, hold=5, floor=.005):
    """Peak post-drift bias and the days needed to fall back to half of it.

    The drift onset is inside the test window, so the rolling absolute bias
    rises after ``start`` and then decays as matured post-drift clicks arrive.
    ``half_life`` is measured from the peak; ``None`` means it never halved.
    """
    curve = rolling_bias(daily, size=size)
    if not curve or start is None:
        return None, None, None
    after = [(day, value) for day, value in curve if day >= start]
    if len(after) < 3:
        return None, None, None
    peak_index = int(np.argmax([abs(value) for _, value in after]))
    peak_day, peak_value = after[peak_index]
    target = max(abs(peak_value) / 2, floor)
    for day, value in after[peak_index:]:
        if abs(value) <= target and abs(value) <= abs(peak_value):
            return int(day - peak_day), abs(peak_value), tolerance
    return None, abs(peak_value), tolerance


def run(config, output, scenarios=SCENARIO_ORDER):
    h = config["horizon_days"]
    rows, freeze, traces = [], [], []
    for scenario in scenarios:
        local = scenario_config(config, scenario)
        clicks = simulate(local, scenario)
        results, bias, daily, tuning, selected, scored = replay(clicks, local)
        start = local["drift_periods"][0][0] if local["drift_periods"] else None
        recovered, peak_bias, _ = recovery_days(daily, start)
        fixed = {row["policy"]: row for row in results
                 if row["model"] == "decomposition"
                 and row["policy"] not in ("adaptive", "adaptive_pooled")}
        best_policy = min(fixed, key=lambda key: fixed[key]["log_loss"]) if fixed else None
        detail = scenario_details(scenario)
        for row in results:
            if row["model"] not in MODELS:
                continue
            if row["policy"] not in (str(h), "adaptive", "adaptive_pooled"):
                continue
            rows.append({
                **detail,
                "model": row["model"], "policy": row["policy"],
                "n": row["n"], "log_loss": row["log_loss"],
                "pr_auc_ap": row["pr_auc_ap"], "ece_10": row["ece_10"],
                "bias": row["bias"], "abs_bias": abs(row["bias"]),
                "cvr": row["cvr"], "mean_prediction": row["mean_prediction"],
                "mean_w_days": row["mean_w_days"],
                "mean_observed_duration_days": row["mean_observed_duration_days"],
                "truth_bias": row.get("bias_vs_truth"),
                "abs_truth_bias": abs(row["bias_vs_truth"]) if row.get("bias_vs_truth") is not None else None,
                "selected_threshold": selected,
                "drift_start": start,
                "recovery_days": recovered,
                "peak_abs_bias": peak_bias,
                "best_fixed_policy": best_policy,
                "delta_vs_best_fixed": (
                    row["log_loss"] - fixed[best_policy]["log_loss"]
                    if row["policy"] == "adaptive" and best_policy else None),
            })
        for row in daily:
            traces.append({"scenario": scenario, "model": row["model"],
                           "policy": row["policy"], "day": row["day"],
                           "bias": row.get("bias"), "scored_n": row.get("scored_n")})
        for row in bias:
            if row["model"] not in MODELS or row["w_days"] != h:
                continue
            freeze.append({**detail, "model": row["model"], "w_days": h,
                           "label_bias": row["label_bias"], "label_lo": row["label_lo"],
                           "label_hi": row["label_hi"],
                           "truth_bias": row.get("truth_bias"), "selected_threshold": selected})
        print(f"{scenario}: threshold={selected:g} peak={peak_bias} "
              f"half_recovery={recovered} drift={detail['drift_components']}", flush=True)

    write_csv(output / "drift_metrics.csv", rows)
    write_csv(output / "drift_frozen.csv", freeze)
    drift_figure([r for r in rows if r["policy"] == str(h)], output / "drift.png", h)
    drift_recovery_figure(
        [r for r in traces if r["scored_n"]], output / "drift_recovery.png",
        {name: scenario_config(config, name)["drift_periods"] for name in scenarios})
    summary = []
    for scenario in scenarios:
        subset = [r for r in rows if r["scenario"] == scenario]
        if not subset:
            continue
        detail = subset[0]
        adaptive = next((r for r in subset if r["model"] == "decomposition"
                         and r["policy"] == "adaptive"), None)
        naive = next((r for r in subset if r["model"] == "naive"
                      and r["policy"] == str(h)), None)
        summary.append({
            "scenario": scenario, "drift_pattern": detail["drift_pattern"],
            "drift_components": detail["drift_components"],
            "adaptive_log_loss": adaptive["log_loss"] if adaptive else None,
            "adaptive_abs_bias": adaptive["abs_bias"] if adaptive else None,
            "naive_abs_bias": naive["abs_bias"] if naive else None,
            "recovery_days": detail["recovery_days"],
            "peak_abs_bias": detail["peak_abs_bias"],
            "mean_w_days": adaptive["mean_w_days"] if adaptive else None,
            "delta_vs_best_fixed": adaptive["delta_vs_best_fixed"] if adaptive else None,
        })
    write_csv(output / "drift_summary.csv", summary)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "results-review")
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--scenarios", nargs="*", default=list(SCENARIO_ORDER))
    args = parser.parse_args()
    summary = run(json.loads(args.config.read_text(encoding="utf-8")), args.output,
                  args.scenarios)
    for row in summary:
        print(f"{row['scenario']:<11} adaptive LL={row['adaptive_log_loss']:.5f} "
              f"|bias|={100 * row['adaptive_abs_bias']:+.2f}pp "
              f"peak={100 * (row['peak_abs_bias'] or 0):.2f}pp "
              f"half_recovery={row['recovery_days']}")


if __name__ == "__main__":
    main()
