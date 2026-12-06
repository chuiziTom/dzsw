"""Ablation study: each row removes exactly one component of the full model.

A1-A3 are model-level comparisons at the same fixed window, so the test
samples and the observation window are held constant.  A4-A6 are policy-level
comparisons inside the same replay.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from delayed_feedback.data import History, simulate
from delayed_feedback.models import coverage, coverage_pooled
from delayed_feedback.plots import ablation_figure
from delayed_feedback.replay import replay

from .common import ROOT, drift_start, load_config, scenario_config, write_csv

SCENARIOS = ("stable", "abrupt", "mix_only")
SHORT = 3


def index(rows, model, policy):
    for row in rows:
        if row["model"] == model and row["policy"] == str(policy):
            return row
    return None


def compare(rows, reference, arm):
    if reference is None or arm is None:
        return None
    return {
        "reference_log_loss": reference["log_loss"],
        "arm_log_loss": arm["log_loss"],
        "delta_log_loss": arm["log_loss"] - reference["log_loss"],
        "reference_bias": reference["bias"],
        "arm_bias": arm["bias"],
        "delta_bias_abs": abs(arm["bias"]) - abs(reference["bias"]),
        "reference_ece": reference["ece_10"],
        "arm_ece": arm["ece_10"],
        "reference_w": reference["mean_w_days"],
        "arm_w": arm["mean_w_days"],
    }


def coverage_gap(config, output, scenario="abrupt", days=45):
    """Measure how far mix-weighted and pooled coverage actually differ.

    A4 removes the traffic-mix weighting, and its effect is close to zero.  The
    explanation offered in the report is that the two coverage estimates differ
    by only a couple of percentage points under this policy's threshold grid.
    Rather than asserting that, the gap is measured here: coverage is a pure
    function of the ingested history, so the whole sweep needs no model fitting.
    """
    horizon = config["horizon_days"]
    lookback = config["lookback_days"]
    local = scenario_config(config, scenario)
    clicks = simulate(local, scenario)
    windows = np.arange(1, horizon + 1)
    start = drift_start(local) or config["test_start"]
    stop = min(start + days, config["calendar_days"])

    history = History(clicks.last_day + 1, horizon)
    rows = []
    for tick, (batch, sales, _) in enumerate(clicks.events(horizon)):
        if tick >= stop:
            break
        history.ingest(tick, clicks.group[batch], sales)
        day = tick + 1  # the history holds feedback through day - 1
        if day < start:
            continue
        mix = coverage(history, lookback, windows)
        pooled = coverage_pooled(history, lookback, windows)
        for window, left, right in zip(windows, mix, pooled):
            rows.append({"scenario": scenario, "day": day, "w_days": int(window),
                         "mix_coverage": float(left), "pooled_coverage": float(right),
                         "gap_pp": 100.0 * float(left - right)})
    write_csv(output / "coverage_gap.csv", rows)
    peak = max(rows, key=lambda row: abs(row["gap_pp"]))
    print(f"coverage gap: max |mix - pooled| = {abs(peak['gap_pp']):.2f}pp "
          f"at W={peak['w_days']}, day {peak['day']}", flush=True)
    return rows


def run(config, output):
    h = config["horizon_days"]
    rows = []
    for scenario in SCENARIOS:
        local = scenario_config(config, scenario)
        clicks = simulate(local, scenario)
        full, _, _, _, selected_full, _ = replay(clicks, local,
                                                 variants=("local", "pooled_delay",
                                                           "windowed"))
        without_penalty, _, _, _, selected_free, _ = replay(
            clicks, local, wait_penalty=0.0)

        specs = [
            ("A1", "delay-distribution correction", "naive",
             lambda w: index(full, "naive", w), "same fixed window, censoring ignored"),
            ("A2", "historical matured cohorts", "decomposition_windowed",
             lambda w: index(full, "decomposition_windowed", w),
             "delay CDF from visible window events only (no matured data)"),
            ("A2b", "disjoint mature cohort", "decomposition_local",
             lambda w: index(full, "decomposition_local", w),
             "delay CDF from the matured part of the recent window"),
            ("A3", "group delay distribution", "decomposition_pooled_delay",
             lambda w: index(full, "decomposition_pooled_delay", w),
             "one pooled delay CDF for every group"),
        ]
        for name, component, model, pick, note in specs:
            for window in (SHORT, h):
                base = index(full, "decomposition", window)
                arm = pick(window)
                result = compare(full, base, arm)
                if result is None:
                    continue
                rows.append({
                    "ablation": name, "component_removed": component, "scenario": scenario,
                    "arm_model": model, "reference_model": "decomposition",
                    "w_days": window, "level": "model", "note": note, **result,
                })

        adaptive = index(full, "decomposition", "adaptive")
        pooled = index(full, "decomposition", "adaptive_pooled")
        result = compare(full, adaptive, pooled)
        rows.append({
            "ablation": "A4", "component_removed": "current traffic-mix weighting",
            "scenario": scenario, "arm_model": "decomposition",
            "reference_model": "decomposition", "w_days": adaptive["mean_w_days"],
            "level": "policy", "note": "pooled coverage instead of mix-weighted",
            **result,
        })

        longest = index(full, "decomposition", h)
        result = compare(full, adaptive, longest)
        rows.append({
            "ablation": "A5", "component_removed": "adaptive window",
            "scenario": scenario, "arm_model": "decomposition",
            "reference_model": "decomposition", "w_days": h,
            "level": "policy", "note": "always wait the full horizon",
            **result,
        })

        free = index(without_penalty, "decomposition", "adaptive")
        result = compare(full, adaptive, free)
        rows.append({
            "ablation": "A6", "component_removed": "wait-cost penalty",
            "scenario": scenario, "arm_model": "decomposition",
            "reference_model": "decomposition", "w_days": free["mean_w_days"],
            "level": "policy",
            "note": f"threshold chosen with c=0 (selected {selected_free:g} vs {selected_full:g})",
            **result,
            "reference_threshold": selected_full, "arm_threshold": selected_free,
        })
        print(f"{scenario}: ablation rows={len(rows)}", flush=True)

    write_csv(output / "ablation.csv", rows)
    summary = []
    order = list(dict.fromkeys(r["ablation"] for r in rows))
    for name in order:
        subset = [r for r in rows if r["ablation"] == name]
        summary.append({
            "ablation": name,
            "component_removed": subset[0]["component_removed"],
            "delta_log_loss": float(np.mean([r["delta_log_loss"] for r in subset])),
            "delta_bias_abs": float(np.mean([r["delta_bias_abs"] for r in subset])),
            "delta_w": float(np.mean([r["arm_w"] - r["reference_w"] for r in subset])),
            "n_runs": len(subset),
        })
    write_csv(output / "ablation_summary.csv", summary)
    ablation_figure(summary, output / "ablation.png")
    coverage_gap(config, output)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "results-review")
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    args = parser.parse_args()
    summary = run(json.loads(args.config.read_text(encoding="utf-8")), args.output)
    for row in summary:
        print(f"{row['ablation']}: dLL={row['delta_log_loss']:+.5f} "
              f"d|bias|={100 * row['delta_bias_abs']:+.3f}pp "
              f"dW={row['delta_w']:+.2f}")


if __name__ == "__main__":
    main()
