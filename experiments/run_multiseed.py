"""Multi-seed replication: mean, standard deviation and 95% interval per metric.

Each seed regenerates the whole click stream (scenario weights are shared
across scenarios inside a seed, so paired contrasts stay comparable).
"""

import argparse
import json
from pathlib import Path

import numpy as np

from delayed_feedback.data import SCENARIO_ORDER, simulate
from delayed_feedback.metrics import exponential_decay, summarize
from delayed_feedback.plots import convergence_figure, multiseed_figure
from delayed_feedback.replay import replay

from .common import ROOT, load_config, scenario_config, write_csv

MODELS = ("naive", "mature", "survival", "decomposition", "esdfm_weighted", "chapelle_exp", "ulc_group", "ddfm_group")
RESULT_METRICS = ("log_loss", "bias", "abs_bias", "ece_10", "pr_auc_ap",
                  "mean_prediction", "mean_w_days", "bias_vs_truth")
BIAS_METRICS = ("label_bias", "label_abs", "truth_bias", "truth_abs")


def collect(config, scenarios, seeds, progress=True):
    results, biases = [], []
    for seed in seeds:
        for scenario in scenarios:
            local = scenario_config(config, scenario, seed=seed)
            clicks = simulate(local, scenario)
            rows, bias, _, _, _, _ = replay(clicks, local)
            for row in rows:
                policy = row["policy"]
                results.append({
                    "scenario": scenario, "seed": seed, "model": row["model"],
                    "policy": policy,
                    "w_days": float(policy) if policy.replace(".", "").isdigit() else None,
                    "log_loss": row["log_loss"], "bias": row["bias"],
                    "abs_bias": abs(row["bias"]), "ece_10": row["ece_10"],
                    "pr_auc_ap": row["pr_auc_ap"],
                    "mean_prediction": row["mean_prediction"],
                    "mean_w_days": row["mean_w_days"],
                    "bias_vs_truth": row.get("bias_vs_truth"),
                })
            for row in bias:
                biases.append({"scenario": scenario, "seed": seed, "model": row["model"],
                               "policy": row["w_days"], "w_days": row["w_days"],
                               **{key: row[key] for key in BIAS_METRICS}})
        if progress:
            print(f"seed {seed} done", flush=True)
    return results, biases


def aggregate(rows, keys, metrics):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in keys), []).append(row)
    out = []
    for identity, block in groups.items():
        summary = {key: value for key, value in zip(keys, identity)}
        summary["n_seeds"] = len({row["seed"] for row in block})
        for metric in metrics:
            values = [row[metric] for row in block if row.get(metric) is not None]
            stats = summarize(values)
            summary[f"{metric}_mean"] = stats["mean"]
            summary[f"{metric}_std"] = stats["std"]
            summary[f"{metric}_lo"] = stats["lo"]
            summary[f"{metric}_hi"] = stats["hi"]
        out.append(summary)
    return sorted(out, key=lambda row: tuple(str(row[key]) for key in keys))


def convergence(seed_rows, stable="stable"):
    """Per-seed fits of log|bias| ~ W (against the known CVR), plus the mean fit."""
    out = []
    models = [m for m in MODELS if any(r["model"] == m for r in seed_rows)]
    for model in models:
        series = [r for r in seed_rows if r["scenario"] == stable and r["model"] == model]
        if not series:
            continue
        windows = sorted({r["w_days"] for r in series if r["w_days"] <= 10})
        if len(windows) < 3:
            continue
        slopes, r2s = [], []
        for seed in sorted({r["seed"] for r in series}):
            index = {(r["seed"], r["w_days"]): r for r in series}
            block = [index[(seed, w)] for w in windows]
            fit = exponential_decay(windows, [r["truth_abs"] for r in block])
            if fit:
                slopes.append(fit["slope"])
                r2s.append(fit["r2"])
        mean_truth = [float(np.mean([r["truth_abs"] for r in series if r["w_days"] == w]))
                      for w in windows]
        mean_label = [float(np.mean([r["label_abs"] for r in series if r["w_days"] == w]))
                      for w in windows]
        pooled = exponential_decay(windows, mean_truth)
        pooled_label = exponential_decay(windows, mean_label)
        stats = summarize(slopes) if slopes else {"mean": None, "std": None,
                                                  "lo": None, "hi": None}
        out.append({
            "scenario": stable, "model": model, "w_points": " ".join(map(str, windows)),
            "n_seeds": len({r["seed"] for r in series}),
            "n_admissible_fits": len(slopes),
            "slope_mean": stats["mean"], "slope_std": stats["std"],
            "slope_lo": stats["lo"], "slope_hi": stats["hi"],
            "r2_mean": float(np.mean(r2s)) if r2s else None,
            "pooled_slope": pooled["slope"] if pooled else None,
            "pooled_intercept": pooled["intercept"] if pooled else None,
            "pooled_r2": pooled["r2"] if pooled else None,
            "daily_multiplier": pooled["daily_multiplier"] if pooled else None,
            "label_slope": pooled_label["slope"] if pooled_label else None,
            "label_r2": pooled_label["r2"] if pooled_label else None,
            "truth_bias_by_window": " ".join(f"{100 * value:.3f}" for value in mean_truth),
            "label_bias_by_window": " ".join(f"{100 * value:.3f}" for value in mean_label),
        })
    return out


def run(config, output, scenarios=SCENARIO_ORDER, n_seeds=20):
    output.mkdir(parents=True, exist_ok=True)
    seeds = [config["seed"] + i for i in range(n_seeds)]
    results, biases = collect(config, scenarios, seeds)
    wide = aggregate(results, ("scenario", "model", "policy"), RESULT_METRICS)
    wide_bias = aggregate(biases, ("scenario", "model", "w_days"), BIAS_METRICS)
    write_csv(output / "multi_seed.csv", wide)
    write_csv(output / "multi_seed_window.csv", wide_bias)
    curve = convergence(biases)
    write_csv(output / "convergence.csv", curve)
    multiseed_figure(wide_bias, output / "multiseed.png", config["horizon_days"])
    convergence_figure([{"model": row["model"], "w_days": w,
                         "abs_bias_mean": float(value) / 100,
                         "slope": row["pooled_slope"], "intercept": row["pooled_intercept"]}
                        for row in curve
                        for w, value in zip([int(v) for v in row["w_points"].split()],
                                            [float(v) for v in row["truth_bias_by_window"].split()])],
                       output / "convergence.png")
    return wide, curve


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "results-review")
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--scenarios", nargs="*", default=list(SCENARIO_ORDER))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    wide, curve = run(config, args.output, args.scenarios, args.seeds)
    print(f"{len(wide)} summary rows, {len(curve)} convergence rows")
    for row in curve:
        if row["pooled_slope"] is not None:
            print(f"{row['model']:<15} slope={row['pooled_slope']:+.4f} "
                  f"R2={row['pooled_r2']:.3f} x{row['daily_multiplier']:.3f}/day")


if __name__ == "__main__":
    main()
