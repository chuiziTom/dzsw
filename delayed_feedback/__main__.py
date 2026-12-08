import argparse
import json
from pathlib import Path
import platform

import numpy as np

from .checks import verify_boundaries, verify_models, verify_policy, verify_results
from .data import drift_periods, simulate, DRIFT_SCENARIOS
from .metrics import exponential_decay
from .plots import bias_figure, replay_figure
from .replay import replay
from .report import write_csv, write_report


def validate(config):
    h = config["horizon_days"]
    windows = config["windows_days"]
    lookback = config["lookback_days"]
    val, test, end = (config[key] for key in ("validation_start", "test_start", "calendar_days"))
    thresholds = config["coverage_thresholds"]
    if not windows or windows != sorted(set(windows)) or not (1 <= windows[0] <= windows[-1] == h):
        raise ValueError("Provide increasing observation windows ending at H.")
    if not (lookback >= h and val >= 2 * lookback + 1 and val + h < test and test + h < end):
        raise ValueError("Allow enough historical, validation, and test days for H and lookback.")
    if not thresholds or not all(0 < t <= 1 for t in thresholds):
        raise ValueError("Coverage thresholds must lie in (0, 1].")
    if min(config["clicks_per_day"], config["bootstrap_draws"], config["bootstrap_block_days"]) <= 0:
        raise ValueError("Clicks per day, bootstrap draws, and block size must be positive.")
    if config["wait_penalty_per_day"] < 0:
        raise ValueError("The wait penalty must be nonnegative.")


def estimate_decay(bias):
    """Fit log|bias| = a - lambda*W on the stable naive curve, if admissible."""
    rows = sorted((r for r in bias if r["scenario"] == "stable" and r["model"] == "naive"
                   and r["w_days"] <= 10), key=lambda r: r["w_days"])
    if len(rows) < 4 or any(r["truth_hi"] >= 0 for r in rows):
        return None
    fit = exponential_decay([r["w_days"] for r in rows],
                            [r["truth_abs"] for r in rows])
    if fit is None:
        return None
    fit["w_days"] = [r["w_days"] for r in rows]
    return fit


def run(config, output):
    validate(config)
    checks = {**verify_boundaries(), **verify_models()}
    sections = {key: [] for key in ("replay_metrics", "window_bias", "replay_daily",
                                    "tuning", "dataset")}
    h = config["horizon_days"]
    for scenario in ("stable", "abrupt"):
        local = {**config, "drift_periods": drift_periods(DRIFT_SCENARIOS[scenario],
                                                          config["calendar_days"])}
        clicks = simulate(local, scenario)
        results, bias, daily, tuning, selected, scored = replay(clicks, local)
        verify_results(clicks, local, results, bias, daily, tuning, selected, scored)
        verify_policy(daily, local)
        y = clicks.converted(h)
        mature = clicks.day + h <= clicks.last_day
        adaptive_days = [r for r in daily if r["policy"] == "adaptive" and r["scored_n"]]
        stats = {
            "total_clicks": len(y), "mature_clicks": int(mature.sum()),
            "mature_positives": int(y[mature].sum()), "mature_cvr": float(y[mature].mean()),
            "latent_total_cvr": float(y.mean()), "test_clicks": int(scored.sum()),
            "test_positives": int(y[scored].sum()), "test_cvr": float(y[scored].mean()),
            "test_true_cvr": float(clicks.probability[scored].mean()),
            "test_tail_excluded": int(((clicks.day >= config["test_start"]) & ~scored).sum()),
            "threshold": selected,
            "first_test_day": int(clicks.day[scored][0]),
            "last_test_day": int(clicks.day[scored][-1]),
            "adaptation_days": sorted({r["w_days"] for r in adaptive_days}),
        }
        for label, rows in zip(sections, (results, bias, daily, tuning, [stats])):
            sections[label].extend({"source": "synthetic-v1", "scenario": scenario, **row}
                                   for row in rows)
        checks[f"{scenario}_common_samples_and_metric_cross_checks"] = True
        print(f"{scenario}: test n={scored.sum()}, CVR={stats['test_cvr']:.4%}, "
              f"threshold={selected:g}")

    output.mkdir(parents=True, exist_ok=True)
    for name, rows in sections.items():
        write_csv(output / f"{name}.csv", rows)
    decay = estimate_decay(sections["window_bias"])
    manifest = {"config": config, "source": "synthetic-v1",
                "python": platform.python_version(), "numpy": np.__version__,
                "decay": decay, "checks": checks}
    (output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    bias_figure(sections["window_bias"], output / "window_bias.png", h)
    replay_figure(sections["replay_daily"], output / "replay.png", config)
    write_report(output / "报告.md", sections, manifest)
    print(f"All checks passed. Results: {output.resolve()}")


def main():
    parser = argparse.ArgumentParser(description="Delayed conversion feedback experiments")
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--criteo", type=Path, metavar="PATH",
                        help="Criteo Attribution .tsv.gz archive")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.check_only:
        print(json.dumps({**verify_boundaries(), **verify_models()}, indent=2))
        return
    if args.criteo:
        from .criteo import run_criteo

        run_criteo(args.criteo, args.output or Path("results-criteo"))
        return
    run(json.loads(args.config.read_text(encoding="utf-8")), args.output or Path("results"))


if __name__ == "__main__":
    main()
