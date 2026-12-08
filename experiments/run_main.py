"""Headline experiment: frozen window-bias curves and the streaming replay.

Writes ``window_bias.csv``, ``replay_metrics.csv``, ``replay_daily.csv``,
``tuning.csv``, ``dataset.csv``, ``identifiability.csv`` and the two figures
into the selected output directory.
"""

import argparse
import json
import platform
from pathlib import Path

import numpy as np

from delayed_feedback import checks
from delayed_feedback.data import GROUPS, simulate
from delayed_feedback.models import DelayedModels, hazards, joint_exp_fit, view
from delayed_feedback.plots import bias_figure, replay_figure
from delayed_feedback.replay import replay

from .common import ROOT, history_until, load_config, scenario_config, write_csv

REFERENCE = ("stable", "abrupt")
VARIANTS = ("local", "pooled_delay", "windowed", "joint_exp")


def run(config, output, scenarios=REFERENCE, variants=VARIANTS, penalty=None,
        prefix=""):
    sections = {key: [] for key in ("replay_metrics", "window_bias", "replay_daily",
                                    "tuning", "dataset")}
    h = config["horizon_days"]
    vocab = {**checks.verify_boundaries(), **checks.verify_models()}
    for scenario in scenarios:
        local = scenario_config(config, scenario)
        clicks = simulate(local, scenario)
        results, bias, daily, tuning, selected, scored = replay(
            clicks, local, variants=variants, wait_penalty=penalty)
        checks.verify_results(clicks, local, results, bias, daily, tuning, selected, scored)
        checks.verify_policy(daily, local)
        y = clicks.converted(h)
        mature = clicks.day + h <= clicks.last_day
        adaptive = [row for row in daily if row["policy"] == "adaptive" and row["scored_n"]]
        stats = {
            "total_clicks": len(y), "mature_clicks": int(mature.sum()),
            "mature_positives": int(y[mature].sum()),
            "mature_cvr": float(y[mature].mean()), "latent_total_cvr": float(y.mean()),
            "test_clicks": int(scored.sum()), "test_positives": int(y[scored].sum()),
            "test_cvr": float(y[scored].mean()),
            "test_true_cvr": float(clicks.probability[scored].mean()),
            "test_tail_excluded": int(((clicks.day >= config["test_start"]) & ~scored).sum()),
            "threshold": selected, "first_test_day": int(clicks.day[scored][0]),
            "last_test_day": int(clicks.day[scored][-1]),
            "adaptation_days": " ".join(map(str, sorted({row["w_days"] for row in adaptive}))),
        }
        for label, rows in zip(sections, (results, bias, daily, tuning, [stats])):
            sections[label].extend({"source": "synthetic-v1", "scenario": scenario, **row}
                                   for row in rows)
        vocab[f"{scenario}_common_samples_and_metric_cross_checks"] = True
        print(f"{scenario}: test n={scored.sum()}, CVR={stats['test_cvr']:.4%}, "
              f"threshold={selected:g}", flush=True)

    output.mkdir(parents=True, exist_ok=True)
    for name, rows in sections.items():
        write_csv(output / f"{prefix}{name}.csv", rows)
    bias_figure(sections["window_bias"], output / f"{prefix}window_bias.png", h)
    replay_figure(sections["replay_daily"], output / f"{prefix}replay.png",
                  scenario_config(config, scenarios[-1]))
    return sections, vocab


def identifiability(config, output):
    """Does a short window identify (p, lambda) jointly? Quantify it."""
    h = config["horizon_days"]
    clicks = simulate(scenario_config(config, "stable"), "stable")
    history = history_until(clicks, config["test_start"], h)
    rows = []
    for window in config["windows_days"]:
        models = DelayedModels(history, config["lookback_days"])
        fits, _ = models.fit(window, variants=("joint_exp",))
        caps, counts, sales = view(models.recent, window)
        events_by_delay, _ = hazards(caps, counts, sales)
        censored_by_age = np.zeros((GROUPS, h))
        censored = counts - sales.sum(axis=-1)
        for index, age in enumerate(caps):
            censored_by_age[:, age - 1] += censored[index]
        _, _, profile = joint_exp_fit(events_by_delay, censored_by_age)
        observed = float(np.mean(fits["naive"]))
        borrowed = float(np.mean(fits["chapelle_exp"]))
        joint = float(np.mean(fits["chapelle_joint"]))
        rows.append({
            "scenario": "stable", "w_days": window, "train_clicks": int(counts.sum()),
            "naive_mean": observed, "borrowed_rate_mean": borrowed,
            "joint_mean": joint,
            "joint_over_borrowed": joint / max(borrowed, 1e-9),
            "profile_range": float(np.mean(profile.max(axis=1) - profile.min(axis=1))),
            "observations": int(counts.sum()),
        })
        print(f"W={window}: naive={observed:.4f} borrowed={borrowed:.4f} "
              f"joint={joint:.4f} range={rows[-1]['profile_range']:.1f}", flush=True)
    write_csv(output / "identifiability.csv", rows)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "results-review")
    parser.add_argument("--config", type=Path, default=ROOT / "config.json")
    parser.add_argument("--penalty", type=float)
    parser.add_argument("--prefix", default="")
    parser.add_argument("--scenarios", nargs="*", default=list(REFERENCE))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    sections, vocab = run(config, args.output, tuple(args.scenarios), VARIANTS, args.penalty)
    identifiability(config, args.output)
    manifest = {"config": config, "source": "synthetic-v1",
                "python": platform.python_version(), "numpy": np.__version__,
                "checks": vocab, "reference_scenarios": list(args.scenarios)}
    (args.output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n",
                                          encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
