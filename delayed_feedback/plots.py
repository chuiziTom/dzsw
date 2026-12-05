import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MODELS = {
    "naive": ("Naive", "#ab4400", "o"),
    "mature": ("Mature", "#4e5969", "x"),
    "survival": ("Survival", "#176291", "s"),
    "decomposition": ("CVR + delay", "#007a63", "D"),
    "chapelle_exp": ("Chapelle exp.", "#7a5195", "^"),
}


def bias_figure(rows, output, h, source="Synthetic clicks"):
    scenarios = list(dict.fromkeys(row["scenario"] for row in rows))
    targets = [("label", "mature labels")]
    if "truth_bias" in rows[0]:
        targets.append(("truth", "known CVR"))
    fig, axes = plt.subplots(len(scenarios), len(targets), squeeze=False,
                             figsize=(11, 7.5 if len(scenarios) > 1 else 4.5),
                             layout="constrained", sharex=True, sharey=True)
    for i, scenario in enumerate(scenarios):
        for j, (target, name) in enumerate(targets):
            ax = axes[i, j]
            ax.axhline(0, linewidth=1, color="#b5bac2", zorder=0)
            for model, (label, color, marker) in MODELS.items():
                series = sorted((r for r in rows if r["scenario"] == scenario and r["model"] == model),
                                key=lambda row: row["w_days"])
                x = [r["w_days"] for r in series]
                y, lo, hi = ([100 * r[f"{target}_{key}"] for r in series] for key in ("bias", "lo", "hi"))
                ax.fill_between(x, lo, hi, color=color, alpha=.10, linewidth=0)
                ax.plot(x, y, label=label, color=color, marker=marker, markersize=4.5)
            ax.set_title(f"{scenario.title()} / {name}")
            ax.grid(axis="y", alpha=.2)
            ax.set_xticks(x)
            if j == 0:
                ax.set_ylabel("Signed CVR bias (pp)")
            if i == len(scenarios) - 1:
                ax.set_xlabel("Observation window W (days)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    fig.suptitle(f"{source} | H = {h} days | frozen pre-test models and 95% block intervals")
    fig.savefig(output, dpi=170)
    plt.close(fig)


def replay_figure(rows, output, config, source="Synthetic stream replay"):
    scenarios = list(dict.fromkeys(row["scenario"] for row in rows))
    fig, axes = plt.subplots(2, len(scenarios), squeeze=False, figsize=(11, 6),
                             sharex="col", layout="constrained")
    h = config["horizon_days"]
    comparison = [("adaptive", "#007a63"), ("adaptive_pooled", "#8a6d3b")]
    if 5 in config["windows_days"] and h != 5:
        comparison.append(("5", "#596476"))
    comparison.append((str(h), "#ab4400"))
    for j, scenario in enumerate(scenarios):
        trace = [r for r in rows if r["scenario"] == scenario and r["model"] == "decomposition"
                 and r["policy"] == "adaptive"]
        ax, bias_ax = axes[:, j]
        day = [r["day"] for r in trace]
        ax.step(day, [r["w_days"] for r in trace], where="post", color="#007a63", label="Selected W")
        ax.plot(day, [r["mean_observed_duration_days"] for r in trace], color="#176291",
                label="Observed duration")
        if scenario == "drift":
            for start, end in config["drift_periods"]:
                if start <= day[-1] and end > day[0]:
                    for panel in (ax, bias_ax):
                        panel.axvspan(max(day[0], start), min(end, day[-1] + 1),
                                      color="#debd74", alpha=.23, zorder=0)
        tail = [r["day"] for r in trace if not r["scored_n"]]
        if tail:
            for panel in (ax, bias_ax):
                panel.axvspan(tail[0], day[-1] + 1, color="#9dabbc", alpha=.18, zorder=0)
        ax.set_title(scenario.title())
        ax.set_ylim(0, h + 1)
        for policy, color in comparison:
            scored = [r for r in rows if r["scenario"] == scenario and r["model"] == "decomposition"
                      and r["policy"] == policy and r["scored_n"]]
            if not scored:
                continue
            residual = 100 * np.array([r["bias"] for r in scored])
            k = min(len(residual), config.get("replay_smoothing_days", 5))
            smoothed = np.convolve(residual, np.ones(k) / k, mode="valid")
            label = ("Adaptive (mix-weighted)" if policy == "adaptive"
                     else "Adaptive (pooled)" if policy == "adaptive_pooled"
                     else f"Fixed W={policy}")
            bias_ax.plot([r["day"] for r in scored[k-1:]], smoothed, color=color,
                         label=label)
        bias_ax.axhline(0, color="#b5bac2", linewidth=1, zorder=0)
        bias_ax.set_xlabel("Click day")
        if j == 0:
            ax.set_ylabel("Days")
            smoothing = config.get("replay_smoothing_days", 5)
            bias_ax.set_ylabel("Daily bias (pp)" if smoothing == 1 else f"{smoothing}-day mean bias (pp)")
            ax.legend(frameon=False, loc="upper left")
            bias_ax.legend(frameon=False, loc="lower right")
    fig.suptitle(f"{source} | CVR + delay model")
    fig.savefig(output, dpi=170)
    plt.close(fig)
