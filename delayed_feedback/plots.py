import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MODELS = {
    "naive": ("Naive", "#ab4400", "o"),
    "mature": ("Mature label", "#4e5969", "x"),
    "survival": ("Discrete survival", "#176291", "s"),
    "decomposition": ("CVR x delay", "#007a63", "D"),
    "chapelle_exp": ("Chapelle exp.", "#7a5195", "^"),
    "esdfm_weighted": ("ES-DFM weights", "#b5651d", "v"),
    "ulc_group": ("ULC counterfactual", "#3b78a0", "X"),
    "ddfm_group": ("DDFM dual", "#9a6b2f", "p"),
    "decomposition_local": ("No history", "#8a6d3b", "P"),
    "decomposition_pooled_delay": ("Pooled delay", "#5b8c5a", "<"),
    "decomposition_windowed": ("No matured data", "#8b5a2b", "h"),
    "chapelle_joint": ("Chapelle joint", "#c05b8c", ">"),
}

GRID = "#b5bac2"
YELLOW = "#debd74"
GREY = "#9dabbc"


def _windows(rows, model):
    return sorted({r["w_days"] for r in rows if r["model"] == model})


def bias_figure(rows, output, h, source="Synthetic clicks"):
    scenarios = list(dict.fromkeys(row["scenario"] for row in rows))
    models = [m for m in MODELS if any(r["model"] == m for r in rows)]
    targets = [("label", "mature labels")]
    if "truth_bias" in rows[0]:
        targets.append(("truth", "known CVR"))
    fig, axes = plt.subplots(len(scenarios), len(targets), squeeze=False,
                             figsize=(11.5, 4.2 * len(scenarios)),
                             layout="constrained", sharex=True, sharey=True)
    for i, scenario in enumerate(scenarios):
        for j, (target, name) in enumerate(targets):
            ax = axes[i, j]
            ax.axhline(0, linewidth=1, color=GRID, zorder=0)
            for model in models:
                label, color, marker = MODELS[model]
                series = sorted((r for r in rows if r["scenario"] == scenario
                                 and r["model"] == model), key=lambda row: row["w_days"])
                if not series:
                    continue
                x = [r["w_days"] for r in series]
                y = [100 * r[f"{target}_bias"] for r in series]
                lo = [100 * r[f"{target}_lo"] for r in series]
                hi = [100 * r[f"{target}_hi"] for r in series]
                ax.fill_between(x, lo, hi, color=color, alpha=.10, linewidth=0)
                ax.plot(x, y, label=label, color=color, marker=marker, markersize=4.5)
            ax.set_title(f"{scenario.title()} / {name}")
            ax.grid(axis="y", alpha=.2)
            ax.set_xticks(_windows(rows, models[0]) if models else [1])
            if j == 0:
                ax.set_ylabel("Signed CVR bias (pp)")
            if i == len(scenarios) - 1:
                ax.set_xlabel("Observation window W (days)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=5, frameon=False)
    fig.suptitle(f"{source} | H = {h} days | frozen pre-test models, 95% block intervals")
    fig.savefig(output, dpi=170)
    plt.close(fig)


def replay_figure(rows, output, config, source="Synthetic stream replay"):
    scenarios = list(dict.fromkeys(row["scenario"] for row in rows))
    fig, axes = plt.subplots(2, len(scenarios), squeeze=False, figsize=(11.5, 6.2),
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
        ax.step(day, [r["w_days"] for r in trace], where="post", color="#007a63",
                label="Selected W")
        ax.plot(day, [r["mean_observed_duration_days"] for r in trace], color="#176291",
                label="Observed duration")
        for start, end in config.get("drift_periods", []):
            if start <= day[-1] and end > day[0]:
                for panel in (ax, bias_ax):
                    panel.axvspan(max(day[0], start), min(end, day[-1] + 1),
                                  color=YELLOW, alpha=.23, zorder=0)
        tail = [r["day"] for r in trace if not r["scored_n"]]
        if tail:
            for panel in (ax, bias_ax):
                panel.axvspan(tail[0], day[-1] + 1, color=GREY, alpha=.18, zorder=0)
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
            bias_ax.plot([r["day"] for r in scored[k - 1:]], smoothed, color=color, label=label)
        bias_ax.axhline(0, color=GRID, linewidth=1, zorder=0)
        bias_ax.set_xlabel("Click day")
        if j == 0:
            ax.set_ylabel("Days")
            smoothing = config.get("replay_smoothing_days", 5)
            bias_ax.set_ylabel("Daily bias (pp)" if smoothing == 1
                               else f"{smoothing}-day mean bias (pp)")
            ax.legend(frameon=False, loc="upper left")
            bias_ax.legend(frameon=False, loc="lower right")
    fig.suptitle(f"{source} | CVR + delay model")
    fig.savefig(output, dpi=170)
    plt.close(fig)


def ablation_figure(rows, output):
    """Delta in log loss and absolute bias per ablation, relative to the full model."""
    labels = [r["ablation"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, .55 * len(rows) + 1.8),
                             layout="constrained")
    for ax, key, title in ((axes[0], "delta_log_loss", "Log loss change"),
                           (axes[1], "delta_bias_abs", "|bias| change (pp)")):
        values = [r[key] for r in rows]
        colors = ["#ab4400" if v > 0 else "#007a63" for v in values]
        ax.barh(labels, values, color=colors, alpha=.85)
        ax.axvline(0, color=GRID, linewidth=1)
        ax.set_title(f"{title} vs full model")
        ax.grid(axis="x", alpha=.2)
        ax.invert_yaxis()
    fig.suptitle("Ablation study (positive = worse than the full model)")
    fig.savefig(output, dpi=170)
    plt.close(fig)


def drift_figure(rows, output, h):
    """Log loss and signed bias per drift scenario for the evaluated models."""
    scenarios = list(dict.fromkeys(row["scenario"] for row in rows))
    models = [m for m in ("naive", "mature", "decomposition", "esdfm_weighted",
                          "chapelle_exp", "ulc_group", "ddfm_group")
              if any(r["model"] == m for r in rows)]
    x = np.arange(len(scenarios))
    width = .8 / max(len(models), 1)
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), layout="constrained", sharex=True)
    for index, model in enumerate(models):
        label, color, _ = MODELS.get(model, (model, "#4e5969", "o"))
        series = {r["scenario"]: r for r in rows if r["model"] == model}
        offset = (index - (len(models) - 1) / 2) * width
        for ax, key, scale in ((axes[0], "log_loss", 1), (axes[1], "bias", 100)):
            heights = [scale * series[s][key] if s in series else 0 for s in scenarios]
            ax.bar(x + offset, heights, width=width * .92, label=label, color=color, alpha=.85)
    axes[0].set_ylabel("Log loss")
    axes[1].set_ylabel("Signed bias (pp)")
    axes[1].axhline(0, color=GRID, linewidth=1)
    for ax in axes:
        ax.grid(axis="y", alpha=.2)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([s.replace("_", " ") for s in scenarios], rotation=20)
    axes[0].legend(frameon=False, ncol=5, loc="upper right")
    fig.suptitle(f"Drift scenarios | frozen W = {h}")
    fig.savefig(output, dpi=170)
    plt.close(fig)


def multiseed_figure(rows, output, h, metric="label_bias"):
    """Mean bias vs W with a 95% interval across seeds."""
    scenarios = list(dict.fromkeys(row["scenario"] for row in rows))
    models = [m for m in ("naive", "mature", "decomposition", "esdfm_weighted",
                          "chapelle_exp", "ulc_group", "ddfm_group")
              if any(r["model"] == m for r in rows)]
    fig, axes = plt.subplots(1, len(scenarios), figsize=(11, 4.4), squeeze=False,
                             layout="constrained", sharex=True)
    for j, scenario in enumerate(scenarios):
        ax = axes[0, j]
        ax.axhline(0, color=GRID, linewidth=1, zorder=0)
        for model in models:
            label, color, marker = MODELS.get(model, (model, "#4e5969", "o"))
            series = sorted((r for r in rows if r["scenario"] == scenario
                             and r["model"] == model), key=lambda row: row["w_days"])
            if not series:
                continue
            x = [r["w_days"] for r in series]
            mean = [100 * r[f"{metric}_mean"] for r in series]
            lo = [100 * r[f"{metric}_lo"] for r in series]
            hi = [100 * r[f"{metric}_hi"] for r in series]
            ax.fill_between(x, lo, hi, color=color, alpha=.12, linewidth=0)
            ax.plot(x, mean, color=color, marker=marker, markersize=4, label=label)
        ax.set_title(scenario.title())
        ax.grid(axis="y", alpha=.2)
        ax.set_xlabel("Observation window W (days)")
        if j == 0:
            ax.set_ylabel("Signed bias (pp), mean over seeds")
    axes[0, -1].legend(frameon=False, loc="lower right", fontsize=8)
    fig.suptitle(f"Multi-seed bias vs W (H = {h}) | mean and 95% interval over seeds")
    fig.savefig(output, dpi=170)
    plt.close(fig)


def convergence_figure(rows, output):
    """log|bias| against W with the fitted exponential line, per model."""
    models = list(dict.fromkeys(row["model"] for row in rows))
    fig, ax = plt.subplots(figsize=(6.4, 4.4), layout="constrained")
    for model in models:
        label, color, marker = MODELS.get(model, (model, "#4e5969", "o"))
        series = sorted((r for r in rows if r["model"] == model), key=lambda r: r["w_days"])
        x = np.array([r["w_days"] for r in series], dtype=float)
        y = np.array([max(r["abs_bias_mean"], 1e-8) for r in series])
        ax.semilogy(x, y, marker=marker, color=color, label=label, markersize=4)
        if series[0].get("slope") not in (None, ""):
            slope = float(series[0]["slope"])
            intercept = float(series[0]["intercept"])
            ax.semilogy(x, np.exp(intercept + slope * x), color=color, linestyle=":",
                        label=f"{label}: exp fit")
    ax.set_xlabel("Observation window W (days)")
    ax.set_ylabel("|bias| (log scale)")
    ax.grid(alpha=.2, which="both")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Empirical convergence of |bias| with W (stable scenario)")
    fig.savefig(output, dpi=170)
    plt.close(fig)

def drift_recovery_figure(rows, output, periods=None, policy="adaptive", size=7):
    """Rolling bias of the adaptive model in each drift regime."""
    scenarios = list(dict.fromkeys(row["scenario"] for row in rows))
    columns = 4
    rows_n = int(np.ceil(len(scenarios) / columns))
    fig, axes = plt.subplots(rows_n, columns, figsize=(11.5, 2.5 * rows_n),
                             squeeze=False, layout="constrained", sharex=True)
    for index, scenario in enumerate(scenarios):
        ax = axes[index // columns, index % columns]
        trace = sorted((r for r in rows if r["scenario"] == scenario
                        and r["model"] == "decomposition" and r["policy"] == policy
                        and r["scored_n"]), key=lambda r: r["day"])
        for start, end in (periods or {}).get(scenario, []):
            ax.axvspan(start, end, color=YELLOW, alpha=.25, zorder=0)
        if trace:
            residual = 100 * np.array([r["bias"] for r in trace])
            k = min(len(residual), size)
            smoothed = np.convolve(residual, np.ones(k) / k, mode="valid")
            ax.plot([r["day"] for r in trace[k - 1:]], smoothed, color="#007a63", linewidth=1.4)
            ax.plot([r["day"] for r in trace], [100 * r["bias"] for r in trace],
                    color="#8aa89f", linewidth=.6, alpha=.6)
        ax.axhline(0, color=GRID, linewidth=1, zorder=0)
        ax.set_title(scenario.replace("_", " ").title(), fontsize=9)
        ax.grid(alpha=.18)
        ax.tick_params(labelsize=8)
    for index in range(len(scenarios), rows_n * columns):
        axes[index // columns, index % columns].axis("off")
    fig.suptitle(f"Adaptive {policy} window: {size}-day rolling bias per drift regime (pp)")
    fig.savefig(output, dpi=170)
    plt.close(fig)
