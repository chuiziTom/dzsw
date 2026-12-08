"""Four figures, Chinese axis labels, no decoration that does not inform."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

CJK = ["Microsoft YaHei", "SimHei", "Noto Sans SC", "SimSun"]
COLORS = {
    "vanilla": "#8c8c8c",
    "chapelle_dfm": "#1f6fb4",
    "ddfm": "#c0392b",
    "miss": "#e08a1e",
}
LABELS = {
    "vanilla": "Vanilla（朴素基线）",
    "chapelle_dfm": "Chapelle DFM",
    "ddfm": "DDFM",
    "miss": "MISS",
}
ORDER = ("vanilla", "chapelle_dfm", "ddfm", "miss")


def setup() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": CJK + ["DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    })


def _numeric(rows: list[dict]) -> list[dict]:
    """CSV rows arrive as strings; cast whatever looks like a number."""
    clean = []
    for row in rows:
        item = {}
        for key, value in row.items():
            try:
                item[key] = float(value)
            except (TypeError, ValueError):
                item[key] = value
        clean.append(item)
    return clean


def delay_figure(rows: list[dict], output) -> None:
    setup()
    rows = _numeric(rows)
    curves = [row for row in rows if row["kind"] == "cumulative_coverage"]
    hist = [row for row in rows if row["kind"] == "histogram"]
    summary = {row["bucket"]: float(row["value"]) for row in rows if row["kind"] == "summary"}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    days = [1, 7, 14, 21, 30]
    coverage = [100 * float(row["value"]) for row in curves]
    axes[0].plot(days, coverage, marker="o", color="#1f6fb4")
    for day, value in zip(days, coverage):
        axes[0].annotate(f"{value:.1f}%", (day, value), textcoords="offset points",
                         xytext=(0, 8), ha="center", fontsize=9)
    axes[0].set_xlabel("点击后时间（天）")
    axes[0].set_ylabel("累计转化覆盖率（%）")
    axes[0].set_title("Criteo 转化延迟累计分布")
    axes[0].set_xticks(days)
    axes[0].set_ylim(0, 105)

    labels = [row["bucket"].replace("d", "") for row in hist]
    counts = [row["value"] for row in hist]  # already floats after _numeric
    positions = np.arange(len(labels))
    axes[1].bar(positions, counts, color="#5b8db8")
    axes[1].set_xticks(positions)
    axes[1].set_xticklabels(labels, rotation=45, ha="right")
    axes[1].set_xlabel("转化延迟区间（天）")
    axes[1].set_ylabel("转化数量（次）")
    axes[1].set_title(
        f"转化延迟分布（中位数 {summary.get('median_days', float('nan')):.2f} 天，"
        f"均值 {summary.get('mean_days', float('nan')):.2f} 天）")
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def metric_figure(summary: list[dict], output) -> None:
    setup()
    rows = {row["method"]: row for row in _numeric(summary)}
    specs = [
        ("auc", "ROC-AUC（越高越好）", "AUC 对比", 1.0),
        ("ap", "PR-AUC / AP（越高越好）", "PR-AUC 对比", 1.0),
        ("nll", "对数损失（越低越好）", "NLL 对比", 1.0),
        ("bias_pp", "CVR 偏差（百分点，越接近 0 越好）", "CVR 偏差对比", 1.0),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for axis, (key, ylabel, title, _) in zip(axes.ravel(), specs):
        methods = [m for m in ORDER if m in rows]
        values = [rows[m][f"{key}_mean"] for m in methods]
        errors = [rows[m][f"{key}_std"] for m in methods]
        axis.bar(range(len(methods)), values, yerr=errors, capsize=4,
                 color=[COLORS[m] for m in methods])
        axis.set_xticks(range(len(methods)))
        axis.set_xticklabels([LABELS[m] for m in methods], rotation=12)
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        for index, (value, error) in enumerate(zip(values, errors)):
            anchor = value + error if value >= 0 else value - error
            axis.annotate(f"{value:.3f}" if key != "bias_pp" else f"{value:+.2f}",
                          (index, anchor), textcoords="offset points",
                          xytext=(0, 6 if value >= 0 else -6), ha="center",
                          va="bottom" if value >= 0 else "top", fontsize=9)
        low, high = axis.get_ylim()
        axis.set_ylim(low, high + 0.22 * (high - low))   # room for the labels
        if key == "bias_pp":
            axis.axhline(0, color="black", linewidth=0.8)
    fig.suptitle("四种方法在真实 Criteo 数据上的主指标（随机种子均值与标准差）")
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def online_figure(curves: list[dict], output) -> None:
    setup()
    curves = _numeric(curves)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4))
    for key, axis, ylabel, title in (
        ("nll", axes[0], "对数损失", "在线对数损失随时间变化"),
        ("bias_pp", axes[1], "CVR 偏差（百分点）", "在线 CVR 偏差随时间变化"),
    ):
        for method in ORDER:
            rows = [row for row in curves if row["method"] == method]
            if not rows:
                continue
            by_batch: dict[int, list[float]] = {}
            for row in rows:
                by_batch.setdefault(int(row["batch_ts"]), []).append(float(row[key]))
            stamps = sorted(by_batch)
            x = np.array([stamp / 86400.0 - 30.0 for stamp in stamps])
            y = np.array([np.mean(by_batch[stamp]) for stamp in stamps])
            smooth = np.convolve(y, np.ones(7) / 7.0, mode="valid")
            axis.plot(x, y, color=COLORS[method], linewidth=0.8, alpha=0.3)
            axis.plot(x[6:], smooth, label=LABELS[method], color=COLORS[method], linewidth=1.8)
        axis.set_xlabel("在线时间（天，0 为在线阶段开始）")
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.axvline(0, color="black", linewidth=0.6, linestyle=":")
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[0].legend(fontsize=8, frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


def freshness_figure(summary: list[dict], output) -> None:
    """Accuracy against freshness, measured on two different clocks.

    Left: how long a click waits before the method can first train on it.
    Right: median age of the training pool at each update (nearly identical
    for all methods, which is itself a result worth showing).
    """
    setup()
    rows = sorted(_numeric(summary), key=lambda row: ORDER.index(row["method"]))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    axis = axes[0]
    # Three methods share x = 0.25 h by construction, so their labels are
    # stacked downwards instead of being written on top of each other.
    seen: dict[float, int] = {}
    for row in sorted(rows, key=lambda item: -item["nll_mean"]):
        method = row["method"]
        x = row["label_wait_hours_mean"]
        rank = seen.get(x, 0)
        seen[x] = rank + 1
        axis.scatter(x, row["nll_mean"], s=150, color=COLORS[method],
                     edgecolor="white", linewidth=1.2, zorder=3)
        axis.annotate(f"{LABELS[method]}（{row['nll_mean']:.3f}）",
                      (x, row["nll_mean"]), textcoords="offset points",
                      xytext=(12, -3 - 15 * rank), fontsize=8, va="center",
                      arrowprops=dict(arrowstyle="-", color=COLORS[method], lw=0.7))
    axis.set_xscale("log")
    axis.set_xlim(0.15, 2000)
    axis.set_xlabel("标签等待代理（小时，对数轴）")
    axis.set_ylabel("对数损失（越低越好）")
    axis.set_title("准确性与标签等待时间")
    axis.set_ylim(min(row["nll_mean"] for row in rows) - 0.05,
                  max(row["nll_mean"] for row in rows) + 0.02)   # room for stacked labels

    axis = axes[1]
    methods = [row["method"] for row in rows]
    ages = [row["freshness_hours_mean"] for row in rows]
    axis.bar(range(len(methods)), ages, color=[COLORS[m] for m in methods])
    axis.set_xticks(range(len(methods)))
    axis.set_xticklabels([LABELS[m] for m in methods], rotation=12)
    axis.set_ylabel("训练池年龄中位数的批次平均值（小时）")
    axis.set_title("训练池样本年龄中位数的批次平均值")
    axis.set_ylim(0, max(ages) * 1.22)   # from zero: equal heights is the point
    for index, row in enumerate(rows):
        axis.annotate(f"{row['freshness_hours_mean']:.0f} 小时\nNLL {row['nll_mean']:.3f}",
                      (index, row["freshness_hours_mean"]), textcoords="offset points",
                      xytext=(0, 4), ha="center", fontsize=8)

    fig.suptitle("准确性与反馈新鲜度的权衡")
    fig.tight_layout()
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
