"""Evaluate delayed feedback on Criteo's public attribution logs."""

import gzip
import hashlib
import json
from pathlib import Path
import platform

import numpy as np

from .checks import verify_boundaries, verify_results
from .data import Clicks, GROUPS
from .plots import bias_figure, replay_figure
from .replay import replay
from .report import pct, pp, write_csv


DAY_SECONDS = 86400
SOURCE = "criteo-attribution"
DATASET_URL = "https://huggingface.co/datasets/criteo/criteo-attribution-dataset"
PUBLISHED_SHA256 = "94ac7a465564349bc7ba008602211d5990a3c53cc133abc0aadef61ea2391a98"
COLUMNS = ["timestamp", "campaign", "conversion_timestamp", "click"]


def read_clicked_impressions(path):
    """Return click rows plus the observation endpoint of all impressions."""
    rows = []
    end = -1
    with gzip.open(path, "rb") as handle:
        header = handle.readline().rstrip().split(b"\t")
        indices = [header.index(name.encode()) for name in COLUMNS]
        t, c, y, clicked = indices
        impressions = 0
        for impressions, line in enumerate(handle, 1):
            fields = line.split(b"\t", max(indices) + 1)
            end = max(end, int(fields[t]))
            if fields[clicked].rstrip() == b"1":
                rows.append((int(fields[t]), int(fields[c]), int(fields[y])))
    return np.asarray(rows, dtype=np.int64).reshape(-1, 3), impressions, end


def prepare_clicks(raw, end, config):
    if not len(raw):
        raise ValueError("The input contains no clicked impressions.")
    timestamp, campaign, conversion = raw.T
    day = timestamp // DAY_SECONDS
    last_day = (end + 1) // DAY_SECONDS - 1
    valid = np.flatnonzero(day <= last_day)
    order = valid[np.argsort(timestamp[valid], kind="stable")]
    day, campaign, timestamp, conversion = (field[order] for field in (day, campaign, timestamp, conversion))
    ids, counts = np.unique(campaign[day < config["validation_start"]], return_counts=True)
    campaigns = ids[np.lexsort((ids, -counts))[:GROUPS - 1]]
    group = np.full(len(day), GROUPS - 1, dtype=int)
    for index, campaign_id in enumerate(campaigns):
        group[campaign == campaign_id] = index

    h = config["horizon_days"]
    elapsed = conversion - timestamp
    positive = (conversion >= 0) & (elapsed >= 0) & (elapsed <= h * DAY_SECONDS)
    delay = np.full(len(day), h + 1, dtype=int)
    # The existing daily replay uses positive delay bins starting at one.
    delay[positive] = np.maximum(1, conversion[positive] // DAY_SECONDS - day[positive])
    return Clicks(day, group, delay, None, last_day), campaigns.tolist(), int((conversion >= 0).sum())


def run_criteo(path: Path, output: Path):
    config = {
        "seed": 20261115, "horizon_days": 7, "windows_days": [1, 2, 3, 4, 5, 6, 7],
        "lookback_days": 7, "validation_start": 9, "test_start": 18,
        "drift_periods": [], "coverage_thresholds": [.55, .70, .82, .92, .98],
        "wait_penalty_per_day": .0004, "bootstrap_draws": 1000, "bootstrap_block_days": 2,
        "replay_smoothing_days": 1,
    }
    raw, impression_count, end = read_clicked_impressions(path)
    print(f"Read {impression_count:,} impressions and {len(raw):,} clicked rows.", flush=True)
    with path.open("rb") as handle:
        source_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    fingerprints = {path.name: source_hash}
    clicks, campaigns, timestamped = prepare_clicks(raw, end, config)
    h = config["horizon_days"]
    if (clicks.last_day - h < config["test_start"]
            or not np.all(np.bincount(clicks.day, minlength=clicks.last_day + 1))):
        raise ValueError("The Criteo input needs continuous daily click cohorts and enough mature test days.")
    checks = verify_boundaries()
    checks["published_archive_checksum"] = source_hash == PUBLISHED_SHA256
    results, bias, daily, tuning, selected, scored = replay(clicks, config)
    verify_results(clicks, config, results, bias, daily, tuning, selected, scored)
    checks["common_samples_and_metric_cross_checks"] = True
    positive = clicks.delay <= h
    experiment = {"source": SOURCE, "scenario": "observed"}
    dataset = []
    for day in range(clicks.last_day + 1):
        mask = clicks.day == day
        mature = day + h <= clicks.last_day
        positives = positive[mask]
        dataset.append({
            "day": day, "clicks": int(mask.sum()),
            "mature": mature, "positives": int(positives.sum()) if mature else None,
            "cvr": float(positives.mean()) if mature else None,
            "positive_share_observed_by_day_1": (
                float((clicks.delay[mask][positives] <= 1).mean()) if mature and positives.any() else None),
            **{f"group_{g}_share": float((clicks.group[mask] == g).mean()) for g in range(GROUPS)},
        })
    summary = {
        "impressions": impression_count, "clicked_impressions": len(raw),
        "complete_day_clicks": len(clicks.day), "clicked_rows_with_conversion_timestamp": timestamped,
        "last_complete_day": clicks.last_day, "test_clicks": int(scored.sum()),
        "test_positives": int(positive[scored].sum()), "test_cvr": float(positive[scored].mean()),
        "test_tail_excluded": int(((clicks.day >= config["test_start"]) & ~scored).sum()),
        "warmup_top_campaigns": campaigns, "selected_threshold": selected,
    }
    first_test_day = config["test_start"]
    test_days = clicks.last_day - h - first_test_day + 1
    early = clicks.day < test_days
    early_mix = np.bincount(clicks.group[early], minlength=GROUPS) / early.sum()
    test_mix = np.bincount(clicks.group[scored], minlength=GROUPS) / scored.sum()
    summary["early_cvr"] = float(positive[early].mean())
    summary["campaign_mix_total_variation"] = float(np.abs(early_mix - test_mix).sum() / 2)
    summary["early_day1_coverage"] = float((clicks.delay[early & positive] <= 1).mean())
    summary["test_day1_coverage"] = float((clicks.delay[scored & positive] <= 1).mean())
    output.mkdir(parents=True, exist_ok=True)
    for file, rows in [("replay_metrics", results), ("window_bias", bias), ("replay_daily", daily),
                       ("tuning", tuning), ("dataset", dataset)]:
        write_csv(output / f"{file}.csv", [{**experiment, **row} for row in rows])
    manifest = {**experiment, "dataset_url": DATASET_URL, "input_sha256": fingerprints,
                "python": platform.python_version(), "numpy": np.__version__,
                "published_archive_sha256": PUBLISHED_SHA256, "config": config,
                "dataset": summary, "checks": checks}
    (output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    bias_figure([{**experiment, **row} for row in bias], output / "window_bias.png", h, "Criteo Attribution")
    replay_figure([{**experiment, **row} for row in daily], output / "replay.png", config, "Criteo stream replay")
    write_criteo_report(output / "报告.md", manifest, results, bias, daily, dataset)
    print(f"Criteo: test n={scored.sum()}, CVR={positive[scored].mean():.4%}. All checks passed.")


def write_criteo_report(path, manifest, results, bias, daily, dataset):
    s, c = manifest["dataset"], manifest["config"]
    h = c["horizon_days"]
    test_end = s["last_complete_day"] - h
    test = dataset[c["test_start"]:test_end + 1]
    source_name, source_hash = next(iter(manifest["input_sha256"].items()))
    checksum = ("与数据发布页公布的校验值一致。"
                if manifest["checks"]["published_archive_checksum"] else "完整性核查结果见运行记录。")
    adaptive = [row for row in daily if row["policy"] == "adaptive" and row["scored_n"]]
    used_windows = "、".join(map(str, sorted({row["w_days"] for row in adaptive})))
    report = [
        "# Criteo 真实日志实验", "",
        f"数据来自 [Criteo Attribution Modeling for Bidding Dataset]({DATASET_URL})（CC BY-NC-SA 4.0）。"
        f"读取 {s['impressions']:,} 条真实曝光，其中 {s['clicked_impressions']:,} 条标记为发生点击。"
        "原始表记录的是曝光时间，因此对这些行用曝光时间近似点击时间。"
        "以日志记录的后续转化为标签，同一笔订单可以关联多次曝光，指标按点击曝光行统计。"
        f"正例定义为记录的转化发生在曝光后 {h}×24 小时内。", "",
        f"输入压缩包 SHA-256 为 `{source_hash}`，{checksum}"
        f"数据包保存在 `data/{source_name}`，运行 "
        f"`python -m delayed_feedback --criteo data/{source_name}` 可离线复现。", "",
        f"使用第 0–{s['last_complete_day']} 天的完整日。点击时可用的特征为预热期曝光点击量最高的五个广告活动及其他活动。"
        f"验证使用第 {c['validation_start']}–{c['test_start'] - h - 1} 天的成熟点击。"
        f"测试使用第 {c['test_start']}–{test_end} 天的 {s['test_clicks']:,} 条成熟点击，"
        f"其中 {s['test_positives']:,} 条正例，CVR 为 {pct(s['test_cvr'])}。"
        f"末尾 {s['test_tail_excluded']:,} 条未成熟点击只参与回放。"
        f"近期训练使用过去 {c['lookback_days']} 个点击日，历史延迟分布使用更旧的成熟队列。"
        "验证初期成熟历史较短，使用当时已具备的历史队列。"
        "回放每天先预测再入账，同日转化保守地在下一日批次入账。"
        "延迟分箱按转化日与曝光日的日历差构造，并把同日转化放在第 1 档，"
        "因此 W 表示日批次观察上限。标签的 7×24 小时时限按原始秒级时间差计算。", "",
        "## 观察窗与偏差", "",
        "偏差为平均预测减去成熟标签的实测 CVR。图中区间来自按测试日做移动块重采样。"
        f"成熟测试只有 {len(test)} 个点击日，区间仅作描述。"
        "训练与调参的不确定性、同一订单重复关联的依赖性均未完整覆盖。", "",
        "![窗口偏差](window_bias.png)", "",
        "| 模型 | W=1 偏差（百分点） | W=7 偏差（百分点） |",
        "|---|---:|---:|",
    ]
    for model in ("naive", "mature", "survival", "decomposition"):
        endpoints = {r["w_days"]: r["label_bias"] for r in bias if r["model"] == model}
        report.append(f"| {model} | {pp(endpoints[1])} | {pp(endpoints[h])} |")
    report.extend([
        "", "## 逐日流式回放", "",
        f"历史验证选择{pct(s['selected_threshold'])}的延迟覆盖阈值，成熟测试日实际使用 W={used_windows} 天。"
        f"测试各天的实测 CVR 在 {pct(min(row['cvr'] for row in test))} 到 "
        f"{pct(max(row['cvr'] for row in test))} 之间。", "",
        f"与开头等长的 {len(test)} 天相比，CVR 从 {pct(s['early_cvr'])} 变为 {pct(s['test_cvr'])}，"
        f"首日窗口内可见的正例比例从 {pct(s['early_day1_coverage'])} 变为 {pct(s['test_day1_coverage'])}，"
        f"六组广告活动构成的总变差距离为 {s['campaign_mix_total_variation']:.3f}。"
        "这组对比描述真实时间段之间的分布变化。每日流量、标签、延迟和分组构成见 [数据概况](dataset.csv)。", "",
        "![逐日回放](replay.png)", "",
        "| 模型 | 窗口策略 | Log Loss | PR-AUC（AP） | ECE | 平均 W（天） | 偏差（百分点） |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for row in results:
        if row["policy"] in {"1", "3", str(h), "adaptive"}:
            report.append(
                f"| {row['model']} | {row['policy']} | {row['log_loss']:.6f} | "
                f"{row['pr_auc_ap']:.6f} | {row['ece_10']:.6f} | {row['mean_w_days']:.2f} | {pp(row['bias'])} |")
    naive = next(row for row in results if row["model"] == "naive" and row["policy"] == "1")
    corrected = next(row for row in results if row["policy"] == "adaptive")
    report.extend([
        "", f"在相同成熟测试样本上，朴素 W=1 的 Log Loss 为 {naive['log_loss']:.6f}，"
        f"自适应分解模型为 {corrected['log_loss']:.6f}。"
        f"对应平均预测偏差为 {pp(naive['bias'])} 与 {pp(corrected['bias'])} 个百分点。"
        "各方法优劣还需结合 ECE 和 AP 观察。当前模型仅使用六组广告活动，"
        "验证调参只有两个点击日，结果用于这段公开日志上的方法演示。", "",
    ])
    report.extend([
        "", "可识别性推导及受控漂移下的偏差收敛速率见 [合成实验报告](../results/报告.md)。"
        "真实日志只观测到实际标签，真实条件转化概率无法直接取得。", "",
    ])
    path.write_text("\n".join(report), encoding="utf-8")
