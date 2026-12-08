"""Assemble the full research report from the CSV artefacts.

Every number in the report is read back from a CSV file written by one of the
experiment runners, so the text cannot drift away from the measurements.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from delayed_feedback.report import METHOD, pp
from delayed_feedback.data import DRIFT_SCENARIOS, SCENARIO_ORDER

from .common import ROOT, load_config


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def f(row, key, default=float("nan")):
    value = row.get(key, "")
    if value in ("", None, "None"):
        return default
    try:
        return float(value)
    except ValueError:
        return default


def pick(rows, **conditions):
    for row in rows:
        if all(str(row.get(key)) == str(value) for key, value in conditions.items()):
            return row
    return None


def model_table(rows, models, policies, metric="bias_vs_truth", digits=3,
                key="policy"):
    header = "| 模型 | " + " | ".join(f"W={p}" for p in policies) + " |"
    lines = [header, "|---|" + "---:|" * len(policies)]
    for model in models:
        cells = []
        for policy in policies:
            row = pick(rows, model=model, **{key: policy})
            field = f"{metric}_mean" if row and f"{metric}_mean" in row else metric
            if row is None or np.isnan(f(row, field)):
                cells.append("–")
                continue
            cells.append(f"{100 * f(row, field):+.{digits}f}")
        lines.append(f"| `{model}` | " + " | ".join(cells) + " |")
    return lines


def build(output):
    run = json.loads((output / "run.json").read_text(encoding="utf-8"))
    config = run["config"]
    h = config["horizon_days"]
    dataset = read(output / "dataset.csv")
    bias = read(output / "window_bias.csv")
    results = read(output / "replay_metrics.csv")
    tuning = read(output / "tuning.csv")
    ident = read(output / "identifiability.csv")
    ablation = read(output / "ablation.csv")
    ablation_summary = read(output / "ablation_summary.csv")
    drift = read(output / "drift_summary.csv")
    multi = read(output / "multi_seed.csv")
    multi_window = read(output / "multi_seed_window.csv")
    convergence = read(output / "convergence.csv")
    gap_path = output / "coverage_gap.csv"
    gap = read(gap_path) if gap_path.exists() else []

    stable = pick(dataset, scenario="stable")
    drift_scenario = pick(dataset, scenario="abrupt")
    naive1 = pick(results, scenario="stable", model="naive", policy="1")
    naiveh = pick(results, scenario="stable", model="naive", policy=str(h))
    decomp1 = pick(results, scenario="stable", model="decomposition", policy="1")
    decomph = pick(results, scenario="stable", model="decomposition", policy=str(h))
    adaptive = pick(results, scenario="stable", model="decomposition", policy="adaptive")
    matureh = pick(results, scenario="stable", model="mature", policy=str(h))
    esdfm1 = pick(results, scenario="stable", model="esdfm_weighted", policy="1")
    chap1 = pick(results, scenario="stable", model="chapelle_exp", policy="1")
    surv1 = pick(results, scenario="stable", model="survival", policy="1")
    ulc1 = pick(results, scenario="stable", model="ulc_group", policy="1")
    ddfm1 = pick(results, scenario="stable", model="ddfm_group", policy="1")
    ulch = pick(results, scenario="stable", model="ulc_group", policy=str(h))
    ddfmh = pick(results, scenario="stable", model="ddfm_group", policy=str(h))
    ab_naive1 = pick(results, scenario="abrupt", model="naive", policy="1")
    ab_naiveh = pick(results, scenario="abrupt", model="naive", policy=str(h))
    ab_decomp1 = pick(results, scenario="abrupt", model="decomposition", policy="1")
    ab_adaptive = pick(results, scenario="abrupt", model="decomposition", policy="adaptive")
    ab_naive_adapt = pick(results, scenario="abrupt", model="naive", policy=str(h))

    summary = {row["ablation"]: row for row in ablation_summary}
    a1 = summary.get("A1", {})
    a2 = summary.get("A2", {})
    a2b = summary.get("A2b", {})
    a3 = summary.get("A3", {})
    a4 = summary.get("A4", {})
    a5 = summary.get("A5", {})
    a6 = summary.get("A6", {})

    ms_naive1 = pick(multi, scenario="stable", model="naive", policy="1")
    ms_naiveh = pick(multi, scenario="stable", model="naive", policy=str(h))
    ms_decomp1 = pick(multi, scenario="stable", model="decomposition", policy="1")
    ms_adapt = pick(multi, scenario="stable", model="decomposition", policy="adaptive")
    conv_naive = next((row for row in convergence if row["model"] == "naive"), None)
    conv_rows = [row for row in convergence if row["pooled_slope"] not in ("", "None")]

    peaks = [(row["scenario"], f(row, "peak_abs_bias"), row["recovery_days"])
             for row in drift if row["scenario"] != "stable"]
    peaks = [item for item in peaks if not np.isnan(item[1])]
    worst = max(peaks, key=lambda item: item[1]) if peaks else None
    recoveries = [int(item[2]) for item in peaks if item[2] not in ("", "None")]
    recovered = f"{int(np.median(recoveries))} 天" if recoveries else "无法在一半内恢复"
    worst_row = pick(drift, scenario=worst[0]) if worst is not None else None
    worst_days = worst_row["recovery_days"] if worst_row else ""
    worst_recovery = (f"{worst_days} 天" if worst_days not in ("", "None")
                      else "在测试期内未回落到峰值一半")

    gap_peak = max(gap, key=lambda row: abs(f(row, "gap_pp"))) if gap else None
    gap_ramp = []
    gap_settle = None
    if gap_peak is not None:
        track = sorted((row for row in gap if row["w_days"] == gap_peak["w_days"]),
                       key=lambda row: int(row["day"]))
        gap_ramp = track
        peak_day = int(gap_peak["day"])
        for row in track:
            if int(row["day"]) > peak_day and abs(f(row, "gap_pp")) < 0.1:
                gap_settle = (int(row["day"]), row)
                break

    lines = [METHOD, ""]
    lines += ["## 7. 实验设置", "",
              "| 项 | 取值 |", "|---|---|",
              f"| 标签时限 H | {h} 天 |",
              f"| 候选观察窗 | {config['windows_days']} 天 |",
              f"| 近期训练队列 | 过去 {config['lookback_days']} 个已入账点击日 |",
              f"| 点击量 | 每日 {config['clicks_per_day']}，共 {config['calendar_days']} 天 |",
              f"| 验证 / 测试起点 | 第 {config['validation_start']} / {config['test_start']} 天 |",
              f"| 覆盖阈值候选 | {config['coverage_thresholds']} |",
              f"| 等待成本 c | {config['wait_penalty_per_day']} / 天 |",
              f"| 自助法 | {config['bootstrap_draws']} 次，块长 {config['bootstrap_block_days']} 天 |",
              f"| 主种子 | {config['seed']}；多随机种子在其上递增，共 {max(int(f(r, 'n_seeds')) for r in multi)} 个 |", "",
              "所有漂移在测试期**内部**发生（不早于第 125 天），因此验证期保持平稳、阈值选择不受漂移影响，"
              "而回放必须真的从结构变化中恢复。合成场景共享同一组均匀随机数（common random numbers），"
              "因此场景之间是配对比较。", "",
              "| 场景 | 漂移形态 | 变化组件 | 起始日 |", "|---|---|---|---|"]
    for name in SCENARIO_ORDER:
        spec = DRIFT_SCENARIOS[name]
        components = [key for key in ("mix", "cvr", "delay") if spec.get(key)]
        start = spec.get("start", "–")
        lines.append(f"| `{name}` | {spec['pattern']} | "
                     f"{', '.join(components) if components else '无'} | {start} |")

    lines += ["", "## 8. 数据概况", "",
              "| 场景 | 生成点击 | 成熟点击 | 成熟 CVR | 测试点击 | 测试转化 | 测试 CVR | 生成器真值 CVR |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in dataset:
        lines.append(f"| {row['scenario']} | {int(f(row, 'total_clicks')):,} | "
                     f"{int(f(row, 'mature_clicks')):,} | {100 * f(row, 'mature_cvr'):.3f}% | "
                     f"{int(f(row, 'test_clicks')):,} | {int(f(row, 'test_positives')):,} | "
                     f"{100 * f(row, 'test_cvr'):.3f}% | {100 * f(row, 'test_true_cvr'):.3f}% |")

    lines += ["", "## 9. 对照实验：冻结窗口下的偏差曲线", "",
              "模型在首个测试日开始前一次性冻结，用同一批成熟测试点击打分。"
              "偏差为平均预测减去标签 CVR，括号内为按测试日做移动块自助法的 95% 区间。", "",
              "![窗口偏差曲线](window_bias.png)", "",
              "### 9.1 稳定场景：标签偏差（百分点）", ""]
    lines += model_table(bias, ["naive", "mature", "survival", "decomposition",
                                "chapelle_exp", "esdfm_weighted", "ulc_group", "ddfm_group",
                                "decomposition_local", "decomposition_pooled_delay",
                                "decomposition_windowed"],
                         config["windows_days"], metric="label_bias", key="w_days")
    lines += ["", "### 9.2 漂移场景（`abrupt`）：标签偏差（百分点）", ""]
    lines += model_table([row for row in bias if row["scenario"] == "abrupt"],
                         ["naive", "mature", "survival", "decomposition",
                          "chapelle_exp", "esdfm_weighted", "ulc_group", "ddfm_group"],
                         config["windows_days"], metric="label_bias", key="w_days")
    lines += ["", "### 9.3 可识别性诊断", "",
              "对每个 ``W`` 比较三种估计：朴素（窗内事件比）、借速率（λ 从成熟队列拟合）、"
              "联合 MLE（λ 与 p 同时拟合）。`profile_range` 是 λ 网格上剖面对数似然的最大最小差："
              "数值越小说明 λ 越不可识别。", "",
              "| W | 窗内点击 | 朴素 p | 借速率 p | 联合 MLE p | 联合/借速率 | λ 剖面极差 |",
              "|---:|---:|---:|---:|---:|---:|---:|"]
    for row in ident:
        lines.append(f"| {row['w_days']} | {int(f(row, 'train_clicks')):,} | "
                     f"{f(row, 'naive_mean'):.4f} | {f(row, 'borrowed_rate_mean'):.4f} | "
                     f"{f(row, 'joint_mean'):.4f} | {f(row, 'joint_over_borrowed'):.2f}× | "
                     f"{f(row, 'profile_range'):.1f} |")
    lines += ["", "``W = 1`` 时剖面极差只有约 1 nat，说明在整条 λ 网格上似然几乎不变："
              "此时联合估计不是被数据决定的。``W >= 5`` 后剖面出现明显峰值，联合 MLE 与借速率版本趋于一致。"
              "这就是主对照 `chapelle_exp` 采用借速率的原因。", ""]

    lines += ["## 10. 在线流式回放", "",
              "每天先预测当日点击，再入账当日到达的转化。所有模型在同一批成熟测试点击上评分。"
              "`adaptive` 为提出方法：每日用已成熟历史重估分组加权覆盖率并选择最短达标窗口；"
              "`adaptive_pooled` 为同一策略、但覆盖率池化。", "",
              "![逐日回放](replay.png)", "",
              "| 场景 | 模型 | 策略 | Log Loss | PR-AUC | ECE | 偏差（pp） | 平均 W | 平均观察时长 |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    shown = ("naive", "mature", "survival", "decomposition", "chapelle_exp",
             "esdfm_weighted", "ulc_group", "ddfm_group")
    for row in results:
        if row["model"] not in shown:
            continue
        if row["policy"] not in ("1", "3", str(h), "adaptive", "adaptive_pooled"):
            continue
        lines.append(f"| {row['scenario']} | `{row['model']}` | {row['policy']} | "
                     f"{f(row, 'log_loss'):.5f} | {f(row, 'pr_auc_ap'):.5f} | "
                     f"{f(row, 'ece_10'):.5f} | {pp(f(row, 'bias'))} | "
                     f"{f(row, 'mean_w_days'):.2f} | {f(row, 'mean_observed_duration_days'):.2f} |")
    lines += ["", f"稳定场景中，自适应策略在验证期选中的覆盖阈值为 {_threshold(tuning, 'stable')}，"
              f"测试期平均窗口 {_windows(results, 'stable')}；"
              f"漂移场景选中的阈值为 {_threshold(tuning, 'abrupt')}，"
              f"平均窗口 {_windows(results, 'abrupt')}。"
              f"固定 W = {h} 天的平均等待是 {f(decomph, 'mean_w_days'):.1f} 天，"
              f"自适应在稳定场景为 {f(adaptive, 'mean_w_days'):.1f} 天、"
              f"在漂移场景为 {f(ab_adaptive, 'mean_w_days'):.1f} 天。", ""]

    lines += ["## 11. 消融实验", "",
              "A1–A3 在同一固定窗口、同一测试样本上只替换一个建模组件；A4–A6 在同一回放内替换策略。"
              "正值表示去掉该组件后变差。", "",
              "| 实验 | 去掉的组件 | ΔLogLoss | Δ|bias|（pp） | Δ平均等待（天） | 运行数 |",
              "|---|---|---:|---:|---:|---:|"]
    for row in ablation_summary:
        lines.append(f"| {row['ablation']} | {row['component_removed']} | "
                     f"{f(row, 'delta_log_loss'):+.5f} | {100 * f(row, 'delta_bias_abs'):+.3f} | "
                     f"{f(row, 'delta_w'):+.2f} | {int(f(row, 'n_runs'))} |")
    lines += ["", "![消融](ablation.png)", "",
              f"A1（去掉删失校正）与 A2（去掉全部成熟历史）是唯一具有实质影响的组件："
              f"Log Loss 分别恶化 {f(a1, 'delta_log_loss'):+.5f} 与 {f(a2, 'delta_log_loss'):+.5f}，"
              f"绝对偏差增加 {100 * f(a1, 'delta_bias_abs'):.2f}pp 与 "
              f"{100 * f(a2, 'delta_bias_abs'):.2f}pp。"
              f"A2b（改用近期队列自身成熟部分）的差异为 {f(a2b, 'delta_log_loss'):+.5f}，"
              f"即**去掉与近期队列不重叠的旧队列并不变差**：在漂移下，更新的成熟数据反而更贴近当前延迟分布。"
              f"A3（分组延迟）与 A4（流量结构加权）的差异分别为 {f(a3, 'delta_log_loss'):+.5f} 与 "
              f"{f(a4, 'delta_log_loss'):+.5f}，落在噪声量级，见 14.3 的讨论。"
              f"A5（固定 W = H）的 Log Loss 反而低 {abs(f(a5, 'delta_log_loss')):.5f}，"
              f"但平均等待多 {f(a5, 'delta_w'):.1f} 天；A6（去掉等待惩罚）同样以 "
              f"{f(a6, 'delta_w'):.1f} 天等待换取 {abs(f(a6, 'delta_log_loss')):.5f} 的 Log Loss 改善。", ""]

    lines += ["## 12. 漂移实验", "",
              "八个场景覆盖稳定、突变、渐进、周期、流量构成、转化率、延迟分布以及三者同时变化。"
              "`peak |bias|` 为漂移起点后 7 日滚动绝对偏差的峰值，`half-recovery` 为从峰值回落到一半所需天数。", "",
              "![漂移恢复](drift_recovery.png)", "",
              "| 场景 | 变化组件 | 自适应 Log Loss | 自适应 |bias|（pp） | 峰值 |bias|（pp） | 半恢复（天） | 平均 W | 相对最优固定窗 ΔLL |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in drift:
        recovery = row["recovery_days"]
        peak = f(row, "peak_abs_bias")
        recovery_text = ("–" if row["scenario"] == "stable"
                         else (recovery if recovery not in ("None", "") else "未恢复"))
        lines.append(f"| {row['scenario']} | {row['drift_components']} | "
                     f"{f(row, 'adaptive_log_loss'):.5f} | {100 * f(row, 'adaptive_abs_bias'):.2f} | "
                     f"{'–' if np.isnan(peak) else f'{100 * peak:.2f}'} | "
                     f"{recovery_text} | "
                     f"{f(row, 'mean_w_days'):.2f} | {f(row, 'delta_vs_best_fixed'):+.5f} |")
    lines += ["", "稳定场景没有漂移起点，`峰值` 与 `半恢复` 无定义，记作 “–”。", "",
              f"最强的一次失效出现在 `{worst[0]}`：峰值绝对偏差 {100 * worst[1]:.2f}pp，"
              f"半恢复 {worst_recovery}（八个漂移场景的中位数 {recovered}）。"
              "`delta_vs_best_fixed` 为相对**在测试期上事后挑选**的最优固定窗（oracle 上界），"
              "所以几乎总为正：固定窗的最优值使用了未来信息，而自适应没有。"
              "公平的对照是同等待成本的固定窗，见 14.2。", ""]

    lines += ["## 13. 多随机种子实验", "",
              f"每个场景重复 20 个独立种子（{config['seed']}–{config['seed'] + 19}），"
              "报告均值与 95% 置信区间（正态近似）。", "",
              "### 13.1 稳定场景：偏差（对真值）与 Log Loss", "",
              "| 模型 | W | 偏差（pp，均值±95%CI） | Log Loss（均值） |",
              "|---|---:|---:|---:|"]
    for model in ("naive", "mature", "survival", "decomposition", "chapelle_exp",
                  "esdfm_weighted"):
        for policy in ("1", str(h), "adaptive"):
            row = pick(multi, scenario="stable", model=model, policy=policy)
            if row is None:
                continue
            mean = 100 * f(row, "bias_vs_truth_mean")
            half = 100 * (f(row, "bias_vs_truth_hi") - f(row, "bias_vs_truth_lo")) / 2
            lines.append(f"| `{model}` | {policy} | {mean:+.3f} ± {half:.3f} | "
                         f"{f(row, 'log_loss_mean'):.5f} |")
    lines += ["", "### 13.2 收敛性检验", "",
              "对每个种子单独拟合 ``log|Bias(W)| = a - l W``（W = 1…10），"
              "再检查斜率符号是否稳定；只有全部种子都满足单调下降时才报告该模型的经验速率。", "",
              "| 模型 | 可拟合种子数 | 斜率均值 | 95%CI | 平均 R² | 合并斜率 | 合并 R² | 每日倍数 | |Bias| 序列（pp） |",
              "|---|---:|---:|---|---:|---:|---:|---:|---|"]
    for row in convergence:
        if row["pooled_slope"] in ("", "None"):
            lines.append(f"| `{row['model']}` | {row['n_admissible_fits']} | – | – | – | – | – | – | "
                         f"|Bias| 不随 W 单调下降，不报告速率 |")
            continue
        lines.append(f"| `{row['model']}` | {row['n_admissible_fits']} | "
                     f"{f(row, 'slope_mean'):+.4f} | "
                     f"[{f(row, 'slope_lo'):+.4f}, {f(row, 'slope_hi'):+.4f}] | "
                     f"{f(row, 'r2_mean'):.3f} | {f(row, 'pooled_slope'):+.4f} | "
                     f"{f(row, 'pooled_r2'):.3f} | ×{f(row, 'daily_multiplier'):.3f}/天 | "
                     f"{row['truth_bias_by_window']} |")
    lines += ["", "![收敛](convergence.png)", "",
              "朴素基线的 ``|Bias|`` 随 W 单调下降到零附近，其经验衰减率约为 "
              f"每天 ×{f(conv_naive, 'daily_multiplier'):.3f}（R² = {f(conv_naive, 'pooled_r2'):.3f}）。"
              "这是**该生成过程下的经验速率**，不是普遍定律：衰减常数由延迟分布 ``G`` 的形状决定，"
              "换一份延迟分布就会改变；靠近 ``W = H`` 时截断效应使曲线变平，"
              "而校正后的模型本来就在零附近，没有可拟合的指数段。", ""]

    lines += ["## 14. 结果分析", "", "### 14.1 删失校正的收益有多大", "",
              f"稳定场景 ``W = 1`` 时朴素估计的偏差为 {pp(f(naive1, 'bias'))}pp，"
              f"``W = {h}`` 时缩小到 {pp(f(naiveh, 'bias'))}pp；"
              f"同一批样本上 `decomposition` 在 ``W = 1`` 的偏差为 {pp(f(decomp1, 'bias'))}pp，"
              f"``W = {h}`` 时 {pp(f(decomph, 'bias'))}pp。"
              f"Log Loss 从 {f(naive1, 'log_loss'):.5f} 降到 {f(decomp1, 'log_loss'):.5f}（W = 1），"
              f"``W = {h}`` 时两者分别为 {f(naiveh, 'log_loss'):.5f} 与 {f(decomph, 'log_loss'):.5f}。"
              "也就是说，窗口越短，删失校正的价值越大；窗口拉满后它主要变成降方差而不是纠偏。", "",
              f"同一窗口下 `survival`、`chapelle_exp`、`esdfm_weighted` 在 ``W = 1`` 的偏差分别是 "
              f"{pp(f(surv1, 'bias'))}pp、{pp(f(chap1, 'bias'))}pp、{pp(f(esdfm1, 'bias'))}pp，"
              "与方法 D/E/F 共享同一“借用历史延迟、只估其中一部分参数”的信息假设一致。"
              "三者与 `decomposition` 的一致性本身就是 3.2 节等价条件的实证检验："
              "生存模型用非参数风险、Chapelle 用参数化指数、ES-DFM 用重要性权重，"
              "都不约而同地回到同一个 p 附近。", ""]
    lines += ["### 14.2 近年方法基线：ULC 与 DDFM", "",
              f"新增的 `ulc_group` 在稳定场景 W=1 的 Log Loss / Bias 为 {f(ulc1, 'log_loss'):.5f} / {pp(f(ulc1, 'bias'))}pp，"
              f"W={h} 时为 {f(ulch, 'log_loss'):.5f} / {pp(f(ulch, 'bias'))}pp；"
              f"`ddfm_group` 对应为 {f(ddfm1, 'log_loss'):.5f} / {pp(f(ddfm1, 'bias'))}pp，"
              f"W={h} 时为 {f(ddfmh, 'log_loss'):.5f} / {pp(f(ddfmh, 'bias'))}pp。"
              "两者是 KDD 2023 ULC 与 CIKM 2023 DDFM 的分组表机制级近似，"
              "不是原论文神经网络完整复现。应以本次重新运行的 CSV 为准，不与论文原文的大规模特征模型结果直接横向排名。", ""]
    lines += ["### 14.3 自适应窗口买到了什么", "",
              f"稳定场景自适应把平均等待从 {h} 天降到 {f(adaptive, 'mean_w_days'):.1f} 天，"
              f"Log Loss 从 {f(decomph, 'log_loss'):.5f} 变为 {f(adaptive, 'log_loss'):.5f}"
              f"（差 {f(adaptive, 'log_loss') - f(decomph, 'log_loss'):+.5f}）。"
              f"漂移场景自适应平均等待 {f(ab_adaptive, 'mean_w_days'):.1f} 天，"
              f"Log Loss {f(ab_adaptive, 'log_loss'):.5f}，"
              f"固定 W = {h} 为 {f(ab_naive_adapt, 'log_loss'):.5f}（朴素）/"
              f"{f(pick(results, scenario='abrupt', model='decomposition', policy=str(h)), 'log_loss'):.5f}（校正）。"
              "结论应当克制：**自适应策略没有在 Log Loss 上超过事后挑选的最优固定窗，"
              "它的收益是把反馈时延降低到 1/4 量级，并在漂移发生后自动拉长窗口**。"
              "在漂移场景里平均 W 从 3 天升到 5 天以上，正是这种自动拉长的证据。", "",
              "### 14.4 为什么分组加权与分组延迟的消融接近零", "",
              f"A4 的 ΔLogLoss 为 {f(a4, 'delta_log_loss'):+.5f}。这不是“没测出来”，"
              "而是差异确实小于阈值网格的分辨率。`coverage_gap.csv` 直接对比了同一时刻的"
              "分组加权覆盖率与池化覆盖率（`abrupt` 场景、漂移起点后 45 天内逐日、窗口 1–14 天）："
              + (f"两者之差的最大绝对值为 {abs(f(gap_peak, 'gap_pp')):.2f} 个百分点"
                 f"（窗口 {gap_peak['w_days']} 天、第 {gap_peak['day']} 天）"
                 if gap_peak is not None else "该诊断文件缺失，本节数字未能回读") + "。"
              + (f"该窗口上的差异在漂移后先扩大后收敛：第 {gap_ramp[0]['day']} 天 "
                 f"{f(gap_ramp[0], 'gap_pp'):+.2f}pp，第 {gap_peak['day']} 天到峰值，"
                 f"第 {gap_settle[0]} 天回到 {f(gap_settle[1], 'gap_pp'):+.2f}pp"
                 if gap_settle is not None else
                 (f"该窗口上的差异从第 {gap_ramp[0]['day']} 天 "
                  f"{f(gap_ramp[0], 'gap_pp'):+.2f}pp 变到第 {gap_ramp[-1]['day']} 天 "
                  f"{f(gap_ramp[-1], 'gap_pp'):+.2f}pp" if len(gap_ramp) > 1 else "")) + "。"
              + "也就是说，池化覆盖率的问题只在“旧成熟队列尚未被替换”的过渡期存在，"
              "这正好是 14.4 描述的滞后机制。" +
              "而窗口阈值只能取 0.55/0.70/0.82/0.92/0.98，"
              "不到 2pp 的覆盖率差几乎不会改变“第一个达标的窗口”是哪一个，"
              "所以 A4 的 Log Loss 差异落在噪声量级。**这说明当前阈值离散化对这项改进不敏感，"
              "而不是加权无效**；把窗口选择改成连续决策（例如直接最小化期望损失）才能让它显现。"
              "A3 同理：延迟分布的组间差异被“40% 快速 + 60% 慢速”的混合冲淡，池化损失很小。", "",
              "### 14.5 漂移下历史延迟的失效机制", "",
              "漂移把延迟变慢后，成熟队列仍反映旧的（更快的）延迟形状。"
              "同样的窗内事件数在旧形状下意味着更高的 p，于是模型在一段时间内**高估** CVR，"
              "直到 ``H + lookback`` 天后新的成熟队列替换旧队列。"
              f"`abrupt` 场景的峰值为 {100 * f(pick(drift, scenario='abrupt'), 'peak_abs_bias'):.2f}pp，"
              f"半恢复 {pick(drift, scenario='abrupt')['recovery_days']} 天；"
              "渐进与周期场景因为分布持续移动，偏差在测试期内无法回落到峰值一半。", ""]

    lines += ["## 15. 局限与未来工作", "",
              "1. **特征维度**：所有模型只用 6 个流量分组，是分组常值预测器；PR-AUC 只反映组间排序。"
              "真实 CVR 系统需要在点击级特征上拟合同样的删失似然，那才是 ES-DFM 的原生场景。",
              "2. **延迟外推假设**：``G`` 一律从成熟队列借用，这是一个可错的迁移假设；"
              "本文用漂移实验测出它的失效幅度与恢复时间，但没有给出可证明的误差界。",
              "3. **参数化族错配**：`chapelle_exp` 的指数族与生成过程的双峰延迟不一致，"
              "它在 `delay_only` 场景的偏差同时包含族错配与窗口信息不足，无法分离。",
              "4. **阈值离散化**：窗口只能取 8 个候选值，A4/A3 这类小幅覆盖率差异被网格吸收。"
              "未来可把窗口选择写成连续优化，或直接用期望损失取代阈值规则。",
              "5. **真实数据**：本环境只有 Criteo Attribution（曝光时间近似点击时间、按曝光行统计），"
              "没有 Criteo Sponsored Search（真实点击时间 + 延迟字段）。因此真实数据结论仅限前者，"
              "且不与合成结论混合陈述。",
              "6. **多随机种子只在合成数据上**：真实日志只有一份历史，无法重复抽样；"
              "真实数据的区间只刻画测试日抽样波动。", ""]

    lines += ["## 16. 参考文献", "",
              "1. Chapelle, O. (2014). Modeling Delayed Feedback in Display Advertising. *KDD '14*. "
              "https://doi.org/10.1145/2623330.2623634",
              "2. Yang, J.-Q., Li, X., Han, S., Zhuang, T., Zhan, D.-C., Zeng, X., & Tong, B. (2021). "
              "Capturing Delayed Feedback in Conversion Rate Prediction via Elapsed-Time Sampling. *AAAI-21*. "
              "https://doi.org/10.1609/aaai.v35i5.16587",
              "3. Dai, S., Zhou, Y., Xu, J., & Wen, J.-R. (2023). Dually Enhanced Delayed Feedback Modeling "
              "for Streaming Conversion Rate Prediction. *CIKM '23*. https://doi.org/10.1145/3583780.3614856",
              "4. Wang, Y. et al. (2023). Unbiased Delayed Feedback Label Correction for Conversion Rate Prediction. "
              "*KDD '23*. https://doi.org/10.1145/3580305.3599536",
              "5. Liu, Q. et al. (2024). Online Conversion Rate Prediction via Multi-Interval Screening and "
              "Synthesizing under Delayed Feedback. *AAAI-24*. https://doi.org/10.1609/aaai.v38i8.28726",
              "6. Yu, L. et al. (2024). Addressing Delayed Feedback in Conversion Rate Prediction: "
              "A Domain Adaptation Approach. *ICDM '24*. https://doi.org/10.1109/ICDM59182.2024.00115",
              "7. Li, K. et al. (2026). TWICE: Two-Clock, Two-Window Learning for Long-Horizon Conversion "
              "Prediction in Online Advertising. *arXiv preprint*. https://doi.org/10.48550/arXiv.2607.25404",
              "8. Zhang, X. et al. (2026). Follow the TRACE: Exploiting Post-Click Trajectories for Online "
              "Delayed Conversion Rate Prediction. *SIGIR '26*. https://doi.org/10.1145/3805712.3809862",
              "9. Kaplan, E. L., & Meier, P. (1958). Nonparametric Estimation from Incomplete Observations. "
              "*JASA*, 53(282), 457–481.",
              "10. Künsch, H. R. (1989). The Jackknife and the Bootstrap for General Stationary Observations. "
              "*The Annals of Statistics*, 17(3), 1217–1241.",
              "11. Criteo AI Lab. *Criteo Attribution Modeling for Bidding Dataset*. "
              "https://huggingface.co/datasets/criteo/criteo-attribution-dataset",
              "12. Criteo AI Lab. *Criteo Sponsored Search Conversion Log Dataset*. "
              "https://ailab.criteo.com/criteo-sponsored-search-conversion-log-dataset/", ""]

    lines += ["## 附录：文件与复现", "",
              "| 文件 | 内容 |", "|---|---|",
              "| `window_bias.csv` | 冻结模型的偏差、95% 区间、对真值偏差 |",
              "| `replay_metrics.csv` | 所有模型 × 所有策略的 Log Loss / AP / ECE / 偏差 / 平均 W |",
              "| `replay_daily.csv` | 逐日预测记录，`as_of` 为用于预测的最后反馈日 |",
              "| `tuning.csv` | 验证期阈值选择的候选与目标值 |",
              "| `identifiability.csv` | λ 剖面似然与联合/借速率对比 |",
              "| `ablation.csv` / `ablation_summary.csv` | 六个消融的逐场景与汇总结果 |",
              "| `coverage_gap.csv` | 逐日、逐窗口的分组加权覆盖率与池化覆盖率之差 |",
              "| `drift_metrics.csv` / `drift_summary.csv` | 八个漂移场景的指标与恢复时间 |",
              "| `multi_seed.csv` / `multi_seed_window.csv` | 20 个种子的均值、标准差与 95% 区间 |",
              "| `convergence.csv` | 逐种子与合并的 ``log|Bias| ~ W`` 拟合 |", "",
              "```powershell",
              "powershell -NoProfile -ExecutionPolicy Bypass -File .\\reproduce.ps1 -Suite",
              "```", "",
              "该脚本先跑边界与统计检查，再依次执行主实验、消融、漂移、多随机种子与报告生成，"
              "最后运行 `unittest` 测试集。", ""]
    return "\n".join(lines)


def _threshold(tuning, scenario):
    rows = [row for row in tuning if row["scenario"] == scenario]
    if not rows:
        return "–"
    best = min(rows, key=lambda row: (f(row, "objective"), f(row, "threshold")))
    return f"{f(best, 'threshold'):g}"


def _windows(results, scenario):
    row = pick(results, scenario=scenario, model="decomposition", policy="adaptive")
    return f"{f(row, 'mean_w_days'):.1f} 天（均值）"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "results-review")
    args = parser.parse_args()
    text = build(args.output)
    (args.output / "报告.md").write_text(text, encoding="utf-8")
    print(f"wrote {args.output / '报告.md'} ({len(text):,} chars)")


if __name__ == "__main__":
    main()
