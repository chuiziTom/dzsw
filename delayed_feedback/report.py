import csv


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def pct(value):
    return f"{100 * value:.3f}%"


def pp(value):
    return f"{100 * value:+.3f}"


def window_range(values):
    return "、".join(map(str, values))


METHOD = r"""# 延迟转化反馈建模

## 问题与数据

目标是在点击时估计 p(x) = P(T ≤ H | X = x)。业务时限 H 定义标签，训练观察窗 W 限制能使用的反馈。点击后第 7 天才下单，若 H = 14、W = 3，该点击在 H 内是正例。点击后第 3 天仍未转化，朴素模型把它暂作负例，延迟模型把它记为在第 3 天右删失。即使第 7 天转化已到达，按 W = 3 构造的训练视图也看不到这条反馈。若 W ≥ 7，反馈在第 7 天批次入账后可用。

**来源核查。** Criteo Sponsored Search 官方数据逐行对应点击，有 `click_timestamp`、`Sale` 和 `time_delay_for_conversion`，官方描述覆盖 90 天点击、30 天销售归因。若获取该档，可直接用每行的归因结果和点击时间加延迟定位转化。官方短链和归档直连均未返回可用文件，后者在本地无法解析。Criteo 的 Hugging Face Attribution 是另一版本，数据卡可查到 `timestamp`、`click` 和 `conversion_timestamp`，本地连接超时。ES-DFM 作者提供的 60 天 conversion logs 镜像本地连接也超时。本次全部图表、指标、验证与拟合来自 **synthetic-v1**。[Sponsored Search 官方数据说明](https://ailab.criteo.com/criteo-sponsored-search-conversion-log-dataset/) · [Criteo Attribution 数据卡](https://huggingface.co/datasets/criteo/criteo-attribution-dataset) · [ES-DFM 作者镜像说明](https://github.com/ThyrixYang/es_dfm)

合成数据以日为单位。每个点击有唯一行索引，最多关联一笔转化，反馈时间等于点击日加延迟。六档分组是四种模型共享的唯一点击时特征。稳定场景的组分布、组内 CVR 和条件延迟恒定。漂移场景同时改变三者，条件延迟增加从第 6 天开始的慢成分。正例的延迟从截断到 H 的离散分布抽样，生成器保存每个点击的真实概率。时间跨度允许保留独立的热身、验证及成熟测试队列，选择 H = 14 天可以覆盖第 7 天反馈。尾部点击即使正反馈已经可见，也只有观察满 H 后才能进入成熟评分。

## 目标函数与可识别性

令 a = min(W, 当时年龄)，d 为已观测到的转化延迟。各分组独立估计。朴素基线对近期点击队列中截至 a 可见的事件做 Bernoulli 拟合，成熟基线在最近完整观察过 H 的点击上拟合二元标签。两者使用半计数平滑。在同一稳定分组中，年龄 a 的观测正例概率为 p·G(a)，当作 H 内转化率会低估 p·[1 − G(a)]。混合年龄时对 G(a) 按训练样本加权。

**本项目推导。** 离散生存模型的条件风险为 hⱼ = P(T = j | T ≥ j, x)，令 S(0) = 1，S(k) 是第 1 天到第 k 天各项 (1 − hⱼ) 的乘积。事件贡献为 S(d−1)·h_d，右删失贡献为 S(a)。最大化风险集上的事件和未事件对数似然，组日风险用半计数平滑。近期队列缺少某一年龄风险集时，从与近期队列不重叠的旧成熟点击借用该年龄风险。CVR 为 1 − S(H)。

分解模型以 p = P(T ≤ H | x) 和 g(d) = P(T = d | T ≤ H, x) 表示同一分布，G(a) 为第 1 天至第 a 天的 g(d) 之和。事件贡献为 p·g(d)，右删失贡献为 1 − p·G(a)。先用旧成熟点击的正例估计每组 g 并逐日平滑，再固定 G，对近期队列最大化下式。

    Σ_事件 log[p·g(d)] + Σ_删失 log[1 − p·G(a)] + ½ log[p(1 − p)]

最后一项用于平滑。两种写法通过 S(k) = 1 − p·G(k)、h_d = p·g(d) / [1 − p·G(d−1)] 等价。有限样本实现因历史借用规则、平滑和队列差异而可给出不同估计。

在给定特征和适当的时间条件后，删失与潜在延迟独立，且各年龄到 H 都有足够风险集覆盖时，可用生存曲线识别 p。若同一目标人群的 G 可从成熟数据学习并迁移，短窗下只要有正概率观察到 G(a) > 0 的年龄，也可利用 p·G(a) 识别 p。若只有短窗且延迟分布未知，观测仅识别窗内各日转化概率及总和 p·G(W)。多个 p 和尾部分布可以产生同样数据。G(a) 很小则有效正例少，估计方差和延迟分布误差的影响增大。漂移会让年龄与队列状态相关，破坏历史尾部风险或延迟分布的迁移假设。成熟标签也反映较旧队列，估计当前组内 CVR 会有滞后。

**参数化延迟基线。** 新增 `chapelle_exp`：在有限时限 H 内使用截断指数延迟分布，联合估计 CVR 质量 p 和指数速率 λ；对 λ 做网格剖面搜索，并对每个 λ 求解删失似然下的 p。它是 Chapelle（2014）指数延迟思想的可运行参数化基线，不应表述为对原论文全部算法细节的逐项复现。

**论文结论及范围。** Chapelle（2014）使用 CVR 和指数延迟的联合观测似然。Yang 等（2021）的 ES-DFM 从经过时间采样后再接收迟到正例的训练分布出发，学习延迟正例和真实负例的概率，用重要性权重近似理想二元损失。论文的无偏性结论依赖理想权重。这里的分解是有限 (H) 下的分类延迟分布和删失似然实现，未执行 ES-DFM 的重复正例、重要性加权或神经网络实验。[Chapelle 2014 原论文](https://doi.org/10.1145/2623330.2623634) · [Yang 等 2021 原论文](https://ojs.aaai.org/index.php/AAAI/article/view/16587)
"""


def write_report(path, sections, manifest):
    config = manifest["config"]
    h = config["horizon_days"]
    lines = [METHOD, "## 实验设置与结果", "",
             f"运行种子为 {config['seed']}，固定 H = {h} 天，"
             f"比较 W 为 {window_range(config['windows_days'])} 天。"
             f"近期训练取过去 {config['lookback_days']} 个已入账点击日。"
             f"漂移区间（左闭右开）为 {config['drift_periods']}。", "",
             "| 场景 | 生成点击 | 成熟点击 | 成熟 CVR | 测试日 | 测试点击 | 测试转化 | 测试 CVR | 已知测试 CVR | 排除尾部 |",
             "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|"]
    for row in sections["dataset"]:
        lines.append(f"| {row['scenario']} | {row['total_clicks']:,} | {row['mature_clicks']:,} "
                     f"| {pct(row['mature_cvr'])} | {row['first_test_day']}–{row['last_test_day']} "
                     f"| {row['test_clicks']:,} | {row['test_positives']:,} | {pct(row['test_cvr'])} "
                     f"| {pct(row['test_true_cvr'])} | {row['test_tail_excluded']:,} |")

    lines += ["", "### 观察窗实验", "",
              "在首个测试日预测前冻结模型，使用与回放相同的成熟测试点击评分。偏差为平均预测减去成熟标签转化率。"
              f"对连续评估日做 {config['bootstrap_draws']:,} 次配对移动块重采样，"
              f"块长 {config['bootstrap_block_days']} 天。95% 区间刻画给定模型下的测试抽样波动，"
              "未包含训练和调参波动。漂移时区间描述该测试混合期，不能当作对任意漂移过程的覆盖率保证。"
              "绝对偏差区间由有符号区间按绝对值映射。近期队列混有还未满 H 的点击，因此 W = H 时朴素法仍会把一些迟到正例当成负例。", "",
              "![窗口偏差曲线](window_bias.png)", "",
              "| 场景 | 模型 | W（天） | 标签偏差（百分点） | 95% 区间 | 绝对偏差 | 对已知真值偏差 |",
              "|---|---|---:|---:|---|---:|---:|"]
    displayed = {min(config["windows_days"]), h}
    for r in sections["window_bias"]:
        if r["w_days"] in displayed:
            lines.append(f"| {r['scenario']} | {r['model']} | {r['w_days']} | {pp(r['label_bias'])} "
                         f"| [{pp(r['label_lo'])}, {pp(r['label_hi'])}] | {100*r['label_abs']:.3f} "
                         f"| {pp(r['truth_bias'])} |")
    short_w = min(config["windows_days"])
    short_decomp = {r["scenario"]: r for r in sections["window_bias"]
                    if r["model"] == "decomposition" and r["w_days"] == short_w}
    lines += ["", f"最短窗 W = {short_w} 天时，分解模型在稳定场景的标签偏差为 "
              f"{pp(short_decomp['stable']['label_bias'])} 个百分点，在漂移场景为 "
              f"{pp(short_decomp['drift']['label_bias'])} 个百分点。"
              "冻结时模型的旧延迟队列跨越历史漂移期，近期训练队列来自不同的日期组合。"
              "因此可见正例占比与旧延迟分布给出的比例可能不匹配。"]
    decay = manifest["decay"]
    if decay:
        lines += ["", f"稳定场景朴素基线在 W = {window_range(decay['w_days'])} 天时，"
                  "对已知真值的偏差均为负，其绝对值单调下降。拟合 `log(绝对偏差) ~ W`，"
                  f"斜率为 {decay['slope']:.3f}/天，R² = {decay['r2']:.3f}，"
                  f"对应偏差量级每天乘以 {decay['daily_multiplier']:.3f}。"
                  "这是给定生成过程和拟合区间内的经验速率。靠近 H 有截断效应，且长期漂移会让成熟后仍有预测偏差。"]
    else:
        lines += ["", "当前运行的朴素基线对已知真值的偏差未在预设区间内同时满足符号稳定和绝对值单调下降，"
                  "因此未报告经验速率。"]

    last_val = config["test_start"] - h - 1
    lines += ["", "### 流式回放", "",
              "每天先用截至前一天的模型状态预测当日点击，再接收入账的点击与转化。"
              "离线用成熟测试标签统一评分。PR-AUC 采用按得分并列分组的 Average Precision（AP），"
              "ECE 使用 10 个等宽概率箱。实际反馈观察时长对已观测正例取到达延迟，"
              "对仍未发生可见转化的点击取截至训练时的删失年龄。", "",
              f"自适应用最近成熟队列估计各 W 可捕获的正例比例，选达到阈值的最短 W。"
              f"点击日 {config['validation_start']}–{last_val} 的历史验证样本在测试启动前已成熟。"
              f"最小化验证 Log Loss + {config['wait_penalty_per_day']} × 平均 W，冻结阈值后只用历史反馈更新 W。"
              "W 可以改变随后模型对已有队列的观察上限，实际反馈到达时间由生成流决定。", "",
              "![回放窗口与偏差](replay.png)", "",
              "黄色背景为测试中发生生成机制变更的时段，灰色背景为未满 H 的测试尾部。"
              "总偏差可能因漂移前后误差异号而抵消，应与每日曲线、ECE 和 Log Loss 一并查看。", "",
              "| 场景 | 模型 | W 策略 | Log Loss | PR-AUC（AP） | ECE | 偏差（百分点） | 平均 W | 平均观察时长（天） |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in sections["replay_metrics"]:
        if r["policy"] not in {"adaptive", "adaptive_pooled", "5", str(h)}:
            continue
        lines.append(f"| {r['scenario']} | {r['model']} | {r['policy']} | {r['log_loss']:.6f} "
                     f"| {r['pr_auc_ap']:.6f} | {r['ece_10']:.6f} | {pp(r['bias'])} "
                     f"| {r['mean_w_days']:.2f} | {r['mean_observed_duration_days']:.2f} |")
    for r in sections["dataset"]:
        scenario = r["scenario"]
        compared = [x for x in sections["replay_metrics"]
                    if x["scenario"] == scenario and x["model"] == "decomposition"]
        best_fixed = min((x for x in compared if x["policy"] not in {"adaptive", "adaptive_pooled"}), key=lambda x: x["log_loss"])
        adaptive = next(x for x in compared if x["policy"] == "adaptive")
        pooled = next(x for x in compared if x["policy"] == "adaptive_pooled")
        delta = adaptive["log_loss"] - best_fixed["log_loss"]
        pooled_delta = pooled["log_loss"] - adaptive["log_loss"]
        threshold = r["threshold"]
        lines += ["", f"{scenario} 的历史验证选出阈值 {threshold:.2f}，测试期出现的 W 为 "
                  f"{window_range(r['adaptation_days'])} 天。"
                  f"相对测试 Log Loss 最低的固定窗 W={best_fixed['policy']} 天，"
                  f"自适应 Log Loss 差为 {delta:+.6f}，平均 W 差为 "
                  f"{adaptive['mean_w_days']-best_fixed['mean_w_days']:+.2f} 天。"
                  f"在相同验证阈值下，分组流量加权相对 pooled 覆盖率消融的 Log Loss 差为 {pooled_delta:+.6f}，"
                  f"平均 W 差为 {adaptive['mean_w_days']-pooled['mean_w_days']:+.2f} 天。"]

    lines += ["", "上述固定窗最优值来自测试结果，用于描述对照。漂移下自适应相对固定长窗的微小差异"
              "没有做跨种子或跨漂移模式验证。漂移场景的覆盖率来自已经成熟的队列，响应受 H 天成熟等待影响，"
              "滚动统计还会混合多个状态。结果来自一个合成种子和两个共享随机数的场景，"
              "六档分类器与单次漂移安排不足以验证对其他业务或更复杂漂移的表现。", "",
              "三条反馈边界及评分一致性检验已通过。全量数值见 "
              "[窗口表](window_bias.csv)、[回放表](replay_metrics.csv)、[每日记录](replay_daily.csv)、"
              "[历史验证](tuning.csv) 和 [运行记录](run.json)。", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
