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


def num(value, digits=6):
    if value is None:
        return "–"
    return f"{value:.{digits}f}"


METHOD = r"""# 延迟转化反馈建模：从右删失样本到自适应观察窗口

## 1. 研究背景

在展示广告与电商推荐中，CVR 模型在**点击发生的那一刻**就要给出 ``p(x) = P(T <= H | x)``，其中 ``T`` 是点击到转化的延迟（天），``H`` 是业务定义的归因时限。训练数据却是**流式到达**的：一次点击在第 1 天只有一个"尚未转化"的标记，真正的转化可能在第 3、7 甚至第 20 天到达。如果把"当下未转化"直接当成负例，训练标签就系统性地偏向负类，模型低估 CVR；如果一直等到每个样本都成熟，模型又会错过最新的流量结构。这个"标签准确性 vs 模型新鲜度"的取舍，是延迟反馈问题的核心。

本项目的科学问题可以拆成五个可检验的子问题：

1. 未观察到转化的样本在什么条件下是**真负例**，在什么条件下只是**右删失**？
2. 朴素处理低估 CVR 的幅度如何随观察窗口 ``W`` 变化，收敛速率是多少？
3. 生存分析与"强度—延迟分解"两种写法在什么条件下给出同一估计？
4. 流量结构或延迟分布发生漂移时，如何用**已成熟的历史**自适应选择观察窗口，同时不使用未来信息？
5. 在线流式反馈下，一个"先预测、后接收反馈"的回放能否正确处理迟到的转化？

## 2. 问题定义

对一次点击 ``x``，记潜在延迟 ``T``（天），标签时限 ``H``。真实标签为 ``y = 1{T <= H}``，目标量 ``p(x) = P(y = 1 | x)``。训练时只允许使用点击后 ``W`` 天内的反馈，``W <= H``。点击在训练时刻的"年龄"为 ``a``，实际可用年龄 ``a~ = min(a, W)``。

定义三个量：

- 事件指示 ``y~ = 1{T <= a~}``：在观察窗内确实看到了转化；
- 延迟分布 ``g(d) = P(T = d | T <= H, x)``，累计 ``G(k) = sum_{d<=k} g(d)``；
- 覆盖率 ``G(a~)``：一次会在 ``H`` 内转化的点击，其转化在 ``a~`` 天内可见的概率。

于是

    P(y~ = 1 | x) = p(x) * G(a~),      P(y~ = 0 | x) = 1 - p(x) * G(a~).

**可识别性。** 若只用一个固定年龄 ``a~``，上式只识别乘积 ``p * G(a~)``，``p`` 与尾部延迟不可分辨。当同一人群存在多个年龄 ``a~ = 1..W`` 且 ``G`` 已知或可从成熟数据迁移时，``p`` 才可识别。这正是本项目所有方法的分水岭：**能否、以及如何获得 ``G``**。

## 3. 数学推导

### 3.1 右删失似然

一次点击的对数似然（``g`` 已知时不依赖 ``g`` 的具体形式）：

    L(p) = sum_{events} log[ p * g(d) ] + sum_{censored} log[ 1 - p * G(a~) ].

对 ``p`` 求导并令其为零：

    score(p) = sum_{events} 1/p - sum_{censored} G(a~) / [1 - p G(a~)] = 0.

``score`` 在 ``p`` 上严格递减（``events >= 1`` 时二阶导为负），所以二分法可精确求解，本项目即如此实现。**注意**：把所有"未转化"都当成负例，等价于用 ``events / n`` 当 ``p``，而它的期望是 ``p * E[G(a~)]``，因此朴素估计的偏差为

    Bias_naive = p * (E[G(a~)] - 1) = -p * (1 - E[G(a~)]),

恒为负，且 ``E[G(a~)]`` 随 ``W`` 增大而增大，故 ``|Bias|`` 随 ``W`` 单调收缩——这是第 7 节实证曲线的理论骨架。

### 3.2 生存分析与分解的等价条件

离散时间生存模型用条件风险 ``h_d = P(T = d | T >= d, x)``，生存函数 ``S(k) = prod_{d<=k} (1 - h_d)``。事件贡献 ``S(d-1) h_d``，右删失贡献 ``S(a~)``。

分解模型用 ``(p, g)`` 参数化同一分布。两者逐点相等当且仅当

    S(k) = 1 - p * G(k),      h_d = p * g(d) / [1 - p * G(d-1)].

也就是说：**生存模型是分解模型在"用非参数风险代替参数化延迟"时的重参数化**。有限样本下二者仍会分歧，来源有四：(i) 尾部风险 ``d > W`` 无数据，生存模型必须外推（本项目从更旧的成熟队列借用 ``h_d``），(ii) ``g`` 的平滑方式不同，(iii) 分解模型固定 ``g`` 后只估计 ``p``，方差更小，(iv) 队列不同。本项目把这一分歧做成可测量对象，而不是假设它为零。

### 3.3 有限窗指数延迟（Chapelle 型）

设 ``T | T <= H ~ TruncExp(l)``，即 ``g(d) = (e^{-l(d-1)} - e^{-ld}) / (1 - e^{-lH})``，累计为 ``G(k) = (1 - e^{-lk}) / (1 - e^{-lH})``。Chapelle (2014) 对 ``(p, l)`` 做联合极大似然。

**本项目的关键判断。** 当 ``W`` 很小（例如 ``W = 1``）时，``(p, l)`` 只能通过乘积 ``p * G(1)`` 识别，联合似然在 ``l`` 方向上是平的，估计结果由 ``p`` 的弱先验与参数边界决定。我们在 `identifiability.csv` 中量化了这一点（见 9.3）：窗口很小时 λ 的剖面似然在整条网格上几乎不变，联合 MLE 退化到与朴素估计接近的数值，只有 ``W`` 足够大之后剖面才出现真正的峰值。因此本项目的主对照 `chapelle_exp` **从成熟历史估计指数速率 ``l``，再用删失似然估计 ``p``**，这与"从历史借用延迟形状"的分解模型保持同一信息假设，从而把比较对象隔离为"参数化延迟 vs 非参数延迟"。联合 MLE 仍以 `chapelle_joint` 保留，仅用于展示不可识别性，**不参与主排名**。

### 3.4 分组加权的自适应窗口（本项目的改进）

历史延迟覆盖率的朴素做法是池化：

    G_pooled(W) = sum_g e_g(<=W) / sum_g e_g

它假设当前流量结构与历史一致。若各组 CVR 与延迟不同而流量结构变化，池化覆盖率会系统性偏离当前点击的真实覆盖。改进写法按**当前流量结构加权**：

    G_hat(W) = sum_g n_g^recent * p_g^hat * G_g(W) / sum_g n_g^recent * p_g^hat,

其中 ``n_g^recent`` 是近期窗口内第 ``g`` 组的点击数（点击时即可知，无未来信息），``p_g^hat`` 与 ``G_g`` 来自已成熟队列。``p_g`` 作为权重是必要的：覆盖率是"转化事件"的覆盖比例，而各组的转化密度不同。

小样本稳定性通过两层收缩实现：

    G_g = (e_g + k_d * G_pooled) / (n_g + k_d),   k_d = 20 伪转化
    p_g = (e_g^H + k_p * p_pooled) / (n_g^mature + k_p),  k_p = 50 伪点击

窗口策略：在候选窗 ``W in {1,2,3,5,7,10,13,14}`` 中选**达到覆盖阈值 ``t`` 的最短窗**。阈值 ``t`` 由历史验证集选择，目标为

    min_t  LogLoss_val(t) + c * mean(W_val(t)),   c = 0.0004 / 天

``c`` 把"多等一天"折算成对数损失的等价代价，对应第 6 节消融 6。阈值在测试开始日一次性冻结，之后每个测试日只用已成熟历史重新计算覆盖率与 ``W``，因此窗口会随漂移调整，但永远不读未来。

### 3.5 ES-DFM 的重要性加权与本项目的化简

Yang 等 (2021) 的 ES-DFM 在 elapsed-time sampling 分布 ``q`` 下训练：点击到达时先作为负例入账，转化迟到时再**插入一条正例副本**。于是

    q(y=1) = p / (1 + pdp),   q(y=0) = (p0 + pdp) / (1 + pdp),   pdp = p * (1 - G(e)),

重要性权重为 ``w(1) = 1 + pdp``、``w(0) = prn = p0 / (p0 + pdp)``，即"提升真正例、压低观测负例"，用两个辅助分类器 ``f_dp``、``f_rn`` 估计。本项目的数据流是**一行一点击、不插入副本**，此时与上式等价的无偏权重对为

    w(1) = 1 / G(a~),        w(0) = prn = (1 - p) / (1 - p G(a~)),

因为非副本分布下 ``q'(1) = p G(a~)``、``q'(0) = 1 - p G(a~)``，直接要求 ``q'(1) w(1) = p``、``q'(0) w(0) = 1 - p`` 即得上式。``prn`` 恰是"观察到未转化"条件下的真负例后验，与原论文的 ``prn`` 同名同义。

本项目的 `esdfm_weighted` 因此是**同一重要性加权机制在表格型分组预测器上的实现**：延迟 CDF 从成熟历史获得，``p`` 由加权对数损失的定点迭代求解（初值取朴素估计）。它**不是**原论文的三头神经网络 + 时间分布采样设计的复现，报告与表格中一律如此标注。

## 4. 右删失机制与数据边界

合成数据以"日"为最小单位：

- 反馈时间 = 点击日 + 延迟日；第 ``d`` 天的转化在**第 ``d`` 天批次**入账，因此回放在第 ``t`` 天先预测、再 ``ingest(t)``。
- 未转化点击的延迟标记为 ``H + 1``，永远不会进入任何观察窗。
- 训练视图由 ``W`` 截断：``visible = sales * 1{d <= min(age, W)}``，即使真实转化已到达，``d > W`` 的反馈在该视图内也不可见。这正是"按时限观察"的建模假设，而非"数据缺失"。
- 尾部点击（``day + H > last_day``）即使正反馈已到达，也不进入成熟评分集，只参与回放。

三个边界由 `checks.verify_boundaries()` 用手工构造的事件流锁定：反馈只在到达后可 见、迟到反馈在 ``W`` 处右删失、正例已可见但未满 ``H`` 时仍被排除。

## 5. 方法清单

| 方法 | 使用的信息 | 处理删失的方式 |
|---|---|---|
| `naive` | 窗内事件 | 不处理，未转化即负例 |
| `mature` | 已满 ``H`` 的队列 | 只训练成熟样本，估计陈旧 |
| `chapelle_exp` | 窗内事件 + 历史指数延迟 | 删失似然，参数化 ``G`` |
| `survival` | 窗内风险集 | 离散风险的非参数估计 + 尾部借用 |
| `decomposition` | 窗内事件 + 历史分组延迟 | 删失似然，非参数 ``G`` |
| `esdfm_weighted` | 同上 | ES-DFM 重要性加权 |
| `proposed` | 上述 + 当前流量结构加权的自适应 ``W`` | 同上，窗口动态 |

## 6. 消融设计

| 实验 | 去掉的组件 | 对照 |
|---|---|---|
| A1 | 延迟分布校正 | `naive` vs `decomposition`（同 ``W``） |
| A2 | 全部成熟历史 | `decomposition_windowed`（只用窗内可见事件估计 ``G``） |
| A2b | 与近期队列不重叠的旧成熟队列 | `decomposition_local`（用近期队列的成熟部分估计 ``G``） |
| A3 | 分组延迟分布 | `decomposition_pooled_delay`（各组共享池化 ``G``） |
| A4 | 当前流量结构加权 | `adaptive_pooled`（覆盖率池化，同阈值选择） |
| A5 | 自适应窗口 | 固定 ``W = H`` |
| A6 | 等待成本惩罚 | ``c = 0`` 时的阈值选择 |
"""


def write_report(path, sections, manifest):
    """Compact report for a single run (kept for the legacy CLI entry points)."""
    config = manifest["config"]
    h = config["horizon_days"]
    lines = [METHOD, "## 8. 本次运行", "",
             f"运行种子 {config['seed']}，固定 H = {h} 天，候选窗口 "
             f"{window_range(config['windows_days'])} 天，近期训练取过去 "
             f"{config['lookback_days']} 个已入账点击日。", "",
             "| 场景 | 生成点击 | 成熟 CVR | 测试点击 | 测试转化 | 测试 CVR | 已知测试 CVR |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for row in sections["dataset"]:
        lines.append(f"| {row['scenario']} | {row['total_clicks']:,} | {pct(row['mature_cvr'])} "
                     f"| {row['test_clicks']:,} | {row['test_positives']:,} | {pct(row['test_cvr'])} "
                     f"| {pct(row['test_true_cvr'])} |")
    lines += ["", "![窗口偏差曲线](window_bias.png)", "",
              "| 场景 | 模型 | W | 标签偏差（pp） | 95% 区间 |",
              "|---|---|---:|---:|---|"]
    displayed = {min(config["windows_days"]), h}
    for row in sections["window_bias"]:
        if row["w_days"] in displayed:
            lines.append(f"| {row['scenario']} | {row['model']} | {row['w_days']} "
                         f"| {pp(row['label_bias'])} | [{pp(row['label_lo'])}, {pp(row['label_hi'])}] |")
    lines += ["", "![回放](replay.png)", "",
              "| 场景 | 模型 | 策略 | Log Loss | AP | ECE | 偏差（pp） | 平均 W |",
              "|---|---|---|---:|---:|---:|---:|---:|"]
    for row in sections["replay_metrics"]:
        if row["policy"] not in {"adaptive", "adaptive_pooled", str(h), "1"}:
            continue
        lines.append(f"| {row['scenario']} | {row['model']} | {row['policy']} "
                     f"| {row['log_loss']:.6f} | {num(row['pr_auc_ap'])} | {row['ece_10']:.6f} "
                     f"| {pp(row['bias'])} | {row['mean_w_days']:.2f} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
