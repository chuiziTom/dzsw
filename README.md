# 延迟转化反馈建模

**数据说明：** 本仓库不含完整 Criteo 数据集。`samples/criteo-sample.tsv` 仅有 6 条格式样本，见 [样本说明](samples/README.md)。复现真实数据实验需从原始发布页下载完整数据，放入 `data/`。

预测点击后 ``W`` 天内是否会转化（标签时限 ``H = 14`` 天），并处理“点击已入账、转化还没回来”的右删失问题。仓库包含模型实现、可复现实验套件、单元测试与一份完整报告。

## 一条命令复现

用 **Python 3.13** 和 PowerShell，在工作区根目录运行：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\reproduce.ps1 -Suite
```

脚本依次执行：边界与统计检查（`--check-only`）→ 主实验（稳定/突变场景的冻结窗口对照与可识别性）→ 六个消融 → 八个漂移场景 → 20 个随机种子的窗口偏差与收敛拟合 → 由 CSV 重新拼装报告 → `unittest` 测试集。所有产物写入 `results-review/`，**不会覆盖** 原有的 `results/` 与 `results-criteo/`。

无网络时可用已缓存的 wheel：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\reproduce.ps1 -Suite -Offline -EnvironmentDir .venv
```

单独使用：`python -m delayed_feedback --config config.json --output results` 跑原 CLI（`--check-only` / `--criteo` 同理）；`python -m unittest discover -s tests -t .` 只跑测试（当前 53 个用例）。

## 目录

| 路径 | 内容 |
|---|---|
| `config.json` | 种子、时限、候选窗口、历史回看、覆盖阈值、等待成本、自助法参数 |
| `delayed_feedback/data.py` | 6 组流量生成器、延迟分布、8 种漂移场景、反馈入账 `History` |
| `delayed_feedback/models.py` | 朴素/成熟标签、离散生存、CVR–延迟分解、Chapelle 指数、ES-DFM 权重、覆盖率与窗口选择 |
| `delayed_feedback/replay.py` | 先预测后入账的流式回放、验证期冻结阈值调参、自适应窗 |
| `delayed_feedback/metrics.py` | Log Loss、AP（并列折叠）、10 桶 ECE、移动块自助法、指数衰减拟合 |
| `delayed_feedback/checks.py` | 边界、模型、覆盖率与策略的四类验收检查 |
| `delayed_feedback/plots.py` | 全部图（偏差、回放、消融、漂移、多种子、收敛、恢复） |
| `experiments/` | `run_main` / `run_ablation` / `run_drift` / `run_multiseed` / `build_report` |
| `tests/` | 生成器、删失似然、模型等价性、指标、回放与泄漏防护的单元测试 |
| `results-review/` | 本次升级的全部产物与 [报告](results-review/报告.md) |
| `results/` · `results-criteo/` | 原有合成实验与真实数据实验的结果（保留未动） |

`results-review/` 里每个数字都能回到一张 CSV：`window_bias.csv`（冻结窗口偏差与 95% 区间）、`replay_metrics.csv`（模型 × 策略）、`replay_daily.csv`（逐日预测与 `as_of`）、`tuning.csv`（阈值候选）、`identifiability.csv`（λ 剖面似然）、`ablation*.csv`、`coverage_gap.csv`（分组加权 vs 池化覆盖率）、`drift_*.csv`、`multi_seed*.csv`、`convergence.csv`。报告 20 节的正文全部由 `build_report.py` 从这些文件回读生成，不存在手写数字。

概率与偏差在 CSV 中以 0–1 的概率单位记录，图上偏差为百分点。`policy` 取固定 W 的天数或 `adaptive`；`replay_daily.csv` 的 `as_of` 是当日预测可用的最后反馈日，`scored_n=0` 表示该日点击尚未成熟。

## 方法范围（避免过度声明）

| 名称 | 实现 | 与文献的关系 |
|---|---|---|
| Naive | 直接把窗内未转化当负样本 | 基线 |
| Mature Label | 只用已满 ``H`` 天的成熟队列 | 基线 |
| Discrete Survival | Kaplan–Meier 型非参数风险，风险集截断到观察窗 | 标准离散生存分析 |
| CVR–Delay Decomposition | ``p·G(W)`` 矩估计 + 借成熟队列的延迟 CDF | 等价于 Chapelle 的分解式 |
| Chapelle Exponential | 截断指数 `g(d)`，λ 在**成熟锚点**上剖面拟合 | 复现 Chapelle (2014) 的参数族与似然，不是全文复现；窗口很小时 λ 与 ``p`` 不可分辨，`identifiability.csv` 给出剖面似然的平坦度量化 |
| ES-DFM Weighted | 去重后的重要性权重 ``w(1)=1/G(ã)``、``w(0)=prn``，不动点求解 | 复现 Yang et al. (AAAI-21) 的**重加权机制**；论文的重复正样本插入、三个神经网络头未实现，故不称“复现论文模型” |
| ULC Group | 反事实截止时间标签 + 组×年龄假负例校正表 | Wang et al. (KDD-23) 的反事实标签校正机制的表格化近似；不含原论文神经网络和嵌入迁移 |
| DDFM Group | 新观测流 + 延迟正例/成熟负例重复流，估计两个软标签权重并融合 | Dai et al. (CIKM-23) 双估计器机制的分组表近似；不含原论文共享底层神经网络 |
| Proposed | 按当前流量构成加权的覆盖率 ``Ĝ(W)=Σ_g n_g p_g G_g(W)/Σ_g n_g p_g``（延迟 PMF 与组 CVR 两级收缩）+ 冻结阈值的自适应窗口 | 本作业的轻量级窗口策略改进；不主张为首创延迟分解算法 |

## 近年方法补充（2022–2026）

本次扩展将两篇 2023 年直接相关论文纳入实验对照：

- **ULC (KDD 2023)**：反事实截止时间标签校正，新增 `ulc_group`。
- **DDFM (CIKM 2023)**：新观测流与重复反馈流的双估计机制，新增 `ddfm_group`。

二者均为六组表格预测器上的机制级近似，不是原论文神经网络完整复现。

另将 MISS (AAAI 2024)、DelayAdapter (ICDM 2024)、TWICE (2026 arXiv) 和 TRACE (SIGIR 2026) 纳入相关工作讨论。MISS 的多区间筛选与合成器、DelayAdapter 的域适应、TWICE 的双时钟条件似然、TRACE 的点击后行为轨迹，均代表近年研究方向；但当前项目缺少相应模型结构或行为序列，故不把它们冒充为已完成实验。

## 近年参考文献

- Dai et al. (2023), Dually Enhanced Delayed Feedback Modeling for Streaming Conversion Rate Prediction, CIKM 2023. https://doi.org/10.1145/3583780.3614856
- Wang et al. (2023), Unbiased Delayed Feedback Label Correction for Conversion Rate Prediction, KDD 2023. https://doi.org/10.1145/3580305.3599536
- Liu et al. (2024), Online Conversion Rate Prediction via Multi-Interval Screening and Synthesizing under Delayed Feedback, AAAI 2024. https://doi.org/10.1609/aaai.v38i8.28726
- Yu et al. (2024), Addressing Delayed Feedback in Conversion Rate Prediction: A Domain Adaptation Approach, ICDM 2024. https://doi.org/10.1109/ICDM59182.2024.00115
- Li et al. (2026), TWICE: Two-Clock, Two-Window Learning for Long-Horizon Conversion Prediction in Online Advertising, arXiv:2607.25404. https://doi.org/10.48550/arXiv.2607.25404
- Zhang et al. (2026), Follow the TRACE: Exploiting Post-Click Trajectories for Online Delayed Conversion Rate Prediction, SIGIR 2026. https://doi.org/10.1145/3805712.3809862

## 主要结论（seed 20261115）

| 场景 / 模型 | 平均 W | 偏差（对真值） | Log Loss | AP | ECE |
|---|---:|---:|---:|---:|---:|
| stable · naive | 1 | −6.63pp | 0.34542 | 0.1546 | 0.0663 |
| stable · decomposition | 1 | +0.39pp | 0.28689 | 0.1538 | 0.0058 |
| stable · decomposition | 14 | −0.04pp | 0.28571 | 0.1578 | 0.0019 |
| stable · decomposition adaptive | 3.00 | +0.08pp | 0.28606 | 0.1575 | 0.0022 |
| abrupt · naive | 1 | −12.58pp | 0.58298 | 0.2014 | 0.1258 |
| abrupt · decomposition adaptive | 5.33 | −3.46pp | 0.39948 | 0.2186 | 0.0346 |
| abrupt · decomposition | 14 | −2.03pp | 0.39175 | 0.2243 | 0.0203 |

要点：删失校正把 1 天窗口的偏差从 −6.6pp 压到 +0.4pp，同时 Log Loss 降 0.059；窗口拉满后它主要变成降方差。自适应窗把平均等待降到 3 天（稳定）/ 5.3 天（突变），但**没有**超过事后挑选的最优固定窗——固定窗的最优值使用了未来信息。20 个种子上朴素估计的 ``|Bias|`` 随 W 单调衰减，每日约 ×0.839（R² = 0.963），这是该生成过程下的经验速率，不是普遍定律。漂移场景的最强失效为 `abrupt` 峰值 8.53pp、半恢复 7 天。

## 真实数据实验

入口为 [Criteo Attribution Modeling for Bidding Dataset](https://huggingface.co/datasets/criteo/criteo-attribution-dataset)（CC BY-NC-SA 4.0）。把完整压缩包放到 `data/criteo_attribution_dataset.tsv.gz`（653,015,824 字节，按发布方 SHA-256 校验；`results-criteo/run.json` 记录了本机实测的校验值）后运行：

```powershell
& .\.venv\Scripts\python.exe -m delayed_feedback --criteo .\data\criteo_attribution_dataset.tsv.gz
```

默认输出 `results-criteo`。该数据集**只记录曝光时间**，因此在发生点击的曝光行上用曝光时间近似点击时间，这是一个明确的代理变量假设；标签时限用 7 天，时间划分与入账规则见报告。Criteo Sponsored Search Conversion Log 提供真实点击时间，但本环境没有该档案，因此真实数据结论只限 Attribution，不与合成结论混合陈述。

## 已知局限

单一延迟分布族、6 个分组常值预测器（PR-AUC 只反映组间排序）、``G`` 一律从成熟队列借用（可错的迁移假设）、窗口只能取 8 个离散候选（因此覆盖率的小幅改进会被阈值网格吸收）、真实日志只有一份历史因而无法做多种子重复抽样。
