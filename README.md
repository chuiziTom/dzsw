# 延迟转化反馈下的在线 CVR 预测方法研究

基于 Chapelle DFM、DDFM 与 MISS 的对比分析；Vanilla 为朴素基线。研究分支 `research/focused-paper-comparison`，Draft PR #2；不修改或合并 main。

## 修复后结果

同一评价集：11064 次点击、972 次 30 天内转化，真实 CVR 8.79%。五个固定随机种子，均值 ± 标准差：

| 方法 | AUC ↑ | NLL ↓ | CVR 偏差（百分点） |
|---|---|---|---|
| vanilla | 0.5874 ± 0.0139 | 0.3940 ± 0.0077 | -6.95 |
| chapelle_dfm | 0.6808 ± 0.0075 | 0.2859 ± 0.0023 | +0.06 |
| ddfm | 0.6984 ± 0.0104 | 0.2782 ± 0.0025 | +1.90 |
| miss | 0.6774 ± 0.0238 | 0.3051 ± 0.0072 | -3.37 |

DDFM 的 AUC、AP 和 NLL 均值最好；Chapelle 的平均预测最接近真实 CVR。Chapelle 与 MISS 的 AUC 均值差异较小，五种子结果不足以据此宣称稳定优势。标准差重叠不是显著性检验。详见 [实验报告](results/实验报告.md) 与 [一致性检查](results/report_check.csv)。

## 本次方法修复

- **Chapelle-style DFM adaptation**：以事件密度与右删失联合似然同时优化神经 CVR 与正标量 λ，未到达转化不读取未来延迟。按天建模，在 30 天内条件截断；区别于原论文逻辑回归和特征相关非截断指数。
- **DDFM 重实现**：15 分钟原始记录、实际购买到达的正副本、30 天成熟负副本；历史原始记录保留。CVR 与辅助 tn/dp 使用独立编码器，整个辅助模型在线冻结；官方损失的 z₂ 原式保留，不截断。
- **MISS paper-based reimplementation**：保留五头和合成器训练逻辑，仅增加冷启动记录。在线开始时成熟池只有 1 条，合成器未训练；30 天头主要通过已到达正例得到训练，成熟负类不足。

## 数据与来源限制

使用现有公开镜像的 `data/raw/criteo_search_sample.csv`，66674 行经规范化去重和清理后得到 33298 点击、2652 转化、89.36 天；约为官方完整数据规模的 0.5%。上游抽样过程、原始镜像 URL 和初次下载日期无可验证记录。**数据来自公开镜像，原始镜像的完整来源链尚无法完全验证。**

2026-12-08 核验当前文件 SHA-256：`9baa3bf1141f5577469f0ac12d6cfd3723bb40eecef4ce41388109cc56f07a6a`。核验日期不是下载日期，哈希也不能证明与官方一致。原始数据不入库。`product_price` 有标签关联，已排除。不是完整官方 6.4GB 数据。

## 复现

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\reproduce.ps1
```

可用现有环境分别执行：

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -t .
.venv\Scripts\python.exe -m experiments.run_main --output validation/single --seeds 1
.venv\Scripts\python.exe -m experiments.run_main --output results --seeds 5
.venv\Scripts\python.exe -m experiments.build_report
```

首次需安装 `requirements.txt`，并将上述同一数据文件放在默认路径。`--raw` 可指定相同格式的本地 CSV；无法承诺未知镜像能重新下载。单种子输出单独保存，不覆盖最终五种子结果。

固定 30 天归因、15 分钟等待、MISS 1/7/14/21/30 天窗口、30 天预训练+30 天在线、6 小时批次；种子为 20261208–20261212。四法主网络结构、输入、学习率和主要更新预算一致，但 DDFM 独立辅助编码器额外增加参数及预训练成本。Trainer 名义 200 步按整轮实际执行 198 步，MISS 执行 200 步，沿用旧预算。

## 代码和产物

- `delayed_feedback/`：数据、反馈视图、四法、回放、指标与中文图。
- `tests/`：52 个用例，含联合删失估计、未来信息不变性、DDFM A–F 时序、辅助冻结和 MISS 冷启动。
- `experiments/`：主实验与报告生成；`pre_repair_metrics.csv` 是提交 474d696 的旧表，仅用于前后对照。
- `results/`：7 个 CSV、4 张中文 PNG、实验报告；旧实验结果已被重新生成。
- `results_run.json`：本次运行配置、数据哈希、共享评价掩码检查、各种子的正速率和 MISS 前几批诊断。

`freshness_hours` 实际为“训练池样本年龄中位数的批次平均值（小时）”。累计池会保留历史样本，DDFM 重复事件还会改变计数，不能据此证明实时性。标签等待字段也只是入口/名义窗口代理，首次入池不等于最终标签已成熟。

52 项测试通过；最终五种子×四法全部重跑，CSV、报告、评价集及图片检查见 `report_check.csv`。论文适配边界、冷启动和来源限制均在报告列明。
