# 延迟转化反馈建模

**数据说明：** 本仓库不含完整 Criteo 数据集。samples/criteo-sample.tsv 仅有 6 条格式样本；见 [样本说明](samples/README.md)。复现真实数据实验，请从原始发布页下载完整数据，再放入 data/。

使用 Criteo 真实日志评估 7 天内的转化概率，并提供 14 天时限的合成实验。实现朴素和成熟标签基线、离散时间生存模型、CVR–延迟分解模型，以及固定窗与自适应窗流式回放。

## 复现

在工作区使用 **Python 3.13** 和 PowerShell 运行一条命令，创建项目虚拟环境、安装锁定依赖、完成两种合成场景并触发边界验收。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\reproduce.ps1
```

当前工作区已缓存 Windows x64 的依赖 wheel。可在无网络时使用已实际验证的命令，从一个新的虚拟环境复现。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\reproduce.ps1 -Offline -EnvironmentDir .venv-final
```

若依赖已安装，可直接运行 `python -m delayed_feedback --config config.json --output results`。改配置时保证观察窗包含 H，且留出足够的热身、成熟验证及测试时间。单独执行三条边界检查用 `python -m delayed_feedback --check-only`。

## 文件

| 路径 | 内容 |
|---|---|
| `config.json` | 种子、时间窗、漂移区间、历史调参候选 |
| `delayed_feedback/data.py` | 数据生成器、分批事件流、反馈状态 |
| `delayed_feedback/models.py` | 四种模型及自适应窗口规则 |
| `delayed_feedback/replay.py` | 冻结窗口实验、历史调参和逐日回放 |
| [报告](results/报告.md) | 定义、似然、可识别性、实验结果与局限 |
| [窗口偏差曲线](results/window_bias.png) · [窗口数值](results/window_bias.csv) | 有符号与绝对偏差、95% 区间及合成真值对照 |
| [回放总表](results/replay_metrics.csv) · [每日记录](results/replay_daily.csv) · [回放图](results/replay.png) | 固定策略与自适应策略，日期、指标及观察时长 |
| [验证候选](results/tuning.csv) · [样本概况](results/dataset.csv) · [运行记录](results/run.json) | 历史阈值选择、转化率、执行环境和验收 |

概率与偏差在 CSV 中以 0 到 1 的概率单位记录，图上偏差单位为百分点。`policy` 为固定 W 的天数或 `adaptive`。`replay_daily.csv` 的 `as_of` 是用于当日预测的最后反馈日，`scored_n=0` 表示该日点击还未成熟，评分字段留空。`mean_observed_duration_days` 是建模时已经观察到的反馈时长，`mean_training_age_days` 是相应样本的点击年龄。

## 真实数据实验

真实数据入口使用 [Criteo Attribution Modeling for Bidding Dataset](https://huggingface.co/datasets/criteo/criteo-attribution-dataset)（CC BY-NC-SA 4.0）。请将完整压缩包下载到 `data/criteo_attribution_dataset.tsv.gz`，共 653,015,824 字节，请按发布方提供的 SHA-256 校验。下载完整数据并安装项目依赖后，可运行下列命令。

```powershell
& .\.venv-final\Scripts\python.exe -m delayed_feedback --criteo .\data\criteo_attribution_dataset.tsv.gz
```

默认输出到 `results-criteo`。查看 [真实数据报告](results-criteo/报告.md)、[偏差曲线](results-criteo/window_bias.png)、[流式回放](results-criteo/replay.png) 和 [运行记录](results-criteo/run.json)。数据只记录曝光时间，因此在发生点击的曝光上用曝光时间近似点击时间。真实数据使用 7 天标签时限，时间划分和反馈入账规则见报告。

原始合成实验使用程序生成的 synthetic-v1，其中稳定与受控漂移场景用于检验可识别性和偏差收敛速率。
