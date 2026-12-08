# 延迟转化反馈建模：Chapelle DFM、DDFM 与 MISS 的真实数据对比

本仓库是一份可复现的对比研究，不做新算法设计。它回答一个问题：在同一份真实的 Criteo Sponsored Search 点击流、同一套特征、同一个在线回放协议下，三类被广泛引用的延迟反馈方法实际表现差多少、差在哪里。

对比对象只有四个：

| 方法 | 出处 | 一句话 |
|---|---|---|
| Vanilla | 本文基线 | 只等 15 分钟，没转化就记 0，普通交叉熵 |
| Chapelle DFM | KDD 2014 | CVR 网络 + 截断指数延迟分布，未转化样本按右删失似然处理 |
| DDFM | CIKM 2023 | 新鲜记录与复制记录分开建模，用两个隐变量分别加权两路损失 |
| MISS | AAAI 2024 | 5 个窗口的预测头 + 轻量合成器，按窗口加权融合 |

## 主要结论（详见 `results/实验报告.md`）

5 个随机种子、6 小时批次、同一评价集（11064 次点击 / 972 次转化），四种方法共用同一套编码器与训练预算：

| 方法 | AUC | PR-AUC | NLL | CVR 偏差 (pp) |
|---|---|---|---|---|
| Vanilla | 0.5874 ± 0.0139 | 0.1171 ± 0.0083 | 0.3940 ± 0.0077 | -6.95 ± 0.07 |
| Chapelle DFM | **0.6804** ± 0.0103 | **0.1882** ± 0.0122 | **0.2852** ± 0.0028 | **-0.50** ± 0.16 |
| DDFM | 0.6639 ± 0.0142 | 0.1702 ± 0.0158 | 0.2900 ± 0.0048 | +0.52 ± 0.70 |
| MISS | 0.6774 ± 0.0238 | 0.1776 ± 0.0196 | 0.3051 ± 0.0072 | -3.37 ± 1.04 |

在这份数据上，2014 年的 Chapelle DFM 在主指标上领先：DDFM 的 NLL 与校准已追到噪声以内（0.2900 对 0.2852，|偏差| 0.52 对 0.50 pp），但 AUC 落后 0.017；MISS 在 AUC 上与 DFM 不可区分（差 0.003，小于自身 ±0.024 的波动），却在 NLL 与校准上明显落后。报告第 7 节逐个回答研究问题，第 9 节列出局限。

## 数据：必须先说清的一件事

目标数据集是 **Criteo Sponsored Search Conversion Logs**（90 天、30 天归因窗口、约 310 MB 压缩 / 6.4 GB 解压）。在本执行环境中官方渠道不可用：

1. `go.criteo.net/criteo-research-search-conversion.tar.gz` 302 跳转到 `criteostorage.blob.core.windows.net`，该域名在公共 DNS 上返回 NXDOMAIN，经代理访问返回 502；
2. Hugging Face 不可达；
3. Kaggle 只提供 Criteo Attribution（展示广告）数据集，没有 Sponsored Search 的镜像。

因此本仓库的实验使用一份公开镜像中**真实的** CriteoSearchData 子集：33298 条去重后点击、2652 次 30 天内转化，字段、单位与延迟分布都与官方文件一致，但样本量约为全量的 0.5%。所有结论只主张「同数据、同协议下的相对比较」，不外推为对论文结论的否定。

原始数据不入库（`data/` 已在 `.gitignore` 中）。`--raw` 指向任意一份同格式文件即可复现：

- 支持 `.csv` / `.tsv` / `.gz` / `.zip` / `.tar.gz`，分隔符自动识别；
- 分块读取，不会把 6.4 GB 一次性读进内存；解析结果会缓存为 Parquet（`data/processed/`）。

## 一条命令复现

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\reproduce.ps1
```

脚本依次执行：建虚拟环境并装依赖 → 单元测试 → 主实验（5 个种子 × 4 个方法）→ 由 CSV 生成四张图与中文报告。全部产物写入 `results/`。

无网络时用已缓存的 wheel：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\reproduce.ps1 -Offline
```

单独跑某一环：

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -t .      # 45 个用例，约 3 秒
.venv\Scripts\python.exe -m experiments.run_main --seeds 1       # 单种子约 25 秒
.venv\Scripts\python.exe -m experiments.build_report             # 只重画图与报告
```

## 项目结构

```
delayed_feedback/
  data.py           读取、审计、编码、时间切分（单位与合法性检查都在这里）
  net.py            共享编码器、头、固定预算的训练器
  stream.py         反馈到达与样本年龄的记账（View）
  baselines.py      Vanilla
  chapelle_dfm.py   截断指数延迟分布 + 删失似然
  ddfm.py           双损失 + 双隐变量，按官方实现的两阶段预训练
  miss.py           多窗口预测头 + 合成器
  replay.py         predict-then-ingest 的在线回放与打分
  metrics.py        AUC / AP / NLL / 偏差 / ECE
  plots.py          四张图（中文坐标轴）
experiments/
  run_main.py       主实验：5 个种子 × 4 个方法 → results/*.csv
  build_report.py   由 CSV 生成四张图与 results/实验报告.md，并逐项回比数字
tests/              45 个用例：数据、删失边界、回放顺序、四个方法的数学
results/            CSV、四张 PNG、实验报告.md、report_check.csv
```

## 三个容易被忽略的实现细节

1. **`product_price` 不能用**：这份镜像里 `price > 0` 与 `Sale = 1` 完全等价，把它当特征会让 AUC 直接等于 1.000。它已从特征集中移除，只在数据审计里出现。
2. **DDFM 的预训练是两个阶段**：CVR 头用普通交叉熵（窗口外的转化记 0），辅助头用 `p_rn` / `p_fn` 的标签；只训练辅助头会让 CVR 头在在线阶段开始时还是随机初始化。
3. **MISS 的 5 个头一次反向传播联合更新**：逐头串行更新会把共享底层在同一批数据上更新 5 次，输出退化成 0/1。

## 复现实验的判定标准

- 同一评价集：在线窗口内标签已在数据中成熟的全部点击，四个方法在同一批 click 上打分。
- 同一特征与编码：词表只在预训练期拟合，高基数 ID 用 `blake2b` 稳定哈希，任何种子看到同一份编码。
- 同一预算：编码器结构、学习率（1e-3）、每次更新步数（6）、预训练步数（200）对四个方法相同。
- 无未来信息：`Sale`、`SalesAmountInEuro`、`time_delay_for_conversion`、`click_timestamp` 都不是模型输入；在线阶段先打分再接收反馈，由 `replay.run()` 的顺序保证，并有单元测试锁定。
