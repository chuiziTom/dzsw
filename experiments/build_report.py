"""Build evidence-linked Chinese report and validate aggregates and table rows."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from delayed_feedback import plots

ROOT=Path(__file__).resolve().parents[1]
METHODS=('vanilla','chapelle_dfm','ddfm','miss')
NAMES={'vanilla':'Vanilla','chapelle_dfm':'Chapelle DFM','ddfm':'DDFM','miss':'MISS'}

def read_csv(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def table(header,rows):
    return '\n'.join(['| '+' | '.join(header)+' |','|'+'|'.join(['---']*len(header))+'|']
                     + ['| '+' | '.join(map(str,row))+' |' for row in rows])

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--results',type=Path,default=ROOT/'results')
    parser.add_argument('--raw',type=Path,default=ROOT/'data/raw/criteo_search_sample.csv')
    parser.add_argument('--skip-figures',action='store_true')
    args=parser.parse_args();out=args.results
    summary=read_csv(out/'main_metrics.csv');seeds=read_csv(out/'seed_metrics.csv')
    online=read_csv(out/'online_metrics.csv');delays=read_csv(out/'delay_distribution.csv')
    audit=read_csv(out/'data_audit.csv');dataset=read_csv(out/'dataset_summary.csv')[0]
    meta=json.loads((out.parent/(out.name+'_run.json')).read_text(encoding='utf-8'))
    before={r['method']:r for r in read_csv(ROOT/'experiments/pre_repair_metrics.csv')}
    rows={r['method']:r for r in summary};nseeds=len(meta['seeds'])
    def v(m,k):return float(rows[m][k+'_mean'])
    def spread(m,k,digits=4):return f"{v(m,k):.{digits}f} ± {float(rows[m][k+'_std']):.{digits}f}"
    winners={k:min(METHODS,key=lambda m:abs(v(m,k)) if k=='bias_pp' else (-v(m,k) if k in ('auc','ap') else v(m,k))) for k in ('auc','ap','nll','bias_pp')}
    metric_rows=[[NAMES[m],spread(m,'auc'),spread(m,'ap'),spread(m,'nll'),spread(m,'bias_pp',2),
                  f"{v(m,'freshness_hours'):.2f}",f"{v(m,'label_wait_hours'):.2f}"] for m in METHODS]
    compare_rows=[[NAMES[m],f"{float(before[m]['auc_mean']):.4f}",f"{v(m,'auc'):.4f}",
                   f"{float(before[m]['nll_mean']):.4f}",f"{v(m,'nll'):.4f}"] for m in METHODS]
    coverage=[[r['bucket'].replace('<=','≤'),f"{100*float(r['value']):.2f}%"] for r in delays if r['kind']=='cumulative_coverage']
    dist={r['bucket']:float(r['value']) for r in delays if r['kind']=='summary'}
    miss=meta['diagnostics'][f"{meta['seeds'][0]}.miss"]['cold_start'];cold=miss[0]
    cold_rows=[[w,cold['head_eligible'][i],cold['head_mature_negatives'][i],cold['head_train_counts'][i]] for i,w in enumerate((1,7,14,21,30))]
    cold_progress=[[f"{(r['now']-30*86400)/3600:g}",r['mature_pool'],r['synth_steps']] for r in miss[:6]]
    cvr=100*float(dataset['evaluation_positives'])/float(dataset['evaluation_clicks'])
    text=fr'''# 延迟转化反馈下的在线 CVR 预测方法研究——基于 Chapelle DFM、DDFM 与 MISS 的对比分析

## 1. 研究问题与证据范围

点击后购买可能延迟数天。短等待窗口把尚未购买的点击暂记为负例，会引入假负例并低估 CVR。本研究比较 Vanilla 与三种论文方法的适配实现，不提出新算法。只在同一份公开镜像子集、同一评价集与固定训练预算下讨论相对表现，不外推完整数据上的方法优劣。

以下结果全部来自本次修复后的 {nseeds} 种子重跑，完成时间（UTC）：{meta['finished_utc']}。修复前数字仅在第 6 节明确对照。CSV 汇总、报告表格、评价集与图文件检查写入 `report_check.csv`；运行配置、文件哈希和冷启动记录见仓库根目录 `results_run.json`。

## 2. 数据来源、审计与限制

数据来自公开镜像，原始镜像的完整来源链尚无法完全验证。镜像原始下载 URL 与初次获取日期没有可核验记录，因此留为未知；本次于 2026-12-08 核验接手文件，不能把核验日期当成最初下载日期。上游为何抽取这些行也无记录，不能宣称随机抽样或完整官方数据。

接手原始文件：`{dataset['raw_file']}`。SHA-256：`{meta['raw_sha256']}`。该哈希只标识当前本地 CSV，不证明其与官方文件一致。原始数据受 `.gitignore` 排除，不上传 GitHub。

本次没有重新抽样。读取原有 CSV 后，按现有规范化字段去重、删除标签与负延迟矛盾的行、按点击时间稳定排序。规范化去重并非逐字节文件去重；审计中“重复行”按这一口径理解。

{table(['审计项','数值'],[[r['item'],r['value']] for r in audit if r['item']!='note'])}

最终 {dataset['rows_unique']} 次点击、{dataset['conversions_30d']} 次 30 天内转化，跨度 {float(dataset['span_days']):.2f} 天。按现有交接记录，子集约为官方完整数据规模的 0.5%；此比例为量级说明，不能由 CSV 字节数精确推算。约 89.36 天的跨度意味着线上尾部部分点击没有足够成熟期，评价时统一排除。

`time_delay_for_conversion` 与 `click_timestamp` 按秒读取，模型内部 DFM 的年龄和延迟统一除以 86400 换算为天，λ 单位为每天。30 天内转化包含 T=H；超过 H 的购买按归因口径为负例。最终标签只用于反馈模拟与成熟评价，不作为点击特征。

仅使用预训练期拟合的类别词表、固定哈希 ID 和 `nb_clicks_1week` 的标准化值及缺失指示。`product_price` 在这份镜像中与标签有直接关联，已排除；`Sale`、销售金额、延迟与时间戳也不进入网络特征。延迟均值 {dist['mean_days']:.2f} 天、中位数 {dist['median_days']:.2f} 天、P90 {dist['p90_days']:.2f} 天。

{table(['观察窗口（天）','累计转化覆盖率'],coverage)}

![转化延迟分布](delay_distribution.png)

## 3. 方法实现与复现边界

### 3.1 Vanilla

点击后 15 分钟进入累计训练池。窗口内转化为正，其余暂记负；之后不补入延迟转化。使用普通二元交叉熵，作为朴素基线。

### 3.2 Chapelle-style DFM adaptation

核对 Chapelle (2014) 第 3–4 节，尤其式 (6)、(9)、(15)：原论文以逻辑回归预测最终 CVR，以特征相关 λ(x)=exp(w_d·x) 建模非截断指数延迟，并联合优化事件和未观测转化的似然。

本项目保留神经 CVR 编码器、全局标量 λ 和 30 天条件截断指数分布，属于明确的适配版本。**通过事件观测与右删失样本的联合似然估计最终转化概率和延迟分布。** 不再从已到达正例单独估计速率，也不冻结 λ。

设 p=σ(f(x))、a=min(当前年龄,H)，所有时间单位为天：

$$g_λ(d)=λe^{{-λd}}/(1-e^{{-λH}}),\qquad G_λ(a)=(1-e^{{-λa}})/(1-e^{{-λH}}).$$

$$\mathcal{{L}}=-\sum_{{i\in E}}[\log p_i+\log g_λ(d_i)]-\sum_{{i\in C}}\log[1-p_iG_λ(a_i)].$$

所有年龄至少 15 分钟的已点击样本均参与，E 仅包含当前已到达的归因内正例；其余通过 C 的年龄贡献删失项。代码只索引 E 的实际延迟，未到达正例的未来延迟不会传入损失。成熟负例在 a=H 时相当于普通负例。

λ=softplus(raw)+10⁻⁶，以与数据无关的 0.2/天起点初始化，预训练与在线均由同一联合目标更新。`expm1`、`logaddexp` 和稳定对数 sigmoid 处理数值问题；训练检测非有限损失。固定预算不保证全局最优；右删失下 p 与 λ 的有限样本可辨识性仍有限。

### 3.3 DDFM：事件机制、独立辅助模型与双损失

核对官方 `add_ddfm_duplicate_samples()`、`ddfm_loss()`、预训练和流式训练脚本。累计池保存已经到达的独立事件；每条含 click_id、sample_ts、label、is_duplicate 与 event_type。快照由事件定义唯一生成，多次更新不会重复追加同一副本。

{table(['点击情况','原始事件','追加事件'],[
['T≤15分钟','点击+15分钟：正例','无'],
['15分钟<T≤30天','点击+15分钟：假负例','实际转化时间：正副本'],
['30天内不转化（含超窗购买）','点击+15分钟：假负例','点击+30天：负副本']])}

延迟正例到达后，原始假负例保留且历史标签不变。当前训练只使用 sample_ts≤now 的事件。超过 H 的购买按 30 天归因口径排除；这是对官方一般事件构造在本项目有限归因任务上的限制。

CVR 主模型与 tn/dp 辅助模型具有**各自独立的编码器**；辅助模型的两头共享其自己的底层。预训练分别优化主模型交叉熵与辅助 tn/dp 目标；截至预训练结束仍未转化的点击按官方预训练规则暂记负。在线冻结整个辅助编码器和两头，只更新 CVR 网络。辅助预测和权重中的主预测均 detach，主损失不向辅助网络反传。

令 P=softplus(-f)、N=softplus(f)，z₁=σ(tn)，z₂=1-σ(f)+σ(dp)：

$$L_{{obs}}=yP+(1-y)[(1-z_1)P+z_1N],$$
$$L_{{dup}}=yP+(1-y)[(1-z_2)P+z_2N],\qquad L=(1-d)L_{{obs}}+dL_{{dup}}.$$

z₂ 按官方原式计算，**没有 [0,1] 截断**。它可能大于 1，因此不能把它一概称作合法概率；未校准权重也可能造成不稳定。本次固定预算运行通过有限损失检查。该版本为“官方事件与损失对齐的 DDFM 重实现”：统一小型 MLP、累计事件池、6 小时批次、固定步数与作者完整数据/按小时训练仍有差异；增加独立辅助编码器也增加了参数和预训练成本，不能宣称四法总算力完全相同。

### 3.4 MISS paper-based reimplementation：冷启动检查

保留 1、7、14、21、30 天五头、延迟正例补入、跨头正例 1/k 权重，以及只使用头输出的 softmax 合成器。五头共享底层，一次反向传播联合更新；合成器只用满 H 的成熟最终标签训练。该版本依论文重实现，未宣称逐行复现。

在首个种子的预训练结束时，各头的可用样本和实际抽中训练次数如下；“训练次数”包含固定预算内重复抽样，不是独立样本量。

{table(['窗口（天）','可用样本数','已满窗口且未转化样本数','累计抽中训练次数'],cold_rows)}

五头均获得非零训练，但 30 天头的成熟负样本仅 {cold['head_mature_negatives'][-1]} 条，训练主要来自已到达正例补入，存在负类冷启动。合成器成熟池仅 {cold['mature_pool']} 条，低于 64 条阈值，预训练更新 {cold['synth_steps']} 次，在线第一批仍是随机初始化的混合权重。这会影响早期预测；不能将其解释为 MISS 在充分预训练条件下的上限。

{table(['在线开始后（小时）','合成器成熟池大小','合成器累计更新步数'],cold_progress)}

本次保留这一真实冷启动，没有用未来成熟标签预热。后续性能随合成器训练和流量变化共同变化，本次没有做独立因果消融，不能把早期误差全部归因于冷启动。各种子的前几批记录保存在运行元数据中。

## 4. 固定实验协议

归因窗口 30 天；预训练前 30 天；在线接下来 30 天；余下约 29 天仅用于尾部成熟。批次 6 小时。种子：{', '.join(map(str,meta['seeds']))}。未增加模型、漂移场景或调参实验。

主 CVR 网络均采用相同特征编码方式、嵌入与两层宽 64 的 ReLU MLP；学习率 0.001、每批 6 步、名义预训练 200 步。沿用原脚本，Trainer 的整轮预算实际为 floor(200/6)×6=198 步，MISS 为 200 步；DDFM 辅助预训练另计 198 步、MISS 合成器另计。此处是固定主要预算的比较，并非严格总参数/总算力匹配。

每批开始先吸收 sample_ts≤批次起点的反馈，再给本批点击打分；本批未来反馈不能回流。词表和数值统计只用预训练期。四法逐个检查评价 click_id 掩码完全相同：{dataset['evaluation_clicks']} 点击 / {dataset['evaluation_positives']} 正例，真实 CVR {cvr:.2f}%。尾部未成熟点击不参与评分。

ROC-AUC 与 PR-AUC/AP 越高越好；NLL 越低越好；CVR 偏差=平均预测−真实 CVR，单位百分点，绝对值越小越好。均值 ± 标准差仅描述随机种子波动，不是置信区间。

`freshness_hours` 为兼容保留字段名，准确名称是**训练池样本年龄中位数的批次平均值（小时）**。所有方法均用累计池，因此这一指标受历史样本累积影响，不能用来证明某方法更实时。DDFM 修复后按训练事件计数，老点击可贡献原始和副本两条记录，年龄统计会上升。

标签等待更直接描述反馈入口：前三法的 0.25 小时是首次训练等待，不代表最终标签已知；MISS 数值为末次更新时按覆盖数量加权的五头名义窗口，正例可提前补入，因此也不是逐点击真实等待时间均值。这两个口径都不能替代完整的实时性或吞吐评测。

## 5. 修复后主结果与在线表现

{table(['方法','AUC ↑','PR-AUC/AP ↑','NLL ↓','CVR偏差（百分点）','池年龄中位数批次均值（小时）','标签等待代理（小时）'],metric_rows)}

AUC 均值最高：**{NAMES[winners['auc']]}**；AP 均值最高：**{NAMES[winners['ap']]}**；NLL 最低：**{NAMES[winners['nll']]}**；平均预测最接近真实 CVR：**{NAMES[winners['bias_pp']]}**。这些是该子集上的指标排序，不等同于稳定统计优势。

当前五个随机种子的均值差异较小，考虑到随机种子波动，尚不足以据此宣称 Chapelle 与 MISS 的排序存在稳定优势。标准差区间是否重叠本身不能判定显著性；没有进行多重比较检验。

![四方法指标对比](model_comparison.png)

![在线性能](online_performance.png)

在线图细线为跨种子逐批均值，粗线为 7 个批次滑动平均。只包含有足够成熟评价点击的批次；不以平滑图代替原始 CSV。批内 NLL 的 P95 是第 95 百分位阈值，不是“最差 5% 批次的平均值”。

{table(['方法','批内NLL的P95（跨种子均值）'],[[NAMES[m],f"{v(m,'nll_worst'):.4f}"] for m in METHODS])}

![训练池年龄与标签等待](freshness_comparison.png)

## 6. 修复前后对照

修复前来自提交 `474d696` 的 `main_metrics.csv`，副本存于 `experiments/pre_repair_metrics.csv`。旧结果只用于对照，不作为修复后结论的证据。

{table(['方法','修复前AUC','修复后AUC','修复前NLL','修复后NLL'],compare_rows)}

Chapelle 的变化对应移除已到达正例的选择性速率拟合，并加入事件密度项、在线联合更新 λ；不能仅凭指标变化认定参数已无偏。DDFM 同时修复事件到达、原始记录保留、独立冻结辅助编码器及未截断 z₂，故结果变化不能分解归因于其中单项。Vanilla 与 MISS 的预测策略和预算未改；其结果应保持与旧运行一致。

{table(['方法','修复后平均预测CVR（%）','真实CVR（%）'],[[NAMES[m],f"{cvr+v(m,'bias_pp'):.2f}",f"{cvr:.2f}"] for m in METHODS])}

## 7. 研究结论

- 哪个方法最好：若按排序能力，选本次 AUC 均值最高的 {NAMES[winners['auc']]}（{v(winners['auc'],'auc'):.4f}）；若按概率质量，NLL 最低是 {NAMES[winners['nll']]}（{v(winners['nll'],'nll'):.4f}）。应按指标分别报告。
- 哪个最接近真实 CVR：{NAMES[winners['bias_pp']]}，平均偏差 {v(winners['bias_pp'],'bias_pp'):+.2f} 个百分点；均值校准接近不保证逐人预测校准。
- 哪个适合短反馈等待：Chapelle 与 DDFM 都可从 15 分钟起利用近期点击，并处理尚未到达的转化；Vanilla 同样等待很短，却承担大量假负例。MISS 多头名义等待更长，且本协议下长窗口头和合成器有明显冷启动。此次没有实测服务延迟或计算吞吐，不能把这一结论扩展为部署性能排名。
- 经典方法与新方法：依据上述修复后指标，经典删失似然仍是有竞争力的基准；复杂方法是否更优取决于指标与条件。小规模子集、有限预算、累计池和冷启动均限制外推，不将差异归因为论文年代或未经检验的单一原因。

## 8. 验收与可复现性

先通过全量单元测试，再完成单种子数值试跑，最后按固定五种子重新运行。测试覆盖联合参数恢复、G(a) 单调与 G(H)=1、正速率和概率边界、未来延迟不变性、DDFM A–F 事件时间、边界 T=w_o/T=H/T>H、完整辅助网络冻结与官方损失公式。MISS 只新增诊断，不改变训练目标。

`report_check.csv` 重新从逐种子记录计算主表均值和标准差，核对每种方法的种子集合、评价样本量、完整主表行、对照行、数据哈希、在线记录数及图文件。任一项失败会让生成脚本退出失败。中文图采用 Microsoft YaHei 等可用中文字体，交付前检查四张实际渲染图。

## 9. 局限

公开镜像来源链与上游抽样过程未完全验证；数据仅为子集，存在选择偏差风险。预训练边界没有完整 30 天成熟队列，DDFM 辅助目标也沿用窗口未到转化记负的官方规则；MISS 合成器冷启动。统一小网络、6 小时批次、累计池与原论文实验协议有差异；增加 DDFM 独立辅助网络后总参数成本也不同。五种子反映训练随机性，不能覆盖数据采样和时间段不确定性。全局截断指数是简化假设，真实延迟长尾不一定服从单一指数。

## 10. 参考资料

1. Chapelle (2014), *Modeling Delayed Feedback in Display Advertising*, KDD. [DOI](https://doi.org/10.1145/2623330.2623634)；[论文全文](https://wnzhang.net/share/rtb-papers/delayed-feedback.pdf)，第 3–4 节。
2. Dai et al. (2023), *Dually Enhanced Delayed Feedback Modeling for Streaming Conversion Rate Prediction*, CIKM. [DOI](https://doi.org/10.1145/3583780.3614856)；[官方代码](https://github.com/KID-22/DDFM)，本次核对 src/data.py、loss.py、pretrain.py、stream_train_test.py。
3. Liu et al. (2024), *Online Conversion Rate Prediction via Multi-Interval Screening and Synthesizing under Delayed Feedback*, AAAI. [DOI](https://doi.org/10.1609/aaai.v38i8.28726)。本地实现按论文重写，合成器结构为项目适配。
4. Criteo Research, *Sponsored Search Conversion Logs*，官方数据口径参考；本项目镜像并非官方完整文件。
'''
    (out/'实验报告.md').write_text(text,encoding='utf-8',newline='\n')
    if not args.skip_figures:
        plots.delay_figure(delays,out/'delay_distribution.png')
        plots.metric_figure(summary,out/'model_comparison.png')
        plots.online_figure(online,out/'online_performance.png')
        plots.freshness_figure(summary,out/'freshness_comparison.png')
    checks=[]
    def check(item,expected,ok):checks.append({'item':item,'expected':expected,'passed':bool(ok)})
    for m in METHODS:
        individual=[r for r in seeds if r['method']==m]
        check(m+'.seeds',meta['seeds'],sorted(int(r['seed']) for r in individual)==sorted(meta['seeds']))
        for key in ('auc','ap','nll','bias_pp','freshness_hours','mature_share','label_wait_hours','nll_worst'):
            values=np.array([float(r[key]) for r in individual])
            for suffix,actual in [('mean',values.mean()),('std',values.std(ddof=1) if nseeds>1 else 0)]:
                check(f'{m}.{key}_{suffix}',actual,np.isclose(float(rows[m][key+'_'+suffix]),actual,rtol=1e-12,atol=1e-12))
        check(m+'.evaluation',dataset['evaluation_clicks'],all(int(r['n'])==int(dataset['evaluation_clicks']) and int(r['positives'])==int(dataset['evaluation_positives']) for r in individual))
        for r in individual:
            count=sum(e['method']==m and e['seed']==r['seed'] for e in online)
            check(f"{m}.{r['seed']}.online_count",r['batches'],count==int(r['batches']))
        line='| '+' | '.join(metric_rows[METHODS.index(m)])+' |'
        check(m+'.report_row',line,line in text)
        line='| '+' | '.join(compare_rows[METHODS.index(m)])+' |'
        check(m+'.before_after',line,line in text)
    for row in coverage:
        line='| '+' | '.join(row)+' |';check('coverage.'+row[0],line,line in text)
    with args.raw.open('rb') as handle:
        digest=hashlib.file_digest(handle,'sha256').hexdigest()
    check('raw_sha256',digest,digest==meta['raw_sha256'] and digest in text)
    check('same_click_ids',True,meta['shared_evaluation_mask_checked'])
    for seed in meta['seeds']:
        diag=meta['diagnostics'][f'{seed}.chapelle_dfm']
        rate=diag['rate_per_day']
        check(f'{seed}.rate_positive_finite',rate,np.isfinite(rate) and rate>0)
        cold_diag=meta['diagnostics'][f'{seed}.miss']['cold_start'][0]
        check(f'{seed}.miss_heads_trained',cold_diag['head_train_counts'],all(n>0 for n in cold_diag['head_train_counts']))
        check(f'{seed}.miss_synth_cold_start',0,cold_diag['synth_steps']==0)
    for m in ('vanilla','miss'):
        for key in ('auc_mean','nll_mean','bias_pp_mean'):
            check(f'{m}.{key}.unchanged',before[m][key],float(before[m][key])==float(rows[m][key]))
    for name in ('delay_distribution','model_comparison','online_performance','freshness_comparison'):
        path=out/(name+'.png');check(name+'.png','>10000 bytes',path.exists() and path.stat().st_size>10000)
    with (out/'report_check.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['item','expected','passed']);writer.writeheader();writer.writerows(checks)
    failed=[r for r in checks if not r['passed']]
    print(f"consistency: {len(checks)-len(failed)}/{len(checks)} passed")
    if failed:raise RuntimeError(failed)

if __name__=='__main__':main()
