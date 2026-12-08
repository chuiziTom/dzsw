"""Main experiment: Vanilla vs Chapelle DFM vs DDFM vs MISS on real Criteo data.

Five seeds, one shared click stream, one shared evaluation set, six-hourly
batches (see ``STEP_HOURS``) and the same encoder budget for every method.
"""

from __future__ import annotations

import argparse
import csv
import json
import hashlib
from datetime import datetime, timezone
import torch
import platform
from dataclasses import asdict
from pathlib import Path

import numpy as np

from delayed_feedback import data as D
from delayed_feedback.baselines import Vanilla, VanillaConfig
from delayed_feedback.chapelle_dfm import ChapelleDFM, DFMConfig
from delayed_feedback.ddfm import DDFM, DDFMConfig
from delayed_feedback.miss import MISS, MISSConfig
from delayed_feedback.replay import ReplayConfig, online_stability, run, score

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (20261208, 20261209, 20261210, 20261211, 20261212)
STEP_HOURS = 6
PRETRAIN_DAYS = 30
ONLINE_DAYS = 30
METHODS = ("vanilla", "chapelle_dfm", "ddfm", "miss")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build_methods(dataset, seed: int):
    return [
        ("vanilla", Vanilla(dataset, VanillaConfig(lr=1e-3, pretrain_steps=200, steps=6), seed=seed)),
        ("chapelle_dfm", ChapelleDFM(dataset, DFMConfig(lr=1e-3, pretrain_steps=200, steps=6), seed=seed)),
        ("ddfm", DDFM(dataset, DDFMConfig(lr=1e-3, pretrain_steps=200, steps=6), seed=seed)),
        ("miss", MISS(dataset, MISSConfig(lr=1e-3, pretrain_steps=200, steps=6), seed=seed)),
    ]


def delay_summary(dataset) -> list[dict]:
    delays = dataset.delay_s[dataset.labels == 1] / D.SECONDS_A_DAY
    rows = [{"kind": "cumulative_coverage", "bucket": f"<={horizon}d",
             "value": float((delays <= horizon).mean())}
            for horizon in (1, 7, 14, 21, 30)]
    edges = [0, 0.25, 0.5, 1, 2, 3, 7, 14, 21, 30]
    counts, _ = np.histogram(delays, bins=edges)
    rows += [{"kind": "histogram", "bucket": f"{left:g}-{right:g}d", "value": float(count)}
             for left, right, count in zip(edges[:-1], edges[1:], counts)]
    rows += [
        {"kind": "summary", "bucket": "n_conversions", "value": float(len(delays))},
        {"kind": "summary", "bucket": "mean_days", "value": float(delays.mean())},
        {"kind": "summary", "bucket": "median_days", "value": float(np.median(delays))},
        {"kind": "summary", "bucket": "p90_days", "value": float(np.percentile(delays, 90))},
        {"kind": "summary", "bucket": "share_within_1h", "value": float((delays <= 1 / 24).mean())},
    ]
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=ROOT / "data" / "raw" / "criteo_search_sample.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--seeds", type=int, default=len(SEEDS))
    args = parser.parse_args()

    frame, audit = D.load_raw(args.raw)
    cutoff = PRETRAIN_DAYS * D.SECONDS_A_DAY
    dataset, vocab = D.build_dataset(frame, cutoff)
    data_end = int(dataset.click_ts.max())
    config = ReplayConfig(
        online_start_ts=cutoff,
        online_end_ts=(PRETRAIN_DAYS + ONLINE_DAYS) * D.SECONDS_A_DAY,
        step_s=STEP_HOURS * 3600,
        pretrain_end_ts=cutoff,
        data_end_ts=data_end,
    )

    per_seed: list[dict] = []
    curves: list[dict] = []
    diagnostics = {}
    shared_mask = None
    for seed in SEEDS[:args.seeds]:
        for name, model in build_methods(dataset, seed):
            result = run(model, dataset, config)
            mask = result.scored & np.isfinite(result.predictions)
            if shared_mask is None:
                shared_mask = mask.copy()
            if not np.array_equal(mask, shared_mask):
                raise RuntimeError('Methods must score the identical click ids')
            if not np.isfinite(result.predictions[mask]).all():
                raise RuntimeError('Nonfinite prediction')
            diagnostics[f'{seed}.{name}'] = {
                'rate_per_day': model.rate if name == 'chapelle_dfm' else None,
                'cold_start': model.diagnostics if name == 'miss' else None,
            }
            metrics = score(result, dataset)
            per_seed.append({
                "method": name, "seed": seed, **metrics,
                "mature_share": model.mature_share,
                "label_wait_hours": model.label_wait_hours,
                **online_stability(result.curve),
            })
            curves += [{"method": name, "seed": seed, **row} for row in result.curve]
            print(f"seed {seed} {name}: auc={metrics['auc']:.4f} nll={metrics['nll']:.4f} "
                  f"bias={metrics['bias_pp']:+.2f}pp fresh={metrics['freshness_hours']:.0f}h", flush=True)

    summary = []
    for name in METHODS:
        rows = [row for row in per_seed if row["method"] == name]
        entry = {"method": name, "n_seeds": len(rows)}
        for key in ("auc", "ap", "nll", "bias_pp", "freshness_hours", "mature_share",
                    "label_wait_hours", "nll_worst"):
            values = np.array([row[key] for row in rows], dtype=np.float64)
            entry[f"{key}_mean"] = float(values.mean())
            entry[f"{key}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        entry.update({"n": rows[0]["n"], "positives": rows[0]["positives"], "cvr": rows[0]["cvr"]})
        summary.append(entry)

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "main_metrics.csv", summary)
    write_csv(args.output / "seed_metrics.csv", per_seed)
    write_csv(args.output / "online_metrics.csv", curves)
    write_csv(args.output / "delay_distribution.csv", delay_summary(dataset))
    write_csv(args.output / "data_audit.csv", audit.as_rows())
    write_csv(args.output / "dataset_summary.csv", [{
        "raw_file": args.raw.name,
        "rows_unique": len(dataset),
        "conversions_30d": int(dataset.labels.sum()),
        "cvr": float(dataset.labels.mean()),
        "span_days": float(dataset.click_ts.max()) / D.SECONDS_A_DAY,
        "pretrain_days": PRETRAIN_DAYS,
        "online_days": ONLINE_DAYS,
        "step_hours": STEP_HOURS,
        "evaluation_clicks": int(summary[0]["n"]),
        "evaluation_positives": int(summary[0]["positives"]),
        "features": ";".join(vocab.names),
        "cardinalities": ";".join(map(str, vocab.cardinalities)),
    }])

    (args.output.parent / (args.output.name + "_run.json")).write_text(json.dumps({
        'finished_utc': datetime.now(timezone.utc).isoformat(),
        'torch': torch.__version__,
        'diagnostics': diagnostics,
        'shared_evaluation_mask_checked': True,
        'raw_sha256': hashlib.file_digest(args.raw.open('rb'), 'sha256').hexdigest(),
        'provenance': {
            'mirror_url': None, 'original_acquired_date': None,
            'verified_local_copy_date': '2026-12-08',
            'statement': '数据来自公开镜像，原始镜像的完整来源链尚无法完全验证。',
            'subset_extraction': '接手现有66674行CSV；上游子集抽取方式、下载URL与初次获取日期无可验证记录；本次不重新抽样，仅去重、删除矛盾行并排序。',
        },
        "python": platform.python_version(),
        "platform": platform.platform(),
        "seeds": list(SEEDS[:args.seeds]),
        "step_hours": STEP_HOURS,
        "config": {
            "pretrain_days": PRETRAIN_DAYS, "online_days": ONLINE_DAYS,
            "horizon_days": D.HORIZON_DAYS, "observe_window_s": D.OBSERVE_WINDOW_S,
            "miss_windows": list(D.MISS_WINDOWS_DAYS),
        },
        "audit": {**asdict(audit)},
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    for row in summary:
        print(f"{row['method']:14s} auc={row['auc_mean']:.4f}±{row['auc_std']:.4f} "
              f"nll={row['nll_mean']:.4f}±{row['nll_std']:.4f} "
              f"bias={row['bias_pp_mean']:+.2f}±{row['bias_pp_std']:.2f}pp")


if __name__ == "__main__":
    main()
