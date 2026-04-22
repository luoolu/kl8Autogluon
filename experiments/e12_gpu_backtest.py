#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E12-GPU: 201天GPU回测 — AutoGluon模型配置对比
=============================================

基于E12 5天CPU结果, 在GPU环境下进行201天统计显著回测。

测试配置:
  A_baseline     — 当前生产配置 (high_quality, excluded AutoETS/Theta)
  B_with_toto    — 加入Toto模型 (AG 1.5, 151M参数, 需GPU)
  E_tabular_heavy — 纯Tabular (SeasonalNaive + Recursive/Direct, 17s训练)
  G_chronos2_ft  — Chronos2全量fine-tune + Tabular (E12最优)

设计:
  - 每个 config×date 结果存为独立JSON, 支持断点续跑
  - 训练完即删除模型文件, 节省磁盘
  - 跑完后生成汇总报告 + 统计检验

用法:
  python experiments/e12_gpu_backtest.py                    # 跑全部4配置
  python experiments/e12_gpu_backtest.py --configs A G      # 只跑A和G
  python experiments/e12_gpu_backtest.py --periods 30       # 只跑30天
  python experiments/e12_gpu_backtest.py --report-only      # 只生成报告
  python experiments/e12_gpu_backtest.py --dry-run          # 验证2天
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import warnings
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

warnings.filterwarnings("ignore")

# Allow HF downloads for Toto/Chronos2
os.environ.setdefault("HF_HUB_OFFLINE", "0")

from kl8Forecasting.backtest_window import resolve_backtest_dates
from Tools.accuracy_first_engine import (
    BACKTEST_BASELINE_HIT_RATE as BASELINE,
    compute_cross_model_signals,
    compute_cross_quantile_signals,
    get_actual,
    load_data,
)

RESULTS_DIR = PROJECT_ROOT / "experiments" / "e12_gpu_results"
QUANTILE_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


# ──────────────────────────────────────────────
# Config definitions
# ──────────────────────────────────────────────

CONFIGS: dict[str, dict] = {
    "A_baseline": {
        "hyperparameters": None,
        "preset": "high_quality",
        "extra": {"excluded_model_types": ["AutoETS", "DynamicOptimizedTheta"]},
        "time_limit": 1800,
        "description": "当前生产配置",
    },
    "B_with_toto": {
        "hyperparameters": {
            "SeasonalNaive": {},
            "RecursiveTabular": {},
            "DirectTabular": {},
            "TemporalFusionTransformer": {},
            "DeepAR": {},
            "Chronos2": [
                {},
                {
                    "ag_args": {"name_suffix": "SmallFineTuned"},
                    "model_path": "autogluon/chronos-2-small",
                    "fine_tune": True,
                    "eval_during_fine_tune": True,
                },
            ],
            "Chronos": {
                "ag_args": {"name_suffix": "WithRegressor"},
                "model_path": "bolt_small",
                "target_scaler": "standard",
                "covariate_regressor": {
                    "model_name": "CAT",
                    "model_hyperparameters": {"iterations": 500},
                },
            },
            "Toto": {},
        },
        "preset": None,
        "extra": {},
        "time_limit": 1800,
        "description": "加入Toto模型 (151M参数)",
    },
    "E_tabular_heavy": {
        "hyperparameters": {
            "SeasonalNaive": {},
            "RecursiveTabular": {"max_num_samples": 500_000},
            "DirectTabular": {"max_num_samples": 500_000},
        },
        "preset": None,
        "extra": {},
        "time_limit": 600,
        "description": "纯Tabular, 最快",
    },
    "G_chronos2_ft": {
        "hyperparameters": {
            "SeasonalNaive": {},
            "RecursiveTabular": {},
            "DirectTabular": {},
            "Chronos2": {"fine_tune": True, "eval_during_fine_tune": True},
        },
        "preset": None,
        "extra": {},
        "time_limit": 1800,
        "description": "Chronos2全量fine-tune + Tabular (E12最优)",
    },
}


# ──────────────────────────────────────────────
# Data preparation (mirrors production code)
# ──────────────────────────────────────────────


def prepare_ts_data(
    df: pd.DataFrame, target_cols: list[str], cutoff_date: str
) -> tuple:
    """Prepare TimeSeriesDataFrame up to cutoff_date (exclusive)."""
    from autogluon.timeseries import TimeSeriesDataFrame

    train_df = df[df["date"] < cutoff_date].copy().reset_index(drop=True)
    if len(train_df) < 200:
        raise ValueError(f"Only {len(train_df)} training rows (need 200+)")

    base_date = pd.Timestamp("2000-01-01")
    train_df["_ts_index"] = [
        base_date + pd.Timedelta(days=i) for i in range(len(train_df))
    ]

    train_df["_day_of_week"] = train_df["date"].dt.dayofweek.astype(float)
    train_df["__day_gap"] = (
        train_df["date"].diff().dt.days.fillna(1).clip(1, 15).astype(float)
    )

    id_vars = ["_ts_index", "_day_of_week", "__day_gap"]
    long_df = train_df[id_vars + target_cols].melt(
        id_vars=id_vars,
        value_vars=target_cols,
        var_name="item_id",
        value_name="target",
    )
    long_df = long_df.rename(columns={"_ts_index": "timestamp"})
    long_df["target"] = long_df["target"].astype(float)
    long_df = long_df.sort_values(["item_id", "timestamp"]).reset_index(drop=True)

    ts_data = TimeSeriesDataFrame.from_data_frame(
        long_df, id_column="item_id", timestamp_column="timestamp"
    )
    return ts_data, len(train_df)


def prepare_future_covariates(
    df: pd.DataFrame,
    target_cols: list[str],
    cutoff_date: str,
    n_train: int,
) -> "TimeSeriesDataFrame":
    """Prepare future known covariates using synthetic index."""
    from autogluon.timeseries import TimeSeriesDataFrame

    base_date = pd.Timestamp("2000-01-01")
    future_ts = base_date + pd.Timedelta(days=n_train)

    actual_date = pd.Timestamp(cutoff_date)
    train_df = df[df["date"] < cutoff_date]
    last_train_date = train_df["date"].max() if len(train_df) > 0 else actual_date
    day_gap = max(1, (actual_date - last_train_date).days)

    records = [
        {
            "item_id": col,
            "timestamp": future_ts,
            "_day_of_week": float(actual_date.dayofweek),
            "__day_gap": float(day_gap),
        }
        for col in target_cols
    ]

    future_df = pd.DataFrame(records)
    future_df["timestamp"] = pd.to_datetime(future_df["timestamp"])

    return TimeSeriesDataFrame.from_data_frame(
        future_df, id_column="item_id", timestamp_column="timestamp"
    )


# ──────────────────────────────────────────────
# Single experiment run
# ──────────────────────────────────────────────


@dataclass
class DayResult:
    config: str
    date: str
    fit_time: int
    n_models: int
    models: list[str]
    wql_scores: dict[str, float]
    we_unique: int
    top5_hits: int
    top10_hits: int
    top20_hits: int
    cm_q06_ge8_pool: int
    cm_q06_ge8_hits: int
    total_unique: int
    error: str | None = None


def result_path(config_name: str, date_str: str) -> Path:
    return RESULTS_DIR / config_name / f"{date_str}.json"


def is_done(config_name: str, date_str: str) -> bool:
    p = result_path(config_name, date_str)
    return p.exists()


def save_result(result: DayResult) -> None:
    p = result_path(result.config, result.date)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump(asdict(result), f, ensure_ascii=False)


def run_single_day(
    config_name: str,
    cfg: dict,
    df: pd.DataFrame,
    target_cols: list[str],
    test_date: str,
) -> DayResult:
    """Train → predict → evaluate for one config × one date."""
    from autogluon.timeseries import TimeSeriesPredictor

    model_dir = RESULTS_DIR / config_name / f"_models_{test_date}"

    ts_data, n_train = prepare_ts_data(df, target_cols, test_date)
    future_cov = prepare_future_covariates(df, target_cols, test_date, n_train)

    known_cov_names = ["_day_of_week", "__day_gap"]

    predictor = TimeSeriesPredictor(
        prediction_length=1,
        path=str(model_dir),
        target="target",
        eval_metric="WQL",
        quantile_levels=QUANTILE_LEVELS,
        known_covariates_names=known_cov_names,
        verbosity=0,
    )

    fit_kwargs = {
        "train_data": ts_data,
        "time_limit": cfg["time_limit"],
        "num_val_windows": 2,
    }

    if cfg["preset"]:
        fit_kwargs["presets"] = cfg["preset"]
    if cfg["hyperparameters"]:
        fit_kwargs["hyperparameters"] = cfg["hyperparameters"]
    fit_kwargs.update(cfg.get("extra", {}))

    t0 = time.time()
    try:
        predictor.fit(**fit_kwargs)
    except Exception as e:
        shutil.rmtree(model_dir, ignore_errors=True)
        return DayResult(
            config=config_name, date=test_date, fit_time=0, n_models=0,
            models=[], wql_scores={}, we_unique=0, top5_hits=0,
            top10_hits=0, top20_hits=0, cm_q06_ge8_pool=0,
            cm_q06_ge8_hits=0, total_unique=0, error=str(e),
        )
    fit_time = int(time.time() - t0)

    # Leaderboard
    try:
        lb = predictor.leaderboard(ts_data)
        models = lb["model"].tolist()
        scores = lb["score_val"].tolist()
    except Exception:
        models, scores = [], []

    # Per-model predictions
    pred_raw: dict[str, dict] = {}
    for model_name in models:
        try:
            model_pred = predictor.predict(
                ts_data, model=model_name, known_covariates=future_cov
            )
            pred_raw[model_name] = {}
            for qcol in model_pred.columns:
                positions = []
                for col in target_cols:
                    v = model_pred.loc[col, qcol].values[0]
                    positions.append(int(round(max(1, min(80, v)))))
                pred_raw[model_name][str(qcol)] = {
                    "positions": positions,
                    "set": set(positions),
                }
        except Exception:
            continue

    # Cleanup models immediately
    shutil.rmtree(model_dir, ignore_errors=True)

    # Evaluate
    actual = get_actual(df, target_cols, test_date)
    if actual is None:
        return DayResult(
            config=config_name, date=test_date, fit_time=fit_time,
            n_models=len(models), models=models[:10], wql_scores={},
            we_unique=0, top5_hits=0, top10_hits=0, top20_hits=0,
            cm_q06_ge8_pool=0, cm_q06_ge8_hits=0, total_unique=0,
            error="no actual data",
        )

    # Top-K by frequency across all models × quantiles
    num_freq: Counter = Counter()
    for model in pred_raw:
        for q, data in pred_raw[model].items():
            for n in data["set"]:
                num_freq[n] += 1
    sorted_nums = sorted(num_freq.keys(), key=lambda n: -num_freq[n])
    top5 = set(sorted_nums[:5])
    top10 = set(sorted_nums[:10])
    top20 = set(sorted_nums[:20])

    # WE unique
    we_pred = pred_raw.get("WeightedEnsemble", {})
    we_nums = set()
    for q, data in we_pred.items():
        we_nums |= data["set"]

    # CM/CQ signals
    cm_signals, _ = compute_cross_model_signals(pred_raw)
    cm_set = cm_signals.get("CM_q0.6_ge8", set())
    cm_pool = len(cm_set) if isinstance(cm_set, set) else 0
    cm_hits = len(actual & cm_set) if isinstance(cm_set, set) and cm_set else 0

    return DayResult(
        config=config_name,
        date=test_date,
        fit_time=fit_time,
        n_models=len(models),
        models=models[:10],
        wql_scores=dict(zip(models[:10], [round(s, 4) for s in scores[:10]])),
        we_unique=len(we_nums),
        top5_hits=len(actual & top5),
        top10_hits=len(actual & top10),
        top20_hits=len(actual & top20),
        cm_q06_ge8_pool=cm_pool,
        cm_q06_ge8_hits=cm_hits,
        total_unique=len(num_freq),
        error=None,
    )


# ──────────────────────────────────────────────
# Backtest runner
# ──────────────────────────────────────────────


def run_backtest(
    config_names: list[str],
    periods: int = 201,
    dry_run: bool = False,
) -> None:
    """Run 201-day backtest for selected configs with checkpointing."""
    df, target_cols = load_data()

    if dry_run:
        periods = min(periods, 2)
        print("[DRY RUN] 只跑2天验证")

    test_dates = resolve_backtest_dates(df[["date"]], periods=periods)
    print(f"\n回测窗口: {test_dates[0]} ~ {test_dates[-1]} ({len(test_dates)}天)")
    print(f"配置: {config_names}")

    # GPU info
    try:
        import torch
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
        else:
            print("  WARNING: CUDA not available, falling back to CPU")
    except ImportError:
        print("  WARNING: torch not installed")

    for config_name in config_names:
        cfg = CONFIGS[config_name]
        print(f"\n{'='*70}")
        print(f"  {config_name}: {cfg['description']}")
        print(f"  time_limit={cfg['time_limit']}s")
        print(f"{'='*70}")

        done = sum(1 for d in test_dates if is_done(config_name, d))
        remaining = len(test_dates) - done
        print(f"  进度: {done}/{len(test_dates)} 已完成, {remaining}天待跑")

        if remaining == 0:
            print("  全部完成, 跳过")
            continue

        errors = 0
        for i, date_str in enumerate(test_dates):
            if is_done(config_name, date_str):
                continue

            print(
                f"  [{done + 1}/{len(test_dates)}] {date_str} ",
                end="", flush=True,
            )

            result = run_single_day(config_name, cfg, df, target_cols, date_str)
            save_result(result)
            done += 1

            if result.error:
                print(f"ERROR: {result.error}")
                errors += 1
                if errors >= 5:
                    print(f"  连续错误过多, 跳过 {config_name}")
                    break
            else:
                errors = 0  # reset on success
                print(
                    f"OK {result.fit_time}s "
                    f"T5={result.top5_hits}/5 "
                    f"T10={result.top10_hits}/10 "
                    f"T20={result.top20_hits}/20 "
                    f"({result.n_models}模型)"
                )

        print(f"  {config_name} 完成: {done}/{len(test_dates)}")


# ──────────────────────────────────────────────
# Statistical analysis & report
# ──────────────────────────────────────────────


def load_all_results(config_name: str) -> list[DayResult]:
    """Load all checkpoint JSONs for a config."""
    config_dir = RESULTS_DIR / config_name
    if not config_dir.exists():
        return []

    results = []
    for f in sorted(config_dir.glob("*.json")):
        if f.name.startswith("_"):
            continue
        with open(f) as fh:
            data = json.load(fh)
        # Convert dict back to DayResult
        results.append(DayResult(**data))
    return results


def binomial_test(hits: int, trials: int, p0: float = BASELINE) -> dict:
    """One-sided binomial test: H1: p > p0."""
    if trials == 0:
        return {
            "p_value": 1.0, "significant": False, "rate": 0.0,
            "ci_low": 0.0, "ci_high": 0.0, "n": 0, "hits": 0,
        }

    rate = hits / trials
    result = stats.binomtest(hits, trials, p0, alternative="greater")
    ci = result.proportion_ci(confidence_level=0.95)

    return {
        "rate": round(float(rate * 100), 2),
        "p_value": round(float(result.pvalue), 6),
        "significant": bool(result.pvalue < 0.05),
        "ci_low": round(float(ci.low * 100), 2),
        "ci_high": round(float(ci.high * 100), 2),
        "n": int(trials),
        "hits": int(hits),
    }


def generate_report(config_names: list[str] | None = None) -> None:
    """Generate comparative report across all configs."""
    if config_names is None:
        config_names = list(CONFIGS.keys())

    print("\n" + "=" * 80)
    print("E12-GPU: 201天回测统计报告")
    print("=" * 80)

    all_data: dict[str, list[DayResult]] = {}
    for name in config_names:
        results = load_all_results(name)
        valid = [r for r in results if r.error is None]
        all_data[name] = valid
        print(f"  {name}: {len(valid)}/{len(results)}天有效")

    if not any(all_data.values()):
        print("  没有结果数据, 退出")
        return

    # ── Summary table ──
    print(f"\n{'─'*80}")
    print(f"  {'Config':<20} {'N':>4} "
          f"{'T5%':>7} {'T10%':>7} {'T20%':>7} "
          f"{'CM%':>7} {'time':>6} {'p(T20)':>8}")
    print(f"{'─'*80}")

    summary_rows = []

    for name in config_names:
        results = all_data[name]
        if not results:
            print(f"  {name:<20} {'—':>4}")
            continue

        n = len(results)

        # Top-K hit rates (each day has max 5/10/20)
        t5_hits = sum(r.top5_hits for r in results)
        t5_total = n * 5
        t10_hits = sum(r.top10_hits for r in results)
        t10_total = n * 10
        t20_hits = sum(r.top20_hits for r in results)
        t20_total = n * 20

        t5 = binomial_test(t5_hits, t5_total)
        t10 = binomial_test(t10_hits, t10_total)
        t20 = binomial_test(t20_hits, t20_total)

        # CM signal
        cm_hits = sum(r.cm_q06_ge8_hits for r in results)
        cm_pool = sum(r.cm_q06_ge8_pool for r in results)
        cm = binomial_test(cm_hits, cm_pool)

        avg_time = np.mean([r.fit_time for r in results])
        avg_models = np.mean([r.n_models for r in results])

        sig_marker = " ***" if t20["significant"] else ""
        print(
            f"  {name:<20} {n:>4} "
            f"{t5['rate']:>6.1f}% {t10['rate']:>6.1f}% {t20['rate']:>6.1f}% "
            f"{cm['rate']:>6.1f}% {avg_time:>5.0f}s "
            f"{t20['p_value']:>7.4f}{sig_marker}"
        )

        summary_rows.append({
            "config": name,
            "n_days": n,
            "t5": t5, "t10": t10, "t20": t20, "cm": cm,
            "avg_time": round(avg_time),
            "avg_models": round(avg_models, 1),
        })

    print(f"{'─'*80}")
    print(f"  基线: {BASELINE*100:.0f}%  |  *** = p < 0.05 (单侧二项检验)")

    # ── Detailed stats ──
    print(f"\n{'─'*80}")
    print("  详细统计检验")
    print(f"{'─'*80}")
    for row in summary_rows:
        name = row["config"]
        print(f"\n  {name}:")
        for metric, label in [("t5", "Top-5"), ("t10", "Top-10"),
                               ("t20", "Top-20"), ("cm", "CM_q0.6_ge8")]:
            s = row[metric]
            sig = "YES" if s["significant"] else "no"
            print(
                f"    {label:<14} {s['rate']:>6.1f}% "
                f"[{s['ci_low']:.1f}%, {s['ci_high']:.1f}%] "
                f"p={s['p_value']:.4f} n={s['n']} sig={sig}"
            )

    # ── Density analysis: high-hit-day distribution ──
    print(f"\n{'─'*80}")
    print("  预测密度分析 (Top-20每日命中分布)")
    print(f"{'─'*80}")

    # Random baseline expectation: T20 hits ~ Hypergeometric(N=80, K=20, n=20)
    # mean=5.0, P(≥7)=12.6%, P(≥8)=5.1%
    from scipy.stats import hypergeom
    rv_baseline = hypergeom(80, 20, 20)
    p_ge7_baseline = 1 - rv_baseline.cdf(6)
    p_ge8_baseline = 1 - rv_baseline.cdf(7)

    print(f"\n  随机基线: P(T20≥7)={p_ge7_baseline*100:.1f}%  "
          f"P(T20≥8)={p_ge8_baseline*100:.1f}%  mean=5.0")

    print(f"\n  {'Config':<20} {'mean':>5} {'std':>5} {'max':>4} "
          f"{'≥7天':>5} {'≥7%':>6} {'≥8天':>5} {'≥8%':>6} "
          f"{'p(≥7)':>8} {'p(≥8)':>8}")
    print(f"  {'─'*78}")

    for row in summary_rows:
        name = row["config"]
        results = all_data[name]
        if not results:
            continue

        t20_daily = [r.top20_hits for r in results]
        n = len(t20_daily)
        mean_t20 = np.mean(t20_daily)
        std_t20 = np.std(t20_daily)
        max_t20 = max(t20_daily)

        ge7_days = sum(1 for x in t20_daily if x >= 7)
        ge8_days = sum(1 for x in t20_daily if x >= 8)
        ge7_pct = ge7_days / n * 100
        ge8_pct = ge8_days / n * 100

        # Binomial test: is frequency of ≥7 days higher than baseline?
        p_ge7 = binomial_test(ge7_days, n, p_ge7_baseline)
        p_ge8 = binomial_test(ge8_days, n, p_ge8_baseline)

        sig7 = " *" if p_ge7["significant"] else ""
        sig8 = " *" if p_ge8["significant"] else ""

        print(
            f"  {name:<20} {mean_t20:>5.1f} {std_t20:>5.1f} {max_t20:>4} "
            f"{ge7_days:>5} {ge7_pct:>5.1f}% {ge8_days:>5} {ge8_pct:>5.1f}% "
            f"{p_ge7['p_value']:>7.4f}{sig7} {p_ge8['p_value']:>7.4f}{sig8}"
        )

        # Store for JSON
        row["density"] = {
            "mean": round(float(mean_t20), 2),
            "std": round(float(std_t20), 2),
            "max": int(max_t20),
            "ge7_days": ge7_days, "ge7_pct": round(ge7_pct, 1),
            "ge8_days": ge8_days, "ge8_pct": round(ge8_pct, 1),
            "p_ge7": p_ge7["p_value"], "p_ge8": p_ge8["p_value"],
        }

    # Histogram for each config
    print(f"\n  Top-20命中直方图 (每日命中数分布)")
    print(f"  {'hits':<6}", end="")
    for name in config_names:
        if all_data[name]:
            print(f" {name[:12]:>12}", end="")
    print(f" {'baseline':>12}")

    for h in range(0, 15):
        row_str = f"  {h:<6}"
        for name in config_names:
            results = all_data[name]
            if not results:
                continue
            cnt = sum(1 for r in results if r.top20_hits == h)
            pct = cnt / len(results) * 100
            row_str += f" {cnt:>4}({pct:>4.1f}%)"
        # Baseline hypergeometric probability
        bp = rv_baseline.pmf(h) * 100
        row_str += f"      {bp:>4.1f}%"
        print(row_str)

    # ── Pairwise comparison (McNemar-like on T20) ──
    if len(summary_rows) >= 2:
        print(f"\n{'─'*80}")
        print("  配对对比 (T20命中率差异)")
        print(f"{'─'*80}")

        # Find common dates across configs
        for i in range(len(config_names)):
            for j in range(i + 1, len(config_names)):
                ci, cj = config_names[i], config_names[j]
                ri, rj = all_data[ci], all_data[cj]
                dates_i = {r.date: r for r in ri}
                dates_j = {r.date: r for r in rj}
                common = sorted(set(dates_i) & set(dates_j))

                if len(common) < 10:
                    print(f"  {ci} vs {cj}: 共同日期不足 ({len(common)})")
                    continue

                diff = [
                    dates_i[d].top20_hits - dates_j[d].top20_hits
                    for d in common
                ]
                mean_diff = np.mean(diff)
                t_stat, p_val = stats.ttest_rel(
                    [dates_i[d].top20_hits for d in common],
                    [dates_j[d].top20_hits for d in common],
                )
                sig = "YES" if p_val < 0.05 else "no"
                winner = ci if mean_diff > 0 else cj
                print(
                    f"  {ci} vs {cj}: "
                    f"Δ={mean_diff:+.2f}/20 "
                    f"t={t_stat:.2f} p={p_val:.4f} sig={sig} "
                    f"→ {winner}"
                )

    # ── Monthly breakdown ──
    print(f"\n{'─'*80}")
    print("  月度Top-20命中率")
    print(f"{'─'*80}")

    months: dict[str, dict[str, list]] = {}
    for name in config_names:
        for r in all_data[name]:
            m = r.date[:7]
            if m not in months:
                months[m] = {}
            if name not in months[m]:
                months[m][name] = []
            months[m][name].append(r.top20_hits)

    header = f"  {'月份':<10}"
    for name in config_names:
        header += f" {name[:12]:>14}"
    print(header)

    for m in sorted(months):
        row = f"  {m:<10}"
        for name in config_names:
            if name in months[m]:
                vals = months[m][name]
                rate = sum(vals) / (len(vals) * 20) * 100
                row += f" {rate:>13.1f}%"
            else:
                row += f" {'—':>14}"
        print(row)

    # ── Save report ──
    report_data = {
        "generated": pd.Timestamp.now().isoformat(),
        "baseline": BASELINE,
        "configs": {
            row["config"]: {
                "n_days": row["n_days"],
                "t5": row["t5"],
                "t10": row["t10"],
                "t20": row["t20"],
                "cm": row["cm"],
                "avg_time": row["avg_time"],
                "avg_models": row["avg_models"],
                "density": row.get("density", {}),
            }
            for row in summary_rows
        },
    }
    report_path = RESULTS_DIR / "report.json"
    with open(report_path, "w") as f:
        json.dump(report_data, f, indent=2, ensure_ascii=False)
    print(f"\n  Saved: {report_path}")


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description="E12-GPU 201天回测")
    parser.add_argument(
        "--configs", nargs="+", default=list(CONFIGS.keys()),
        choices=list(CONFIGS.keys()),
        help="要测试的配置 (默认: 全部)",
    )
    parser.add_argument(
        "--periods", type=int, default=201,
        help="回测天数 (默认: 201)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="只跑2天验证",
    )
    parser.add_argument(
        "--report-only", action="store_true",
        help="只生成报告",
    )
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.report_only:
        generate_report(args.configs)
        return

    print("=" * 70)
    print("E12-GPU: AutoGluon模型配置 201天GPU回测")
    print("=" * 70)

    run_backtest(args.configs, periods=args.periods, dry_run=args.dry_run)
    generate_report(args.configs)


if __name__ == "__main__":
    main()
