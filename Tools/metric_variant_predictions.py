#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E140: 用 AutoGluon 1.6 新增的 MAEB / WAPEB / MQL 各训一套, 单独出预测文件.

生产的 eval_metric 仍然是 SQL (E140 实测结论: MQL≡WQL 只是重标定;
MAEB/WAPEB 只看 mean 列、对分位扇面完全不敏感, 且会把 E103 的等距梯子排到
第 1 名). 这里不改生产, 只是把这三个指标各自选出来的模型和号池**单独落盘**,
方便肉眼对照它们到底选出了什么。

必须用 AutoGluon >= 1.6 运行 (这三个指标 1.5 里不存在):

    .venv-ag16/bin/python Tools/metric_variant_predictions.py

输出到当日目录:
    predictions_MAEB.csv / predictions_WAPEB.csv / predictions_MQL.csv
    (+ 各自 _detailed.csv)
    METRIC_VARIANTS.md   —— 与生产 SQL 的对照
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from datetime import timedelta
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
DEFAULT_METRICS = ["MAEB", "WAPEB", "MQL"]


def _load_kl8_module():
    path = REPO / "kl8Forecasting" / "kl8_forecasting.py"
    spec = importlib.util.spec_from_file_location("kl8_forecasting", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _top20(row) -> set[int]:
    return {
        int(row[f"number_{i}"])
        for i in range(1, 21)
        if pd.notna(row.get(f"number_{i}"))
    }


def _jaccard(a: set[int], b: set[int]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def _pool_of(df: pd.DataFrame, model: str, quantile: str) -> set[int] | None:
    sel = df[(df["model"] == model) & (df["quantile"].astype(str) == quantile)]
    if sel.empty:
        return None
    return _top20(sel.iloc[0])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", nargs="+", default=DEFAULT_METRICS)
    parser.add_argument("--time-limit", type=int, default=600)
    parser.add_argument("--preset", default="high_quality")
    parser.add_argument("--date", default=None, help="输出目录日期 (默认按数据推算)")
    args = parser.parse_args()

    import autogluon.timeseries as agts
    from autogluon.timeseries import TimeSeriesPredictor
    from autogluon.timeseries.metrics import (
        AVAILABLE_METRICS,
        check_get_evaluation_metric,
    )

    print(f"AutoGluon TimeSeries {agts.__version__}")

    missing = [m for m in args.metrics if m not in AVAILABLE_METRICS]
    if missing:
        print(
            f"ERROR: 本环境的 AutoGluon {agts.__version__} 没有指标 {missing}。\n"
            f"       这些是 1.6 新增的, 请用 .venv-ag16/bin/python 运行。\n"
            f"       可用: {sorted(AVAILABLE_METRICS)}"
        )
        return 2

    # BIAS 一类 evaluate_only 指标不能当 eval_metric, 提前拦掉
    bad = []
    for m in args.metrics:
        if getattr(
            check_get_evaluation_metric(m, prediction_length=1), "evaluate_only", False
        ):
            bad.append(m)
    if bad:
        print(
            f"ERROR: {bad} 是 evaluate_only 指标 (optimum=0, 两侧都算差), 不能用于模型选择。"
        )
        return 2

    mod = _load_kl8_module()
    # E140: 见 kl8_forecasting.patch_lightning_matmul_check 的说明 —— 不打补丁
    # 的话 Chronos2SmallFineTuned 会把后面的 TFT / DeepAR 训崩
    mod.patch_lightning_matmul_check()

    print("\n[1/3] 数据准备 (复用生产代码路径)...")
    df, target_cols = mod.load_and_preprocess_data(str(REPO / "Data" / "kl8_data.csv"))
    ts_data = mod.prepare_timeseries_data(df, target_cols)
    future_cov = mod.prepare_known_covariates_future(df, target_cols, 1)

    forecast_date = (
        pd.Timestamp(args.date) if args.date else df["date"].max() + timedelta(days=1)
    )
    out_dir = REPO / "Forecasted" / "kl8" / forecast_date.strftime("%Y-%m-%d")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"  输出目录: {out_dir}")

    summary: dict[str, dict] = {}
    for idx, metric in enumerate(args.metrics, 1):
        print(f"\n[2/3] ({idx}/{len(args.metrics)}) 训练 eval_metric={metric} ...")
        predictor = TimeSeriesPredictor(
            prediction_length=1,
            path=str(out_dir / f"ag_models_{metric}"),
            target="target",
            eval_metric=metric,
            eval_metric_seasonal_period=1,
            quantile_levels=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
            known_covariates_names=["_day_of_week", "_day_gap"],
            freq="ns",
        )
        predictor.fit(
            train_data=ts_data,
            presets=args.preset,
            time_limit=args.time_limit,
            num_val_windows=2,
        )
        predictions = predictor.predict(ts_data, known_covariates=future_cov)
        lb = predictor.leaderboard(ts_data)

        mod.save_predictions(
            predictions,
            predictor,
            forecast_date,
            str(out_dir),
            target_cols,
            args.preset,
            ts_data,
            future_cov,
            filename=f"predictions_{metric}.csv",
            detailed_filename=f"predictions_{metric}_detailed.csv",
        )

        summary[metric] = {
            "best_model_val": str(
                lb.sort_values("score_val", ascending=False).iloc[0]["model"]
            ),
            "best_model_test": str(lb.iloc[0]["model"]),
            "models_trained": [str(m) for m in lb["model"].tolist()],
            "score_val_best": float(lb["score_val"].max()),
        }
        print(f"  最优模型 (val): {summary[metric]['best_model_val']}")

    # ---------------- 对照报表 ----------------
    print("\n[3/3] 生成对照报表 METRIC_VARIANTS.md ...")
    prod_path = out_dir / "predictions.csv"
    prod = pd.read_csv(prod_path) if prod_path.exists() else None

    lines: list[str] = []
    lines.append(
        f"# Metric 变体预测对照 (E140) — {forecast_date.strftime('%Y-%m-%d')}\n"
    )
    lines.append(
        "> 生产的 `eval_metric` 仍然是 **SQL**（`predictions.csv`）。本页是把 AutoGluon 1.6 "
        "新增的 **MAEB / WAPEB / MQL** 各训一套后单独落盘的结果，只供对照，**不参与生产选号**。\n"
    )
    lines.append(
        "> ⚠️ E140 实测结论（`experiments/e140_metric_selection/`，留出最后 200 期、6 个候选预测）：\n"
        "> - **MQL ≡ WQL**：比值离散度 2.2e-16，排序完全一致 —— 只是重标定，不改变任何模型选择。\n"
        "> - **MAEB / WAPEB 只读 `mean` 列**，对分位扇面宽窄完全不敏感（收窄一半/正确/放大一倍"
        "三者得分极差 0.00e+00），而下游号池吃的是 q0.1..q0.9。\n"
        "> - 更关键：**MAEB/WAPEB 会把 E103 的等距梯子排到第 1 名**（梯子天然无偏，偏差惩罚项"
        "反而奖励它），用它们选型会把管线推向坍缩。\n"
    )
    lines.append(
        f"> 本页由 AutoGluon **{agts.__version__}** 生成（生产是 1.5.0）。因此这里的模型集"
        f"**包含 1.6 才有的 `Toto2`**，生产的 `predictions.csv` 里没有。\n"
    )

    lines.append("\n## 各 metric 选出的最优模型\n")
    lines.append("| eval_metric | 最优模型 (验证集) | 训练出的模型数 |")
    lines.append("|---|---|---:|")
    if prod is not None:
        lines.append(
            f"| **SQL**（生产） | — 见 `predictions.csv` | {prod['model'].nunique()} |"
        )
    for m in args.metrics:
        s = summary[m]
        lines.append(f"| {m} | `{s['best_model_val']}` | {len(s['models_trained'])} |")

    if prod is not None:
        lines.append("\n## WeightedEnsemble 号池 与生产 SQL 的重合度\n")
        lines.append(
            "对每个分位取 WeightedEnsemble 的 20 号池，和生产 SQL 的同分位号池比 Jaccard。\n"
        )
        header = "| 分位 | " + " | ".join(args.metrics) + " |"
        lines.append(header)
        lines.append("|---" * (len(args.metrics) + 1) + "|")
        variant_frames = {
            m: pd.read_csv(out_dir / f"predictions_{m}.csv") for m in args.metrics
        }
        for q in ["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9"]:
            base = _pool_of(prod, "WeightedEnsemble", q)
            if base is None:
                continue
            cells = []
            for m in args.metrics:
                other = _pool_of(variant_frames[m], "WeightedEnsemble", q)
                cells.append("—" if other is None else f"{_jaccard(base, other):.2f}")
            lines.append(f"| q{q} | " + " | ".join(cells) + " |")

        lines.append("\n## 退化行过滤情况\n")
        lines.append(
            "`save_predictions` 会删掉与上期开奖 20/20 完全一致的行（统计模型 fallback "
            "成 SeasonalNaive 时，其 `mean`/`q0.5` 就是复读上期）。缺失的分位即被过滤者。\n"
        )
        lines.append("| 文件 | 模型 | 缺失的分位 |")
        lines.append("|---|---|---|")
        all_q = {"0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "mean"}
        for label, frame in [("predictions.csv (SQL)", prod)] + [
            (f"predictions_{m}.csv", variant_frames[m]) for m in args.metrics
        ]:
            for model, g in frame.groupby("model"):
                miss = sorted(all_q - set(g["quantile"].astype(str)))
                if miss:
                    lines.append(f"| {label} | `{model}` | {', '.join(miss)} |")

    lines.append(
        "\n---\n**诚实底线**: 换 metric 不产生 edge。KL8 每号命中率恒为 25% "
        "(i.i.d. Bernoulli)，本页只用于观察不同选型目标会挑出什么模型/号池。\n"
    )

    md_path = out_dir / "METRIC_VARIANTS.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")
    json_path = out_dir / "metric_variants.json"
    json_path.write_text(
        json.dumps(
            {"autogluon_version": agts.__version__, "metrics": summary},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"  Saved: {md_path}")
    print(f"  Saved: {json_path}")
    for m in args.metrics:
        print(f"  Saved: {out_dir / f'predictions_{m}.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
