#!/usr/bin/env python3
"""Flag silent model losses in the daily method snapshot.

In September 2026 a dependency change dropped four AutoGluon deep models, two
TimesFM3 variants and all NeuralForecast output for a week while every report
still rendered. Two signals are compared with recent *healthy* snapshots:

* per-category entry counts: below 90% of the median, or zero;
* whole models: a model present in each of the last 7 healthy snapshots with
  none of its entries today (quantile suffixes grouped, so a single missing
  quantile, as happens occasionally, is not an alarm).

Days whose own stored check failed are left out of later baselines, so a
lasting outage cannot become the new normal. A deliberate, reviewed reduction
is acknowledged by adding the category to ``BASELINE_RESETS``.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = "ALL_METHODS_PREDICTIONS.json"
HEALTH_FILE = "pipeline_health.json"
SNAPSHOT_FILE = "ALL_METHODS_PREDICTIONS.json"
WINDOW = 14
STABLE_WINDOW = 7
MIN_HISTORY = 3
DROP_RATIO = 0.9
DATE_DIR = re.compile(r"^\d{4}-\d{2}-\d{2}$")
QUANTILE_SUFFIX = re.compile(r"_q(?:0\.\d+|mean)$")
FAILING = ("degraded", "missing_snapshot", "check_failed")
# Category -> first date whose snapshots form its baseline after a reviewed change.
BASELINE_RESETS: dict[str, str] = {
    # AutoGluon 1.6.1 upgrade (E141) replaced ChronosWithRegressor[bolt_small].
    "AutoGluon": "2026-08-09",
    # E152: NF_PatchTST_MAE became NF_PatchTST_Bernoulli (median loss removed).
    "NeuralForecast": "2026-11-07",
    # E152: the size-0 ranked_seeds "pool" is gone; E57 is newly ingested.
    "E97_Hyper": "2026-11-07",
    # E153: Sparse_ETS_s20 removed (pool identical to Sparse_Theta_s20).
    "Sparse": "2026-11-09",
}


def category_counts(rows):
    counts = {}
    for row in rows:
        if isinstance(row, dict):
            key = row.get("category")
            key = key if isinstance(key, str) and key else "unknown"
            counts[key] = counts.get(key, 0) + 1
    return counts


def model_key(method):
    return QUANTILE_SUFFIX.sub("", method)


def load_snapshot(folder):
    """{"counts": {category: n}, "methods": {method: category}}, or None."""
    try:
        rows = json.loads((Path(folder) / SNAPSHOT).read_text())["predictions"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not isinstance(rows, list):
        return None
    methods = {}
    for row in rows:
        if isinstance(row, dict) and isinstance(row.get("method"), str):
            category = row.get("category")
            methods[row["method"]] = (
                category if isinstance(category, str) and category else "unknown"
            )
    return {"counts": category_counts(rows), "methods": methods}


def stored_status(folder):
    try:
        data = json.loads((Path(folder) / HEALTH_FILE).read_text())
    except (OSError, ValueError):
        return None
    return data.get("status") if isinstance(data, dict) else None


def _models(snapshot):
    grouped = {}
    for method, category in snapshot["methods"].items():
        grouped.setdefault(model_key(method), {"category": category, "entries": 0})
        grouped[model_key(method)]["entries"] += 1
    return grouped


def assess(
    today,
    history,
    resets=None,
    drop_ratio=DROP_RATIO,
    min_history=MIN_HISTORY,
    stable_window=STABLE_WINDOW,
    date=None,
):
    """``today``: snapshot or None; ``history``: [(date, snapshot)] oldest first.

    A reset date only applies when judging ``date`` on or after it.
    """
    resets = BASELINE_RESETS if resets is None else resets
    resets = {c: d for c, d in resets.items() if date is None or d <= date}
    if today is None:
        return {"status": "missing_snapshot", "issues": [], "n_history": len(history)}
    if len(history) < min_history:
        return {
            "status": "insufficient_history",
            "issues": [],
            "today": today["counts"],
            "n_history": len(history),
        }

    def usable(category):
        start = resets.get(category, "")
        return [snap for day, snap in history if day >= start]

    categories = sorted({c for _, snap in history for c in snap["counts"]})
    baseline, issues = {}, {}
    for category in categories:
        rows = usable(category)
        if len(rows) < min_history:
            continue  # baseline rebuilding after an acknowledged change
        base = statistics.median(snap["counts"].get(category, 0) for snap in rows)
        baseline[category] = base
        count = today["counts"].get(category, 0)
        if base > 0 and count == 0:
            kind = "missing"
        elif base > 0 and count < drop_ratio * base:
            kind = "dropped"
        else:
            continue
        issues[category] = {
            "category": category,
            "today": count,
            "baseline": base,
            "kind": kind,
        }

    today_models = _models(today)
    recent = [(day, _models(snap)) for day, snap in history[-stable_window:]]
    latest = recent[-1][1]
    for model in sorted(set(latest) - set(today_models)):
        category = latest[model]["category"]
        start = resets.get(category, "")
        window = [models for day, models in recent if day >= start]
        if (
            category not in baseline
            or len(window) < min_history
            or not all(model in models for models in window)
        ):
            continue
        issue = issues.setdefault(
            category,
            {
                "category": category,
                "today": today["counts"].get(category, 0),
                "baseline": baseline[category],
                "kind": "models_gone",
            },
        )
        issue.setdefault("models_gone", []).append(model)
        issue["entries_gone"] = issue.get("entries_gone", 0) + latest[model]["entries"]
    ordered = [issues[c] for c in sorted(issues)]
    return {
        "status": "degraded" if ordered else "ok",
        "issues": ordered,
        "today": today["counts"],
        "baseline": baseline,
        "new_categories": sorted(set(today["counts"]) - set(categories)),
        "n_history": len(history),
    }


def previous_snapshots(forecast_dir, date, window=WINDOW):
    """Most recent healthy snapshots strictly before ``date`` (oldest first)."""
    folders = sorted(
        p
        for p in Path(forecast_dir).iterdir()
        if p.is_dir() and DATE_DIR.match(p.name) and p.name < date
    )
    found = []
    for folder in reversed(folders):
        if stored_status(folder) in FAILING:
            continue
        snapshot = load_snapshot(folder)
        if snapshot is not None:
            found.append((folder.name, snapshot))
            if len(found) == window:
                break
    return list(reversed(found))


STATUS_TEXT = {
    "ok": "正常",
    "degraded": "⚠️ 异常：有方法类别骤降、归零或整模型消失",
    "missing_snapshot": "⚠️ 异常：当日全方法汇总缺失或无法读取",
    "check_failed": "⚠️ 健康检查自身出错，无法确认今日模型是否完整",
    "insufficient_history": "健康快照不足，暂不判断",
}
KIND_TEXT = {"missing": "归零", "dropped": "骤降", "models_gone": "整模型消失"}


def render(date, result):
    dates = result.get("history_dates", [])
    lines = [
        f"# 流水线健康检查 — {date}",
        "",
        f"状态：**{STATUS_TEXT[result['status']]}**",
        "",
        f"基线：此前 {result['n_history']} 份健康的全方法快照"
        + (f"（{dates[0]} 至 {dates[-1]}）" if dates else "")
        + f"；类别条目数低于中位数 {DROP_RATIO:.0%} 或归零，或近 {STABLE_WINDOW} 份快照都有的模型今日全部缺失，即告警。"
        "自身告警过的日子不进入以后的基线。",
        "告警表示当日有模型没有产出，报告照常生成但方法不完整。常见原因：依赖升级（torch 与 torchvision 不匹配）、"
        "GPU/NCCL 错误、上游预测文件缺失。排查：运行 `Tools/check_env_after_upgrade.py`，查看 `logs/cron_kl8.log` 中的“失败”。",
        "",
    ]
    if result.get("error"):
        lines += [f"错误：`{result['error']}`", ""]
    if result.get("previous_draw_snapshot_missing"):
        lines += [
            f"**警告：上一期开奖日 {result['previous_draw_snapshot_missing']} 没有快照。**"
            "依赖“昨日快照”的报表 (昨日命中、趋势、共高交集等) 实际用的是更早的一份，标注的“昨日”不准确。",
            "",
        ]
    if "today" in result:
        flagged = {i["category"]: i for i in result["issues"]}
        baseline = result.get("baseline", {})
        judged = result["status"] in ("ok", "degraded")
        lines += ["|类别|今日条目数|基线中位数|状态|", "|---|---:|---:|---|"]
        for category in sorted(set(result["today"]) | set(baseline)):
            base = baseline.get(category)
            if not judged:
                status = "基线不足"
            elif category in flagged:
                status = KIND_TEXT[flagged[category]["kind"]]
            else:
                status = (
                    "新增" if category in result.get("new_categories", []) else "正常"
                )
            lines.append(
                f"|{category}|{result['today'].get(category, 0)}|"
                f"{'—' if base is None else f'{base:g}'}|{status}|"
            )
        gone = [i for i in result["issues"] if i.get("models_gone")]
        if gone:
            lines += [
                "",
                "消失的模型（近期每份健康快照都有、今日一个条目都没有）：",
                "",
            ]
            for issue in gone:
                names = issue["models_gone"]
                shown = "、".join(f"`{n}`" for n in names[:8])
                more = f" 等 {len(names)} 个" if len(names) > 8 else ""
                lines.append(
                    f"- {issue['category']}：{shown}{more}（共 {issue['entries_gone']} 个条目）"
                )
    return "\n".join(lines) + "\n"


DRAWS_CSV = ROOT / "Data" / "kl8_data.csv"


def missing_previous_draw_snapshot(forecast_dir, date, draws_csv=DRAWS_CSV):
    """Date of the last draw before ``date`` if it has no snapshot folder, else None."""
    import csv

    try:
        with open(draws_csv, newline="") as fh:
            prev = [
                row["date"] for row in csv.DictReader(fh) if row.get("date", "") < date
            ]
    except OSError:
        return None
    if not prev:
        return None
    last = max(prev)
    folder = Path(forecast_dir) / last
    return None if (folder / SNAPSHOT_FILE).exists() else last


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", required=True)
    parser.add_argument("--forecast-dir", type=Path, default=ROOT / "Forecasted/kl8")
    args = parser.parse_args(argv)
    folder = args.forecast_dir / args.date
    try:
        history = previous_snapshots(args.forecast_dir, args.date)
        result = assess(load_snapshot(folder), history, date=args.date)
    except Exception as exc:  # the check itself must never fail silently
        history = []
        result = {
            "status": "check_failed",
            "issues": [],
            "n_history": 0,
            "error": f"{type(exc).__name__}: {exc}",
        }
    result["date"] = args.date
    result["history_dates"] = [day for day, _ in history]
    missing = missing_previous_draw_snapshot(args.forecast_dir, args.date, DRAWS_CSV)
    # E152: 2026-11-05 had a draw but no snapshot; downstream reports silently
    # treated 11-04 as "yesterday" and this check still said ok. Reported in its
    # own field so today's (healthy) snapshot still enters later baselines.
    result["previous_draw_snapshot_missing"] = missing
    folder.mkdir(parents=True, exist_ok=True)
    (folder / HEALTH_FILE).write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    (folder / "PIPELINE_HEALTH.md").write_text(render(args.date, result))
    print(folder / "PIPELINE_HEALTH.md")
    return 1 if result["status"] in FAILING else 0


if __name__ == "__main__":
    raise SystemExit(main())
