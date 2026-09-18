#!/usr/bin/env python3
"""E146: reproducible, equal-size, issue-ordered research on 40%/45% hits.

Only reads Forecasted snapshots. Report metadata is checked using E145's
same-day/pre-draw/data-cutoff gate, but cannot prove per-pool creation times.
This is an exploratory archive replay, never a verified prospective trial.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from scipy.stats import binomtest, hypergeom

ROOT = Path(__file__).resolve().parents[1]
SEED = 20260918
WINDOW = 14
MIN_OBS = 7
PRIOR_STRENGTH = 14
RULES = (
    "freq40_14",
    "freq45_14",
    "shrink40_14",
    "density14",
    "yesterday_best",
    "fixed20",
    "random20",
)
THRESHOLDS = (7, 8, 9, 10)


def null_tail(threshold):
    """Uniform draw: X ~ Hypergeom(80, 20, 20), E[X] = 5."""
    return float(hypergeom.sf(threshold - 1, 80, 20, 20))


def bh_qvalues(pvalues):
    arr = np.asarray(pvalues, dtype=float)
    if not len(arr):
        return []
    order = np.argsort(arr, kind="stable")
    ranked = arr[order] * len(arr) / np.arange(1, len(arr) + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    result = np.empty(len(arr))
    result[order] = np.minimum(adjusted, 1)
    return result.tolist()


def validate_pools(rows):
    """Reject malformed/non-20 pools; collapse identical sets before selection.

    The lexicographically first method names the pool. Aliases remain available
    to update each method's historical observations, never as extra candidates.
    """
    if not isinstance(rows, list):
        raise ValueError("predictions must be a list")
    grouped, reasons = defaultdict(list), Counter()
    methods = {}
    for row in rows:
        if not isinstance(row, dict):
            reasons["not_an_object"] += 1
            continue
        numbers = row.get("numbers", [])
        if (
            not isinstance(numbers, list)
            or len(numbers) != 20
            or any(type(n) is not int or not 1 <= n <= 80 for n in numbers)
            or len(set(numbers)) != 20
            or row.get("size") != 20
            or not isinstance(row.get("method"), str)
            or not row["method"]
        ):
            reasons["invalid_or_non20"] += 1
            continue
        key = tuple(sorted(numbers))
        if row["method"] in methods and methods[row["method"]] != key:
            raise ValueError(f"conflicting pools for method {row['method']}")
        methods[row["method"]] = key
        grouped[key].append(row)
    pools = []
    for numbers, aliases in grouped.items():
        ordered = sorted(aliases, key=lambda r: r["method"])
        pools.append(
            {
                "method": ordered[0]["method"],
                "category": ordered[0].get("category", "unknown"),
                "numbers": list(numbers),
                "aliases": sorted({r["method"] for r in ordered}),
            }
        )
    valid = sum(map(len, grouped.values()))
    audit = {
        "total_rows": len(rows),
        "valid_rows": valid,
        "unique_pools": len(pools),
        "duplicate_rows": valid - len(pools),
        "duplicate_pool_groups": sum(len(v) > 1 for v in grouped.values()),
        "rejected_rows": sum(reasons.values()),
        "rejection_reasons": dict(reasons),
    }
    return sorted(pools, key=lambda p: p["method"]), audit


def load_draws(path):
    draws = {}
    with Path(path).open(newline="") as handle:
        for row in csv.DictReader(handle):
            issue = int(row["issue"])
            draw = {
                "issue": issue,
                "date": row["date"],
                "numbers": [int(row[f"num_{i}"]) for i in range(1, 21)],
            }
            if len(set(draw["numbers"])) != 20 or not all(
                1 <= n <= 80 for n in draw["numbers"]
            ):
                raise ValueError(f"invalid draw {issue}")
            if issue in draws and draws[issue] != draw:
                raise ValueError(f"conflicting draw issue {issue}")
            draws[issue] = draw
    return sorted(draws.values(), key=lambda d: d["issue"])


def _local_time(value):
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is not None:
        stamp = stamp.astimezone(ZoneInfo("Asia/Shanghai")).replace(tzinfo=None)
    return stamp


def load_snapshot(folder, draws):
    """Validate available metadata, not a claim of immutable pre-draw custody."""
    folder = Path(folder)
    day = folder.name
    paths = [
        folder / name
        for name in (
            "ALL_METHODS_PREDICTIONS.json",
            "daily_report.json",
            "predictions.csv",
        )
    ]
    snapshot = json.loads(paths[0].read_text())
    report = json.loads(paths[1].read_text())
    if not isinstance(snapshot, dict) or not isinstance(report, dict):
        raise ValueError("snapshot and report must be JSON objects")
    if snapshot.get("date") != day or report.get("date") != day:
        raise ValueError("snapshot/report date mismatch")
    deadline = datetime.fromisoformat(day + "T21:30:00")
    generated = _local_time(report["generated_at"])
    if generated.date().isoformat() != day or generated >= deadline:
        raise ValueError("generated_at is not same-day before 21:30 Asia/Shanghai")
    previous = [d for d in draws if d["date"] < day]
    if not previous:
        raise ValueError("no prior draw")
    cutoff = max(previous, key=lambda d: d["issue"])
    if report.get("data_date") != cutoff["date"]:
        raise ValueError("data_date is not the previous draw issue")
    with paths[2].open(newline="") as handle:
        ag_rows = list(csv.DictReader(handle))
    if not ag_rows:
        raise ValueError("empty AutoGluon CSV")
    for row in ag_rows:
        stamp = _local_time(row["timestamp"])
        if stamp.date().isoformat() != day or stamp >= deadline:
            raise ValueError("AutoGluon timestamp is not same-day before draw")
    pools, audit = validate_pools(snapshot["predictions"])
    audit.update(
        {
            "date": day,
            "generated_at": report["generated_at"],
            "data_date": cutoff["date"],
            "cutoff_issue": cutoff["issue"],
            "metadata_checks_passed": True,
            "strict_prospective_verified": False,
            "per_pool_generated_at_available": all(
                isinstance(row, dict) and bool(row.get("generated_at"))
                for row in snapshot["predictions"]
            ),
            "archive_limit": "Aggregate report timestamps do not authenticate each pool; backfill cannot be excluded.",
            "sha256": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
            },
        }
    )
    return {"pools": pools, "audit": audit}


def select_pool(rule, pools, history, prior_issues, target_issue):
    """Select using previous draw issues only; caller scores the result later."""
    if rule == "fixed20":
        return {"method": "control_fixed_1_to_20", "numbers": list(range(1, 21))}
    if rule == "random20":
        rng = np.random.default_rng(np.random.SeedSequence([SEED, target_issue]))
        return {
            "method": "control_seeded_random20",
            "numbers": sorted(
                rng.choice(np.arange(1, 81), size=20, replace=False).tolist()
            ),
        }
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule}")
    recent_issues = sorted({i for i in prior_issues if i < target_issue})[-WINDOW:]
    if not recent_issues:
        return None
    allowed = set(recent_issues)
    scored = []
    for pool in pools:
        hist = [r for r in history.get(pool["method"], []) if r["issue"] in allowed]
        if rule == "yesterday_best":
            recent = [r["hits"] for r in hist if r["issue"] == recent_issues[-1]]
            if not recent:
                continue
            score = recent[-1]
        else:
            if len(hist) < MIN_OBS:
                continue
            hits = np.array([r["hits"] for r in hist])
            if rule == "freq40_14":
                score = float(np.mean(hits >= 8))
            elif rule == "freq45_14":
                score = float(np.mean(hits >= 9))
            elif rule == "shrink40_14":
                score = float(
                    (sum(hits >= 8) + PRIOR_STRENGTH * null_tail(8))
                    / (len(hits) + PRIOR_STRENGTH)
                    - null_tail(8)
                )
            else:
                score = float(hits.mean() / 20)
        scored.append((-score, pool["method"], pool, len(hist)))
    if not scored:
        return None
    neg_score, _, chosen, n_obs = min(scored, key=lambda x: (x[0], x[1]))
    return {
        "method": chosen["method"],
        "numbers": chosen["numbers"],
        "selection_score": -neg_score,
        "n_prior_observations": n_obs,
    }


def _observe(history, pools, draw):
    actual = set(draw["numbers"])
    for pool in pools:
        hits = len(set(pool["numbers"]) & actual)
        for method in pool["aliases"]:
            history[method].append({"issue": draw["issue"], "hits": hits})


def walk_forward(draws, snapshots, first_issue, history_start_issue=0):
    history, prior_issues, rows = defaultdict(list), [], []
    for draw in sorted(draws, key=lambda d: d["issue"]):
        issue = draw["issue"]
        if issue < history_start_issue:
            continue
        pools = snapshots.get(issue, {}).get("pools", [])
        if issue >= first_issue:
            # Intentionally finish every selection before revealing this outcome.
            selected = {
                rule: select_pool(rule, pools, history, prior_issues, issue)
                for rule in RULES
            }
            for rule, chosen in selected.items():
                if chosen is not None:
                    rows.append(
                        {
                            "rule": rule,
                            "issue": issue,
                            "date": draw["date"],
                            **chosen,
                            "hits": len(set(chosen["numbers"]) & set(draw["numbers"])),
                        }
                    )
        _observe(history, pools, draw)
        prior_issues.append(issue)  # Missing snapshots still consume one draw.
    return rows


@lru_cache(maxsize=256)
def _sum_null(n):
    single = hypergeom.pmf(np.arange(21), 80, 20, 20)
    dist = np.array([1.0])
    for _ in range(n):
        dist = np.convolve(dist, single)
    return dist


def summarize(rows, n_boot=4000):
    if not rows:
        return {"n_draws": 0}
    hits = np.asarray([r["hits"] for r in rows], dtype=int)
    if len({r["issue"] for r in rows}) != len(rows):
        raise ValueError("summary must have one pool per draw")
    rng = np.random.default_rng(SEED)
    sampled = hits[rng.integers(0, len(hits), (n_boot, len(hits)))]
    result = {
        "n_draws": len(rows),
        "mean_hits": float(hits.mean()),
        "mean_ci95": np.quantile(sampled.mean(axis=1), [0.025, 0.975]).tolist(),
        "hit_density": float(hits.mean() / 20),
        "mean_null_p": min(1.0, float(_sum_null(len(hits))[int(hits.sum()) :].sum())),
    }
    for threshold in THRESHOLDS:
        successes = int(sum(hits >= threshold))
        exact_ci = binomtest(successes, len(hits)).proportion_ci(method="exact")
        result.update(
            {
                f"n_ge{threshold}": successes,
                f"p_ge{threshold}": successes / len(hits),
                f"p_ge{threshold}_ci95": [float(exact_ci.low), float(exact_ci.high)],
                f"tail_ge{threshold}_null_p": float(
                    binomtest(
                        successes,
                        len(hits),
                        null_tail(threshold),
                        alternative="greater",
                    ).pvalue
                ),
            }
        )
    return result


def _paired_difference(rows, control_rows):
    control = {r["issue"]: r["hits"] for r in control_rows}
    matched = [r for r in rows if r["issue"] in control]
    selected = np.array([r["hits"] for r in matched])
    baseline = np.array([control[r["issue"]] for r in matched])
    differences = selected - baseline
    if not len(differences):
        return {"n_paired_draws": 0}
    rng = np.random.default_rng(SEED)
    resampled = differences[rng.integers(0, len(differences), (4000, len(differences)))]
    result = {
        "n_paired_draws": len(differences),
        "mean_hits_difference": float(differences.mean()),
        "difference_ci95": np.quantile(resampled.mean(axis=1), [0.025, 0.975]).tolist(),
    }
    for threshold in THRESHOLDS:
        result[f"p_ge{threshold}_difference"] = float(
            (selected >= threshold).mean() - (baseline >= threshold).mean()
        )
    promotion_deltas = [result["mean_hits_difference"]] + [
        result[f"p_ge{k}_difference"] for k in (7, 8, 10)
    ]
    result["point_estimate_pareto_dominates"] = all(
        d >= 0 for d in promotion_deltas
    ) and any(d > 0 for d in promotion_deltas)
    return result


def _window_summary(rows, dates):
    rows = [r for r in rows if r["date"] in dates]
    by_rule = {rule: [r for r in rows if r["rule"] == rule] for rule in RULES}
    result = {rule: summarize(selected) for rule, selected in by_rule.items()}
    for rule in RULES:
        for control in ("fixed20", "random20"):
            result[rule]["vs_" + control] = _paired_difference(
                by_rule[rule], by_rule[control]
            )
    return result


def _adjust_summaries(summaries):
    tests = [
        (summary, key, value)
        for summary in summaries
        for key, value in summary.items()
        if key.endswith("_null_p")
    ]
    for (summary, key, _), q in zip(tests, bh_qvalues([t[2] for t in tests])):
        summary[key.replace("_null_p", "_bh_q")] = q
    return len(tests)


def _method_table(draws, snapshots, first_issue):
    history = defaultdict(list)
    trajectories = defaultdict(list)
    for draw in draws:
        if draw["issue"] >= first_issue:
            pools = snapshots.get(draw["issue"], {}).get("pools", [])
            _observe(history, pools, draw)
            for pool in pools:
                for method in pool["aliases"]:
                    trajectories[method].append((draw["issue"], tuple(pool["numbers"])))
    # Deduplicate prediction trajectories, never coincidentally equal outcomes.
    # This fixed-method table is descriptive and not a selection strategy.
    grouped = defaultdict(list)
    for method, rows in history.items():
        if len(rows) >= MIN_OBS:
            grouped[tuple(trajectories[method])].append(method)
    summaries = []
    for aliases in grouped.values():
        rows = history[min(aliases)]
        summaries.append(
            {
                "method": min(aliases),
                "aliases": sorted(aliases),
                **summarize(rows, n_boot=1000),
            }
        )
    n_tests = _adjust_summaries(summaries)
    return {
        "n_methods_before_history_dedup": len(history),
        "n_unique_histories": len(summaries),
        "bh_test_count": n_tests,
        "scope": "post-hoc fixed-method histories, separate BH family; no promotion",
        "top40": sorted(
            summaries, key=lambda s: (-s["n_ge8"], -s["mean_hits"], s["method"])
        )[:15],
        "top45": sorted(
            summaries, key=lambda s: (-s["n_ge9"], -s["mean_hits"], s["method"])
        )[:15],
        "n_any_bh_pass_005": sum(
            any(v < 0.05 for k, v in s.items() if k.endswith("_bh_q"))
            for s in summaries
        ),
    }


def validate_target(all_draws, target_date, target_issue):
    """Check the date/issue pair before selecting the historical cutoff."""
    target = datetime.strptime(target_date, "%Y-%m-%d").date()
    if target.isoformat() != target_date:
        raise ValueError("target date must use YYYY-MM-DD")
    known = [d for d in all_draws if d["date"] == target_date]
    previous = sorted(
        [d for d in all_draws if d["date"] < target_date], key=lambda d: d["issue"]
    )
    if not previous:
        raise ValueError("target issue has no preceding draw")
    if known:
        expected = known[0]["issue"]
    else:
        if any(d["date"] > target_date for d in all_draws):
            raise ValueError("target issue date is absent inside the draw history")
        last = previous[-1]["issue"]
        # New-year issue numbering restarts at 001; validate the supplied pair.
        expected = last + 1 if last // 1000 == target.year else target.year * 1000 + 1
    if target_issue != expected or target_issue <= previous[-1]["issue"]:
        raise ValueError(
            f"target issue {target_issue} does not match {target_date}; expected {expected}"
        )
    return previous


def run_research(data_csv, forecast_dir, target_date, target_issue, start_date):
    all_draws = load_draws(data_csv)
    draws = validate_target(all_draws, target_date, target_issue)
    main_draws = [d for d in draws if d["date"] >= start_date]
    if len(main_draws) <= WINDOW:
        raise ValueError("need more than 14 post-fix draws")
    sensitivity = draws[-90:]
    load_from = max(0, len(draws) - 90 - WINDOW)
    snapshots, audits, excluded = {}, [], []
    for draw in draws[load_from:]:
        try:
            snapshot = load_snapshot(Path(forecast_dir) / draw["date"], all_draws)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            excluded.append(
                {"issue": draw["issue"], "date": draw["date"], "reason": str(exc)}
            )
            continue
        snapshots[draw["issue"]] = snapshot
        audits.append(snapshot["audit"])
    loaded_draws = draws[load_from:]
    replay = walk_forward(loaded_draws, snapshots, sensitivity[0]["issue"])
    post_fix = walk_forward(
        main_draws, snapshots, main_draws[WINDOW]["issue"], main_draws[0]["issue"]
    )
    main_dates = [d["date"] for d in main_draws]
    windows = {
        "post_fix_39_with_earlier_warmup": _window_summary(replay, set(main_dates)),
        "post_fix_burnin14": _window_summary(post_fix, set(main_dates[WINDOW:])),
        "sensitivity_last90": _window_summary(replay, {d["date"] for d in sensitivity}),
        "first_half_post_fix": _window_summary(
            replay, set(main_dates[: len(main_dates) // 2])
        ),
        "second_half_post_fix": _window_summary(
            replay, set(main_dates[len(main_dates) // 2 :])
        ),
    }
    n_tests = _adjust_summaries(
        [s for window in windows.values() for s in window.values()]
    )
    today = load_snapshot(Path(forecast_dir) / target_date, all_draws)
    history = defaultdict(list)
    for draw in loaded_draws:
        _observe(history, snapshots.get(draw["issue"], {}).get("pools", []), draw)
    # NF failure leaves no valid NF pool today; malformed/empty entries are
    # already rejected without filling them with arbitrary numbers.
    candidates = {
        rule: select_pool(
            rule, today["pools"], history, [d["issue"] for d in draws], target_issue
        )
        for rule in RULES
    }
    return {
        "experiment": "E146",
        "target_date": target_date,
        "target_issue": target_issue,
        "latest_draw": draws[-1],
        "seed": SEED,
        "data_sha256": hashlib.sha256(Path(data_csv).read_bytes()).hexdigest(),
        "protocol": {
            "size": 20,
            "40_percent_means_hits_ge": 8,
            "45_percent_means_hits_ge": 9,
            "rules": list(RULES),
            "window_issues": WINDOW,
            "min_observations": MIN_OBS,
            "beta_prior_strength": PRIOR_STRENGTH,
            "tie_break": "lexicographic canonical method name",
            "same_pool_alias_rule": "deduplicate current sets; use lexicographically first alias's history",
            "alias_limit": "a newly appearing canonical alias can mask a longer-lived alias's history; tie policy is fixed and not optimized after outcomes",
            "main_date_range": [main_dates[0], main_dates[-1]],
            "pure_post_fix_range": [main_dates[WINDOW], main_dates[-1]],
            "sensitivity_range": [sensitivity[0]["date"], sensitivity[-1]["date"]],
            "provenance": "metadata-checked archive replay; per-pool pre-draw generation and absence of backfill unverified",
            "warmup_limit": "39-draw view uses earlier pre-fix history initially; burnin14 view uses only post-fix observations",
            "null_assumption": "uniform independent 20-of-80 draws and archive pools actually chosen before outcomes",
            "inference_limit": "exploratory rules chosen after viewing related project history; BH is descriptive and not a prospective guarantee",
            "bootstrap": "resample whole draw issues (not individual numbers); iid issue bootstrap does not prove serial independence",
            "tail_intervals": "two-sided 95% Clopper-Pearson exact binomial intervals; zero events do not imply zero probability",
            "bh_family": "all 7 rules x 5 windows x (mean plus 4 tail metrics), including both controls",
            "bh_test_count": n_tests,
            "automatic_sota_promotion": False,
            "pareto_rule": "paired point estimates require nonnegative deltas on mean/P>=7/P>=8/P>=10 and at least one positive; descriptive dominance alone never authorizes promotion",
            "today_record_rule": "shrink40_14",
            "today_record_status": "preset research candidate; not selected by this replay's performance; no established edge",
        },
        "null": {"mean_hits": 5, **{f"p_ge{k}": null_tail(k) for k in THRESHOLDS}},
        "windows": windows,
        "fixed_method_descriptive": _method_table(
            draws, snapshots, main_draws[0]["issue"]
        ),
        "snapshots": audits,
        "excluded_snapshots": excluded,
        "today_snapshot": today["audit"],
        "today_candidates": candidates,
        "replay_rows": replay,
        "post_fix_rows": post_fix,
    }


def render_markdown(result):
    p = result["protocol"]
    lines = [
        "# E146：40% / 45% 高命中方法复核",
        "",
        f"目标 {result['target_date']} / {result['target_issue']}；数据截止 {result['latest_draw']['date']} / {result['latest_draw']['issue']}。",
        "固定 20 号池：40% = ≥8 命中，45% = ≥9 命中。空池、不足20号、重复号码均剔除，不补数。",
        "档案逐期回放通过报告日期、21:30前时间戳和前一期 data_date 检查；逐池生成时间及无回填未获证明，不能称前瞻实测。",
        "",
        "规则：最近14个开奖期的 ≥8 / ≥9 比例、向随机基线收缩的 ≥8 比例、平均密度；至少7次历史观察。另测上一期最高（字典序打破平局）、固定1–20、按issue确定种子的随机20号。",
        "同日同池仅保留字典序最小的方法标签，别名保留供历史更新。所有规则先选当期池，再读取当期结果。",
        "",
        f"随机同尺寸基线：mean=5，P(≥8)={result['null']['p_ge8']:.4%}，P(≥9)={result['null']['p_ge9']:.4%}，P(≥10)={result['null']['p_ge10']:.4%}。",
        "BH 同时校正7规则×5窗口×5指标=175项（均值及≥7/8/9/10）；固定方法的事后排名单独校正。均值区间按完整开奖期重采样；尾比例采用 Clopper–Pearson 精确二项区间，0次不等于概率为0。",
        "",
    ]
    for name, window in result["windows"].items():
        lines += [
            f"## {name}",
            "",
            "|规则|期数|均值 [95%CI]|≥7|≥8 (40%)|≥9 (45%)|≥10|mean BH q|",
            "|---|---:|---|---:|---:|---:|---:|---:|",
        ]
        for rule, s in window.items():
            if s["n_draws"]:
                ci = s["mean_ci95"]
                lines.append(
                    f"|{rule}|{s['n_draws']}|{s['mean_hits']:.3f} [{ci[0]:.3f},{ci[1]:.3f}]|"
                    + "|".join(f"{s[f'p_ge{k}']:.1%}" for k in THRESHOLDS)
                    + f"|{s['mean_bh_q']:.3f}|"
                )
        lines.append("")
    lines += [
        "39期视图的首14期可能使用修复前预热记录；burnin14 从修复后第15期起评分，样本更小。90期是敏感性分析，包含旧模型版本。",
        "这些结果不构成稳定命中率提高的证据。探索冠军不自动替换 SOTA；后续应冻结一个规则并持续记录开奖前快照。",
        "",
        "## 40% / 45% 事后固定方法排行",
        "",
    ]
    for key, label in (("top40", "40%"), ("top45", "45%")):
        lines += [
            f"### {label}",
            "",
            "|方法|期数|均值|≥8次|≥9次|mean BH q|",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for s in result["fixed_method_descriptive"][key][:8]:
            lines.append(
                f"|{s['method']}|{s['n_draws']}|{s['mean_hits']:.3f}|{s['n_ge8']}|{s['n_ge9']}|{s['mean_bh_q']:.3f}|"
            )
        lines.append("")
    lines += [
        "## 今日候选（每条20号候选池）",
        "",
        "规则尚无已验证预测优势；多个候选不是免费增加单池命中率，不能合并成40/45个“命中号码”。",
        "固定记录主候选为 shrink40_14，freq45_14 作为45%频次对照；未按本次回测冠军挑选主候选。freq40_14 与 shrink40_14 今天相同，候选之间也可能高度相关。",
        "",
    ]
    for rule, chosen in result["today_candidates"].items():
        if chosen:
            lines.append(
                f"- **{rule}** / `{chosen['method']}`："
                + " ".join(f"{n:02d}" for n in chosen["numbers"])
            )
    valid = sum(
        s["valid_rows"]
        for s in result["snapshots"]
        if s["date"] >= p["main_date_range"][0]
    )
    duplicates = sum(
        s["duplicate_rows"]
        for s in result["snapshots"]
        if s["date"] >= p["main_date_range"][0]
    )
    lines += [
        "",
        "## 审计",
        "",
        f"主区间合法20池原始行 {valid}，同日同池重复行 {duplicates}；完整日期级审计、文件哈希、拒绝原因及逐期选择见 JSON。",
        f"今日：{json.dumps(result['today_snapshot'], ensure_ascii=False)}",
        "",
        f"复现：`.venv/bin/python Tools/high_hit_research.py --date {result['target_date']} --issue {result['target_issue']}`。默认日期/期号固定为 E146 原始实验，供重现使用。",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="2026-09-18")
    parser.add_argument("--issue", type=int, default=2026251)
    parser.add_argument("--start-date", default="2026-08-10")
    parser.add_argument("--data", type=Path, default=ROOT / "Data/kl8_data.csv")
    parser.add_argument("--forecast-dir", type=Path, default=ROOT / "Forecasted/kl8")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "experiments/e146_high_hit"
    )
    args = parser.parse_args()
    result = run_research(
        args.data, args.forecast_dir, args.date, args.issue, args.start_date
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "e146_results.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    (args.output / "E146_RESULTS.md").write_text(render_markdown(result))
    print(
        json.dumps(
            {
                "output": str(args.output),
                "main": result["windows"]["post_fix_39_with_earlier_warmup"],
                "excluded_snapshots": len(result["excluded_snapshots"]),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
