#!/usr/bin/env python3
"""Freeze KL8 40%/45% candidates locally and settle by exact draw issue.

The local timestamp and hashes detect accidental rewrites, not third-party
custody. Archive replay and records first created after outcomes stay separate
from the locally recorded pre-draw series.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
import fcntl
import hashlib
import json
from math import comb
import os
from pathlib import Path
import tempfile
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
ZONE = ZoneInfo("Asia/Shanghai")
HISTORY_FILE = "high_hit_40_45_history.json"
RULE_LABELS = {"shrink40_14": "40% 收缩频率", "freq45_14": "45% 频率"}
INTERSECTION_LABELS = {
    "primary": "两主规则严格交集",
    "shortlist40": "40% 档前三池严格交集",
    "shortlist45": "45% 档前三池严格交集",
    "combined": "两档去重后全部池严格交集",
}


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _hash(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _pool_score(numbers, actual):
    if (
        not isinstance(numbers, list)
        or any(type(n) is not int or not 1 <= n <= 80 for n in numbers)
        or len(numbers) != len(set(numbers))
    ):
        raise ValueError("invalid frozen pool")
    matched = sorted(set(numbers) & actual)
    size, hits = len(numbers), len(matched)
    return {
        "size": size,
        "hits": hits,
        "hit_numbers": matched,
        "rate": hits / size if size else None,
        "ge40": hits * 100 >= size * 40 if size else None,
        "ge45": hits * 100 >= size * 45 if size else None,
    }


def _selection_comparison(pools, universe, actual):
    """Exact uniform K-pool expectations conditional on today's eligible pools."""
    if not pools or not universe:
        return None
    candidates = {
        tuple(pool["numbers"]): _pool_score(pool["numbers"], actual)
        for pool in universe
    }
    selected = {
        tuple(pool["numbers"]): _pool_score(pool["numbers"], actual) for pool in pools
    }
    if not selected.keys() <= candidates.keys():
        raise ValueError("selected pool missing from frozen control universe")
    total, k = len(candidates), len(selected)
    result = {
        "k": k,
        "universe_size": total,
        "selected_density": sum(s["hits"] for s in selected.values())
        / sum(s["size"] for s in selected.values()),
        "random_density": sum(s["rate"] for s in candidates.values()) / total,
    }
    for label in ("40", "45"):
        winners = sum(s["ge" + label] for s in candidates.values())
        result["selected_any" + label] = any(s["ge" + label] for s in selected.values())
        result["random_any" + label] = 1 - comb(total - winners, k) / comb(total, k)
    return result


def update_history(history, analysis, draws, now):
    """Pure, idempotent transition; never replace a previously frozen choice."""
    if now.tzinfo is None:
        raise ValueError("now must carry a timezone")
    history = (
        deepcopy(history)
        if history is not None
        else {"schema_version": 1, "entries": []}
    )
    if history.get("schema_version") != 1 or not isinstance(
        history.get("entries"), list
    ):
        raise ValueError("unsupported history schema")
    entries = {}
    for entry in history["entries"]:
        if entry["analysis_sha256"] != _hash(entry["analysis"]):
            raise ValueError("frozen analysis hash mismatch")
        day = entry["analysis"]["target_date"]
        if day in entries:
            raise ValueError("duplicate target date in history")
        entries[day] = entry
    actual_by_issue = {}
    for draw in draws:
        if len(draw["numbers"]) != 20:
            raise ValueError("draw must contain 20 numbers")
        _pool_score(draw["numbers"], set())
        if draw["issue"] in actual_by_issue and actual_by_issue[draw["issue"]] != draw:
            raise ValueError("conflicting draw outcome")
        actual_by_issue[draw["issue"]] = draw
    target, target_date = analysis["target_issue"], analysis["target_date"]
    if target_date not in entries:
        stamp = now.astimezone(ZONE)
        deadline = datetime.fromisoformat(
            analysis["target_date"] + "T21:30:00"
        ).replace(tzinfo=ZONE)
        predraw = (
            stamp.date().isoformat() == analysis["target_date"]
            and stamp < deadline
            and target not in actual_by_issue
        )
        entry = {
            "recorded_at": stamp.isoformat(),
            "record_kind": "local_pre_draw" if predraw else "retrospective_or_off_date",
            "analysis_sha256": _hash(analysis),
            "analysis": deepcopy(analysis),
            "settlement": None,
        }
        entries[target_date] = entry
        history["entries"].append(entry)

    actual_by_date = {draw["date"]: draw for draw in actual_by_issue.values()}
    for day, entry in entries.items():
        frozen = entry["analysis"]
        issue = frozen["target_issue"]
        draw = actual_by_issue.get(issue)
        actual_date_draw = actual_by_date.get(day)
        if (draw is not None and draw["date"] != day) or (
            actual_date_draw is not None and actual_date_draw["issue"] != issue
        ):
            if entry["settlement"] is not None:
                raise ValueError(
                    "settled outcome issue/date changed; manual audit required"
                )
            # An inferred next issue can land on a holiday or stale-data date.
            # Preserve that first forecast, exclude it from performance and let
            # a later correctly dated recommendation proceed independently.
            entry["target_resolution"] = {
                "status": "invalid_target_date",
                "draw_date_for_inferred_issue": draw["date"] if draw else None,
                "draw_issue_for_target_date": actual_date_draw["issue"]
                if actual_date_draw
                else None,
            }
            continue
        if draw is None:
            continue
        if entry.get("target_resolution"):
            raise ValueError("previously invalid target changed; manual audit required")
        outcome = {
            "issue": issue,
            "date": draw["date"],
            "numbers": sorted(draw["numbers"]),
        }
        if entry["settlement"] is not None:
            if entry["settlement"]["draw"] != outcome:
                raise ValueError("settled outcome changed; manual audit required")
            continue
        actual = set(outcome["numbers"])
        entry["settlement"] = {
            "draw": outcome,
            "settled_at": now.astimezone(ZONE).isoformat(),
            "candidates": {
                rule: _pool_score(candidate["numbers"], actual) if candidate else None
                for rule, candidate in frozen["candidates"].items()
            },
            "intersections": {
                key: _pool_score(pool["numbers"], actual)
                for key, pool in frozen.get("intersections", {}).items()
            },
            "shortlists": {
                key: [
                    {"method": pool["method"], **_pool_score(pool["numbers"], actual)}
                    for pool in frozen.get(key, [])
                ]
                for key in ("shortlist40", "shortlist45")
            },
            "selection_comparison": {
                key: _selection_comparison(
                    frozen.get(key, []), frozen.get("control_universe", []), actual
                )
                for key in ("shortlist40", "shortlist45")
            },
        }
    history["entries"].sort(
        key=lambda e: (e["analysis"]["target_issue"], e["analysis"]["target_date"])
    )
    return history


def _numbers(numbers):
    return " ".join(f"{n:02d}" for n in numbers) if numbers else "空集（不补号）"


def _percent(value):
    return f"{value:.2%}" if value is not None else "—"


def _frequency(stat, threshold):
    n = stat.get("n_observations", 0)
    return f"{stat.get(f'n_ge{threshold}', 0)}/{n}" if n else "无有效观察"


def render_daily(entry):
    result = entry["analysis"]
    baseline = result["baseline"]
    lines = [
        f"# 40%+ / 45%+ 每日候选与交集 — {result['target_date']}",
        "",
        f"目标期 **{result['target_issue']}**；开奖数据截止 {result['latest_draw']['date']} / {result['latest_draw']['issue']}。",
        "未公布的目标期号按上一真实期推算；只有实际开奖的期号与日期均吻合才结算。休市或数据延迟造成的错配会单独标记并排除，不将推荐挪到另一日评分。",
        "",
        "目标是事前筛出高命中方法；每天几百种方法中事后存在赢家，不等于能提前识别。当前候选尚无已验证的密度提升。",
        f"20号池：40%+需≥8中，45%+需≥9中。公平独立开奖下的单池基线分别为 **{_percent(baseline['p40'])} / {_percent(baseline['p45'])}**，平均5中。",
        "概率按 [SciPy 超几何分布](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.hypergeom.html) 计算；下列历史频次及其区间是描述统计，不能直接视为下一期概率。",
        "",
        "## 今日主候选",
        "",
        "固定沿用 E146 两条规则；只看目标期之前14个真实开奖期，至少7期有效观察。40%档向随机基线收缩，45%档按历史≥9次率排序；字典序破同分。趋势只供解释，不事后改规则。",
        "",
    ]
    for rule, chosen in result["candidates"].items():
        label = RULE_LABELS.get(rule, rule)
        if chosen is None:
            lines += [f"### {label}", "", "历史覆盖不足或今日池缺失，暂停选池。", ""]
            continue
        lines += [
            f"### {label}：`{chosen['method']}`",
            "",
            f"**{_numbers(chosen['numbers'])}**",
            "",
        ]
        stats = chosen.get("statistics", {})
        lines += ["|开奖期窗口|40%+次数|45%+次数|平均命中/20|", "|---|---:|---:|---:|"]
        for key, label in (
            ("recent7", "近7期"),
            ("previous7", "此前7期"),
            ("recent14", "近14期"),
            ("recent30", "近30期"),
        ):
            stat = stats.get(key, {})
            mean = stat.get("mean_hits")
            lines.append(
                f"|{label}|{_frequency(stat, 8)}|{_frequency(stat, 9)}|{mean:.3f}|"
                if mean is not None
                else f"|{label}|{_frequency(stat, 8)}|{_frequency(stat, 9)}|—|"
            )
        recent = stats.get("recent14", {})
        for threshold, label in ((8, "40%"), (9, "45%")):
            ci = recent.get(f"p_ge{threshold}_ci95")
            if ci:
                lines.append(
                    f"近14期 {label}+ 频率95%精确区间：{_percent(ci[0])}–{_percent(ci[1])}。"
                )
        delta = stats.get("trend", {}).get("mean_hits_delta")
        if delta is not None:
            lines.append(
                f"近期趋势：近7期相对此前7期平均命中变化 **{delta:+.3f} 个/20**；不代表未来上升或回补。"
            )
        lines.append("")

    lines += [
        "## 每档前三个不同号码池",
        "",
        "同一档按同一规则顺序选择、逐池去重；两档间可以重合。以下为候选清单，不能把其中事后最好的一池算成事前单池成绩。",
        "",
        "|档位|方法|近14期40%+|近14期45%+|今日号码|",
        "|---|---|---:|---:|---|",
    ]
    for key, label in (("shortlist40", "40%"), ("shortlist45", "45%")):
        for pool in result.get(key, []):
            stat = pool.get("statistics", {}).get("recent14", {})
            lines.append(
                f"|{label}|`{pool['method']}`|{_frequency(stat, 8)}|{_frequency(stat, 9)}|{_numbers(pool['numbers'])}|"
            )
    lines += [
        "",
        "## 严格交集号码",
        "",
        "交集只表示号码重合；池大小变小后高比例事件基线也改变，逐号基线仍为25%。空集不补数，也不算0中样本。",
        "",
    ]
    for key, pool in result.get("intersections", {}).items():
        lines.append(
            f"- **{INTERSECTION_LABELS.get(key, key)}**（{pool['size']}号、{pool.get('distinct_pool_count', '—')}个不同池）：**{_numbers(pool['numbers'])}**。"
        )
        if pool.get("degenerate_same_pool"):
            lines.append("  两主规则实际选中同池，仅有一份号码集合，不能视为独立印证。")
        if pool.get("missing_rules"):
            lines.append("  部分所需候选缺失，本交集不可用。")
        if pool.get("null_p40") is not None:
            lines.append(
                f"  该大小固定池随机40%+/45%+基线：{_percent(pool['null_p40'])} / {_percent(pool['null_p45'])}。"
            )

    replay = result.get("replay", {})
    lines += [
        "",
        "## 事前规则的历史逐期回放",
        "",
        "每期先用此前信息选当期池，再核对当期开奖结果。历史文件无法证明从未回填，以下与本账本之后的实际记录分开。",
        "",
        "|窗口|规则|有效期数|平均命中/20|40%+|45%+|",
        "|---|---|---:|---:|---:|---:|",
    ]
    for window in ("recent30", "last90"):
        for rule, row in replay.get(window, {}).items():
            n = row.get("n_draws", 0)
            if n:
                lines.append(
                    f"|{window}|{rule}|{n}|{row['mean_hits']:.3f}|{row['n40']}/{n}|{row['n45']}/{n}|"
                )
            for control, control_row in row.get("controls", {}).items():
                count = control_row.get("n_draws", 0)
                if count:
                    lines.append(
                        f"|{window}|↳ {control}（同期开出对照）|{count}|{control_row['mean_hits']:.3f}|{control_row['n40']}/{count}|{control_row['n45']}/{count}|"
                    )

    source = result.get("source_audit", {})
    reports = source.get("yesterday_reports", {})
    latest = reports.get("latest") or {}
    lines += [
        "",
        "研究补充：[E147：每天都有40%+方法，能否提前选出来？](../../../experiments/e147_high_hit_selector/E147_RESULTS.md)。这是截至2026-09-22的固定档案研究，不会作为每日择优依据。",
        "",
        "## 来源与跟踪",
        "",
        f"扫描 `YESTERDAY_HITS.md` 共 {reports.get('n_reports', 0)} 份。MD 是筛选后的复盘，完整频率分母按对应预测JSON与原始开奖重建，按issue排序；缺报既不补0，也不借更早的期填满。",
    ]
    if latest:
        lines.append(
            f"最近复盘：`{latest.get('path', '')}`，回顾开奖日 {latest.get('draw_date', '—')}。"
        )
        recap = latest.get("reconstructed") or {}
        if recap:
            lines.append(
                f"按合法20号池重算：{recap.get('n_distinct_pools', '—')}个不同池，40%+ {recap.get('n40', '—')}个，45%+ {recap.get('n45', '—')}个；与MD全尺寸口径可能不同。"
            )
    lines += [
        f"历史快照排除 {len(source.get('excluded_snapshots', []))} 期；原因、来源哈希与完整统计见同目录 `high_hit_40_45.json`。",
        "",
        f"首次本地记录：`{entry['recorded_at']}`；类别：`{entry['record_kind']}`。",
        f"冻结分析 SHA256：`{entry['analysis_sha256']}`。",
        "首次选定号码保留；重跑只补对应issue的开奖结果。哈希和本机时间用于检查意外覆盖，不构成第三方事前封存。",
        "累计结果见 [独立跟踪文件](../HIGH_HIT_40_45_TRACKER.md)。",
    ]
    if entry.get("target_resolution"):
        lines += ["", "**状态：无对应开奖（目标期号/日期未匹配，排除成绩）。**"]
    elif entry["settlement"]:
        lines += ["", "## 对应期开奖结算", ""]
        for rule, score in entry["settlement"]["candidates"].items():
            if score is not None:
                lines.append(
                    f"- {rule}：{score['hits']}/{score['size']}（{_percent(score['rate'])}），命中 {_numbers(score['hit_numbers'])}。"
                )
    else:
        lines += ["", "**状态：待对应期开奖。**"]
    return "\n".join(lines) + "\n"


def render_history(history):
    entries = history["entries"]
    live = [
        e
        for e in entries
        if e["record_kind"] == "local_pre_draw" and not e.get("target_resolution")
    ]
    retrospective = [e for e in entries if e["record_kind"] != "local_pre_draw"]
    lines = [
        "# KL8 40%+ / 45%+ 独立每日跟踪",
        "",
        "固定事前规则：shrink40_14 / freq45_14；主池、各档前三池与严格交集全部保存首次号码。",
        "本地开奖前记录与历史回填分列；只按精确issue结算，不用其他期或缺失结果代替。统计仅描述已记录表现，不保证下一期。",
        "",
        f"本地当日开奖前记录 {len(live)} 期，其中已结算 {sum(e['settlement'] is not None for e in live)} 期；回填/非当日记录 {len(retrospective)} 期。",
        f"目标期日错配记录 {sum(bool(e.get('target_resolution')) for e in entries)} 条，保留原推荐但排除成绩。",
        "",
        "## 本地开奖前记录的已结算成绩",
        "",
        "|对象|有效期数|平均命中|总体命中密度|40%+次数|45%+次数|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for group, keys in (
        ("candidates", RULE_LABELS),
        ("intersections", INTERSECTION_LABELS),
    ):
        for key in keys:
            scores = [e["settlement"][group].get(key) for e in live if e["settlement"]]
            scores = [s for s in scores if s and s["size"]]
            if scores:
                n = len(scores)
                total = sum(s["hits"] for s in scores)
                lines.append(
                    f"|{key}|{n}|{total / n:.3f}|{total / sum(s['size'] for s in scores):.2%}|{sum(s['ge40'] for s in scores)}/{n}|{sum(s['ge45'] for s in scores)}/{n}|"
                )
    if not any(e["settlement"] for e in live):
        lines += ["", "尚无已结算的本地开奖前记录。"]
    lines += [
        "",
        "## 事前选前三池能否抓到赢家",
        "",
        "逐期比较实际选择与从当日同一可选范围均匀抽取相同数量不同池的精确随机期望。基准池和推荐一起冻结；至少一池命中与单池密度分别报告，不能混用。",
        "",
        "|规则|已结算期数|至少一池40%+：选择 / 随机|至少一池45%+：选择 / 随机|平均密度：选择 / 随机|",
        "|---|---:|---:|---:|---:|",
    ]
    for key in ("shortlist40", "shortlist45"):
        comparisons = [
            e["settlement"].get("selection_comparison", {}).get(key)
            for e in live
            if e["settlement"]
        ]
        comparisons = [c for c in comparisons if c]
        if comparisons:
            n = len(comparisons)
            pairs = [
                " / ".join(
                    _percent(sum(c[field] for c in comparisons) / n) for field in fields
                )
                for fields in (
                    ("selected_any40", "random_any40"),
                    ("selected_any45", "random_any45"),
                    ("selected_density", "random_density"),
                )
            ]
            lines.append(f"|{key}|{n}|" + "|".join(pairs) + "|")
    lines += [
        "",
        "未满三池时按实际K比较；无有效池不入分母。小样本点估计不等于已验证提升。",
    ]
    lines += [
        "",
        "## 每日记录",
        "",
        "|期号|日期|记录类别|40%主池|45%主池|两档全部池交集|结算|",
        "|---|---|---|---|---|---|---|",
    ]
    for entry in reversed(entries):
        result = entry["analysis"]
        selected = result["candidates"]
        labels = [
            (selected.get(rule) or {}).get("method", "缺失") for rule in RULE_LABELS
        ]
        core = result.get("intersections", {}).get("combined", {}).get("numbers", [])
        settled = entry["settlement"]
        outcome = "待开奖"
        if entry.get("target_resolution"):
            outcome = "无对应开奖（期日错配）"
        elif settled:
            outcome = " / ".join(
                f"{s['hits']}/{s['size']}" if s else "缺失"
                for s in (settled["candidates"].get(r) for r in RULE_LABELS)
            )
        day = result["target_date"]
        lines.append(
            f"|{result['target_issue']}|[{day}]({day}/HIGH_HIT_40_45.md)|{entry['record_kind']}|{labels[0]}|{labels[1]}|{_numbers(core)}|{outcome}|"
        )
    lines += [
        "",
        "完整冻结号码、各档前三池逐池结算、命中交集和来源哈希见 `high_hit_40_45_history.json`。本地时间与哈希不等同第三方封存；历史回放与本表成绩分开。",
    ]
    return "\n".join(lines) + "\n"


def _atomic_write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=path.parent, delete=False
        ) as handle:
            name = handle.name
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
    finally:
        if name and os.path.exists(name):
            os.unlink(name)


def write_reports(forecast_dir, history, target_issue, target_date=None):
    folder = Path(forecast_dir)
    matching = [
        e
        for e in history["entries"]
        if (
            e["analysis"]["target_date"] == target_date
            if target_date is not None
            else e["analysis"]["target_issue"] == target_issue
        )
    ]
    if len(matching) != 1:
        raise ValueError("ambiguous target issue; supply target_date")
    # The ledger is the durable source of truth; derived reports can be rebuilt.
    _atomic_write(
        folder / HISTORY_FILE,
        json.dumps(history, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
    )
    # Refresh settled historical date files as well, so their links do not keep
    # claiming 'pending' after the aggregate ledger has scored them.
    for entry in history["entries"]:
        daily = folder / entry["analysis"]["target_date"]
        _atomic_write(
            daily / "high_hit_40_45.json",
            json.dumps(entry, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        )
        _atomic_write(daily / "HIGH_HIT_40_45.md", render_daily(entry))
    _atomic_write(folder / "HIGH_HIT_40_45_TRACKER.md", render_history(history))


def main():
    if __package__:
        from .high_hit_daily_analysis import build_analysis
        from .high_hit_research import load_draws
    else:
        from high_hit_daily_analysis import build_analysis
        from high_hit_research import load_draws

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default=datetime.now(ZONE).date().isoformat())
    parser.add_argument("--data", type=Path, default=ROOT / "Data/kl8_data.csv")
    parser.add_argument("--forecast-dir", type=Path, default=ROOT / "Forecasted/kl8")
    args = parser.parse_args()
    result = build_analysis(args.data, args.forecast_dir, args.date)
    draws = load_draws(args.data)
    args.forecast_dir.mkdir(parents=True, exist_ok=True)
    # Lock the directory inode so atomic ledger replacement does not change the
    # lock target. Concurrent manual/cron runs cannot discard each other's rows.
    descriptor = os.open(args.forecast_dir, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        path = args.forecast_dir / HISTORY_FILE
        history = json.loads(path.read_text()) if path.exists() else None
        history = update_history(history, result, draws, datetime.now(ZONE))
        write_reports(
            args.forecast_dir, history, result["target_issue"], result["target_date"]
        )
    finally:
        os.close(descriptor)
    print(args.forecast_dir / args.date / "HIGH_HIT_40_45.md")


if __name__ == "__main__":
    main()
