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

try:
    from Tools.ticket_overlap import any_hit_probability, disjoint_tickets
except ModuleNotFoundError:  # Direct execution from Tools/.
    from ticket_overlap import any_hit_probability, disjoint_tickets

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
TICKET_COUNT = 3
ADDENDUM_KEYS = {"recorded_at", "record_kind", "record_sha256", "payload"}


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _hash(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def null_tail_for_size(size, percent):
    """Uniform-draw P(hits * 100 >= size * percent) for a fixed pool of this size."""
    need = -(-size * percent // 100)
    return sum(
        comb(20, h) * comb(60, size - h) for h in range(need, min(size, 20) + 1)
    ) / comb(80, size)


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


def _addendum_hash(addendum):
    """Covers timing and record kind as well as the tickets themselves."""
    return _hash({k: addendum[k] for k in ("recorded_at", "record_kind", "payload")})


def _interleaved_sources(analysis):
    first, second = analysis.get("shortlist40", []), analysis.get("shortlist45", [])
    order = []
    for i in range(max(len(first), len(second))):
        order += [pools[i] for pools in (first, second) if i < len(pools)]
    return order


def disjoint_payload(analysis):
    """Deterministic E148 tickets built only from the frozen analysis."""
    sources = _interleaved_sources(analysis)
    if not sources:
        return None
    tickets = disjoint_tickets(
        sources, analysis.get("control_universe", []), TICKET_COUNT
    )
    numbers = [ticket["numbers"] for ticket in tickets]
    shortlist = [pool["numbers"] for pool in analysis.get("shortlist40", [])]
    return {
        "rule": "interleave shortlist40/shortlist45 distinct pools; each ticket keeps its source's unused numbers, pads by frozen control-universe votes; pairwise disjoint",
        "k": TICKET_COUNT,
        "tickets": tickets,
        "exact_p_any40": any_hit_probability(numbers, 8),
        "exact_p_any45": any_hit_probability(numbers, 9),
        "reference": {
            "shortlist40_union_size": len({n for pool in shortlist for n in pool}),
            "shortlist40_exact_p_any40": any_hit_probability(shortlist, 8),
            "shortlist40_exact_p_any45": any_hit_probability(shortlist, 9),
        },
        "scope": "every ticket still expects 5/20 hits; only overlap changes P(at least one ticket)",
    }


def _predraw(stamp, target_date, target, actual_by_issue):
    deadline = datetime.fromisoformat(target_date + "T21:30:00").replace(tzinfo=ZONE)
    return (
        stamp.date().isoformat() == target_date
        and stamp < deadline
        and target not in actual_by_issue
    )


def _score_disjoint(frozen, actual):
    scores = [_pool_score(t["numbers"], actual) for t in frozen["payload"]["tickets"]]
    hits = sum(score["hits"] for score in scores)
    return {
        "tickets": scores,
        "hits": hits,
        "density": hits / sum(score["size"] for score in scores),
        "any40": any(score["ge40"] for score in scores),
        "any45": any(score["ge45"] for score in scores),
    }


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
        if "disjoint_tickets" in entry:
            addendum = entry["disjoint_tickets"]
            if not isinstance(addendum, dict) or set(addendum) != ADDENDUM_KEYS:
                raise ValueError("malformed frozen disjoint tickets")
            if addendum["record_sha256"] != _addendum_hash(addendum):
                raise ValueError("frozen disjoint tickets hash mismatch")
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
    stamp = now.astimezone(ZONE)
    if target_date not in entries:
        predraw = _predraw(stamp, target_date, target, actual_by_issue)
        entry = {
            "recorded_at": stamp.isoformat(),
            "record_kind": "local_pre_draw" if predraw else "retrospective_or_off_date",
            "analysis_sha256": _hash(analysis),
            "analysis": deepcopy(analysis),
            "settlement": None,
        }
        entries[target_date] = entry
        history["entries"].append(entry)
    # E148 tickets derive from the frozen analysis only. Entries frozen before
    # this feature get them once as a separately timestamped addendum, and
    # never after the outcome is known.
    actual_by_date = {draw["date"]: draw for draw in actual_by_issue.values()}
    current = entries[target_date]
    frozen_target = current["analysis"]["target_issue"]
    if (
        "disjoint_tickets" not in current
        and current["settlement"] is None
        and not current.get("target_resolution")
        and frozen_target not in actual_by_issue
        and target_date not in actual_by_date
    ):
        payload = disjoint_payload(current["analysis"])
        if payload is not None:
            addendum = {
                "recorded_at": stamp.isoformat(),
                "record_kind": "local_pre_draw"
                if _predraw(stamp, target_date, frozen_target, actual_by_issue)
                else "retrospective_or_off_date",
                "payload": payload,
            }
            current["disjoint_tickets"] = {
                **addendum,
                "record_sha256": _addendum_hash(addendum),
            }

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
            "disjoint_tickets": _score_disjoint(entry["disjoint_tickets"], actual)
            if entry.get("disjoint_tickets")
            else None,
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


def _render_disjoint(entry):
    frozen = entry.get("disjoint_tickets")
    if not frozen:
        return []
    payload = frozen["payload"]
    reference = payload["reference"]
    lines = [
        "",
        f"## 同样{payload['k']}张票：互不重号方案（E148，冻结跟踪）",
        "",
        "每张20号票平均5中、单票40%+概率7.09%，与选什么号无关；能改变的只有“几张票至少一张达标”的概率——票之间重号越多，越像同一张票。",
        "下列票依次取40%/45%两档候选池中尚未用过的号码，不足20个时按今日可选池的得票补齐，三张两两不重号。",
        "",
        "|票|来源池|沿用来源号码数|号码|",
        "|---:|---|---:|---|",
    ]
    for i, ticket in enumerate(payload["tickets"], 1):
        source = (
            f"`{ticket['source_method']}`" if ticket["source_method"] else "按得票补齐"
        )
        lines.append(
            f"|{i}|{source}|{ticket['n_from_source']}|{_numbers(ticket['numbers'])}|"
        )
    lines += [
        "",
        f"精确概率（均匀开奖）：至少一张40%+ **{_percent(payload['exact_p_any40'])}**，至少一张45%+ **{_percent(payload['exact_p_any45'])}**；"
        f"对比今日40%档前三池（共 {reference['shortlist40_union_size']} 个不同号码）为 {_percent(reference['shortlist40_exact_p_any40'])} / {_percent(reference['shortlist40_exact_p_any45'])}。",
        "每张票的期望命中、期望回报不变；这是把“同中同不中”拆开，不是预测能力。",
        f"记录：`{frozen['recorded_at']}`（{frozen['record_kind']}），SHA256 `{frozen['record_sha256']}`。",
    ]
    return lines


def _render_settlement(settlement):
    lines = [
        "",
        "## 对应期开奖结算",
        "",
        f"开奖号码：{_numbers(settlement['draw']['numbers'])}",
        "",
    ]
    for rule, score in settlement["candidates"].items():
        if score is not None:
            lines.append(
                f"- {RULE_LABELS.get(rule, rule)}：{score['hits']}/{score['size']}（{_percent(score['rate'])}），命中 {_numbers(score['hit_numbers'])}。"
            )
    for key, label in (("shortlist40", "40%档前三池"), ("shortlist45", "45%档前三池")):
        pools = settlement.get("shortlists", {}).get(key, [])
        if pools:
            lines.append(
                f"- {label}："
                + "；".join(f"`{p['method']}` {p['hits']}/{p['size']}" for p in pools)
                + "。"
            )
    for key, score in settlement.get("intersections", {}).items():
        if score and score["size"]:
            lines.append(
                f"- {INTERSECTION_LABELS.get(key, key)}：{score['hits']}/{score['size']}，命中 {_numbers(score['hit_numbers'])}。"
            )
    disjoint = settlement.get("disjoint_tickets")
    if disjoint:
        lines.append(
            "- 互不重号三票："
            + " / ".join(f"{t['hits']}/{t['size']}" for t in disjoint["tickets"])
            + f"；至少一张40%+：{'是' if disjoint['any40'] else '否'}，45%+：{'是' if disjoint['any45'] else '否'}。"
        )
    return lines


def _health_lines(health):
    """Banner when the day's pipeline lost models; the frozen analysis is unchanged.

    The health file is a derived report: any unexpected shape degrades to a
    generic banner instead of breaking the re-render of every ledger date.
    """
    if not isinstance(health, dict):
        return []
    status = health.get("status")
    link = "见 [PIPELINE_HEALTH.md](PIPELINE_HEALTH.md)。"
    if status == "check_failed":
        return [f"> ⚠️ **流水线健康检查自身出错**，无法确认今日模型是否完整，{link}", ""]
    if status == "missing_snapshot":
        return [f"> ⚠️ **流水线健康检查未通过**：当日全方法汇总缺失，{link}", ""]
    if status != "degraded":
        return []
    issues = health.get("issues")
    parts = []
    for issue in issues if isinstance(issues, list) else []:
        if not isinstance(issue, dict):
            continue
        name = str(issue.get("category", "未知类别"))
        today, base = issue.get("today"), issue.get("baseline")
        numeric = all(
            isinstance(v, (int, float)) and not isinstance(v, bool)
            for v in (today, base)
        )
        parts.append(f"{name} {today:g}/{base:g}" if numeric else name)
    detail = "，".join(parts) or "详情见报告"
    return [
        f"> ⚠️ **流水线健康检查未通过**：{detail}（今日条目数/近期健康中位数）。"
        f"本日可选池不完整，候选按不完整的池选出，{link}",
        "",
    ]


def render_daily(entry, health=None):
    result = entry["analysis"]
    baseline = result["baseline"]
    lines = [
        f"# 40%+ / 45%+ 每日候选与交集 — {result['target_date']}",
        "",
        *_health_lines(health),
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
    lines += _render_disjoint(entry)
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
        "研究补充：[E147：每天都有40%+方法，能否提前选出来？](../../../experiments/e147_high_hit_selector/E147_RESULTS.md)；"
        "[E148：开奖替换零假设与多票重叠](../../../experiments/e148_high_hit_null/E148_RESULTS.md)——每天几十个40%+池与随机开奖对同样池的期望一致，"
        "方法达标不延续。两者都是固定档案研究，不作为每日择优依据。",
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
    if isinstance(health, dict) and health.get("status") == "ok":
        lines.append(
            "流水线健康：正常（各方法类别条目数均不低于近期中位数的 90%，见 [PIPELINE_HEALTH.md](PIPELINE_HEALTH.md)）。"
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
        lines += _render_settlement(entry["settlement"])
    else:
        lines += ["", "**状态：待对应期开奖。**"]
    return "\n".join(lines) + "\n"


def _render_disjoint_history(live):
    settled = [
        e
        for e in live
        if e["settlement"]
        and e["settlement"].get("disjoint_tickets")
        and e["disjoint_tickets"]["record_kind"] == "local_pre_draw"
    ]
    lines = [
        "",
        "## 互不重号三票（E148）",
        "",
        "三张票两两不重号，只改变“至少一张达标”的概率，不改变每张票期望。实际次数与各期精确概率之和对比。",
        "",
    ]
    if not settled:
        return lines + ["尚无已结算的开奖前互不重号记录。"]
    n = len(settled)
    payloads = [e["disjoint_tickets"]["payload"] for e in settled]
    scores = [e["settlement"]["disjoint_tickets"] for e in settled]
    lines += [
        "|已结算期数|至少一张40%+：实际 / 精确期望|至少一张45%+：实际 / 精确期望|每票命中密度（期望25%）|",
        "|---:|---:|---:|---:|",
        f"|{n}|{sum(s['any40'] for s in scores)} / {sum(p['exact_p_any40'] for p in payloads):.2f}|"
        f"{sum(s['any45'] for s in scores)} / {sum(p['exact_p_any45'] for p in payloads):.2f}|"
        f"{sum(s['hits'] for s in scores) / sum(sum(t['size'] for t in s['tickets']) for s in scores):.2%}|",
    ]
    return lines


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
        "|对象|有效期数|平均命中|总体命中密度|40%+次数（同尺寸随机期望次数）|45%+次数（同尺寸随机期望次数）|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for group, keys in (
        ("candidates", RULE_LABELS),
        ("intersections", INTERSECTION_LABELS),
    ):
        for key, label in keys.items():
            scores = [e["settlement"][group].get(key) for e in live if e["settlement"]]
            scores = [s for s in scores if s and s["size"]]
            if scores:
                n = len(scores)
                total = sum(s["hits"] for s in scores)
                expected = {
                    pct: sum(null_tail_for_size(s["size"], pct) for s in scores)
                    for pct in (40, 45)
                }
                lines.append(
                    f"|{label}|{n}|{total / n:.3f}|{total / sum(s['size'] for s in scores):.2%}"
                    f"|{sum(s['ge40'] for s in scores)}/{n}（随机{expected[40]:.2f}）"
                    f"|{sum(s['ge45'] for s in scores)}/{n}（随机{expected[45]:.2f}）|"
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
    lines += _render_disjoint_history(live)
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


def _load_health(folder):
    try:
        health = json.loads((folder / "pipeline_health.json").read_text())
    except (OSError, ValueError):
        return None
    return health if isinstance(health, dict) else None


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
        _atomic_write(
            daily / "HIGH_HIT_40_45.md", render_daily(entry, _load_health(daily))
        )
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
