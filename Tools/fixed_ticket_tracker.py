#!/usr/bin/env python3
"""Settle the E150 fixed KL8 tickets on every real draw from issue 2026259.

The tickets never change, so the record is a pure function of the frozen file
and the draw history; the ledger exists to catch a data source that rewrites
an already settled draw. Results are read against exact uniform-draw odds and,
on the same issues, against the E148 tickets the daily report freezes from
model candidates.
"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import csv
from datetime import datetime
import fcntl
from functools import lru_cache
import json
from math import comb
import os
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, ttest_rel

try:
    from Tools.fixed_tickets import PICK10_COST, PICK10_PRIZES, ROOT, ZONE, load_frozen
    from Tools.high_hit_daily_tracker import _addendum_hash, _atomic_write
    from Tools.high_hit_research import load_draws
except ModuleNotFoundError:  # Direct execution from Tools/.
    from fixed_tickets import PICK10_COST, PICK10_PRIZES, ROOT, ZONE, load_frozen
    from high_hit_daily_tracker import _addendum_hash, _atomic_write
    from high_hit_research import load_draws

HISTORY_FILE = "fixed_tickets_history.json"
TRACKER_FILE = "FIXED_TICKETS_TRACKER.md"
DAILY_FILE = "FIXED_TICKETS.md"
HIGH_HIT_HISTORY = "high_hit_40_45_history.json"
FREEZE_COMMIT = "22dd1cd"  # pushed 2026-09-26 18:41 +08:00, before that night's draw
PREREGISTRATION = "experiments/e150_fixed_tickets/PREREGISTRATION.md"
CONFIRMATORY_N = 150
THRESHOLDS = {"ge8": 8, "ge9": 9, "ge10": 10}
HIT_PMF = np.array([comb(20, h) * comb(60, 20 - h) / comb(80, 20) for h in range(21)])


def load_top_prizes(path):
    """Announced pick-10 top prize by issue, for draws that had a winner."""
    prizes = {}
    with Path(path).open(newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                winners = int(float(row["extra_3"]))
                amount = float(row["extra_4"].replace(",", ""))
                issue = int(row["issue"])
            except (KeyError, TypeError, AttributeError, ValueError):
                continue
            if winners > 0 and 0 < amount <= PICK10_PRIZES[10]:
                prizes[issue] = amount
    return prizes


def score_draw(frozen, draw, top_prize=None):
    """Per-ticket hits, any-of-first-k flags and pick-10 prizes for one draw."""
    actual = set(draw["numbers"])
    if len(actual) != 20 or not actual <= set(range(1, 81)):
        raise ValueError(f"invalid draw {draw['issue']}")
    tickets = []
    for ticket in frozen["tickets"]:
        matched = sorted(actual & set(ticket["numbers"]))
        tickets.append(
            {"id": ticket["id"], "hits": len(matched), "hit_numbers": matched}
        )
    if sum(ticket["hits"] for ticket in tickets) != 20:
        raise ValueError("fixed tickets no longer partition 1..80")
    pick10 = []
    for ticket in frozen["tickets"]:
        for half, numbers in sorted(ticket["pick10"].items()):
            hits = len(actual & set(numbers))
            record = {
                "ticket": ticket["id"],
                "half": half,
                "hits": hits,
                "prize": PICK10_PRIZES.get(hits, 0),
            }
            if hits == 10:
                # The top prize floats; use the announced amount when present.
                announced = top_prize is not None
                record["prize"] = top_prize if announced else PICK10_PRIZES[10]
                record["top_prize_source"] = (
                    "announced" if announced else "nominal_cap_needs_audit"
                )
            pick10.append(record)
    return {
        "issue": draw["issue"],
        "date": draw["date"],
        "numbers": sorted(actual),
        "tickets": tickets,
        "any_of_first": {
            str(k): {
                key: any(t["hits"] >= need for t in tickets[:k])
                for key, need in THRESHOLDS.items()
            }
            for k in (3, 4)
        },
        "pick10": pick10,
    }


def update_history(history, frozen, draws, top_prizes, now):
    """Pure and idempotent: settle every real draw from the start issue once."""
    if now.tzinfo is None:
        raise ValueError("now must carry a timezone")
    history = (
        deepcopy(history)
        if history is not None
        else {
            "schema_version": 1,
            "frozen_sha256": frozen["payload_sha256"],
            "settled": [],
        }
    )
    if (
        history.get("schema_version") != 1
        or history.get("frozen_sha256") != frozen["payload_sha256"]
    ):
        raise ValueError("history does not belong to this freeze")
    settled = {record["issue"]: record for record in history["settled"]}
    for draw in draws:
        if draw["issue"] < frozen["start_issue"]:
            continue
        if draw["date"] < frozen["start_date"]:
            raise ValueError(f"draw {draw['issue']} predates the freeze")
        record = score_draw(frozen, draw, top_prizes.get(draw["issue"]))
        previous = settled.get(draw["issue"])
        if previous is None:
            settled[draw["issue"]] = {
                **record,
                "settled_at": now.astimezone(ZONE).isoformat(),
            }
        elif (previous["date"], previous["numbers"]) != (
            record["date"],
            record["numbers"],
        ):
            raise ValueError(
                f"settled draw {draw['issue']} changed; manual audit required"
            )
        elif draw["issue"] in top_prizes and any(
            bet.get("top_prize_source") == "nominal_cap_needs_audit"
            for bet in previous["pick10"]
        ):
            # A floating top prize published after first settlement replaces the cap.
            previous["pick10"] = record["pick10"]
    history["settled"] = sorted(settled.values(), key=lambda r: r["issue"])
    return history


@lru_cache(maxsize=None)
def _sum_pmf(n):
    pmf = np.ones(1)
    for _ in range(n):
        pmf = np.convolve(pmf, HIT_PMF)
    return pmf


def mean_hits_pvalue(hits):
    """Exact two-sided p for the total hits of one ticket over n draws."""
    pmf, total = _sum_pmf(len(hits)), sum(hits)
    lower, upper = pmf[: total + 1].sum(), pmf[total:].sum()
    return float(min(1.0, 2 * min(lower, upper)))


def holm(pvalues):
    """Holm step-down adjustment; valid under any dependence between tests."""
    order = sorted(range(len(pvalues)), key=pvalues.__getitem__)
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def _count(flags, n, p):
    count = sum(flags)
    return {
        "count": count,
        "expected": n * p,
        "p": binomtest(count, n, p).pvalue if n else None,
    }


def summarize(records, frozen):
    n, odds = len(records), frozen["exact_odds"]
    tickets = []
    for i, ticket in enumerate(frozen["tickets"]):
        hits = [record["tickets"][i]["hits"] for record in records]
        row = {
            "id": ticket["id"],
            "mean_hits": sum(hits) / n if n else None,
            "p_mean": mean_hits_pvalue(hits) if n else None,
        }
        for key, need in THRESHOLDS.items():
            row[key] = _count([h >= need for h in hits], n, odds["ticket"]["p_" + key])
        tickets.append(row)
    any_of_first = {
        k: {
            key: _count(
                [record["any_of_first"][k][key] for record in records],
                n,
                odds["any_of_first"][k]["p_" + key],
            )
            for key in ("ge8", "ge9")
        }
        for k in ("3", "4")
    }
    bets = [bet for record in records for bet in record["pick10"]]
    tiers = Counter(bet["hits"] for bet in bets)
    cost, prize = len(bets) * PICK10_COST, sum(bet["prize"] for bet in bets)
    return {
        "n": n,
        "tickets": tickets,
        "any_of_first": any_of_first,
        "pick10": {
            "bets": len(bets),
            "cost": cost,
            "prize": prize,
            "return_rate": prize / cost if cost else None,
            "nominal_return_rate": odds["pick10"]["expected_return_per_yuan"],
            "tiers": {
                str(h): {
                    "count": tiers.get(h, 0),
                    "expected": len(bets) * odds["pick10"]["p_hits"][str(h)],
                }
                for h in sorted(PICK10_PRIZES, reverse=True)
            },
            "needs_audit": sum(
                bet.get("top_prize_source") == "nominal_cap_needs_audit" for bet in bets
            ),
        },
    }


def head_to_head(records, high_hit_history):
    """Same-issue pairs with the E148 tickets frozen before each draw."""
    fixed = {record["issue"]: record for record in records}
    pairs = []
    for entry in (high_hit_history or {}).get("entries", []):
        addendum, settlement = entry.get("disjoint_tickets"), entry.get("settlement")
        issue = entry.get("analysis", {}).get("target_issue")
        if (
            not addendum
            or addendum.get("record_kind") != "local_pre_draw"
            or entry.get("target_resolution")
            or not settlement
            or not settlement.get("disjoint_tickets")
            or issue not in fixed
        ):
            continue
        if addendum.get("record_sha256") != _addendum_hash(addendum):
            raise ValueError(f"E148 tickets for {issue} fail their hash")
        if settlement["draw"]["numbers"] != fixed[issue]["numbers"]:
            raise ValueError(f"draw {issue} differs between the two trackers")
        daily = settlement["disjoint_tickets"]
        if len(daily["tickets"]) != 3 or any(t["size"] != 20 for t in daily["tickets"]):
            continue
        mine = fixed[issue]["tickets"][:3]
        pairs.append(
            {
                "issue": issue,
                "fixed_any40": any(t["hits"] >= 8 for t in mine),
                "daily_any40": daily["any40"],
                "fixed_any45": any(t["hits"] >= 9 for t in mine),
                "daily_any45": daily["any45"],
                "fixed_hits": sum(t["hits"] for t in mine),
                "daily_hits": daily["hits"],
            }
        )
    return sorted(pairs, key=lambda pair: pair["issue"])


def compare(pairs):
    """Exact McNemar for the any-ticket flags, paired t for total hits."""
    n = len(pairs)
    result = {"n": n}
    if not n:
        return result
    for key in ("any40", "any45"):
        only_fixed = sum(p["fixed_" + key] and not p["daily_" + key] for p in pairs)
        only_daily = sum(p["daily_" + key] and not p["fixed_" + key] for p in pairs)
        discordant = only_fixed + only_daily
        result[key] = {
            "fixed": sum(p["fixed_" + key] for p in pairs),
            "daily": sum(p["daily_" + key] for p in pairs),
            "fixed_only": only_fixed,
            "daily_only": only_daily,
            "p": binomtest(only_fixed, discordant, 0.5).pvalue if discordant else 1.0,
        }
    fixed = [p["fixed_hits"] for p in pairs]
    daily = [p["daily_hits"] for p in pairs]
    difference = np.subtract(fixed, daily)
    varied = n > 1 and difference.std(ddof=1) > 0
    result["hits"] = {
        "fixed_mean": float(np.mean(fixed)),
        "daily_mean": float(np.mean(daily)),
        "p": float(ttest_rel(fixed, daily).pvalue) if varied else None,
    }
    return result


def confirmatory(records, frozen, pairs):
    """The preregistered 13 tests on the first 150 settled draws, Holm-adjusted."""
    if len(records) < CONFIRMATORY_N:
        return None
    first = records[:CONFIRMATORY_N]
    issues = {record["issue"] for record in first}
    summary = summarize(first, frozen)
    comparison = compare([pair for pair in pairs if pair["issue"] in issues])
    tests = [(f"票{t['id']} 平均命中 vs 5", t["p_mean"]) for t in summary["tickets"]]
    tests += [(f"票{t['id']} ≥8 中次数", t["ge8"]["p"]) for t in summary["tickets"]]
    tests += [
        (f"票1–{k} 至少一张 ≥8", summary["any_of_first"][k]["ge8"]["p"])
        for k in ("3", "4")
    ]
    tests += [
        ("对比每日三票：至少一张40%+", comparison.get("any40", {}).get("p")),
        ("对比每日三票：至少一张45%+", comparison.get("any45", {}).get("p")),
        ("对比每日三票：三张总命中", comparison.get("hits", {}).get("p")),
    ]
    # An untestable comparison cannot reject; keep the family size at 13.
    raw = [1.0 if p is None else p for _, p in tests]
    return {
        "n": CONFIRMATORY_N,
        "n_pairs": comparison["n"],
        "tests": [
            {"name": name, "p": p, "p_holm": adjusted}
            for (name, _), p, adjusted in zip(tests, raw, holm(raw))
        ],
    }


def target_issue(draws, report_date):
    """The issue drawn on report_date: recorded, else the next in sequence."""
    known = [draw["issue"] for draw in draws if draw["date"] == report_date]
    if known:
        return known[0]
    earlier = [draw for draw in draws if draw["date"] < report_date]
    if not earlier:
        return None
    last, year = earlier[-1]["issue"], int(report_date[:4])
    return last + 1 if last // 1000 == year else year * 1000 + 1


def _numbers(numbers):
    return " ".join(f"{n:02d}" for n in numbers) if numbers else "—"


def _p(value):
    return "—" if value is None else f"{value:.3f}"


def _ticket_table(frozen):
    lines = ["|票|20 个号码|选十 A|选十 B|", "|---:|---|---|---|"]
    for ticket in frozen["tickets"]:
        pick10 = ticket["pick10"]
        lines.append(
            f"|{ticket['id']}|{_numbers(ticket['numbers'])}|{_numbers(pick10['A'])}|{_numbers(pick10['B'])}|"
        )
    return lines


def _odds_table(frozen):
    odds = frozen["exact_odds"]
    rows = [("任一张", odds["ticket"])] + [
        (f"票1–{k} 至少一张", odds["any_of_first"][k]) for k in ("3", "4")
    ]
    return [
        "|每期精确概率|40%+（≥8 中）|45%+（≥9 中）|50%+（≥10 中）|",
        "|---|---:|---:|---:|",
        *(
            f"|{label}|{row['p_ge8']:.2%}|{row['p_ge9']:.2%}|{row['p_ge10']:.2%}|"
            for label, row in rows
        ),
    ]


def _summary_tables(summary):
    n = summary["n"]
    lines = [
        "|票|期数|平均命中/20|40%+ 次数（精确期望）|45%+ 次数（精确期望）|50%+ 次数（精确期望）|平均命中 p|",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["tickets"]:
        cells = "|".join(
            f"{row[key]['count']}（{row[key]['expected']:.2f}）" for key in THRESHOLDS
        )
        lines.append(
            f"|{row['id']}|{n}|{row['mean_hits']:.3f}|{cells}|{_p(row['p_mean'])}|"
        )
    lines += [
        "",
        "|至少一张|40%+ 次数（精确期望）|p|45%+ 次数（精确期望）|p|",
        "|---|---:|---:|---:|---:|",
    ]
    for k, row in summary["any_of_first"].items():
        lines.append(
            f"|票1–{k}|{row['ge8']['count']}（{row['ge8']['expected']:.2f}）|{_p(row['ge8']['p'])}"
            f"|{row['ge9']['count']}（{row['ge9']['expected']:.2f}）|{_p(row['ge9']['p'])}|"
        )
    pick10 = summary["pick10"]
    tiers = "；".join(
        f"中{h} {row['count']} 注（期望 {row['expected']:.2f}）"
        for h, row in pick10["tiers"].items()
    )
    lines += [
        "",
        f"选十 8 注：共 {pick10['bets']} 注、成本 {pick10['cost']:,} 元，按奖表回收 {pick10['prize']:,.0f} 元，"
        f"实际返奖率 {pick10['return_rate']:.2%}（名义 {pick10['nominal_return_rate']:.2%}）。{tiers}。",
    ]
    if pick10["needs_audit"]:
        lines.append(
            f"⚠️ {pick10['needs_audit']} 注中 10 暂按 500 万封顶计，需核对当期公布奖金。"
        )
    return lines


def _comparison_lines(comparison):
    if not comparison["n"]:
        return ["尚无两边都有开奖前记录并已结算的同一期。"]
    rows = [
        (label, comparison[key])
        for key, label in (("any40", "至少一张40%+"), ("any45", "至少一张45%+"))
    ]
    hits = comparison["hits"]
    return [
        "|同期指标（精确期望相同）|固定票 1–3|每日三票|只有固定票达标|只有每日三票达标|McNemar p|",
        "|---|---:|---:|---:|---:|---:|",
        *(
            f"|{label}|{row['fixed']}/{comparison['n']}|{row['daily']}/{comparison['n']}"
            f"|{row['fixed_only']}|{row['daily_only']}|{_p(row['p'])}|"
            for label, row in rows
        ),
        "",
        f"三张总命中均值：固定票 {hits['fixed_mean']:.3f}，每日三票 {hits['daily_mean']:.3f}（期望都是 15），配对 t 检验 p = {_p(hits['p'])}。",
    ]


def render_daily(frozen, records, summary, comparison, report_date, target):
    odds = frozen["exact_odds"]
    target_text = f"第 **{target}** 期" if target else "的一期"
    lines = [
        f"# KL8 固定票 — {report_date}",
        "",
        f"今天开奖{target_text}照常使用下面四张票（E150：自 {frozen['start_issue']} 期起每期不变，休市顺延）。",
        f"开奖前冻结于 `{frozen['frozen_at']}`，推送 GitHub 提交 `{FREEZE_COMMIT}`；"
        f"文件 SHA-256 `{frozen['payload_sha256'][:16]}…` 写死在代码里，改动即报错。",
        "**不是预测**：任何 20 号票平均 5 中、40%+ 概率 7.09%，与选什么号无关。四张票两两不重号、合起来正好 01–80，"
        "所以每期四张的总命中恒为 20，不能当成绩。",
        "",
        *_ticket_table(frozen),
        "",
        *_odds_table(frozen),
        "",
        f"选十每注中 10 的概率 1/{1 / odds['pick10']['p10']:,.0f}；按奖表名义返奖率 "
        f"{odds['pick10']['expected_return_per_yuan']:.2%}，期望恒为负。",
    ]
    if records:
        latest = records[-1]
        won = [b for b in latest["pick10"] if b["prize"]]
        lines += [
            "",
            f"## 最近一期：第 {latest['issue']} 期（{latest['date']}）",
            "",
            f"开奖号码：{_numbers(latest['numbers'])}",
            "",
            "|票|命中/20|命中号码|",
            "|---:|---:|---|",
            *(
                f"|{t['id']}|{t['hits']}|{_numbers(t['hit_numbers'])}|"
                for t in latest["tickets"]
            ),
            "",
            "选十 8 注："
            + "，".join(
                f"{b['ticket']}{b['half']} 中{b['hits']}" for b in latest["pick10"]
            )
            + f"；奖金合计 {sum(b['prize'] for b in won):,.0f} 元 / 成本 {len(latest['pick10']) * PICK10_COST} 元。",
            "",
            f"## 累计（已结算 {summary['n']} 期）",
            "",
            *_summary_tables(summary),
            "",
            "与日报 E148 每日三票（模型候选生成，开奖前冻结）同期对比：",
            "",
            *_comparison_lines(comparison),
        ]
    else:
        lines += ["", "**尚无已结算的开奖。** 第一期结果将在开奖数据更新后出现。"]
    lines += [
        "",
        f"p 值在第 {CONFIRMATORY_N} 期之前只作描述；确认性检验见 [预注册](../../../{PREREGISTRATION})。"
        f"累计与逐期记录见 [固定票跟踪](../{TRACKER_FILE})。",
    ]
    return "\n".join(lines) + "\n"


def render_tracker(frozen, records, summary, pairs, comparison, tests):
    lines = [
        "# KL8 固定票跟踪（E150）",
        "",
        f"四张票自 {frozen['start_issue']} 期（{frozen['start_date']}）起每期不变；开奖前冻结并推送 GitHub（提交 `{FREEZE_COMMIT}`）。"
        f"规则、概率与检验计划见 [预注册](../../{PREREGISTRATION})。",
        "每个真实开奖期都结算，无任何剔除；已结算开奖若被数据源改动，程序报错等待人工核对。",
        "",
        *_ticket_table(frozen),
        "",
        *_odds_table(frozen),
        "",
    ]
    if not records:
        return "\n".join(lines + ["**尚无已结算的开奖。**"]) + "\n"
    lines += [
        f"## 累计：已结算 {summary['n']} 期（第 {records[0]['issue']}–{records[-1]['issue']} 期）",
        "",
        "四张票每期总命中恒为 20，四张的平均恒为 5.0，彼此负相关；只有单张票与“至少一张”的次数有信息。",
        "",
        *_summary_tables(summary),
        "",
        "## 与日报 E148 每日三票同期对比",
        "",
        "每日三票由当天模型候选生成、开奖前冻结；与固定票 1–3 张数相同，“至少一张 40%+”的精确概率都是 21.10%。",
        "",
        *_comparison_lines(comparison),
        "",
        "## 预注册确认性检验",
        "",
    ]
    if tests is None:
        lines.append(
            f"第 {CONFIRMATORY_N} 期结算后进行（当前 {summary['n']}/{CONFIRMATORY_N}）；此前所有 p 值只作描述。"
        )
    else:
        lines += [
            f"前 {tests['n']} 期、13 项、Holm 校正（同期对比 {tests['n_pairs']} 对）。无法计算的项按 p = 1 计入。",
            "",
            "|检验|p|Holm p|",
            "|---|---:|---:|",
            *(f"|{t['name']}|{t['p']:.4f}|{t['p_holm']:.4f}|" for t in tests["tests"]),
            "",
            f"校正后显著：{sum(t['p_holm'] < 0.05 for t in tests['tests'])}/13。显著项只记为需要重复验证的异常，不宣称优势。",
        ]
    daily = {pair["issue"]: pair for pair in pairs}
    lines += [
        "",
        "## 逐期记录",
        "",
        "|期号|日期|票1|票2|票3|票4|选十奖金（成本 16 元）|每日三票|",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for record in reversed(records):
        hits = [t["hits"] for t in record["tickets"]]
        pair = daily.get(record["issue"])
        other = f"总 {pair['daily_hits']}" if pair else "—"
        lines.append(
            f"|{record['issue']}|[{record['date']}]({record['date']}/{DAILY_FILE})|"
            + "|".join(map(str, hits))
            + f"|{sum(b['prize'] for b in record['pick10']):,.0f}|{other}|"
        )
    return "\n".join(lines) + "\n"


def write_reports(forecast_dir, frozen, history, high_hit, report_date, target):
    folder = Path(forecast_dir)
    records = history["settled"]
    summary = summarize(records, frozen)
    pairs = head_to_head(records, high_hit)
    comparison = compare(pairs)
    tests = confirmatory(records, frozen, pairs)
    # The ledger is the durable record; the Markdown files are rebuilt from it.
    _atomic_write(
        folder / HISTORY_FILE,
        json.dumps(history, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
    )
    _atomic_write(
        folder / report_date / DAILY_FILE,
        render_daily(frozen, records, summary, comparison, report_date, target),
    )
    _atomic_write(
        folder / TRACKER_FILE,
        render_tracker(frozen, records, summary, pairs, comparison, tests),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default=datetime.now(ZONE).date().isoformat())
    parser.add_argument("--data", type=Path, default=ROOT / "Data/kl8_data.csv")
    parser.add_argument("--forecast-dir", type=Path, default=ROOT / "Forecasted/kl8")
    args = parser.parse_args()
    frozen = load_frozen()
    draws = load_draws(args.data)
    prizes = load_top_prizes(args.data)
    args.forecast_dir.mkdir(parents=True, exist_ok=True)
    # Same directory lock as the high-hit tracker, whose ledger is read here.
    descriptor = os.open(args.forecast_dir, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        path = args.forecast_dir / HISTORY_FILE
        history = json.loads(path.read_text()) if path.exists() else None
        history = update_history(history, frozen, draws, prizes, datetime.now(ZONE))
        high_hit_path = args.forecast_dir / HIGH_HIT_HISTORY
        high_hit = (
            json.loads(high_hit_path.read_text()) if high_hit_path.exists() else None
        )
        write_reports(
            args.forecast_dir,
            frozen,
            history,
            high_hit,
            args.date,
            target_issue(draws, args.date),
        )
    finally:
        os.close(descriptor)
    print(args.forecast_dir / args.date / DAILY_FILE)


if __name__ == "__main__":
    main()
