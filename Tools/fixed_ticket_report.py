#!/usr/bin/env python3
"""Markdown pages for the E150 fixed-ticket tracker (pure rendering).

Every page states that the tickets are not a prediction, and no p-value is
shown before the one-time analysis of the first 150 settled draws.
"""

from __future__ import annotations

try:
    from Tools.fixed_tickets import (
        AMENDMENT_COMMIT,
        CONFIRMATORY_N,
        FREEZE_COMMIT,
        FREEZE_PUSHED_AT,
        MIN_PAIRS,
        PICK10_COST,
        PREREGISTRATION,
    )
except ModuleNotFoundError:  # Direct execution from Tools/.
    from fixed_tickets import (
        AMENDMENT_COMMIT,
        CONFIRMATORY_N,
        FREEZE_COMMIT,
        FREEZE_PUSHED_AT,
        MIN_PAIRS,
        PICK10_COST,
        PREREGISTRATION,
    )

TRACKER_FILE = "FIXED_TICKETS_TRACKER.md"
DAILY_FILE = "FIXED_TICKETS.md"
PAIR_STATUS = {
    "pushed_before_draw": "开奖前已推送",
    "pushed_after_draw": "开奖后才推送",
    "unverified": "尚未核实推送时间",
    "invalid_tickets": "三票不合规（非各 20 号或有重号）",
    "not_predraw_record": "非开奖前本地记录",
    "unsettled": "E148 尚未结算",
    "missing": "当日无 E148 三票记录",
}
THRESHOLD_LABELS = (("ge8", "40%+"), ("ge9", "45%+"), ("ge10", "50%+"))


def _numbers(numbers):
    return " ".join(f"{n:02d}" for n in numbers) if numbers else "—"


def _total(pair):
    return "—" if pair["daily_hits"] is None else str(pair["daily_hits"])


def _banner(notice):
    return [f"> ⚠️ {notice}", ""] if notice else []


def _intro(frozen, prefix):
    odds = frozen["exact_odds"]
    lines = [
        f"开奖前冻结：提交 `{FREEZE_COMMIT}`，GitHub 服务器端推送记录 {FREEZE_PUSHED_AT}"
        "（私有仓库：推送时间由 GitHub 记录、本机无法改写，但外人看不到）；"
        f"冻结内容哈希 `{frozen['payload_sha256'][:16]}…` 写死在代码里，改动即报错。"
        f"检验计划见 [预注册（含修订 1，`{AMENDMENT_COMMIT}`）]({prefix}{PREREGISTRATION})。",
        "**不是预测**：任何 20 号票平均 5 中、40%+ 概率 7.09%，与选什么号无关；期望上与任何模型票相同，逐期仍可能更好或更差。"
        "四张票两两不重号、合起来正好 01–80，所以每期四张的总命中恒为 20，不能当成绩。",
        "",
        "|票|20 个号码|选十 A|选十 B|",
        "|---:|---|---|---|",
    ]
    for ticket in frozen["tickets"]:
        pick10 = ticket["pick10"]
        lines.append(
            f"|{ticket['id']}|{_numbers(ticket['numbers'])}|{_numbers(pick10['A'])}|{_numbers(pick10['B'])}|"
        )
    rows = [("任一张", odds["ticket"])] + [
        (f"票1–{k} 至少一张", odds["any_of_first"][k]) for k in ("3", "4")
    ]
    lines += [
        "",
        "|每期精确概率|40%+（≥8 中）|45%+（≥9 中）|50%+（≥10 中）|",
        "|---|---:|---:|---:|",
        *(
            f"|{label}|{row['p_ge8']:.2%}|{row['p_ge9']:.2%}|{row['p_ge10']:.2%}|"
            for label, row in rows
        ),
        "",
        f"选十每注中 10 的概率 1/{1 / odds['pick10']['p10']:,.0f}；按现行奖表名义返奖率 "
        f"{odds['pick10']['expected_return_per_yuan']:.2%}，期望恒为负。",
    ]
    return lines


def _draw_block(record, pair):
    lines = [
        f"开奖号码：{_numbers(record['numbers'])}",
        "",
        "|票|命中/20|命中号码|",
        "|---:|---:|---|",
        *(
            f"|{t['id']}|{t['hits']}|{_numbers(t['hit_numbers'])}|"
            for t in record["tickets"]
        ),
        "",
        "选十 8 注："
        + "，".join(f"{b['ticket']}{b['half']} 中{b['hits']}" for b in record["pick10"])
        + f"；奖金合计 {sum(b['prize'] for b in record['pick10']):,.0f} 元 / 成本 {len(record['pick10']) * PICK10_COST} 元。",
    ]
    if pair:
        if not pair["eligible"]:
            counted = f"不计入主检验：{PAIR_STATUS[pair['status']]}"
        elif pair.get("in_window", True):
            counted = "计入主检验"
        else:
            counted = f"合格同期对，但在前 {CONFIRMATORY_N} 期之外，只作描述"
        lines.append(
            f"同期 E148 每日三票总命中 {_total(pair)}（固定票 1–3 为 {pair['fixed_hits']}）；{counted}。"
        )
    return lines


def render_daily(
    frozen,
    report_date,
    target,
    inferred,
    record,
    previous,
    following,
    pairs,
    notice=None,
):
    """One dated page; following is the next draw when this date had none."""
    if record:
        heading = f"本日开奖第 **{target}** 期，照常使用下面四张票"
    elif following:
        heading = "本日没有开奖（休市或停售），下一期照常使用下面四张票"
    elif target is not None and inferred:
        heading = (
            f"本日开奖（按数据中最后一期推算为第 **{target}** 期，休市或数据未更新时会有出入）"
            "照常使用下面四张票"
        )
    else:
        heading = "本日开奖照常使用下面四张票"
    lines = [
        f"# KL8 固定票 — {report_date}",
        "",
        *_banner(notice),
        f"{heading}（E150：自 {frozen['start_issue']} 期起每期不变）。",
        *_intro(frozen, "../../../"),
        "",
    ]
    if record:
        lines += [
            f"## 本期结果：第 {record['issue']} 期（{record['date']}）",
            "",
            *_draw_block(record, pairs.get(record["issue"])),
        ]
    elif following:
        lines += [
            "## 本期结果",
            "",
            f"该日没有开奖，不计入。下一次开奖是第 {following['issue']} 期"
            f"（[{following['date']}](../{following['date']}/{DAILY_FILE})）。",
        ]
    else:
        lines += [
            "## 本期结果",
            "",
            "尚无本期开奖数据（未开奖或数据未更新），更新后写入本页。",
        ]
    if previous:
        lines += [
            "",
            f"## 上一期：第 {previous['issue']} 期（{previous['date']}）",
            "",
            *_draw_block(previous, pairs.get(previous["issue"])),
        ]
    lines += [
        "",
        f"累计与逐期记录见 [固定票跟踪](../{TRACKER_FILE})；第 {CONFIRMATORY_N} 期之前不显示任何 p 值。",
    ]
    return "\n".join(lines) + "\n"


def _summary_lines(summary):
    n = summary["n"]
    lines = [
        "|票|期数|平均命中/20（期望 5）|"
        + "|".join(f"{label} 次数（精确期望）" for _, label in THRESHOLD_LABELS)
        + "|",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary["tickets"]:
        cells = "|".join(
            f"{row[key]['count']}（{row[key]['expected']:.2f}）"
            for key, _ in THRESHOLD_LABELS
        )
        lines.append(f"|{row['id']}|{n}|{row['mean_hits']:.3f}|{cells}|")
    lines += [
        "",
        "|至少一张|40%+ 次数（精确期望）|45%+ 次数（精确期望）|",
        "|---|---:|---:|",
    ]
    for k, row in summary["any_of_first"].items():
        lines.append(
            f"|票1–{k}|{row['ge8']['count']}（{row['ge8']['expected']:.2f}）"
            f"|{row['ge9']['count']}（{row['ge9']['expected']:.2f}）|"
        )
    pick10 = summary["pick10"]
    top_share = pick10["nominal_return_rate"] - pick10["nominal_without_top"]
    tiers = "；".join(
        f"中{h} {row['count']} 注（期望 {row['expected']:.2f}）"
        for h, row in pick10["tiers"].items()
    )
    lines += [
        "",
        f"选十 8 注：共 {pick10['bets']} 注、成本 {pick10['cost']:,} 元，按奖表回收 {pick10['prize']:,.0f} 元，"
        f"实际返奖率 {pick10['return_rate']:.2%}。名义 {pick10['nominal_return_rate']:.2%} 中有 {top_share:.2%} "
        f"来自概率 1/8,911,711 的中 10，不含中 10 为 {pick10['nominal_without_top']:.2%}；"
        "实际返奖率通常远低于名义值，不能用来评价票。",
        f"各奖级：{tiers}。",
    ]
    if pick10["needs_audit"]:
        lines.append(
            f"⚠️ {pick10['needs_audit']} 注中 10 暂按 500 万封顶计（当期没有可用的公布奖金），需人工核对。"
        )
    return lines


def _comparison_lines(comparison, excluded):
    lines = []
    n = comparison["n"]
    if n:
        hits = comparison["hits"]
        lines += [
            "|全部合格同期对（描述，两边精确概率相同）|固定票 1–3|每日三票|只有固定票达标|只有每日三票达标|",
            "|---|---:|---:|---:|---:|",
            *(
                f"|{label}|{comparison[key]['fixed']}/{n}|{comparison[key]['daily']}/{n}"
                f"|{comparison[key]['fixed_only']}|{comparison[key]['daily_only']}|"
                for key, label in (("any40", "至少一张40%+"), ("any45", "至少一张45%+"))
            ),
            "",
            f"三张总命中均值：固定票 {hits['fixed_mean']:.3f}，每日三票 {hits['daily_mean']:.3f}（期望都是 15）。",
        ]
    else:
        lines.append(
            "尚无合格的同期对（E148 三票须在开奖日 21:30 前已推送到 GitHub）。"
        )
    if excluded:
        lines.append(
            "不计入的同期："
            + "，".join(f"{PAIR_STATUS[k]} {v} 期" for k, v in sorted(excluded.items()))
            + "。"
        )
    return lines


def _family_lines(title, family):
    return [
        f"**{title}**",
        "",
        "|检验|p|Holm p|",
        "|---|---:|---:|",
        *(
            f"|{t['name']}{'（未检验，按 p = 1 计）' if t['untestable'] else ''}|{t['p']:.4f}|{t['p_holm']:.4f}|"
            for t in family
        ),
        "",
        f"校正后 p < 0.05：{sum(t['p_holm'] < 0.05 for t in family)}/{len(family)}。",
        "",
    ]


def _confirmatory_lines(tests, n):
    if tests is None:
        return [
            f"第 {CONFIRMATORY_N} 期结算后一次性进行，结果写入账本后不再重算（当前 {n}/{CONFIRMATORY_N}）；此前不显示任何 p 值。"
        ]
    lines = [
        f"前 {tests['n']} 期（第 {tests['issues'][0]}–{tests['issues'][-1]} 期），合格同期对 {tests['n_pairs']} 对；"
        f"于 {tests['computed_at']} 计算并冻结。",
        "",
    ]
    if tests["primary"] is None:
        lines += [f"**主检验：未检验**（合格同期对少于 {MIN_PAIRS} 对）。", ""]
    else:
        lines += _family_lines("主检验：每日模型三票 vs 固定票 1–3", tests["primary"])
    lines += _family_lines("次要：四张固定票上的开奖均匀性", tests["secondary"])
    return lines + [
        "不显著只表示没有发现大于预注册最小可检出差异的差别，不等于两者相同；显著只记为需要重复验证的异常。"
    ]


def render_tracker(
    frozen, records, summary, comparison, excluded, tests, pairs, notice=None
):
    lines = [
        "# KL8 固定票跟踪（E150）",
        "",
        *_banner(notice),
        f"四张票自 {frozen['start_issue']} 期（{frozen['start_date']}）起每期不变。"
        "每个真实开奖期都结算，无任何剔除；开奖序列断档或已结算记录被改动时，程序报错、页面显示警告，"
        "账本停在最后一次成功结算，人工核对后恢复。",
        *_intro(frozen, "../../"),
        "",
    ]
    if not records:
        return "\n".join(lines + ["**尚无已结算的开奖。**"]) + "\n"
    lines += [
        f"## 累计：已结算 {summary['n']} 期（第 {records[0]['issue']}–{records[-1]['issue']} 期）",
        "",
        "四张票每期总命中恒为 20，四张的平均恒为 5.0，彼此负相关；只有单张票与“至少一张”的次数有信息。",
        "",
        *_summary_lines(summary),
        "",
        "## 与日报 E148 每日三票同期对比",
        "",
        "每日三票由当天模型候选生成；与固定票 1–3 张数相同，“至少一张 40%+”的精确概率都是 21.10%。"
        "只计三票合规、且按 GitHub 服务器端推送记录在开奖日 21:30 前已推送的同一期；命中按冻结号码重新计算。",
        "",
        *_comparison_lines(comparison, excluded),
        "",
        "## 预注册检验",
        "",
        *_confirmatory_lines(tests, summary["n"]),
        "",
        "## 逐期记录",
        "",
        "|期号|日期|票1|票2|票3|票4|选十奖金（成本 16 元）|每日三票总命中|",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for record in reversed(records):
        pair = pairs.get(record["issue"])
        other = "—"
        if pair:
            if not pair["eligible"]:
                other = f"{_total(pair)}（不计：{PAIR_STATUS[pair['status']]}）"
            elif pair.get("in_window", True):
                other = _total(pair)
            else:
                other = f"{_total(pair)}（窗口外）"
        lines.append(
            f"|{record['issue']}|[{record['date']}]({record['date']}/{DAILY_FILE})|"
            + "|".join(str(t["hits"]) for t in record["tickets"])
            + f"|{sum(b['prize'] for b in record['pick10']):,.0f}|{other}|"
        )
    return "\n".join(lines) + "\n"


def render_failure(report_date, error):
    return (
        f"# KL8 固定票 — {report_date}\n\n"
        f"> ⚠️ **固定票结算失败**：{error}\n>\n"
        "> 账本停在最后一次成功结算，需人工核对后恢复。票本身不变，见 "
        f"[预注册](../../../{PREREGISTRATION}) 与 [固定票跟踪](../{TRACKER_FILE})。\n"
    )
