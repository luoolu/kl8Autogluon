#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WE Table Viewer 更新脚本
========================

每日pipeline后运行, 自动:
1. 导出所有WE table数据为JSON (含越界过滤)
2. 嵌入HTML模板生成 we_table_viewer.html
3. 为最新预测日生成V2公式日报 (写入daily_report.json + PRECISION_REPORT.md)

用法:
  python Tools/update_we_viewer.py                  # 更新HTML + 最新日日报
  python Tools/update_we_viewer.py --html-only      # 只更新HTML
  python Tools/update_we_viewer.py --date 2026-03-31  # 指定日期
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from Tools.accuracy_first_engine import load_data, get_actual

PRED_BASE = PROJECT_ROOT / "Forecasted" / "kl8"
TEMPLATE_PATH = PROJECT_ROOT / "Tools" / "we_table_viewer_template.html"
OUTPUT_HTML = PRED_BASE / "we_table_viewer.html"
NUM_COLS = [f"number_{i}" for i in range(1, 21)]
Q_ORDER = ["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9"]
TARGET_QS = ["0.4", "0.6", "0.7", "0.8"]

# Backtest hit rates for reference
PAIR_RATES = {
    ("0.4", "0.6"): 28.59, ("0.4", "0.7"): 25.38, ("0.4", "0.8"): 26.36,
    ("0.6", "0.7"): 23.24, ("0.6", "0.8"): 26.03, ("0.7", "0.8"): 26.98,
}
KEY_PAIRS = [
    ("0.4", "0.8", 26.36, "同时≥7冠军"),
    ("0.6", "0.9", 25.39, "同时≥7冠军"),
    ("0.2", "0.5", 20.17, "反向信号"),
    ("0.4", "0.5", 21.73, "反向信号"),
    ("0.5", "0.6", 27.76, "正向"),
    ("0.1", "0.8", 27.19, "正向"),
    ("0.4", "0.6", 28.59, "最强信号"),
]


def load_we_quantiles(date_str: str) -> dict[str, set[int]] | None:
    pf = PRED_BASE / date_str / "predictions.csv"
    if not pf.exists():
        return None
    pdf = pd.read_csv(pf)
    we = pdf[pdf["model"] == "WeightedEnsemble"].copy()
    if we.empty:
        return None
    we["quantile"] = we["quantile"].astype(str)
    we = we.set_index("quantile")[NUM_COLS]
    q_nums = {}
    for q in Q_ORDER:
        if q not in we.index:
            continue
        vals = set(int(round(we.loc[q, c])) for c in NUM_COLS)
        q_nums[q] = {v for v in vals if 1 <= v <= 80}
    return q_nums if len(q_nums) >= 9 else None


def compute_exclude(q_nums: dict[str, set[int]]) -> set[int]:
    bad_25 = q_nums.get("0.2", set()) & q_nums.get("0.5", set())
    bad_45 = q_nums.get("0.4", set()) & q_nums.get("0.5", set())
    num_cnt: Counter = Counter()
    for q in Q_ORDER:
        for n in q_nums.get(q, set()):
            num_cnt[n] += 1
    ge3 = {n for n, c in num_cnt.items() if c >= 3}
    return bad_25 | bad_45 | ge3


# ── HTML Generation ──


def generate_html() -> None:
    """Export WE data and build HTML viewer."""
    print("生成 HTML viewer...")

    df, target_cols = load_data()
    actual_dates = set(df["date"].dt.strftime("%Y-%m-%d"))

    pred_dates = sorted(
        d.name
        for d in PRED_BASE.iterdir()
        if d.is_dir() and d.name.startswith("2") and (d / "predictions.csv").exists()
    )

    frames = []
    for date_str in pred_dates:
        pdf = pd.read_csv(PRED_BASE / date_str / "predictions.csv")
        we = pdf[pdf["model"] == "WeightedEnsemble"].copy()
        if we.empty:
            continue
        we["quantile"] = we["quantile"].astype(str)
        we = we.set_index("quantile")[NUM_COLS]
        rows = [q for q in Q_ORDER if q in we.index]
        if not rows:
            continue
        grid = []
        for q in rows:
            row = [int(round(we.loc[q, col])) for col in NUM_COLS]
            row = [v if 1 <= v <= 80 else 0 for v in row]
            grid.append(row)
        actual = get_actual(df, target_cols, date_str) if date_str in actual_dates else None
        a = sorted(actual) if actual else None
        # Load engine signals from daily_report.json
        sig = {}
        rpt_path = PRED_BASE / date_str / "daily_report.json"
        if rpt_path.exists():
            try:
                rpt = json.loads(rpt_path.read_text())
                # Extract key signal numbers
                for key in ['top5', 'top10', 'top20', 'tier_A', 'tier_B', 'tier_S']:
                    if key in rpt and isinstance(rpt[key], list):
                        sig[key] = [int(x) for x in rpt[key]]
                # Extract allhit groups
                ah = rpt.get('allhit', rpt.get('grid_picks', {}).get('allhit_groups', {}))
                if isinstance(ah, dict):
                    for grp in ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']:
                        if grp in ah and isinstance(ah[grp], list):
                            sig[f'ah_{grp}'] = [int(x) for x in ah[grp]]
            except Exception:
                pass
        frames.append({"d": date_str, "a": a, "g": grid, "s": sig if sig else None})

    data_json = json.dumps(frames, separators=(",", ":"))

    template = TEMPLATE_PATH.read_text()
    html = template.replace("%%DATA_PLACEHOLDER%%", data_json)
    OUTPUT_HTML.write_text(html)

    print(f"  {OUTPUT_HTML} ({len(html)} bytes, {len(frames)}帧, 最新: {frames[-1]['d']})")


# ── V2 Formula Daily Report ──


def generate_v2_report(target_date: str) -> None:
    """Generate V2 formula section for a specific date's daily report."""
    print(f"生成 V2 日报: {target_date}")

    df, target_cols = load_data()
    q_nums = load_we_quantiles(target_date)
    if not q_nums:
        print(f"  无 WE 数据: {target_date}")
        return

    exclude = compute_exclude(q_nums)
    bad_25 = q_nums.get("0.2", set()) & q_nums.get("0.5", set())
    bad_45 = q_nums.get("0.4", set()) & q_nums.get("0.5", set())
    num_cnt: Counter = Counter()
    for q in Q_ORDER:
        for n in q_nums.get(q, set()):
            num_cnt[n] += 1
    ge3 = {n for n, c in num_cnt.items() if c >= 3}

    # Kept / removed per quantile
    kept = {q: sorted(q_nums.get(q, set()) - exclude) for q in TARGET_QS}
    removed = {q: sorted(q_nums.get(q, set()) & exclude) for q in TARGET_QS}
    kept_union = sorted(set().union(*(set(v) for v in kept.values())))
    removed_union = sorted(set().union(*(set(v) for v in removed.values())))

    # Multi-quantile in kept
    multi = {}
    for n in kept_union:
        qs = [q for q in TARGET_QS if n in q_nums.get(q, set()) and n not in exclude]
        if len(qs) >= 2:
            multi[n] = [f"q{q}" for q in qs]

    full_pool = set().union(*(q_nums.get(q, set()) for q in TARGET_QS))

    # ── Update daily_report.json ──
    report_path = PRED_BASE / target_date / "daily_report.json"
    if report_path.exists():
        with open(report_path) as f:
            report = json.load(f)
    else:
        report = {}

    # Last 7 days curve
    all_dates = sorted(
        d.name
        for d in PRED_BASE.iterdir()
        if d.is_dir() and d.name.startswith("2") and (d / "predictions.csv").exists()
    )
    ti = all_dates.index(target_date) if target_date in all_dates else -1
    last7 = all_dates[max(0, ti - 6) : ti + 1] if ti >= 0 else []

    curve = []
    for d in last7:
        actual = get_actual(df, target_cols, d)
        dq = load_we_quantiles(d)
        if not actual or not dq:
            continue
        exc = compute_exclude(dq)
        row = {"date": d}
        for qi in TARGET_QS:
            row[f"q{qi}_hits"] = len(actual & dq.get(qi, set()))
        kp = set()
        rp = set()
        for qi in TARGET_QS:
            kp |= dq.get(qi, set()) - exc
            rp |= dq.get(qi, set()) & exc
        row["v2_kept_hits"] = len(actual & kp)
        row["v2_kept_pool"] = len(kp)
        row["v2_removed_hits"] = len(actual & rp)
        row["v2_removed_pool"] = len(rp)
        curve.append(row)

    # Yesterday detail
    yesterday = all_dates[ti - 1] if ti > 0 else None
    y_detail = None
    if yesterday:
        y_actual = get_actual(df, target_cols, yesterday)
        y_q = load_we_quantiles(yesterday)
        if y_actual and y_q:
            y_exc = compute_exclude(y_q)
            yk = set()
            yr = set()
            for qi in TARGET_QS:
                yk |= y_q.get(qi, set()) - y_exc
                yr |= y_q.get(qi, set()) & y_exc
            y_detail = {
                "date": yesterday,
                "kept_hits": sorted(y_actual & yk),
                "kept_pool": len(yk),
                "removed_hits": sorted(y_actual & yr),
                "removed_pool": len(yr),
            }

    # Key pairs
    key_pairs_data = {}
    for qi, qj, _, _ in KEY_PAIRS:
        key = f"q{qi}_q{qj}"
        key_pairs_data[key] = sorted(q_nums.get(qi, set()) & q_nums.get(qj, set()))

    report["formula_v2"] = {
        "formula": "(q0.4∪q0.6∪q0.7∪q0.8) − (q0.2∩q0.5) − (q0.4∩q0.5) − (≥3分位共识)",
        "backtest": "208天 26.01% p=0.034",
        "excluded": {
            "q02_q05": sorted(bad_25),
            "q04_q05": sorted(bad_45),
            "ge3_consensus": sorted(ge3),
            "total_excluded": len(exclude),
        },
        "kept": kept,
        "kept_union": kept_union,
        "kept_count": len(kept_union),
        "removed": removed,
        "removed_union": removed_union,
        "removed_count": len(removed_union),
        "multi_quantile": multi,
        "original_pool_size": len(full_pool),
        "last_7_days": curve,
        "yesterday": y_detail,
        "key_pairs": key_pairs_data,
    }

    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"  JSON: {report_path}")

    # ── Append to PRECISION_REPORT.md ──
    md_path = PRED_BASE / target_date / "PRECISION_REPORT.md"
    if not md_path.exists():
        print(f"  无 PRECISION_REPORT.md: {target_date}")
        return

    md = md_path.read_text()
    if "最优选号公式 V2" in md:
        print("  PRECISION_REPORT.md 已含V2节, 跳过")
        return

    from itertools import combinations

    lines = []
    lines.append("\n---\n")
    lines.append("## 12. 最优选号公式 V2 (208天回测: 26.01%, p=0.034)\n")
    lines.append("**公式**: `(q0.4 ∪ q0.6 ∪ q0.7 ∪ q0.8) − (q0.2∩q0.5) − (q0.4∩q0.5) − (≥3分位共识)`\n")

    lines.append("\n### 排除集")
    lines.append("| 排除原因 | 号码 | 个数 |")
    lines.append("|----------|------|------|")
    lines.append(f"| q0.2∩q0.5 反向共识(20.17%) | {sorted(bad_25)} | {len(bad_25)} |")
    lines.append(f"| q0.4∩q0.5 反向共识(21.73%) | {sorted(bad_45) or '—'} | {len(bad_45)} |")
    lines.append(f"| ≥3分位共识(24.65%无效) | {sorted(ge3)} | {len(ge3)} |")
    lines.append(f"| **总排除** | | **{len(exclude)}** |")

    lines.append(f"\n### 保留号码 ({len(kept_union)}个, 原{len(full_pool)}个的{len(kept_union)*100//len(full_pool)}%)\n")
    lines.append("| 分位 | 保留号码 | 个数 |")
    lines.append("|------|---------|------|")
    for q in TARGET_QS:
        lines.append(f"| q{q} | {kept[q]} | {len(kept[q])} |")

    if multi:
        multi_str = ", ".join(f"{n}({'+'.join(multi[n])})" for n in sorted(multi))
        lines.append(f"\n**多分位重点号**: {multi_str}")

    lines.append(f"\n### 被筛掉号码 ({len(removed_union)}个)\n")
    lines.append("| 分位 | 被筛掉号码 | 个数 |")
    lines.append("|------|-----------|------|")
    for q in TARGET_QS:
        lines.append(f"| q{q} | {removed[q]} | {len(removed[q])} |")

    # 7-day curve
    lines.append("\n### 12.1 近7天各分位命中曲线\n")
    lines.append("| 日期 | q0.4 | q0.6 | q0.7 | q0.8 | V2保留 | V2筛掉 |")
    lines.append("|------|------|------|------|------|--------|--------|")
    for row in curve:
        lines.append(
            f"| {row['date']} | {row['q0.4_hits']}/20 | {row['q0.6_hits']}/20 "
            f"| {row['q0.7_hits']}/20 | {row['q0.8_hits']}/20 "
            f"| {row['v2_kept_hits']}/{row['v2_kept_pool']} "
            f"| {row['v2_removed_hits']}/{row['v2_removed_pool']} |"
        )

    if y_detail:
        yk_h = y_detail["kept_hits"]
        yr_h = y_detail["removed_hits"]
        yk_p = y_detail["kept_pool"]
        yr_p = y_detail["removed_pool"]
        yk_r = len(yk_h) / yk_p * 100 if yk_p else 0
        yr_r = len(yr_h) / yr_p * 100 if yr_p else 0
        lines.append(
            f"\n**昨日({yesterday})V2命中**: "
            f"保留{len(yk_h)}/{yk_p}个 ({yk_r:.0f}%), "
            f"筛掉命中{len(yr_h)}/{yr_p}个 ({yr_r:.0f}%)"
        )
        lines.append(f"- 保留命中号码: {yk_h}")
        lines.append(f"- 筛掉命中号码: {yr_h}")

    # Pairwise
    lines.append("\n### 12.2 今日q4678两两交集号码\n")
    lines.append("| 分位对 | 交集号码 | 个数 | 回测命中率 |")
    lines.append("|--------|---------|------|-----------|")
    for qi, qj in combinations(TARGET_QS, 2):
        common = sorted(q_nums.get(qi, set()) & q_nums.get(qj, set()))
        rate = PAIR_RATES.get((qi, qj), "?")
        tag = " **强**" if isinstance(rate, float) and rate > 27 else ""
        lines.append(f"| q{qi}∩q{qj} | {common} | {len(common)} | {rate}%{tag} |")

    # Multi-q consensus
    q4678_cnt: Counter = Counter()
    for q in TARGET_QS:
        for n in q_nums.get(q, set()):
            q4678_cnt[n] += 1
    max_c = max(q4678_cnt.values()) if q4678_cnt else 0

    lines.append(f"\n### 12.3 今日多分位共识号码 (最大共识: {max_c}分位)\n")
    lines.append("| ≥K分位 | 号码 | 个数 | 在V2保留中? |")
    lines.append("|--------|------|------|-----------|")
    for k in range(max_c, 1, -1):
        nums = sorted(n for n, c in q4678_cnt.items() if c >= k)
        in_k = [n for n in nums if n in set(kept_union)]
        ex_k = [n for n in nums if n not in set(kept_union)]
        lines.append(f"| ≥{k}分位 | {nums} | {len(nums)} | 保留{len(in_k)}/排除{len(ex_k)} |")

    # Key pairs
    lines.append("\n### 12.4 关键分位对共识号码\n")
    lines.append("| 分位对 | 共识号码 | 个数 | 回测命中率 | 信号类型 |")
    lines.append("|--------|---------|------|-----------|---------|")
    for qi, qj, rate, sig_type in KEY_PAIRS:
        common = sorted(q_nums.get(qi, set()) & q_nums.get(qj, set()))
        tag = "🔴" if rate < 23 else "🟢" if rate > 27 else ""
        lines.append(f"| q{qi}∩q{qj} | {common} | {len(common)} | {rate}% | {tag} {sig_type} |")

    lines.append("\n### 回测性能")
    lines.append("| 指标 | 值 |")
    lines.append("|------|-----|")
    lines.append("| 命中率 | 26.01% (p=0.034 显著) |")
    lines.append("| 日均号码 | 30.2 |")
    lines.append("| ≥9命中 | 每2.5天 |")
    lines.append("| ≥10命中 | 每5天 |")

    md_path.write_text(md + "\n".join(lines) + "\n")
    print(f"  MD: {md_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="WE Table Viewer + V2日报更新")
    parser.add_argument("--html-only", action="store_true", help="只更新HTML")
    parser.add_argument("--date", type=str, default=None, help="指定日期 (默认: 最新预测日)")
    args = parser.parse_args()

    generate_html()

    if not args.html_only:
        if args.date:
            target = args.date
        else:
            pred_dates = sorted(
                d.name
                for d in PRED_BASE.iterdir()
                if d.is_dir()
                and d.name.startswith("2")
                and (d / "predictions.csv").exists()
            )
            target = pred_dates[-1] if pred_dates else None

        if target:
            generate_v2_report(target)
        else:
            print("无可用预测日期")

    print("完成")


if __name__ == "__main__":
    main()
