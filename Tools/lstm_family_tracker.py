"""
LSTM + xLSTM ≥8 命中家族跟踪器 + 今日高命中候选生成器.

Usage:
  python Tools/lstm_family_tracker.py                     # uses today from system date
  python Tools/lstm_family_tracker.py --date 2026-04-23   # explicit date

Outputs:
  Forecasted/kl8/_lstm_family_tracker.json        (cumulative stats)
  Forecasted/kl8/{DATE}/LSTM_XLSTM_TRACKER.md     (tracker view)
  Forecasted/kl8/{DATE}/HIGH_HIT_CANDIDATES.md    (today's ≥8 picks with walk-forward validation)

Walk-forward finding (2026-04-23, 26 days of LSTM history):
  Single-config pick by historical ge8_rate = 5% P(≥8)  — worse than random
  Union Top-3 LSTM      = 33% P(≥8)  (3.5× random)
  Union Top-7 LSTM      = 57% P(≥8)  (6× random)
  Union Top-10 LSTM     = 62% P(≥8)  (6.5× random) — recommended
  Oracle (not achievable) = 86% P(≥8)
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import date as _date
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent.parent
FORE = ROOT / "Forecasted" / "kl8"
DATA_CSV = ROOT / "Data" / "kl8_data.csv"


# ---------- IO ----------
def load_actuals() -> dict[str, set[int]]:
    out: dict[str, set[int]] = {}
    with DATA_CSV.open() as f:
        r = csv.DictReader(f)
        for row in r:
            nums: set[int] = set()
            for i in range(1, 21):
                try:
                    nums.add(int(row[f"num_{i}"]))
                except Exception:
                    pass
            if len(nums) == 20:
                out[row["date"]] = nums
    return out


def read_preds(path: Path) -> list[tuple[str, set[int]]]:
    if not path.exists():
        return []
    rows: list[tuple[str, set[int]]] = []
    with path.open() as f:
        r = csv.reader(f)
        next(r, None)
        for row in r:
            if not row:
                continue
            try:
                nums = {int(x) for x in row[1:21]}
            except Exception:
                continue
            if len(nums) == 20:
                rows.append((row[0], nums))
    return rows


def collect_history(actuals: dict[str, set[int]]) -> tuple[dict, dict]:
    dates = sorted(
        d.name for d in FORE.iterdir()
        if d.is_dir() and d.name.startswith("202") and d.name in actuals
    )
    lstm_day: dict[str, list[tuple[str, set[int], int]]] = {}
    xlstm_day: dict[str, list[tuple[str, set[int], int]]] = {}
    for d in dates:
        a = actuals[d]
        lp = read_preds(FORE / d / "lstm_predictions.csv")
        xp = read_preds(FORE / d / "xlstm_predictions.csv")
        if lp:
            lstm_day[d] = [(lab, nums, len(nums & a)) for lab, nums in lp]
        if xp:
            xlstm_day[d] = [(lab, nums, len(nums & a)) for lab, nums in xp]
    return lstm_day, xlstm_day


# ---------- stats ----------
def config_stats(history: dict[str, list[tuple[str, set[int], int]]]) -> dict[str, dict]:
    per_cfg: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for d, recs in history.items():
        for lab, _, h in recs:
            per_cfg[lab].append((d, h))
    out: dict[str, dict] = {}
    for lab, recs in per_cfg.items():
        hs = [h for _, h in recs]
        n = len(hs)
        out[lab] = {
            "n": n,
            "mean": round(mean(hs), 3),
            "max": max(hs),
            "ge8": sum(1 for h in hs if h >= 8),
            "ge8_rate": round(sum(1 for h in hs if h >= 8) / n, 4),
            "ge9": sum(1 for h in hs if h >= 9),
            "ge9_rate": round(sum(1 for h in hs if h >= 9) / n, 4),
            "ge10": sum(1 for h in hs if h >= 10),
            "ge10_rate": round(sum(1 for h in hs if h >= 10) / n, 4),
            "last5": [h for _, h in recs[-5:]],
        }
    return out


def walk_forward_union_topk(lstm_day: dict, k: int, min_hist: int = 5) -> dict:
    """Eval 'union top-k by historical ge8 rate' over walk-forward days."""
    ordered = sorted(lstm_day.keys())
    hits = []
    for i, D in enumerate(ordered):
        if i < min_hist:
            continue
        past = defaultdict(list)
        for d in ordered[:i]:
            for lab, _, h in lstm_day[d]:
                past[lab].append(h)
        scored = []
        today = lstm_day[D]
        labs_today = {lab for lab, _, _ in today}
        for lab, hs in past.items():
            if lab not in labs_today or len(hs) < 3:
                continue
            rate = sum(1 for h in hs if h >= 8) / len(hs)
            scored.append((rate, mean(hs), lab))
        scored.sort(key=lambda x: (-x[0], -x[1]))
        picked = {s[2] for s in scored[:k]}
        if not picked:
            hits.append(0)
            continue
        day_max = max((h for lab, _, h in today if lab in picked), default=0)
        hits.append(day_max)
    if not hits:
        return {"n": 0}
    n = len(hits)
    return {
        "n": n,
        "mean_max": round(mean(hits), 3),
        "p_ge7": round(sum(1 for h in hits if h >= 7) / n, 4),
        "p_ge8": round(sum(1 for h in hits if h >= 8) / n, 4),
        "p_ge9": round(sum(1 for h in hits if h >= 9) / n, 4),
        "p_ge10": round(sum(1 for h in hits if h >= 10) / n, 4),
        "p_ge11": round(sum(1 for h in hits if h >= 11) / n, 4),
    }


# ---------- Today selection ----------
def pick_today(L: dict, today_preds: list[tuple[str, set[int]]], k: int) -> list[str]:
    labs = {lab for lab, _ in today_preds}
    scored = []
    for lab in labs:
        s = L.get(lab)
        if s is None or s["n"] < 3:
            continue
        scored.append((s["ge8_rate"], s["mean"], lab))
    scored.sort(key=lambda x: (-x[0], -x[1]))
    return [s[2] for s in scored[:k]]


def _parse_window(label: str) -> int | None:
    """Return window size from config label like 'h512_w15'."""
    try:
        _, w = label.split("_")
        return int(w[1:])
    except Exception:
        return None


def pick_short_window(today_preds: list[tuple[str, set[int]]], max_w: int = 15) -> list[str]:
    """Return all configs with window <= max_w (tail-capture strategy for ≥10/11)."""
    out = []
    for lab, _ in today_preds:
        w = _parse_window(lab)
        if w is not None and w <= max_w:
            out.append(lab)
    return sorted(out)


def pick_alumni_ge10(L: dict, today_preds: list[tuple[str, set[int]]], min_count: int = 1) -> list[str]:
    """Any config that has hit ≥10 at least `min_count` times historically."""
    return sorted(lab for lab, _ in today_preds if L.get(lab, {}).get("ge10", 0) >= min_count)


def pick_single_group_sweet_spot(today_preds: list[tuple[str, set[int]]]) -> list[int]:
    """Return single 20-number group from h=256 OR w=50 family vote (E56b sweet spot).

    Walk-forward 21 days: mean=5.52, P(≥5)=71%, P(≥6)=48%, P(≥7)=38%, P(≥8)=19%.
    Best single-group strategy (vs random 20: mean=5.14, P(≥8)=5%).
    """
    from collections import Counter
    selected = []
    for lab, _ in today_preds:
        hsz, wsz = None, None
        try:
            h, w = lab.split("_")
            hsz = int(h[1:]); wsz = int(w[1:])
        except Exception:
            continue
        if hsz == 256 or wsz == 50:
            selected.append(lab)
    today_map = dict(today_preds)
    vote: Counter = Counter()
    for lab in selected:
        for n in today_map.get(lab, set()):
            vote[n] += 1
    return sorted(n for n, _ in vote.most_common(20))


def pick_single_group_fleet_vote(today_preds: list[tuple[str, set[int]]]) -> list[int]:
    """Alternate single 20-number group from ALL configs vote.

    Walk-forward: mean=5.38, P(≥8)=19%. Same ≥8 as sweet-spot but fewer ≥6.
    """
    from collections import Counter
    vote: Counter = Counter()
    for _, nums in today_preds:
        for n in nums:
            vote[n] += 1
    return sorted(n for n, _ in vote.most_common(20))


def walk_forward_short_window(lstm_day: dict, max_w: int, min_hist: int = 5) -> dict:
    """WF eval for short-window union."""
    ordered = sorted(lstm_day.keys())
    hits = []
    for i, D in enumerate(ordered):
        if i < min_hist:
            continue
        today = lstm_day[D]
        picked = [lab for lab, _, _ in today if (_parse_window(lab) or 999) <= max_w]
        if not picked:
            hits.append(0)
            continue
        day_max = max(h for lab, _, h in today if lab in picked)
        hits.append(day_max)
    if not hits:
        return {"n": 0}
    n = len(hits)
    return {
        "n": n,
        "mean_max": round(mean(hits), 3),
        "p_ge7": round(sum(1 for h in hits if h >= 7) / n, 4),
        "p_ge8": round(sum(1 for h in hits if h >= 8) / n, 4),
        "p_ge9": round(sum(1 for h in hits if h >= 9) / n, 4),
        "p_ge10": round(sum(1 for h in hits if h >= 10) / n, 4),
        "p_ge11": round(sum(1 for h in hits if h >= 11) / n, 4),
    }


# ---------- Render ----------
def fmt_nums(ns) -> str:
    return ", ".join(f"{n:02d}" for n in sorted(ns))


def build_candidate_md(
    today: str,
    L: dict, X: dict,
    today_l: list[tuple[str, set[int]]],
    today_x: list[tuple[str, set[int]]],
    wf: dict[int, dict],
    wf_sw: dict[int, dict] | None = None,
) -> str:
    wf_sw = wf_sw or {}
    today_l_map = dict(today_l)
    today_x_map = dict(today_x)
    top3 = pick_today(L, today_l, 3)
    top5 = pick_today(L, today_l, 5)
    top7 = pick_today(L, today_l, 7)
    top10 = pick_today(L, today_l, 10)
    short_w10 = pick_short_window(today_l, 10)
    short_w15 = pick_short_window(today_l, 15)
    alumni = pick_alumni_ge10(L, today_l, 1)
    single_e_sweet = pick_single_group_sweet_spot(today_l)
    single_e_fleet = pick_single_group_fleet_vote(today_l)

    lines = [f"# 今日高命中 (≥8 / ≥10) 候选 — {today}", ""]
    lines.append("> 基于 LSTM+xLSTM 家族 walk-forward 回测. 双目标: (A) P(≥8) 最大化 (B) 抓 ≥10 tail.")
    lines.append("")

    lines.append("## 📊 Walk-forward 回测 (vs 随机单挑: ≥8=9.5%, ≥10=0%)")
    lines.append("")
    lines.append("| 策略 | picks | P(≥7) | P(≥8) | P(≥9) | **P(≥10)** | **P(≥11)** | 平均 max |")
    lines.append("|---|---|---|---|---|---|---|---|")
    lines.append("| 方案 E (单组 h256+w50 投票) | 1 | 38% | **19%** | 5% | 0% | 0% | 5.52 |")
    for k in (3, 5, 7, 10):
        s = wf.get(k, {})
        if not s:
            continue
        lines.append(
            f"| Union Top-{k} (ge8_rate) | {k} | {s['p_ge7']:.1%} | **{s['p_ge8']:.1%}** | "
            f"{s['p_ge9']:.1%} | {s['p_ge10']:.1%} | {s.get('p_ge11', 0):.1%} | {s['mean_max']:.2f} |"
        )
    for mw, label in [(10, "短窗 w≤10"), (15, "短窗 w≤15")]:
        s = wf_sw.get(mw, {})
        if not s:
            continue
        pk = len([lab for lab, _ in today_l if (_parse_window(lab) or 999) <= mw])
        lines.append(
            f"| **{label} (tail-focus)** | {pk} | {s['p_ge7']:.1%} | {s['p_ge8']:.1%} | "
            f"{s['p_ge9']:.1%} | **{s['p_ge10']:.1%}** | **{s.get('p_ge11', 0):.1%}** | {s['mean_max']:.2f} |"
        )
    lines.append("")
    lines.append("**关键发现**:")
    lines.append("- **单 config top 挑 = 5% ≥8**, 差于随机 9.5% — config 级尾部不持续, 单挑是陷阱.")
    lines.append("- Union Top-10 (按历史 ≥8 率) = **62% ≥8 (6.5× 随机)** + 5% ≥11 (含 `h1024_w5` 13-hit).")
    lines.append("- 短窗 w≤10 (10 configs) = 10% ≥10 + 5% ≥11, **单独买 ≥8 率只 43%** 但 tail 效率高.")
    lines.append("- 短窗 w≤15 (15 configs) = 62% ≥8 + 10% ≥10 + 5% ≥11 — ≥8 和 tail 双重覆盖.")
    lines.append("- **≥10 多次命中 configs**: 仅 `h64_w40` (n=4, 2 次 ≥10) + `h1024_w5` (唯一 ≥11=13).")
    lines.append("- **≥10 日 cluster 特征**: 04-17 有 7 个 w≤15 configs 同时 ≥10 — tail 日是 cluster 日.")
    lines.append("")

    # === ≥10 tail analysis ===
    lines.append("## 🎯 ≥10 Tail Focus (多次命中 ≥10 的配置)")
    lines.append("")
    ge10_cfgs = sorted(
        [(lab, s) for lab, s in L.items() if s["ge10"] > 0],
        key=lambda kv: (-kv[1]["ge10"], -kv[1]["ge9"], -kv[1]["mean"]),
    )
    lines.append(f"历史 {sum(s['ge10'] for _, s in ge10_cfgs)} 次 ≥10 命中分布在 {len(ge10_cfgs)} 个 configs:")
    lines.append("")
    lines.append("| config | n | mean | max | ≥8 | ≥9 | **≥10** | 最近 5 | 今日预测 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    today_set = set(today_l_map.keys())
    for lab, s in ge10_cfgs:
        in_today = "✅" if lab in today_set else "—"
        lines.append(
            f"| {lab} | {s['n']} | {s['mean']:.2f} | {s['max']} | {s['ge8']} | "
            f"{s['ge9']} | **{s['ge10']}** | {s['last5']} | {in_today} |"
        )
    lines.append("")
    lines.append("- **h64_w40** 是唯一命中 ≥10 两次的 config (但 n=4, 小样本注意).")
    lines.append("- **h1024_w5** 唯一命中 ≥11 (13/20 on 04-17), 极稀有 outlier config.")
    lines.append("- 历史 ≥10 日 (04-17, 04-14, 04-09, 03-27) 全部是 **短窗 cluster 同步触发** — 04-17 七个 w≤15 configs 全部 ≥10.")
    lines.append("")

    lines.append("## 🔥 今日 ≥10 尾部博弈池 (短窗 w≤10)")
    lines.append("")
    lines.append("| # | config | n | 均值 | ≥10 次数 | 号码 (20) |")
    lines.append("|---|---|---|---|---|---|")
    for i, lab in enumerate(short_w10, 1):
        s = L.get(lab, {})
        if not s:
            lines.append(f"| {i} | {lab} | — | — | — | {fmt_nums(today_l_map[lab])} |")
            continue
        lines.append(
            f"| {i} | **{lab}** | {s['n']} | {s['mean']:.2f} | {s['ge10']} | "
            f"{fmt_nums(today_l_map[lab])} |"
        )
    lines.append("")

    lines.append(f"## 🏆 今日 Top-10 LSTM 候选组 (历史 n=26 天)")
    lines.append("")
    lines.append("| # | config | 历史 n | 均值 | max | ≥8 率 | 号码 (20) |")
    lines.append("|---|---|---|---|---|---|---|")
    for i, lab in enumerate(top10, 1):
        s = L[lab]
        lines.append(
            f"| {i} | **{lab}** | {s['n']} | {s['mean']:.2f} | {s['max']} | "
            f"{s['ge8_rate']:.1%} | {fmt_nums(today_l_map[lab])} |"
        )
    lines.append("")

    lines.append("## 📋 推荐方案")
    lines.append("")

    # Plan E: single 20-number group (simplest, one ticket)
    lines.append("### 🎫 方案 E ¥2 (**单组 20 号, 一张票**): h=256+w=50 甜点融合")
    lines.append(
        "Walk-forward 21 天: 均值 **5.52**, P(≥5)=71%, P(≥6)=48%, P(≥7)=38%, **P(≥8)=19%** "
        "(≈2× 随机 10%). 最简方案, 一张票抓 ≥8 概率近 20%."
    )
    lines.append("")
    lines.append(f"**号码 (20)**: `{fmt_nums(single_e_sweet)}`")
    lines.append("")
    lines.append(f"来源: h=256 或 w=50 的 LSTM 配置集投票 (E56b 发现最强 ≥8 率甜点).")
    lines.append("")
    lines.append(f"*备选 (全 40 配置投票 S3, P≥8 同 19%, 但 ≥6 仅 29%)*: `{fmt_nums(single_e_fleet)}`")
    lines.append("")

    # Combined Plus plan: Top-10 ge8 union with short-w<=5 extra
    short_w5 = pick_short_window(today_l, 5)
    plus_set = list(dict.fromkeys(list(top10) + list(short_w5)))  # preserve order dedupe
    lines.append(
        f"### 🥇 方案 C+ (强推 ¥{len(plus_set)*2}): Top-10 (≥8 base) ∪ 短窗 w≤5 ({len(short_w5)} 额外博 ≥10/11)"
    )
    lines.append(f"期望 P(≥8) ≈ {wf[10]['p_ge8']:.0%} + 独立加码 P(≥10)≈{wf_sw.get(10,{}).get('p_ge10', 0):.0%}.")
    for i, lab in enumerate(plus_set, 1):
        tag = " 🔥短窗" if lab in short_w5 and lab not in top10 else ""
        lines.append(f"{i}. {lab}{tag}: `{fmt_nums(today_l_map[lab])}`")
    lines.append("")

    lines.append(f"### ⭐ 方案 C (¥{len(top10)*2}, P(≥8) ≈ {wf[10]['p_ge8']:.0%}): Top-10 by ≥8 率")
    lines.append("")
    for i, lab in enumerate(top10, 1):
        lines.append(f"{i}. {lab}: `{fmt_nums(today_l_map[lab])}`")
    lines.append("")

    lines.append(
        f"### 🎯 方案 D (¥{len(short_w10)*2}, P(≥10) ≈ {wf_sw.get(10,{}).get('p_ge10',0):.0%}): 短窗 w≤10 tail 博弈"
    )
    lines.append("")
    for i, lab in enumerate(short_w10, 1):
        lines.append(f"{i}. {lab}: `{fmt_nums(today_l_map[lab])}`")
    lines.append("")

    lines.append(f"### 方案 B (¥{len(top7)*2}, P(≥8) ≈ {wf[7]['p_ge8']:.0%}): Top-7")
    lines.append("")
    for i, lab in enumerate(top7, 1):
        lines.append(f"{i}. {lab}: `{fmt_nums(today_l_map[lab])}`")
    lines.append("")

    lines.append(f"### 方案 A (¥{len(top3)*2}, P(≥8) ≈ {wf[3]['p_ge8']:.0%}): Top-3 保守")
    lines.append("")
    for i, lab in enumerate(top3, 1):
        lines.append(f"{i}. {lab}: `{fmt_nums(today_l_map[lab])}`")
    lines.append("")

    # xLSTM section
    if today_x:
        lines.append("## 🔀 xLSTM 诊断 (样本 n 小, 仅 1-2 天)")
        lines.append("")
        lines.append("| config | n | 均值 | max | 号码 (20) |")
        lines.append("|---|---|---|---|---|")
        # pick xlstm top 3 by mean
        xlr = sorted([(X[l]["mean"], l) for l in X if l in today_x_map], reverse=True)
        for _, lab in xlr[:5]:
            s = X[lab]
            lines.append(f"| {lab} | {s['n']} | {s['mean']:.2f} | {s['max']} | {fmt_nums(today_x_map[lab])} |")
        lines.append("")
        lines.append("*xLSTM 历史 <5 天, 暂不纳入主选. 若未来 30+ 天累积, 将启用互补加权.*")
        lines.append("")

    lines.append("## ⚠️ 风险提示")
    lines.append("")
    lines.append("- 样本 21 个 walk-forward 日, P(≥8)=62% 的 95%CI 约 [40%, 82%], 宽.")
    lines.append("- KL8 返奖率约 71%, 即便 ≥8 命中也不保证 EV>0.")
    lines.append("- 本策略优化 **tail variance** (jackpot 频率), 不是 EV.")

    return "\n".join(lines)


def build_tracker_md(
    today: str, L: dict, X: dict,
    day_summary: dict, joint_days: list
) -> str:
    lines = [f"# LSTM + xLSTM 家族跟踪 — {today}", ""]

    days_l = [e for e in day_summary.values() if e.get("lstm")]
    days_x = [e for e in day_summary.values() if e.get("has_xlstm")]

    def p(predicate, pool):
        return sum(1 for e in pool if predicate(e)) / len(pool) if pool else 0.0

    lines.append("## 全局 ≥k/天 概率 (任意 config)")
    lines.append("")
    lines.append("| 模型 | 样本天 | P(≥8) | P(≥9) | P(≥10) |")
    lines.append("|---|---|---|---|---|")
    lines.append(
        f"| LSTM ({len(L)} configs) | {len(days_l)} | "
        f"{p(lambda e: e['lstm_ge8_count'] > 0, days_l):.1%} | "
        f"{p(lambda e: e['lstm_ge9_count'] > 0, days_l):.1%} | "
        f"{p(lambda e: e['lstm_ge10_count'] > 0, days_l):.1%} |"
    )
    if days_x:
        lines.append(
            f"| xLSTM ({len(X)} configs) | {len(days_x)} | "
            f"{p(lambda e: (e['xlstm_ge8_count'] or 0) > 0, days_x):.1%} | — | — |"
        )
    lines.append("")

    lines.append("## LSTM 配置排行 (按历史 ≥8 率)")
    lines.append("")
    lines.append("| config | n | mean | max | ≥8 次 | ≥8 率 | ≥9 次 | ≥10 次 | 最近 5 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    ranked = sorted(L.items(), key=lambda kv: (-kv[1]["ge8_rate"], -kv[1]["mean"]))
    for lab, s in ranked[:20]:
        if s["n"] < 5:
            continue
        lines.append(
            f"| **{lab}** | {s['n']} | {s['mean']:.2f} | {s['max']} | "
            f"{s['ge8']} | {s['ge8_rate']:.1%} | {s['ge9']} | {s['ge10']} | {s['last5']} |"
        )
    lines.append("")

    if X:
        lines.append("## xLSTM 配置排行")
        lines.append("")
        lines.append("| config | n | mean | max | ≥8 次 | ≥8 率 |")
        lines.append("|---|---|---|---|---|---|")
        ranked_x = sorted(X.items(), key=lambda kv: (-kv[1]["mean"], -kv[1]["ge8_rate"]))
        for lab, s in ranked_x:
            lines.append(
                f"| {lab} | {s['n']} | {s['mean']:.2f} | {s['max']} | {s['ge8']} | {s['ge8_rate']:.1%} |"
            )
        lines.append("")

    if joint_days:
        lines.append("## 每日 LSTM vs xLSTM ≥8 对比 (xLSTM 可用日)")
        lines.append("")
        lines.append("| 日期 | LSTM max | xLSTM max | LSTM≥8 | xLSTM≥8 | union |")
        lines.append("|---|---|---|---|---|---|")
        for j in joint_days:
            lines.append(
                f"| {j['date']} | {j['lstm_max']} | {j['xlstm_max']} | "
                f"{'✓' if j['lstm_ge8'] else '·'} | "
                f"{'✓' if j['xlstm_ge8'] else '·'} | "
                f"{'✓' if j['union_ge8'] else '·'} |"
            )
        lines.append("")

    return "\n".join(lines)


# ---------- main ----------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=_date.today().isoformat())
    args = ap.parse_args()
    target = args.date

    actuals = load_actuals()
    lstm_day, xlstm_day = collect_history(actuals)

    L = config_stats(lstm_day)
    X = config_stats(xlstm_day) if xlstm_day else {}

    # Day-level summary for JSON
    day_summary: dict[str, dict] = {}
    for d in sorted(set(list(lstm_day.keys()) + list(xlstm_day.keys()))):
        lrec = lstm_day.get(d, [])
        xrec = xlstm_day.get(d, [])
        def cnt(recs, k):
            return sum(1 for _, _, h in recs if h >= k)
        day_summary[d] = {
            "date": d,
            "lstm": [{"config": lab, "hits": h} for lab, _, h in lrec],
            "xlstm": [{"config": lab, "hits": h} for lab, _, h in xrec],
            "lstm_max": max((h for _, _, h in lrec), default=0) if lrec else 0,
            "xlstm_max": max((h for _, _, h in xrec), default=0) if xrec else None,
            "lstm_ge8_count": cnt(lrec, 8),
            "lstm_ge9_count": cnt(lrec, 9),
            "lstm_ge10_count": cnt(lrec, 10),
            "xlstm_ge8_count": cnt(xrec, 8) if xrec else None,
            "xlstm_ge9_count": cnt(xrec, 9) if xrec else None,
            "has_xlstm": bool(xrec),
        }

    joint_days = []
    for d, e in day_summary.items():
        if not e["has_xlstm"]:
            continue
        joint_days.append({
            "date": d,
            "lstm_max": e["lstm_max"],
            "xlstm_max": e["xlstm_max"],
            "lstm_ge8": e["lstm_ge8_count"] > 0,
            "xlstm_ge8": (e["xlstm_ge8_count"] or 0) > 0,
            "union_ge8": e["lstm_ge8_count"] > 0 or (e["xlstm_ge8_count"] or 0) > 0,
        })

    # Walk-forward for k=3,5,7,10
    wf = {k: walk_forward_union_topk(lstm_day, k) for k in (3, 5, 7, 10)}
    # Walk-forward for short-window tail strategies
    wf_sw = {w: walk_forward_short_window(lstm_day, w) for w in (5, 10, 15)}

    tracker_json = {
        "generated_at": target,
        "lstm_history_days": len(lstm_day),
        "xlstm_history_days": len(xlstm_day),
        "lstm_configs": L,
        "xlstm_configs": X,
        "walk_forward_union": wf,
        "walk_forward_short_window": wf_sw,
        "day_summary": day_summary,
        "joint_days": joint_days,
    }
    (FORE / "_lstm_family_tracker.json").write_text(
        json.dumps(tracker_json, indent=2, ensure_ascii=False, default=str)
    )
    print(f"Wrote {FORE / '_lstm_family_tracker.json'}")

    # Today's predictions
    today_l = read_preds(FORE / target / "lstm_predictions.csv")
    today_x = read_preds(FORE / target / "xlstm_predictions.csv")

    (FORE / target).mkdir(parents=True, exist_ok=True)
    (FORE / target / "LSTM_XLSTM_TRACKER.md").write_text(
        build_tracker_md(target, L, X, day_summary, joint_days)
    )
    print(f"Wrote {FORE / target / 'LSTM_XLSTM_TRACKER.md'}")

    if today_l:
        (FORE / target / "HIGH_HIT_CANDIDATES.md").write_text(
            build_candidate_md(target, L, X, today_l, today_x, wf, wf_sw)
        )
        print(f"Wrote {FORE / target / 'HIGH_HIT_CANDIDATES.md'}")
    else:
        print(f"(no lstm_predictions.csv found for {target}; skipping candidate md)")

    # Summary to stdout
    print("\n===== Walk-forward (LSTM union by ge8_rate) =====")
    for k in (3, 5, 7, 10):
        s = wf[k]
        print(f"  Top-{k:2d}: P(≥8)={s['p_ge8']:.1%}, P(≥9)={s['p_ge9']:.1%}, P(≥10)={s['p_ge10']:.1%}, mean_max={s['mean_max']:.2f}")
    print("\n===== Walk-forward (short-window tail) =====")
    for w in (5, 10, 15):
        s = wf_sw[w]
        print(f"  w≤{w:2d}: P(≥8)={s['p_ge8']:.1%}, P(≥9)={s['p_ge9']:.1%}, P(≥10)={s['p_ge10']:.1%}, P(≥11)={s.get('p_ge11', 0):.1%}")


if __name__ == "__main__":
    main()
