"""
LSTM + xLSTM ≥8 命中家族跟踪器 + 今日高命中候选生成器.

Usage:
  python Tools/lstm_family_tracker.py                     # uses today from system date
  python Tools/lstm_family_tracker.py --date 2026-04-23   # explicit date

Outputs:
  Forecasted/kl8/_lstm_family_tracker.json        (cumulative stats)
  Forecasted/kl8/{DATE}/LSTM_XLSTM_TRACKER.md     (tracker view)
  Forecasted/kl8/{DATE}/HIGH_HIT_CANDIDATES.md    (today's ≥8 picks with walk-forward validation)

Walk-forward tables are recomputed from available history. Top-k results measure
multiple pools' daily maximum, not a single-pool probability or expected return.
Fixed 20-number random pool: P(>=8)=7.088585%, P(>=9)=2.102405%, P(>=10)=0.474265%.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import date as _date
from math import comb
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
        d.name
        for d in FORE.iterdir()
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
def config_stats(
    history: dict[str, list[tuple[str, set[int], int]]],
) -> dict[str, dict]:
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


def pick_short_window(
    today_preds: list[tuple[str, set[int]]], max_w: int = 15
) -> list[str]:
    """Return all configs with window <= max_w (tail-capture strategy for ≥10/11)."""
    out = []
    for lab, _ in today_preds:
        w = _parse_window(lab)
        if w is not None and w <= max_w:
            out.append(lab)
    return sorted(out)


def pick_alumni_ge10(
    L: dict, today_preds: list[tuple[str, set[int]]], min_count: int = 1
) -> list[str]:
    """Any config that has hit ≥10 at least `min_count` times historically."""
    return sorted(
        lab for lab, _ in today_preds if L.get(lab, {}).get("ge10", 0) >= min_count
    )


def pick_single_group_sweet_spot(today_preds: list[tuple[str, set[int]]]) -> list[int]:
    """Return single 20-number group from h=256 OR w=50 family vote (E56b sweet spot).

    Historical E56b candidate; its current forward performance needs independent validation.
    """
    from collections import Counter

    selected = []
    for lab, _ in today_preds:
        hsz, wsz = None, None
        try:
            h, w = lab.split("_")
            hsz = int(h[1:])
            wsz = int(w[1:])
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

    The historical E56b result is not a current forward-performance estimate.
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
    L: dict,
    X: dict,
    today_l: list[tuple[str, set[int]]],
    today_x: list[tuple[str, set[int]]],
    wf: dict[int, dict],
    wf_sw: dict[int, dict] | None = None,
) -> str:
    wf_sw = wf_sw or {}
    today_l_map = dict(today_l)
    today_x_map = dict(today_x)
    top3 = pick_today(L, today_l, 3)
    top7 = pick_today(L, today_l, 7)
    top10 = pick_today(L, today_l, 10)
    short_w10 = pick_short_window(today_l, 10)
    single_e_sweet = pick_single_group_sweet_spot(today_l)
    single_e_fleet = pick_single_group_fleet_vote(today_l)

    lines = [f"# 今日高命中 (≥8 / ≥10) 候选 — {today}", ""]
    lines.append(
        "> 基于 LSTM+xLSTM 家族 walk-forward 回测. 双目标: (A) P(≥8) 最大化 (B) 抓 ≥10 tail."
    )
    lines.append("")

    random_tail = {
        k: sum(comb(20, h) * comb(60, 20 - h) for h in range(k, 21)) / comb(80, 20)
        for k in (8, 9, 10)
    }
    lines.append("## 📊 Walk-forward 回测（多组每日最大值）")
    lines.append(
        "固定单个 20 号池的精确随机基线："
        f"≥8={random_tail[8]:.3%}、≥9={random_tail[9]:.3%}、≥10={random_tail[10]:.3%}。"
        "多组最大值须与相同组数、池间重叠的随机组合比较，不能除以单池概率宣称倍数提升。"
    )
    lines.append("")
    lines.append(
        "| 策略 | 最大组数 | P(≥7) | P(≥8) | P(≥9) | **P(≥10)** | **P(≥11)** | 平均 max |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for k in (3, 5, 7, 10):
        s = wf.get(k, {})
        if not s.get("n"):
            continue
        lines.append(
            f"| Top-{k} 多组最大值 (ge8_rate) | {k} | {s['p_ge7']:.1%} | **{s['p_ge8']:.1%}** | "
            f"{s['p_ge9']:.1%} | {s['p_ge10']:.1%} | {s.get('p_ge11', 0):.1%} | {s['mean_max']:.2f} |"
        )
    for mw, label in [(10, "短窗 w≤10"), (15, "短窗 w≤15")]:
        s = wf_sw.get(mw, {})
        if not s.get("n"):
            continue
        pk = len([lab for lab, _ in today_l if (_parse_window(lab) or 999) <= mw])
        lines.append(
            f"| **{label} (tail-focus)** | {pk} | {s['p_ge7']:.1%} | {s['p_ge8']:.1%} | "
            f"{s['p_ge9']:.1%} | **{s['p_ge10']:.1%}** | **{s.get('p_ge11', 0):.1%}** | {s['mean_max']:.2f} |"
        )
    lines.append("")
    lines.append("**本次评估**:")
    for k in (3, 5, 7, 10):
        stat = wf.get(k, {})
        if stat.get("n"):
            lines.append(
                f"- Top-{k}：{stat['n']} 个评估期，多组最大命中 ≥8 的频率 "
                f"{stat['p_ge8']:.1%}；≥10 的频率 {stat['p_ge10']:.1%}。"
            )
    lines.append(
        "- 各组号码可能重复或高度重叠；更多组数带来更多尝试，不能视为单池预测能力提升。"
    )
    lines.append(
        "- 历史频率是样本统计；是否持续有效，需固定策略后在未参与选型的后续期独立检验。"
    )
    lines.append("")

    # === ≥10 tail analysis ===
    lines.append("## 🎯 ≥10 Tail Focus (多次命中 ≥10 的配置)")
    lines.append("")
    ge10_cfgs = sorted(
        [(lab, s) for lab, s in L.items() if s["ge10"] > 0],
        key=lambda kv: (-kv[1]["ge10"], -kv[1]["ge9"], -kv[1]["mean"]),
    )
    lines.append(
        f"历史 {sum(s['ge10'] for _, s in ge10_cfgs)} 次 ≥10 命中分布在 {len(ge10_cfgs)} 个 configs:"
    )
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
    lines.append("以上配置次数随历史数据更新；单次尾部命中不能证明后续仍有优势。")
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

    lines.append("## 🏆 今日 Top-10 LSTM 候选组（每组样本数见表）")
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
    lines.append("### 🎫 方案 E（单组号码池）: h=256+w=50 投票融合")
    lines.append(
        "这是 E56b 留下的候选构造；本页未重新计算其单池 walk-forward 结果，"
        "不沿用旧样本的 19% 作为今天的命中概率。20 号池是研究候选集合，不能直接等同一张 ¥2 彩票。"
    )
    lines.append("")
    lines.append(f"**号码 (20)**: `{fmt_nums(single_e_sweet)}`")
    lines.append("")
    lines.append("来源: h=256 或 w=50 的 LSTM 配置集投票。")
    lines.append("")
    lines.append(
        f"*备选（当前全部配置投票，独立效果待验证）*: `{fmt_nums(single_e_fleet)}`"
    )
    lines.append("")

    # Combined Plus plan: Top-10 ge8 union with short-w<=5 extra
    short_w5 = pick_short_window(today_l, 5)
    plus_set = list(
        dict.fromkeys(list(top10) + list(short_w5))
    )  # preserve order dedupe
    lines.append(f"### 方案 C+（{len(plus_set)} 组候选）: Top-10 ∪ 短窗 w≤5")
    lines.append("合并组合未在本页单独回测；组间相关，不能把各子方案历史频率相加。")
    for i, lab in enumerate(plus_set, 1):
        tag = " 🔥短窗" if lab in short_w5 and lab not in top10 else ""
        lines.append(f"{i}. {lab}{tag}: `{fmt_nums(today_l_map[lab])}`")
    lines.append("")

    lines.append(f"### 方案 C（{len(top10)} 组候选）: Top-10 by 历史 ≥8 率")
    lines.append("")
    for i, lab in enumerate(top10, 1):
        lines.append(f"{i}. {lab}: `{fmt_nums(today_l_map[lab])}`")
    lines.append("")

    lines.append(f"### 方案 D（{len(short_w10)} 组候选）: 短窗 w≤10")
    lines.append("")
    for i, lab in enumerate(short_w10, 1):
        lines.append(f"{i}. {lab}: `{fmt_nums(today_l_map[lab])}`")
    lines.append("")

    lines.append(f"### 方案 B（{len(top7)} 组候选）: Top-7")
    lines.append("")
    for i, lab in enumerate(top7, 1):
        lines.append(f"{i}. {lab}: `{fmt_nums(today_l_map[lab])}`")
    lines.append("")

    lines.append(f"### 方案 A（{len(top3)} 组候选）: Top-3")
    lines.append("")
    for i, lab in enumerate(top3, 1):
        lines.append(f"{i}. {lab}: `{fmt_nums(today_l_map[lab])}`")
    lines.append("")

    # xLSTM section
    if today_x:
        lines.append("## 🔀 xLSTM 诊断")
        lines.append("")
        lines.append("| config | n | 均值 | max | 号码 (20) |")
        lines.append("|---|---|---|---|---|")
        # pick xlstm top 3 by mean
        xlr = sorted(
            [(X[label]["mean"], label) for label in X if label in today_x_map],
            reverse=True,
        )
        for _, lab in xlr[:5]:
            s = X[lab]
            lines.append(
                f"| {lab} | {s['n']} | {s['mean']:.2f} | {s['max']} | {fmt_nums(today_x_map[lab])} |"
            )
        lines.append("")
        x_days = max((s["n"] for s in X.values()), default=0)
        lines.append(
            f"*xLSTM 配置历史最长 {x_days} 天; 本页方案只用 LSTM 配置, xLSTM 仅作诊断展示.*"
        )
        lines.append("")

    lines.append("## ⚠️ 风险提示")
    lines.append("")
    lines.append(
        "- 样本数以本次 walk-forward 表为准；策略经过历史筛选，仍需独立留出集或前瞻记录验证。"
    )
    lines.append("- KL8 返奖率约 57.5%, 即便 ≥8 命中也不保证 EV>0.")
    lines.append(
        "- 多组最大命中频率上升可能来自尝试次数增加，不代表单池命中率或收益提高。"
    )

    return "\n".join(lines)


def build_tracker_md(
    today: str, L: dict, X: dict, day_summary: dict, joint_days: list
) -> str:
    lines = [f"# LSTM + xLSTM 家族跟踪 — {today}", ""]

    days_l = [e for e in day_summary.values() if e.get("lstm")]
    days_x = [e for e in day_summary.values() if e.get("has_xlstm")]

    def p(predicate, pool):
        return sum(1 for e in pool if predicate(e)) / len(pool) if pool else 0.0

    random_tail = {
        k: sum(comb(20, h) * comb(60, 20 - h) for h in range(k, 21)) / comb(80, 20)
        for k in (8, 9, 10)
    }
    lines.append("## 任一配置 ≥k 的日频率 (多配置取最大, 非单池概率)")
    lines.append("")
    lines.append("| 模型 | 样本天 | ≥8 | ≥9 | ≥10 |")
    lines.append("|---|---|---|---|---|")
    lines.append(
        f"| LSTM (历史累计 {len(L)} 个配置标签) | {len(days_l)} | "
        f"{p(lambda e: e['lstm_ge8_count'] > 0, days_l):.1%} | "
        f"{p(lambda e: e['lstm_ge9_count'] > 0, days_l):.1%} | "
        f"{p(lambda e: e['lstm_ge10_count'] > 0, days_l):.1%} |"
    )
    if days_x:
        lines.append(
            f"| xLSTM (历史累计 {len(X)} 个配置标签) | {len(days_x)} | "
            f"{p(lambda e: (e['xlstm_ge8_count'] or 0) > 0, days_x):.1%} | — | — |"
        )
    lines.append("")
    lines.append(
        "> 上表是当日全部配置取最大值后的频率, 配置越多越高, 不是任何单个号码池的命中概率。"
        "单个 20 号池的精确随机基线: "
        f"≥8={random_tail[8]:.2%}、≥9={random_tail[9]:.2%}、≥10={random_tail[10]:.2%}。"
    )
    lines.append("")

    lines.append("## LSTM 配置排行 (按历史 ≥8 率)")
    lines.append("")
    lines.append(
        "| config | n | mean | max | ≥8 次 | ≥8 率 | ≥9 次 | ≥10 次 | 最近 5 |"
    )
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
        ranked_x = sorted(
            X.items(), key=lambda kv: (-kv[1]["mean"], -kv[1]["ge8_rate"])
        )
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

    # E152: only draws before the target (a re-run after the draw used to leak it).
    actuals = {d: a for d, a in load_actuals().items() if d < target}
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
        joint_days.append(
            {
                "date": d,
                "lstm_max": e["lstm_max"],
                "xlstm_max": e["xlstm_max"],
                "lstm_ge8": e["lstm_ge8_count"] > 0,
                "xlstm_ge8": (e["xlstm_ge8_count"] or 0) > 0,
                "union_ge8": e["lstm_ge8_count"] > 0 or (e["xlstm_ge8_count"] or 0) > 0,
            }
        )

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
        print(
            f"  Top-{k:2d}: P(≥8)={s['p_ge8']:.1%}, P(≥9)={s['p_ge9']:.1%}, P(≥10)={s['p_ge10']:.1%}, mean_max={s['mean_max']:.2f}"
        )
    print("\n===== Walk-forward (short-window tail) =====")
    for w in (5, 10, 15):
        s = wf_sw[w]
        print(
            f"  w≤{w:2d}: P(≥8)={s['p_ge8']:.1%}, P(≥9)={s['p_ge9']:.1%}, P(≥10)={s['p_ge10']:.1%}, P(≥11)={s.get('p_ge11', 0):.1%}"
        )


if __name__ == "__main__":
    main()
