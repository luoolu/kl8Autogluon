#!/usr/bin/env python3
"""每日方法命中率统计追踪器

对所有预测方法计算历史命中数/命中率/趋势，生成每日提醒报告。

用法:
    python Tools/method_hit_tracker.py [--date 2026-05-27]

输出:
    Forecasted/kl8/{date}/METHOD_STATS.md      — 人类可读报告
    Forecasted/kl8/{date}/method_stats.json    — 结构化数据
"""

import pandas as pd
import json
import os
import argparse
import numpy as np
from collections import defaultdict
from datetime import date
from pathlib import Path

from fallback_aliases import is_fallback_copy
from method_prune import STALE_AFTER_DAYS, is_dead, is_retired
from method_high_hit_profile import (
    build_high_hit_tracking,
    build_windowed_high_hit_tracking,
    render_high_hit_md,
    render_windowed_high_hit_md,
    trailing_draw_history,
    weekly_reminder_alert,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = PROJECT_ROOT / "Data" / "kl8_data.csv"
FORECAST_DIR = PROJECT_ROOT / "Forecasted" / "kl8"

BASELINE = 0.25
MIN_RELIABLE_DAYS = 8  # historical screening threshold; not proof of a forward edge
RECENT_WINDOW = 14  # trailing draws for the "recent form" lens (user 2026-06-05).
# Descriptive only: E107/E110 tested K∈{3,5,7,10,14,20} and none predicts the
# next draw (KL8 ~ i.i.d. Bernoulli 0.25).  A 14-day window just gives a steadier,
# timelier read of recent form than the old 3-day tail; it is NOT an edge.
_BOOT_SEED = 20260529  # deterministic bootstrap (E58 reproducibility)
FAM_CATS = {
    "LSTM",
    "xLSTM",
    "DensityOpt",
}  # candidate families used by the historical screening rule


def bootstrap_ci(rates, n_boot: int = 1000, seed: int = _BOOT_SEED):
    """Return (lo, hi) 95% bootstrap CI on the mean of per-day hit-rates."""
    arr = np.asarray(rates, dtype=float)
    n = len(arr)
    if n == 0:
        return 0.0, 0.0
    if n == 1:
        return float(arr[0]), float(arr[0])
    rng = np.random.default_rng(seed)
    means = arr[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def apply_fdr_gate(stats: dict, q_max: float = 0.05) -> dict:
    """Return stats with a BH q per unique pool history; failing reliable+ -> tentative+.

    E152: 20 of 491 methods had an unadjusted CI_lo > 0.25, while replaying the
    real pools against random draws gave 3-30 (mean 9.7), so the label alone
    was a selection effect. Methods with an identical hit history are one test.
    """
    from scipy.stats import t as student_t

    groups: dict[tuple, list[str]] = defaultdict(list)
    for method, s in stats.items():
        groups[(s.get("_history_key"), s["n_days"])].append(method)
    tests = []
    for members in groups.values():
        s = stats[members[0]]
        p = (
            float(student_t.sf(s["t"], s["n_days"] - 1))
            if s["n_days"] >= 2
            else 1.0
        )
        tests.append((p, members))
    tests.sort(key=lambda x: x[0])
    m = len(tests)
    out = {k: {kk: vv for kk, vv in v.items() if kk != "_history_key"} for k, v in stats.items()}
    q_running = 1.0
    for rank in range(m, 0, -1):
        p, members = tests[rank - 1]
        q_running = min(q_running, p * m / rank)
        for method in members:
            out[method]["fdr_q"] = round(q_running, 4)
            if out[method]["reliability"] == "reliable+" and q_running >= q_max:
                out[method]["reliability"] = "tentative+"
    return out


def classify_reliability(rates, sizes, method: str):
    """Score a method against the random baseline using its full history.

    Returns dict with ci_lo/ci_hi (bootstrap), t (paired excess-over-random
    t-stat), label in {reliable+, tentative+, neutral, dead}, dead, dead_reason.
    Labels are descriptive and intervals are unadjusted for method selection.
    """
    rates = np.asarray(rates, dtype=float)
    sizes = np.asarray(sizes, dtype=float)
    n = len(rates)
    ci_lo, ci_hi = bootstrap_ci(rates)
    # paired t on excess hits over random expectation (0.25 * size)
    if n >= 2:
        excess = rates * sizes - BASELINE * sizes
        sd = excess.std(ddof=1)
        t = float(excess.mean() / (sd / np.sqrt(n))) if sd > 0 else 0.0
    else:
        t = 0.0
    dead, reason = is_dead(method, n_days=n, ci_hi=ci_hi)
    mean_rate = float(rates.mean()) if n else 0.0
    if dead:
        label = "dead"
    elif n >= MIN_RELIABLE_DAYS and ci_lo > BASELINE:
        label = "reliable+"
    elif mean_rate > 0.27 and n >= 3:
        label = "tentative+"
    else:
        label = "neutral"
    return {
        "ci_lo": round(ci_lo, 4),
        "ci_hi": round(ci_hi, 4),
        "t": round(t, 2),
        "reliability": label,
        "dead": dead,
        "dead_reason": reason,
    }


def pick_diverse_tickets(
    ordered_methods,
    pool_of,
    category_of,
    k: int = 3,
    max_jaccard: float = 0.9,
    distinct_cats_first: int = 2,
):
    """Greedily pick up to ``k`` de-correlated tickets for a multi-ticket play.

    ``ordered_methods`` is pre-ranked (best first). ``pool_of(m)`` -> set of
    numbers, ``category_of(m)`` -> category. Skips a method whose pool is a
    near-duplicate (Jaccard > ``max_jaccard``) of an already-chosen pool, and
    forces the first ``distinct_cats_first`` picks to be different categories.
    Multi-ticket max-of-3 only beats a single pool when the tickets are
    de-correlated (E100d: 5.56 -> 6.9 / 20). Returns list of method names.
    """
    chosen, pools, cats = [], [], set()
    for m in ordered_methods:
        pool = pool_of(m)
        if not pool:
            continue
        if any(len(pool & cp) / max(1, len(pool | cp)) > max_jaccard for cp in pools):
            continue
        if len(chosen) < distinct_cats_first and category_of(m) in cats:
            continue
        chosen.append(m)
        pools.append(pool)
        cats.add(category_of(m))
        if len(chosen) >= k:
            break
    return chosen


_SOTA_MARK_START = "<!-- E100_RELIABILITY_START -->"
_SOTA_MARK_END = "<!-- E100_RELIABILITY_END -->"


def inject_daily_sota(out_dir, today_rec, multi_ticket, goal_pools):
    """Prepend an E100 reliability headline (top reliable pick + multi-ticket +
    big-pool) into DAILY_SOTA.md. Idempotent: any prior block between the
    markers is replaced, so re-runs don't accumulate."""
    sota_path = out_dir / "DAILY_SOTA.md"
    if not sota_path.exists():
        return
    block = [_SOTA_MARK_START, "## 🛡️ E100 历史筛选 (bootstrap CI 加权，待前瞻验证)", ""]
    if today_rec:
        r = today_rec[0]
        nums = ", ".join(str(n) for n in r["numbers"])
        block.append(
            f"**单注最稳 (size-{len(r['numbers'])})**: `{r['method']}` "
            f"— 命中率 {r['hit_rate']:.1%}, 95%CI[{r['ci_lo']:.1%},{r['ci_hi']:.1%}], "
            f"历史{r['n_days']}天"
        )
        block.append(f"- `{nums}`")
        block.append("")
    if multi_ticket.get("tickets"):
        block.append("**多注 max-of-3 (冲命中数, best-of-3≈6.42/20, 随机组合数学)**:")
        for i, t in enumerate(multi_ticket["tickets"]):
            block.append(
                f"- P{i + 1} `{t['method'][:34]}`: {', '.join(str(n) for n in t['numbers'])}"
            )
        u = multi_ticket["union"]
        block.append(
            f"- **3注并集 ({len(u)}号, 回测均值≈10命中)**: `{', '.join(str(n) for n in u)}`"
        )
        block.append("")
    if goal_pools.get("goal1_big"):
        g = goal_pools["goal1_big"]
        block.append(
            f"**大池冲命中数 (size-30, 随机期望 7.5)**: "
            f"`{', '.join(str(n) for n in g['pool_30'])}`"
        )
        block.append("")
    block.append(
        "> ⚠️ size-20 稳定 10+ 不可达 (随机期望 5.0/20); 冲命中数用多注/大池. 详见 METHOD_STATS.md."
    )
    block.append(_SOTA_MARK_END)
    block.append("")

    txt = sota_path.read_text(encoding="utf-8")
    # 移除旧块
    if _SOTA_MARK_START in txt and _SOTA_MARK_END in txt:
        pre = txt.split(_SOTA_MARK_START)[0]
        post = txt.split(_SOTA_MARK_END, 1)[1].lstrip("\n")
        txt = pre + post
    sota_path.write_text("\n".join(block) + "\n" + txt, encoding="utf-8")


def load_draws():
    """加载所有开奖数据"""
    kl8 = pd.read_csv(DATA_CSV).sort_values("issue").drop_duplicates("issue")
    num_cols = [f"num_{i}" for i in range(1, 21)]
    draws = {}
    for _, row in kl8.iterrows():
        d = row["date"]
        draws[d] = set(int(row[c]) for c in num_cols)
    return draws


def get_available_days():
    """获取有ALL_METHODS_PREDICTIONS.json的天"""
    days = []
    for d in sorted(os.listdir(FORECAST_DIR)):
        if (
            d[:2] == "20"
            and "-" in d
            and (FORECAST_DIR / d / "ALL_METHODS_PREDICTIONS.json").exists()
        ):
            days.append(d)
    return days


def overdue_hot_rankings(target_date: str, lookback: int = 30):
    """Return (overdue_desc, hot_desc): numbers 1-80 ranked by draws-since-last-seen
    and by frequency in the last ``lookback`` draws — computed only from draws
    strictly before ``target_date`` (issue-axis, E95). Overdue is the strongest
    small-pool signal in the E100 backtest."""
    if not DATA_CSV.exists():
        return [], []
    df = pd.read_csv(DATA_CSV).sort_values("issue").drop_duplicates("issue")
    df = df[df["date"] < target_date]
    if df.empty:
        return list(range(1, 81)), list(range(1, 81))
    cols = [f"num_{i}" for i in range(1, 21)]
    last_seen = {}
    freq = defaultdict(int)
    recent = df.tail(lookback)
    for idx, (_, r) in enumerate(df.iterrows()):
        for c in cols:
            last_seen[int(r[c])] = idx
    for _, r in recent.iterrows():
        for c in cols:
            freq[int(r[c])] += 1
    n = len(df)
    overdue = sorted(range(1, 81), key=lambda k: (-(n - last_seen.get(k, -1)), k))
    hot = sorted(range(1, 81), key=lambda k: (-freq.get(k, 0), k))
    return overdue, hot


def recent_form(
    hits_list: list[int],
    avg_size: float,
    hit_rate: float,
    window: int = RECENT_WINDOW,
) -> tuple[list[int], float, float]:
    """Trailing-``window`` recent form for one method (descriptive, not predictive).

    Returns ``(recent_hits, recent_rate, trend)`` where ``recent_hits`` is the last
    ``window`` raw daily hits (all of them if history is shorter), ``recent_rate`` is
    their mean hit-rate (mean hits / ``avg_size``), and ``trend`` is
    ``recent_rate - hit_rate`` (positive = recently above its own all-time rate).
    Safe on empty history / zero size.  Pure + deterministic."""
    recent = hits_list[-window:] if hits_list else []
    recent_rate = (
        (sum(recent) / len(recent)) / avg_size if recent and avg_size > 0 else 0.0
    )
    return recent, recent_rate, recent_rate - hit_rate


def valid_prediction_pool(pred: object) -> set[int] | None:
    """A malformed or empty pool is missing evidence, never a zero-hit draw."""
    if (
        not isinstance(pred, dict)
        or not isinstance(pred.get("method"), str)
        or not pred["method"].strip()
    ):
        return None
    numbers = pred.get("numbers")
    size = pred.get("size")
    if not isinstance(numbers, list) or not numbers or type(size) is not int:
        return None
    if any(type(n) is not int or not 1 <= n <= 80 for n in numbers):
        return None
    pool = set(numbers)
    if len(pool) != len(numbers) or len(pool) != size:
        return None
    return pool


def compute_stats(target_date: str):
    draws = load_draws()
    draw_dates = [d for d in draws if d < target_date]
    days = [d for d in get_available_days() if d < target_date]

    if not days:
        print(f"No historical days with predictions before {target_date}")
        return

    # 收集每个方法每天的命中数
    method_history = defaultdict(list)  # method -> [(date, hits, pool_size)]
    last_seen_idx = {}  # method -> index into processed_days (most recent appearance)
    processed_days = []  # production-day timeline actually scored (E95: not calendar)

    for day in days:
        if day not in draws:
            continue
        actual = draws[day]
        json_path = FORECAST_DIR / day / "ALL_METHODS_PREDICTIONS.json"
        with open(json_path) as f:
            data = json.load(f)

        idx = len(processed_days)
        processed_days.append(day)
        for pred in data["predictions"]:
            nums = valid_prediction_pool(pred)
            if nums is None:
                continue
            method = pred["method"]
            if is_fallback_copy(method, day):
                continue  # E152: SeasonalNaive output under another model's name
            hits = len(nums & actual)
            method_history[method].append((day, hits, len(nums)))
            last_seen_idx[method] = idx

    # 移除"过时"方法 — 流水线已不再产出 (旧 LSTM_h512/h1024 网格、带空格的畸形名等);
    # 其历史已冻结, 命中率不可再兑现, 故从追踪宇宙整体剔除 (排名/推荐/高命中区块均不含).
    latest_idx = len(processed_days) - 1
    retired = []
    for method in list(method_history):
        days_since = latest_idx - last_seen_idx[method]
        if is_retired(days_since):
            hist = method_history.pop(method)
            retired.append(
                {
                    "method": method,
                    "last_day": processed_days[last_seen_idx[method]],
                    "days_since": days_since,
                    "n_days": len(hist),
                }
            )
    retired.sort(key=lambda r: (-r["days_since"], r["method"]))

    # 计算统计指标
    stats = {}
    for method, history in method_history.items():
        n_days = len(history)
        if n_days == 0:
            continue
        hits_list = [h for _, h, _ in history]
        sizes = [s for _, _, s in history]
        avg_size = sum(sizes) / n_days
        avg_hits = sum(hits_list) / n_days
        hit_rate = avg_hits / avg_size if avg_size > 0 else 0
        max_hits = max(hits_list)
        min_hits = min(hits_list)

        # 趋势: 最近 RECENT_WINDOW 天 (默认14) vs 全部 (描述性, 非预测)
        recent_history = trailing_draw_history(history, RECENT_WINDOW, draw_dates)
        recent = [h for _, h, _ in recent_history]
        recent_rate = (
            sum(h / s for _, h, s in recent_history) / len(recent_history)
            if recent_history
            else None
        )
        trend = recent_rate - hit_rate if recent_rate is not None else None

        # 高命中天数 (≥35%)
        high_days = sum(1 for _, h, s in history if s > 0 and h / s >= 0.35)

        # 类别
        cat = method.split("_")[0]
        if method.startswith("DensityOpt_"):
            cat = "DensityOpt"

        rel = classify_reliability(
            [h / s if s > 0 else 0.0 for _, h, s in history],
            [s for _, _, s in history],
            method,
        )
        stats[method] = {
            "category": cat,
            "n_days": n_days,
            "avg_size": round(avg_size, 1),
            "avg_hits": round(avg_hits, 2),
            "hit_rate": round(hit_rate, 4),
            "max_hits": max_hits,
            "min_hits": min_hits,
            "high_days": high_days,
            "high_rate": round(high_days / n_days, 3),
            "trend": round(trend, 4) if trend is not None else None,
            "recent_hits": recent,
            "recent_rate": round(recent_rate, 4) if recent_rate is not None else None,
            "recent_window": RECENT_WINDOW,
            "recent_expected_n": min(RECENT_WINDOW, len(draw_dates)),
            "last_hits": hits_list[-1] if hits_list else 0,
            "_history_key": tuple(hits_list),
            **rel,
        }

    stats = apply_fdr_gate(stats)

    # 排序 — dead 方法剔除出主排名, 单独列出 (可靠性低于随机基线);
    # n<3 天的方法证据不足, 不进入排名 (但仍可能在 pruned 里若机制退化).
    ranked_all = sorted(stats.items(), key=lambda x: -x[1]["hit_rate"])
    ranked = [(m, s) for m, s in ranked_all if not s["dead"] and s["n_days"] >= 3]
    pruned = [(m, s) for m, s in ranked_all if s["dead"]]

    # 分类统计
    cat_stats = defaultdict(list)
    for method, s in ranked:
        cat_stats[s["category"]].append((method, s))

    # 生成报告
    out_dir = FORECAST_DIR / target_date
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- JSON ---
    json_out = {
        "date": target_date,
        "eval_days": len(days),
        "total_methods": len(stats),
        "active_methods": len(ranked),
        "pruned_count": len(pruned),
        "retired_count": len(retired),
        "retired_methods": retired,
        "top_methods": [{"method": m, **s} for m, s in ranked[:50]],
        "reliable_methods": [
            {"method": m, **s} for m, s in ranked if s["reliability"] == "reliable+"
        ],
        "pruned_methods": [
            {
                "method": m,
                "reliability": s["reliability"],
                "n_days": s["n_days"],
                "hit_rate": s["hit_rate"],
                "ci_hi": s["ci_hi"],
                "reason": s["dead_reason"],
            }
            for m, s in pruned
        ],
        "alerts": [],
    }

    # 生成提醒
    alerts = []

    # 高命中率方法 (>30%)
    elite = [(m, s) for m, s in ranked if s["hit_rate"] > 0.30 and s["n_days"] >= 3]
    if elite:
        alerts.append(
            {
                "type": "HIGH_HIT",
                "message": f"🏆 {len(elite)}个方法命中率>30%",
                "methods": [m for m, _ in elite[:10]],
            }
        )

    # 上升趋势 (trend > +5pp)
    rising = [
        (m, s)
        for m, s in ranked
        if s["trend"] is not None and s["trend"] > 0.05 and s["n_days"] >= 3
    ]
    if rising:
        alerts.append(
            {
                "type": "RISING",
                "message": f"📈 {len(rising)}个方法近期上升趋势",
                "methods": [m for m, _ in rising[:10]],
            }
        )

    # 下降趋势 (trend < -5pp)
    falling = [
        (m, s)
        for m, s in ranked
        if s["trend"] is not None and s["trend"] < -0.05 and s["n_days"] >= 3
    ]
    if falling:
        alerts.append(
            {
                "type": "FALLING",
                "message": f"📉 {len(falling)}个方法近期下降",
                "methods": [m for m, _ in falling[:10]],
            }
        )

    # 稳定高命中 (high_rate >= 50%)
    stable_high = [
        (m, s) for m, s in ranked if s["high_rate"] >= 0.5 and s["n_days"] >= 3
    ]
    if stable_high:
        alerts.append(
            {
                "type": "STABLE_HIGH",
                "message": f"⭐ {len(stable_high)}个方法≥50%天命中率>35%",
                "methods": [m for m, _ in stable_high[:10]],
            }
        )

    # --- 反转效应: 昨天Top方法今天应回避 ---
    # 加载昨天的命中率来计算反转推荐
    prev_day_rates = {}
    if len(days) >= 1:
        last_day = days[-1]
        if last_day in draws:
            last_actual = draws[last_day]
            last_json = FORECAST_DIR / last_day / "ALL_METHODS_PREDICTIONS.json"
            if last_json.exists():
                import json as _json

                with open(last_json) as _f:
                    last_data = _json.load(_f)
                for p in last_data.get("predictions", []):
                    pool = valid_prediction_pool(p)
                    if pool is not None:
                        prev_day_rates[p["method"]] = len(pool & last_actual) / len(
                            pool
                        )

    reversal_avoid = []
    reversal_prefer = []
    if prev_day_rates:
        prev_ranked_methods = sorted(prev_day_rates.items(), key=lambda x: -x[1])
        # 昨天Top-20 → 今天回避
        reversal_avoid = [m for m, r in prev_ranked_methods[:20] if r >= 0.35]
        # 昨天Bottom-20中有历史高命中率的 → 今天优先
        prev_bottom = [m for m, r in prev_ranked_methods[-30:] if r <= 0.20]
        reversal_prefer = [
            m for m in prev_bottom if m in stats and stats[m]["hit_rate"] > 0.27
        ]

        if reversal_avoid:
            alerts.append(
                {
                    "type": "REVERSAL_AVOID",
                    "message": f"🔄 反转回避: 昨天Top {len(reversal_avoid)}个方法(≥35%)今天大概率回落",
                    "methods": reversal_avoid[:8],
                }
            )
        if reversal_prefer:
            alerts.append(
                {
                    "type": "REVERSAL_PREFER",
                    "message": f"🔄 反转优先: 昨天低命中但历史强的{len(reversal_prefer)}个方法今天可能反弹",
                    "methods": reversal_prefer[:8],
                }
            )

    # --- Sharpe稳定性排名 ---
    import numpy as np

    sharpe_ranked = []
    for method, hist in method_history.items():
        if len(hist) < 4:
            continue
        if method in stats and stats[method]["dead"]:
            continue  # dead 方法不进入任何推荐/排名
        rates = [h / s if s > 0 else 0 for _, h, s in hist]
        avg = np.mean(rates)
        std = np.std(rates)
        sharpe = avg - 0.5 * std
        sharpe_ranked.append((method, sharpe, avg, std))
    sharpe_ranked.sort(key=lambda x: -x[1])

    json_out["sharpe_top15"] = [
        {"method": m, "sharpe": round(sh, 4), "avg": round(a, 4), "std": round(s, 4)}
        for m, sh, a, s in sharpe_ranked[:15]
    ]
    json_out["reversal_avoid"] = reversal_avoid[:10]
    json_out["reversal_prefer"] = reversal_prefer[:10]

    # 组合建议: 找互补方法 (命中号码不重叠的高命中方法)
    json_out["alerts"] = alerts

    # --- 今日推荐Top-3: 可靠性优先 (CI下界 > 基线) + 反转过滤 ---
    # E100: 不再单看 9 天点估计 Sharpe; 先选 bootstrap CI 下界 > 0.25 的 reliable+ 方法,
    # 其次 tentative+, 排除 dead 与昨日反转回避.
    today_rec = []
    avoid_set = set(reversal_avoid)
    sharpe_map = {m: (sh, a, s) for m, sh, a, s in sharpe_ranked}
    # 加载今天的号码池
    today_json = out_dir / "ALL_METHODS_PREDICTIONS.json"
    today_pred_map = {}
    if today_json.exists():
        with open(today_json) as _f:
            _td = json.load(_f)
        today_pred_map = {
            p["method"]: p["numbers"]
            for p in _td.get("predictions", [])
            if valid_prediction_pool(p) is not None
        }

    _rel_rank = {"reliable+": 0, "tentative+": 1, "neutral": 2}

    def _rec_key(m):
        s = stats[m]
        return (
            _rel_rank.get(s["reliability"], 3),
            -s["ci_lo"],
            -s["hit_rate"],
        )

    candidates = [
        m
        for m in today_pred_map
        if m in stats
        and not stats[m]["dead"]
        and m not in avoid_set
        and stats[m]["reliability"] in ("reliable+", "tentative+")
    ]
    candidates.sort(key=_rec_key)

    # E100d: 强制多样性 — max-of-3 仅在 3 注去相关时才提升命中数 (mean 5.56→6.9).
    # 贪心选 reliability 最高且与已选池 jaccard<0.9 + 尽量跨类别的方法.
    def _pool(m):
        return {int(n) for n in today_pred_map.get(m, []) if 1 <= int(n) <= 80}

    chosen_pools = []
    chosen_cats = set()
    for m in candidates:
        s = stats[m]
        pool = _pool(m)
        if not pool:
            continue
        # 跳过与已选近重复的池
        if any(len(pool & cp) / max(1, len(pool | cp)) > 0.9 for cp in chosen_pools):
            continue
        # 前两注尽量不同类别 (LSTM/xLSTM/DensityOpt 去相关)
        if len(today_rec) < 2 and s["category"] in chosen_cats and len(candidates) > 3:
            continue
        sh, avg, std = sharpe_map.get(m, (0.0, s["hit_rate"], 0.0))
        today_rec.append(
            {
                "method": m,
                "reliability": s["reliability"],
                "n_days": s["n_days"],
                "hit_rate": s["hit_rate"],
                "ci_lo": s["ci_lo"],
                "ci_hi": s["ci_hi"],
                "t": s["t"],
                "sharpe": round(sh, 4),
                "avg": round(avg, 4),
                "std": round(std, 4),
                "numbers": sorted(pool),
            }
        )
        chosen_pools.append(pool)
        chosen_cats.add(s["category"])
        if len(today_rec) >= 3:
            break
    json_out["today_recommended_top3"] = today_rec

    # --- 多注 max-of-3 (E100d: 冲命中数的最优实战打法) ---
    # 单池上限 ~6.4/20; 3 注去相关后 best-of-3 ≈ 6.42/20 (P≥8≈19.8%, 随机组合数学), 并集(~36) ≈10/36.
    # 仅用 size-20 池 (回测验证的尺寸), 跨类别+池差异去相关.
    def _pool20(m):
        p = {int(n) for n in today_pred_map.get(m, []) if 1 <= int(n) <= 80}
        return p if len(p) == 20 else set()

    mt_candidates = [m for m in candidates if stats[m]["category"] in FAM_CATS]
    mt_methods = pick_diverse_tickets(
        mt_candidates, _pool20, lambda m: stats[m]["category"], k=3
    )
    multi_ticket = {}
    if len(mt_methods) >= 2:
        mt_pools = [_pool20(m) for m in mt_methods]
        union = sorted(set().union(*mt_pools))
        multi_ticket = {
            "tickets": [
                {"method": m, "numbers": sorted(_pool20(m))} for m in mt_methods
            ],
            "union": union,
            "union_size": len(union),
            "backtest": "随机 best-of-3≈6.42/20 (P≥8≈19.8%); 3注并集~36号≈9命中 (0.25×size)",
        }
    json_out["multi_ticket"] = multi_ticket

    # --- Top-2/Top-3 组合 ---
    combo_data = {}
    if len(today_rec) >= 2:
        s1 = set(today_rec[0].get("numbers", []))
        s2 = set(today_rec[1].get("numbers", []))
        s3 = set(today_rec[2].get("numbers", [])) if len(today_rec) >= 3 else set()
        # 找第一个与#1不同的方法作为互补
        complement = s3 if s1 == s2 and s3 else s2
        union = sorted(s1 | complement)
        intersection = sorted(s1 & complement)
        combo_data = {
            "union": union,
            "union_size": len(union),
            "intersection": intersection,
            "intersection_size": len(intersection),
            "methods_used": [
                today_rec[0]["method"],
                today_rec[2]["method"] if s1 == s2 and s3 else today_rec[1]["method"],
            ],
        }
        if s3 and s1 != s2:
            full_union = sorted(s1 | s2 | s3)
            full_inter = sorted(s1 & s2 & s3)
            combo_data["full_union"] = full_union
            combo_data["full_union_size"] = len(full_union)
            combo_data["full_intersection"] = full_inter
    json_out["combo"] = combo_data

    # --- 目标池 (E100): 两个用户目标的最优构造 ---
    # 共识排名 = 今日所有 reliable+/tentative+ 家族(LSTM/xLSTM/DensityOpt)方法的投票计数.
    # Goal 1 (大池冲命中数): 共识 top-30 / top-35. 随机期望 7.5/30, 8.75/35.
    #   注意: 命中 15/30 在回测里从未出现 (结构上限 ~10/30, ~12/35).
    # Goal 2 (小池全中 选k中k): 共识 top-k 高置信核 (k=7..10). 实测从未全中 —
    #   随机 选7中7≈1/41000, 选10中10≈1/8.9M, 任何方法都改变不了, 属彩票级长尾.
    voters = [
        m
        for m in today_pred_map
        if m in stats
        and not stats[m]["dead"]
        and stats[m]["reliability"] in ("reliable+", "tentative+")
        and stats[m]["category"] in FAM_CATS
    ]
    if not voters:  # 退化: 用任何 reliable+/tentative+
        voters = [m for m in candidates]
    vote_cnt = defaultdict(int)
    for m in voters:
        for n in today_pred_map.get(m, []):
            try:
                v = int(n)
            except (ValueError, TypeError):
                continue
            if 1 <= v <= 80:
                vote_cnt[v] += 1
    consensus_rank = [
        k for k, _ in sorted(vote_cnt.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    overdue_rank, hot_rank = overdue_hot_rankings(target_date)

    goal_pools = {"voters": voters[:12]}
    if consensus_rank:
        goal_pools["goal1_big"] = {
            "pool_30": sorted(consensus_rank[:30]),
            "pool_35": sorted(consensus_rank[:35]),
            "backtest": "随机期望 7.5/30, 8.75/35; 命中15/30 从未出现",
        }
        # Goal 2: 高置信核 — 共识 top-k (附 overdue top-k 备选, 回测小池均值更高)
        goal_pools["goal2_allhit"] = {
            f"consensus_top{k}": sorted(consensus_rank[:k]) for k in (7, 8, 9, 10)
        }
        goal_pools["goal2_allhit"]["overdue_alt"] = {
            f"overdue_top{k}": sorted(overdue_rank[:k]) for k in (7, 8, 9, 10)
        }
        goal_pools["goal2_allhit"]["note"] = (
            "选k中k 全中属彩票级长尾 (随机 选7中7≈1/41000, 选10中10≈1/8.9M); "
            "实测从未全中. 高置信核仅作'最可能全中'的押注, 非可达目标."
        )
    json_out["goal_pools"] = goal_pools

    # --- E108 高命中(45+/50+)追踪 + 次日表现 + 忽略名单 (用户 2026-06-02) ---
    # 标注多次高命中的方法及其"次日一般什么表现"(诚实回归检验), 以及长期低命中
    # 应忽略的方法。机制见 method_high_hit_profile (E106/E107: 高命中日不预测明天)。
    high_hit_block = build_high_hit_tracking(
        method_history, stats, draw_dates=draw_dates
    )
    json_out["high_hit_tracking"] = high_hit_block

    # --- 多次高命中窗口追踪 (用户 2026-06-06) ---
    # 每个方法在 近1周/10天/半月/1月 内出现 40+/45+/50+ 命中的次数 + 每日刷新的命中趋势.
    # 用户特别要求: 近7天内多次高命中的方法, 每日在"今日提醒"中提示其趋势状态.
    # 描述性近况, 非预测 (KL8 ≈ i.i.d. Bernoulli 0.25; 高命中日次日回落到 ~25%).
    windowed_block = build_windowed_high_hit_tracking(
        method_history, stats, draw_dates=draw_dates
    )
    json_out["windowed_high_hit_tracking"] = windowed_block
    wk_alert = weekly_reminder_alert(windowed_block)
    if wk_alert:
        alerts.insert(0, wk_alert)  # 同一 list 对象, json_out["alerts"] 同步更新

    with open(out_dir / "method_stats.json", "w") as f:
        json.dump(json_out, f, ensure_ascii=False, indent=2)

    # --- Markdown ---
    md = [
        f"# 方法命中率统计 — {target_date}\n",
        f"**评估天数**: {len(days)} | **有效方法**: {len(ranked)} | "
        f"**已剔除**: {len(pruned)} | **已退役(过时)**: {len(retired)} | **基线**: 25%\n",
        "> ⚠️ **可达性说明 (E100, {n}天回测)**: KL8 每号≈i.i.d. Bernoulli(0.25), "
        "size-20 池期望命中 5.0; 任何方法的长期均值都在 5.0 附近, 单日 max 属随机波动. "
        "**size-20 稳定命中 10-12 不可达** (结构上限). 目标1(大池冲命中数)见下方 size-30/35 共识池 "
        "(随机期望 7.5/8.75); 目标2(选k中k全中)属彩票级长尾(实测从未全中). "
        "推荐按 bootstrap 95%CI 下界排序, 而非单点命中率.\n".format(n=len(days)),
        "---\n",
    ]

    # 今日推荐Top-3
    if today_rec:
        md.append("\n## 🎯 今日候选 Top-3 (历史 CI 筛选，待前瞻验证)\n")
        for i, r in enumerate(today_rec):
            nums_str = ", ".join(str(n) for n in r["numbers"])
            tag = {"reliable+": "历史较高", "tentative+": "🟡待验"}.get(
                r.get("reliability", ""), ""
            )
            md.append(f"**#{i + 1} {r['method']}**  [{tag}]")
            md.append(
                f"- 命中率={r['hit_rate']:.1%} | 95%CI[{r['ci_lo']:.1%}, {r['ci_hi']:.1%}] "
                f"| t={r['t']:+.1f} | 历史{r['n_days']}天"
            )
            md.append(f"- 号码({len(r['numbers'])}): `{nums_str}`\n")
        md.append(
            "> 选择逻辑: 先选 bootstrap 95%CI 下界 > 25% 的 reliable+ 方法, 其次 tentative+ "
            "(历史均值较高), 剔除 dead 与昨日反转回避. 候选按跨类别和池差异筛选。"
            "区间未校正多方法筛选与相关性，不能据此声称已证明预测优势。\n"
        )

    # 多注 max-of-3 (实战冲命中数最优)
    if multi_ticket.get("tickets"):
        md.append("\n## 🎫 多注 max-of-3 (冲命中数最优实战打法)\n")
        md.append("| 注 | 方法 | 号码(20) |")
        md.append("|---|------|----------|")
        for i, t in enumerate(multi_ticket["tickets"]):
            nums = ", ".join(str(n) for n in t["numbers"])
            md.append(f"| P{i + 1} | {t['method'][:32]} | {nums} |")
        u = multi_ticket["union"]
        md.append(f"\n**3注并集 ({len(u)}号)** — 扫雷, 回测均值≈10命中(max 12):")
        md.append(f"- `{', '.join(str(n) for n in u)}`\n")
        md.append(
            f"> {multi_ticket['backtest']}. 单池命中率不变(~32%), 但多注取最好的一注/"
            "并集能稳定提升**命中数** — 这是 size-20 上限下唯一可行的'更多命中'路径.\n"
        )

    # 目标池 (两个用户目标)
    if goal_pools.get("goal1_big"):
        g1 = goal_pools["goal1_big"]
        md.append("\n## 🎯 目标1 — 大池冲命中数 (共识 top-N)\n")
        md.append("**size-30** (随机期望 7.5):")
        md.append(f"- `{', '.join(str(n) for n in g1['pool_30'])}`\n")
        md.append("**size-35** (回测 mean≈9.1, max 12):")
        md.append(f"- `{', '.join(str(n) for n in g1['pool_35'])}`\n")
        md.append(
            "> ⚠️ 命中 15/30 在 9 天回测里**从未出现** (上限 ~10/30, ~12/35). "
            "大池只提升命中**数**, 不提升命中**率**; 期望 = size×25%.\n"
        )
    if goal_pools.get("goal2_allhit"):
        g2 = goal_pools["goal2_allhit"]
        md.append("\n## 🎰 目标2 — 小池全中 选k中k (高置信核)\n")
        md.append("| 选k | 共识高置信核 | overdue 备选 |")
        md.append("|---|---|---|")
        for k in (7, 8, 9, 10):
            cons = ", ".join(str(n) for n in g2[f"consensus_top{k}"])
            ov = ", ".join(str(n) for n in g2["overdue_alt"][f"overdue_top{k}"])
            md.append(f"| 选{k} | {cons} | {ov} |")
        md.append(
            "\n> ⚠️ **全中是彩票级长尾**: 随机 选7中7≈1/41000, 选10中10≈1/8.9M; "
            "9 天回测 0 次全中. 此核为'最可能全中'的押注号, **非可达目标**. "
            "理性当娱乐, 勿加注.\n"
        )

    # 组合推荐
    if combo_data:
        md.append("\n## 🔗 Top组合 (追求更高命中数)\n")
        methods_used = combo_data.get("methods_used", [])
        union = combo_data.get("union", [])
        inter = combo_data.get("intersection", [])
        md.append(
            f"**组合方法**: {' + '.join(m.split('_', 1)[-1][:30] for m in methods_used)}\n"
        )
        md.append(f"**并集 ({len(union)}号)** — 命中数最大化:")
        md.append(f"- `{', '.join(str(n) for n in union)}`\n")
        md.append(f"**交集 ({len(inter)}号)** — 密度最高:")
        md.append(f"- `{', '.join(str(n) for n in inter)}`\n")
        if "full_union" in combo_data:
            fu = combo_data["full_union"]
            md.append(f"**三方并集 ({len(fu)}号)**:")
            md.append(f"- `{', '.join(str(n) for n in fu)}`\n")

    # 提醒
    if alerts:
        md.append("## ⚡ 今日提醒\n")
        for a in alerts:
            md.append(f"- **{a['message']}**")
            md.append(f"  - {', '.join(a['methods'][:5])}")
        md.append("")

    # Top-30 方法
    # E108 高命中追踪 + 次日表现 + 忽略名单 (置于明细表之前, 便于一眼识别)
    md.append(render_high_hit_md(high_hit_block))
    # 多次高命中窗口追踪 (1周/10天/半月/1月) + 本周提醒 + 每日命中趋势 (用户 2026-06-06)
    md.append(render_windowed_high_hit_md(windowed_block))

    md.append("## 🏆 命中率 Top-30 (已剔除 dead 方法)\n")
    md.append(
        f"> 排名按全样本命中率 (CI 仅作历史筛选，未校正多重比较); `近{RECENT_WINDOW}期` = 最近 "
        f"{RECENT_WINDOW} 期命中率 (描述性近况, 非预测), 与全样本对比看趋势.\n"
    )
    md.append(
        f"| # | 方法 | 类别 | 天数 | 命中率 | 95%CI | 可靠性 | 最高 | 趋势 | 近{RECENT_WINDOW}期 |"
    )
    md.append("|---|------|------|------|--------|-------|------|------|------|------|")
    _rel_emoji = {"reliable+": "✅", "tentative+": "🟡", "neutral": "⚪"}
    for i, (m, s) in enumerate(ranked[:30]):
        delta = s["trend"]
        trend_mark = (
            "—"
            if delta is None
            else "📈"
            if delta > 0.03
            else "📉"
            if delta < -0.03
            else "→"
        )
        recent_pct = f"{s['recent_rate']:.0%}" if s["recent_rate"] is not None else "—"
        recent_pct += f" ({len(s['recent_hits'])}/{s['recent_expected_n']}期)"
        rel = _rel_emoji.get(s["reliability"], "")
        md.append(
            f"| {i + 1} | {m[:38]} | {s['category']} | {s['n_days']} | "
            f"**{s['hit_rate']:.1%}** | [{s['ci_lo']:.0%},{s['ci_hi']:.0%}] | "
            f"{rel}{s['reliability']} | {s['max_hits']} | {trend_mark} | {recent_pct} |"
        )

    # 按类别最佳
    md.append("\n## 📊 各类别最佳方法\n")
    for cat in [
        "AG",
        "LSTM",
        "LSTM",
        "xLSTM",
        "Sparse",
        "NF",
        "DensityOpt",
        "E57",
        "E97",
    ]:
        cat_methods = cat_stats.get(cat, [])
        if not cat_methods:
            continue
        best = cat_methods[0]
        m, s = best
        delta = s["trend"]
        trend_mark = (
            "—"
            if delta is None
            else "↑"
            if delta > 0.02
            else "↓"
            if delta < -0.02
            else "→"
        )
        md.append(
            f"- **{cat}**: {m} — {s['hit_rate']:.1%} (均{s['avg_hits']:.1f}/{s['avg_size']:.0f}, "
            f"max={s['max_hits']}, 趋势{trend_mark})"
        )

    # 已剔除方法 (dead — 机制退化 或 长期统计性低于随机)
    md.append(f"\n## 🗑️ 已剔除方法 ({len(pruned)}个, 不进入排名/推荐)\n")
    if pruned:
        md.append("| 方法 | 命中率 | 天数 | CI上界 | 剔除原因 |")
        md.append("|------|--------|------|--------|----------|")
        for m, s in sorted(pruned, key=lambda x: x[1]["hit_rate"]):
            md.append(
                f"| {m[:40]} | {s['hit_rate']:.1%} | {s['n_days']} | "
                f"{s['ci_hi']:.1%} | {s['dead_reason']} |"
            )
    else:
        md.append("(无)")

    # 已退役方法 (过时 — 流水线已不再产出, 历史冻结, 不可兑现)
    if retired:
        md.append(
            f"\n## 🚮 已退役方法 ({len(retired)}个, 流水线已停产 ≥{STALE_AFTER_DAYS}个产出日)\n"
        )
        md.append(
            "> 这些方法已不再生成, 历史命中率无法兑现, 已整体移出追踪 (不计入有效方法).\n"
        )
        md.append("| 方法 | 最后产出日 | 停产产出日数 | 历史天数 |")
        md.append("|------|-----------|------------|---------|")
        for r in retired:
            md.append(
                f"| {r['method'][:40]} | {r['last_day']} | {r['days_since']} | {r['n_days']} |"
            )

    # 组合建议
    md.append("\n## 🔗 组合建议\n")
    md.append("以下方法命中率高且来自不同类别，适合组合使用:\n")
    # 每个类别取最佳1个
    combo = []
    seen_cats = set()
    for m, s in ranked:
        if s["category"] not in seen_cats and s["hit_rate"] > 0.27 and s["n_days"] >= 3:
            combo.append((m, s))
            seen_cats.add(s["category"])
        if len(combo) >= 5:
            break
    for m, s in combo:
        md.append(f"- **{m}** ({s['category']}) — {s['hit_rate']:.1%}")

    # Sharpe稳定性排名
    if sharpe_ranked:
        md.append("\n## 📐 Sharpe稳定性 Top-10 (均值高+波动小)\n")
        md.append("| # | 方法 | Sharpe | 均值 | 标准差 |")
        md.append("|---|------|--------|------|--------|")
        for i, (m, sh, a, s) in enumerate(sharpe_ranked[:10]):
            md.append(f"| {i + 1} | {m[:45]} | {sh:.4f} | {a:.1%} | {s:.1%} |")
        md.append("\n> Sharpe = 均值 - 0.5×标准差. 越高=越稳定可靠.")

    # 反转信号
    if reversal_avoid or reversal_prefer:
        md.append("\n## 🔄 反转效应 (前一天Top→第二天平均回落20pp)\n")
        if reversal_avoid:
            md.append("\n**今日回避** (昨天≥35%命中, 今天大概率回落):")
            for m in reversal_avoid[:8]:
                r = prev_day_rates.get(m, 0)
                md.append(f"- ~~{m}~~ (昨{r:.0%})")
        if reversal_prefer:
            md.append("\n**今日优先** (昨天低命中但历史强, 反弹信号):")
            for m in reversal_prefer[:8]:
                s = stats.get(m, {})
                md.append(
                    f"- **{m}** (历史{s.get('hit_rate', 0):.1%}, 昨{prev_day_rates.get(m, 0):.0%}→反弹)"
                )

    with open(out_dir / "METHOD_STATS.md", "w") as f:
        f.write("\n".join(md))

    # 把 E100 可靠性头条 + 多注最优注入主报告 DAILY_SOTA.md (idempotent, 标记包裹)
    inject_daily_sota(out_dir, today_rec, multi_ticket, goal_pools)

    # 打印摘要
    print(f"[{target_date}] 评估{len(days)}天, {len(stats)}个方法")
    print("  Top-5 命中率:")
    for m, s in ranked[:5]:
        print(
            f"    {m[:45]:45s} {s['hit_rate']:.1%} (avg {s['avg_hits']:.1f}/{s['avg_size']:.0f})"
        )
    if alerts:
        print(f"  提醒: {len(alerts)}条")
        for a in alerts:
            print(f"    {a['message']}")
    print(f"  → {out_dir / 'METHOD_STATS.md'}")
    print(f"  → {out_dir / 'method_stats.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", default=str(date.today()))
    args = parser.parse_args()
    compute_stats(args.date)
