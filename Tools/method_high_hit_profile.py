"""E108 — High-hit / next-day / ignore profiling for METHOD_STATS.

Implements the user's spec (2026-06-02): mark in METHOD_STATS which methods hit
45+/50+ multiple times, **what they do the next day** (the honest regression
check), and which long-history methods are chronically low and should be ignored.

Why this matters — and why it is NOT a way to beat 0.25:
  E106/E107 found results consistent with the 0.25 random baseline: a method's 45+/50+ day is a
  lone spike, and the day-after mean collapses straight back to ~0.25 (94-day
  panel: per-day winner reshuffles, lag-k autocorr≈0). This module makes that
  visible per-method, so the report stops implying yesterday's spike is
  repeatable. The "ignore list" prunes methods whose *full* history sits below
  the random bar. These are descriptive screening labels; unadjusted intervals
  across many correlated methods do not establish a predictive edge.

All functions are pure (operate on history lists / stat dicts); no file IO.
``history`` is the tracker's per-method list of ``(date, hits, size)`` tuples,
already chronological. Production callers supply the complete ``draw_dates``
axis; missing predictions never shorten windows or become next-draw outcomes.
"""

from __future__ import annotations

import math

BASELINE = 0.25
LOW = 0.40  # "40+" — i.e. >=8/20 (the broadest high-hit tier the user tracks)
HIGH = 0.45  # "45+" — i.e. >=9/20
VERY_HIGH = 0.50  # "50+" — i.e. >=10/20
IGNORE_MIN_N = 20  # need a fair sample before declaring a method chronically low
IGNORE_MAX_MEAN = 0.24  # full-history mean below this ...
IGNORE_MAX_CI_HI = 0.25  # ... AND CI upper bound not clearing random => ignore

# Windowed multi-occurrence tracking (user 2026-06-06).  Windows are trailing
# DRAW counts on the issue axis (E95: KL8 draws ~daily, with market-closed gaps),
# so "1 week / 10 days / half-month / 1 month" map to the last 7/10/15/30 draws.
WINDOWS = (("近1周", 7), ("近10天", 10), ("近半月", 15), ("近1月", 30))
# Thresholds shown per window, broadest last so each cell reads `50+/45+/40+`.
WINDOW_THRESHOLDS = (("50+", VERY_HIGH), ("45+", HIGH), ("40+", LOW))
WEEK_LABEL = "近1周"  # the window the user wants reminded daily
TREND_SHORT = 7  # recent-form short window (draws)
TREND_LONG = 30  # longer baseline window (draws)
TREND_EPS = 0.03  # |Δrate| below this reads as "flat"
MIN_OCCURRENCES = 2  # "多次出现" = appeared at least this many times in a window


UNIVERSE, DRAWN = 80, 20


def null_tail_prob(size: int, threshold: float) -> float:
    """P(a random size-``size`` pool reaches ``hits/size >= threshold``) — exact
    hypergeometric (80 numbers, 20 drawn). E153: the same rate bar is 10-100x
    harder for big pools (45%: size 20 -> 2.1%, size 35 -> 0.02%)."""
    if size <= 0:
        return 0.0
    k_min = math.ceil(threshold * size - 1e-9)
    total = math.comb(UNIVERSE, size)
    return (
        sum(
            math.comb(DRAWN, k) * math.comb(UNIVERSE - DRAWN, size - k)
            for k in range(max(k_min, 0), min(size, DRAWN) + 1)
        )
        / total
    )


def hit_rates_from_history(history: list[tuple]) -> list[float]:
    """[(date, hits, size), ...] -> [rate, ...] with rate = hits/size (0 if size 0)."""
    return [(h / s if s else 0.0) for _, h, s in history]


def trailing_draw_history(
    history: list[tuple], window: int, draw_dates: list[str] | None = None
) -> list[tuple]:
    """Select observations inside the last global draw slots, without backfill."""
    if draw_dates is None:
        return history[-window:]
    by_date = {row[0]: row for row in history}
    return [by_date[d] for d in draw_dates[-window:] if d in by_date]


def _next_draw_rates(
    history: list[tuple], hi: float, draw_dates: list[str] | None
) -> list[float]:
    if draw_dates is None:
        rates = hit_rates_from_history(history)
        return [rates[k + 1] for k in range(len(rates) - 1) if rates[k] >= hi]
    rates = {d: h / s for d, h, s in history if s > 0}
    return [
        rates[b]
        for a, b in zip(draw_dates, draw_dates[1:])
        if a in rates and b in rates and rates[a] >= hi
    ]


def high_hit_profile(
    history: list[tuple],
    hi: float = HIGH,
    vhi: float = VERY_HIGH,
    draw_dates: list[str] | None = None,
) -> dict:
    """Count 45+/50+ days and the mean rate on the method's NEXT day after each 45+ day.

    With ``draw_dates``, only the immediately following draw is eligible, even
    across market closures. Missing next-draw predictions are excluded.
    Omitting the axis preserves the legacy next-observation behavior.
    """
    if draw_dates is not None:
        history = trailing_draw_history(history, len(draw_dates), draw_dates)
    rates = hit_rates_from_history(history)
    n = len(rates)
    n_hi = sum(1 for r in rates if r >= hi)
    n_vhi = sum(1 for r in rates if r >= vhi)
    after = _next_draw_rates(history, hi, draw_dates)
    day_after_mean = (sum(after) / len(after)) if after else None
    return {
        "n_days": n,
        "n_high45": n_hi,
        "n_high50": n_vhi,
        "high45_rate": round(n_hi / n, 4) if n else 0.0,
        "day_after_high_mean": round(day_after_mean, 4) if after else None,
        "day_after_high_n": len(after),
    }


def ignore_verdict(
    stat: dict,
    min_n: int = IGNORE_MIN_N,
    lo_mean: float = IGNORE_MAX_MEAN,
    max_ci_hi: float = IGNORE_MAX_CI_HI,
) -> tuple[bool, str]:
    """Should this method be ignored? (dead, or chronically below random on a fair sample).

    Returns ``(ignore, reason)``. A method is ignored only when its FULL-history
    mean is below ``lo_mean`` AND its bootstrap CI upper bound fails to clear
    random — i.e. we are confident it is not merely unlucky.
    """
    if stat.get("dead"):
        return True, "dead (机制退化/统计性低于随机)"
    n = stat.get("n_days", 0)
    hr = stat.get("hit_rate", 0.0)
    ci_hi = stat.get("ci_hi", 1.0)
    if n >= min_n and hr < lo_mean and ci_hi <= max_ci_hi + 1e-9:
        return True, f"长期低命中 {hr:.1%} < 基线 (n={n}, CI上界 {ci_hi:.1%} ≤ 25%)"
    return False, ""


def classify_high_hit(profile: dict, stat: dict) -> str:
    """Label a method: ``ignore`` | ``spiky`` | ``consistent`` | ``normal``.

    * ignore     — fails ``ignore_verdict``
    * consistent — historical next-draw mean and unadjusted CI clear the screening
                   thresholds. Descriptive only, not proof of a forward edge.
    * spiky      — has 45+ days but does not clear those descriptive thresholds
    * normal     — no notable 45+ history
    """
    if ignore_verdict(stat)[0]:
        return "ignore"
    if profile.get("n_high45", 0) >= 2:
        dam = profile.get("day_after_high_mean")
        clears_ci_screen = stat.get("ci_lo", 0.0) > BASELINE
        if (
            dam is not None
            and dam >= BASELINE + 0.05
            and profile.get("day_after_high_n", 0) >= 5
            and clears_ci_screen
        ):
            return "consistent"
        return "spiky"
    return "normal"


def pooled_day_after_high(
    histories, hi: float = HIGH, draw_dates: list[str] | None = None
) -> tuple[float | None, int]:
    """Mean next-day rate across ALL methods' 45+ days (the honest headline).

    Expected ≈ 0.25 under i.i.d. — quantifies that a high day predicts nothing.
    ``histories`` is an iterable of per-method history lists.
    """
    after: list[float] = []
    for hist in histories:
        after.extend(_next_draw_rates(hist, hi, draw_dates))
    if not after:
        return None, 0
    return sum(after) / len(after), len(after)


def build_high_hit_tracking(
    histories: dict[str, list[tuple]],
    stats: dict[str, dict],
    hi: float = HIGH,
    min_high: int = 2,
    draw_dates: list[str] | None = None,
) -> dict:
    """Assemble the ``high_hit_tracking`` block for method_stats.json.

    ``histories``: method -> [(date, hits, size)]; ``stats``: method -> stat dict
    (must carry n_days/hit_rate/ci_hi/ci_lo/dead/category). Returns a JSON-able
    dict with the pooled headline, the multi-time high-hitters (sorted by 45+
    count then day-after mean), and the ignore list.
    """
    pooled_mean, pooled_n = pooled_day_after_high(
        histories.values(), hi=hi, draw_dates=draw_dates
    )

    high_hitters = []
    ignore_list = []
    for method, hist in histories.items():
        stat = stats.get(method, {})
        prof = high_hit_profile(hist, hi=hi, draw_dates=draw_dates)
        ign, reason = ignore_verdict(stat)
        if ign:
            ignore_list.append(
                {
                    "method": method,
                    "category": stat.get("category", ""),
                    "hit_rate": stat.get("hit_rate", 0.0),
                    "n_days": stat.get("n_days", 0),
                    "ci_hi": stat.get("ci_hi", 0.0),
                    "reason": reason,
                }
            )
        if prof["n_high45"] >= min_high:
            high_hitters.append(
                {
                    "method": method,
                    "category": stat.get("category", ""),
                    "n_high45": prof["n_high45"],
                    "n_high50": prof["n_high50"],
                    "day_after_high_mean": prof["day_after_high_mean"],
                    "day_after_high_n": prof["day_after_high_n"],
                    "hit_rate": stat.get("hit_rate", 0.0),
                    "ci_lo": stat.get("ci_lo", 0.0),
                    "n_days": stat.get("n_days", 0),
                    "label": classify_high_hit(prof, stat),
                }
            )

    high_hitters.sort(
        key=lambda e: (
            -e["n_high45"],
            -e["n_high50"],
            -(e["day_after_high_mean"] or 0),
            e["method"],
        )
    )
    ignore_list.sort(key=lambda e: (e["hit_rate"], e["method"]))
    return {
        "baseline": BASELINE,
        "high_threshold": hi,
        "very_high_threshold": VERY_HIGH,
        "pooled_day_after_high_mean": (
            round(pooled_mean, 4) if pooled_mean is not None else None
        ),
        "pooled_day_after_high_n": pooled_n,
        "n_high_hitters": len(high_hitters),
        "n_ignored": len(ignore_list),
        "high_hitters": high_hitters,
        "ignore_list": ignore_list,
    }


def render_high_hit_md(block: dict, top: int = 25) -> str:
    """Render the METHOD_STATS.md section for the high-hit tracking block."""
    pm = block.get("pooled_day_after_high_mean")
    pn = block.get("pooled_day_after_high_n", 0)
    hi_pct = int(block.get("high_threshold", HIGH) * 100)
    vhi_pct = int(block.get("very_high_threshold", VERY_HIGH) * 100)
    pooled_str = f"{pm:.1%}" if pm is not None else "—"
    lines = [
        f"\n## ⭐ 高命中方法追踪 ({hi_pct}+/{vhi_pct}+) 与次日表现\n",
        f"> **诚实头条**: 所有方法在任意 {hi_pct}+ 命中日之后, **次日平均命中率 = "
        f"{pooled_str}** (n={pn} 个方法-期样本，含相关方法，非独立样本数)。"
        f"仅匹配紧接的下一开奖期，休市按期跳过，缺报不计零、不跨期补齐。"
        f"与25%基线作描述性比较；历史高命中和未经多重比较校正的CI均不能证明前向优势。\n",
    ]
    hh = block.get("high_hitters", [])
    if hh:
        lines.append(f"### 多次 {hi_pct}+ 命中的方法 (按次数排序)\n")
        lines.append(
            "| 方法 | 类别 | 45+次 | 50+次 | 次日均命中 | 次日n | 历史均 | CI下界 | 天数 | 判定 |"
        )
        lines.append(
            "|------|------|------:|------:|------:|------:|------:|------:|----:|------|"
        )
        _lab = {
            "spiky": "🎲 历史尖峰",
            "consistent": "历史较高(待前瞻验证)",
            "ignore": "🗑️ 忽略",
            "normal": "—",
        }
        for e in hh[:top]:
            dam = e.get("day_after_high_mean")
            dam_str = f"{dam:.1%}" if dam is not None else "—"
            lines.append(
                f"| {e['method'][:38]} | {e.get('category', '')} | {e['n_high45']} | "
                f"{e['n_high50']} | {dam_str} | {e.get('day_after_high_n', 0)} | "
                f"{e.get('hit_rate', 0):.1%} | {e.get('ci_lo', 0):.1%} | "
                f"{e.get('n_days', 0)} | {_lab.get(e.get('label', ''), e.get('label', ''))} |"
            )
        lines.append("")
    ig = block.get("ignore_list", [])
    lines.append(
        f"### 🗑️ 建议忽略 (长期低命中, n≥{IGNORE_MIN_N} 且 CI 上界 ≤ 25%): {len(ig)} 个\n"
    )
    if ig:
        lines.append("| 方法 | 类别 | 历史均命中 | CI上界 | 天数 | 原因 |")
        lines.append("|------|------|------:|------:|----:|------|")
        for e in ig[:top]:
            lines.append(
                f"| {e['method'][:38]} | {e.get('category', '')} | {e.get('hit_rate', 0):.1%} | "
                f"{e.get('ci_hi', 0):.1%} | {e.get('n_days', 0)} | {e.get('reason', '')} |"
            )
        lines.append("")
    else:
        lines.append("(暂无 — 多数方法历史不足 n≥20 或 CI 仍含随机)\n")
    return "\n".join(lines)


def windowed_threshold_counts(
    history: list[tuple],
    windows: tuple = WINDOWS,
    thresholds: tuple = WINDOW_THRESHOLDS,
    draw_dates: list[str] | None = None,
) -> dict:
    """Count, per trailing window, how many days cleared each rate threshold.

    Returns ``{window_label: {"n", "mean_rate", "counts": {thr: int}}}``.
    ``n`` counts observed predictions; ``expected_n`` counts global draw slots.
    Missing slots are excluded from rates and never backfilled with older data.
    """
    out: dict = {}
    for wlabel, w in windows:
        rows = trailing_draw_history(history, w, draw_dates)
        seg = hit_rates_from_history(rows)
        expected = min(w, len(draw_dates)) if draw_dates is not None else len(seg)
        out[wlabel] = {
            "n": len(seg),
            "expected_n": expected,
            "missing_n": expected - len(seg),
            "coverage": round(len(seg) / expected, 4) if expected else 0.0,
            "mean_rate": round(sum(seg) / len(seg), 4)
            if seg
            else (None if draw_dates is not None else 0.0),
            "counts": {tl: sum(1 for r in seg if r >= tv) for tl, tv in thresholds},
            # E153: expected count for random pools of the sizes actually seen.
            "null_expected": {
                tl: round(sum(null_tail_prob(row[2], tv) for row in rows), 4)
                for tl, tv in thresholds
            },
        }
    return out


def windowed_hit_trend(
    history: list[tuple],
    short: int = TREND_SHORT,
    long: int = TREND_LONG,
    eps: float = TREND_EPS,
    draw_dates: list[str] | None = None,
) -> dict:
    """Recent-form trend: mean rate over the last ``short`` draws vs last ``long``.

    Returns ``{rate_short, rate_long, delta, direction, short, long}`` where
    ``direction`` is 📈 (recently hotter than its monthly form), 📉, or → (flat).
    DESCRIPTIVE ONLY — KL8 ≈ i.i.d. Bernoulli(0.25); a hot trend does not predict
    the next draw (E106/E108). Empty-safe + deterministic."""
    s = hit_rates_from_history(trailing_draw_history(history, short, draw_dates))
    long_seg = hit_rates_from_history(trailing_draw_history(history, long, draw_dates))
    if not s or not long_seg:
        return {
            "rate_short": round(sum(s) / len(s), 4)
            if s
            else (None if draw_dates is not None else 0.0),
            "rate_long": round(sum(long_seg) / len(long_seg), 4)
            if long_seg
            else (None if draw_dates is not None else 0.0),
            "delta": None if draw_dates is not None else 0.0,
            "direction": "→",
            "short": short,
            "long": long,
            "n_short": len(s),
            "n_long": len(long_seg),
        }
    rs = sum(s) / len(s)
    rl = sum(long_seg) / len(long_seg)
    delta = rs - rl
    direction = "📈" if delta >= eps else "📉" if delta <= -eps else "→"
    return {
        "rate_short": round(rs, 4),
        "rate_long": round(rl, 4),
        "delta": round(delta, 4),
        "direction": direction,
        "short": short,
        "long": long,
        "n_short": len(s),
        "n_long": len(long_seg),
    }


def build_windowed_high_hit_tracking(
    histories: dict[str, list[tuple]],
    stats: dict[str, dict],
    windows: tuple = WINDOWS,
    thresholds: tuple = WINDOW_THRESHOLDS,
    min_occurrences: int = MIN_OCCURRENCES,
    qualify: float = LOW,
    week_label: str = WEEK_LABEL,
    max_tracked: int = 30,
    max_weekly: int = 20,
    draw_dates: list[str] | None = None,
) -> dict:
    """Assemble the ``windowed_high_hit_tracking`` block for method_stats.json.

    A method qualifies when it cleared the broadest tier (``qualify``, default
    40%) at least ``min_occurrences`` times in ANY window. Dead methods are
    skipped. ``weekly_high_hitters`` are the subset that did so within the
    ``week_label`` window — the user's daily reminder set. Lists are sorted by
    severity (50+ -> 45+ -> 40+ in the longest window, then recent trend) and
    capped for publish size, while ``n_tracked``/``n_weekly`` report the true
    totals. Descriptive recent-form only (see ``windowed_hit_trend``)."""
    pooled_mean, pooled_n = pooled_day_after_high(
        histories.values(), hi=qualify, draw_dates=draw_dates
    )
    qkey = next(
        (tl for tl, tv in thresholds if abs(tv - qualify) < 1e-9), thresholds[-1][0]
    )
    month_label = windows[-1][0]

    tracked: list[dict] = []
    weekly: list[dict] = []
    for method, hist in histories.items():
        stat = stats.get(method, {})
        if stat.get("dead"):
            continue
        wc = windowed_threshold_counts(hist, windows, thresholds, draw_dates=draw_dates)
        max_q = max((wc[wl]["counts"][qkey] for wl, _ in windows), default=0)
        if max_q < min_occurrences:
            continue
        prof = high_hit_profile(hist, hi=HIGH, draw_dates=draw_dates)
        trend = windowed_hit_trend(hist, draw_dates=draw_dates)
        entry = {
            "method": method,
            "category": stat.get("category", ""),
            "hit_rate": stat.get("hit_rate", 0.0),
            "ci_lo": stat.get("ci_lo", 0.0),
            "n_days": stat.get("n_days", len(hist)),
            "label": classify_high_hit(prof, stat),
            "windows": wc,
            "trend": trend,
        }
        tracked.append(entry)
        wk_counts = wc.get(week_label, {}).get("counts", {})
        if wk_counts.get(qkey, 0) >= min_occurrences:
            weekly.append(
                {
                    "method": method,
                    "category": stat.get("category", ""),
                    "counts_7d": wk_counts,
                    "trend": trend,
                    "label": entry["label"],
                }
            )

    def _month_counts(e: dict) -> dict:
        return e["windows"].get(month_label, {}).get("counts", {})

    def _month_excess(e: dict, tier: str) -> float:
        """Observed minus size-matched random expectation (E153)."""
        w = e["windows"].get(month_label, {})
        return w.get("counts", {}).get(tier, 0) - w.get("null_expected", {}).get(
            tier, 0.0
        )

    tracked.sort(
        key=lambda e: (
            -round(_month_excess(e, "50+"), 6),
            -round(_month_excess(e, "45+"), 6),
            -round(_month_excess(e, "40+"), 6),
            -(
                e["trend"]["rate_short"]
                if e["trend"]["rate_short"] is not None
                else -1.0
            ),
            e["method"],
        )
    )
    weekly.sort(
        key=lambda e: (
            -e["counts_7d"].get("50+", 0),
            -e["counts_7d"].get("45+", 0),
            -e["counts_7d"].get("40+", 0),
            -(e["trend"]["delta"] if e["trend"]["delta"] is not None else -1.0),
            e["method"],
        )
    )
    return {
        "windows": [{"label": wl, "n": w} for wl, w in windows],
        "thresholds": [{"label": tl, "value": tv} for tl, tv in thresholds],
        "min_occurrences": min_occurrences,
        "week_label": week_label,
        "pooled_day_after_high_mean": (
            round(pooled_mean, 4) if pooled_mean is not None else None
        ),
        "pooled_day_after_high_n": pooled_n,
        "n_tracked": len(tracked),
        "n_weekly": len(weekly),
        "tracked": tracked[:max_tracked],
        "weekly_high_hitters": weekly[:max_weekly],
    }


def weekly_reminder_alert(block: dict, top: int = 8) -> dict | None:
    """Build the daily 'this-week multi-hitter' alert (user 2026-06-06 emphasis).

    Returns an alert dict ({type, message, methods}) for the tracker's 今日提醒
    list, or None if no method cleared the bar this week. Each method string
    carries its strongest weekly tier + trend arrow."""
    wk = block.get("weekly_high_hitters", [])
    if not wk:
        return None
    minocc = block.get("min_occurrences", MIN_OCCURRENCES)
    total = block.get("n_weekly", len(wk))
    methods = []
    for e in wk[:top]:
        c = e.get("counts_7d", {})
        tr = e.get("trend", {})
        if c.get("50+", 0):
            tier = f"{c['50+']}×50+"
        elif c.get("45+", 0):
            tier = f"{c['45+']}×45+"
        else:
            tier = f"{c.get('40+', 0)}×40+"
        methods.append(f"{e['method'][:34]}(近7天{tier}/{tr.get('direction', '→')})")
    return {
        "type": "WEEKLY_HIGH_HIT",
        "message": (
            f"📣 本周提醒: {total}个方法近7天≥{minocc}次高命中(40+/45+/50+) — "
            "趋势状态见'多次高命中'区块 (描述性, 不预测明天)"
        ),
        "methods": methods,
    }


def render_windowed_high_hit_md(block: dict, top: int = 30) -> str:
    """Render the METHOD_STATS.md windowed multi-occurrence high-hit section."""
    windows = block.get("windows", [])
    pm = block.get("pooled_day_after_high_mean")
    pn = block.get("pooled_day_after_high_n", 0)
    pooled_str = f"{pm:.1%}" if pm is not None else "—"
    minocc = block.get("min_occurrences", MIN_OCCURRENCES)
    n_tracked = block.get("n_tracked", 0)
    n_weekly = block.get("n_weekly", 0)

    lines = [
        "\n## 📈 多次高命中方法追踪 (40+/45+/50+ × 周/10天/半月/月) 与命中趋势\n",
        f"> 统计每个方法在 **近1周(7)/近10天/近半月(15)/近1月(30)** 内出现 "
        f"**≥40% / ≥45% / ≥50%** 命中的次数 (每格 `50+/45+/40+`), 并给出 "
        f"近7期 vs 近30期 命中趋势 (📈近期热/📉冷/→平)。窗口按完整开奖期轴，缺报不计零、"
        f"不补旧期；覆盖=已观测期/窗口开奖期。**描述性近况, 非预测**: "
        f"任意 40+ 命中日之后紧接下一开奖期平均命中率 = {pooled_str} (n={pn} 个相关方法-期样本)，"
        f"与25%基线比较，不代表已证实前向优势。\n",
    ]

    # --- 本周提醒 (user's daily-reminder emphasis) ---
    wk = block.get("weekly_high_hitters", [])
    lines.append(
        f"### 📣 本周提醒 — 近7天内 ≥{minocc} 次高命中的方法 (趋势状态, 共 {n_weekly} 个)\n"
    )
    if wk:
        for e in wk[:top]:
            c = e.get("counts_7d", {})
            tr = e.get("trend", {})
            lines.append(
                f"- **{e['method'][:40]}** ({e.get('category', '')}) — 近7天 "
                f"{c.get('50+', 0)}×50+ / {c.get('45+', 0)}×45+ / {c.get('40+', 0)}×40+; "
                f"趋势 {tr.get('direction', '→')} "
                f"(近7天 {tr.get('rate_short', 0):.0%} vs 近30天 {tr.get('rate_long', 0):.0%}, "
                f"Δ{tr.get('delta', 0):+.0%})"
            )
        lines.append("")
    else:
        lines.append("(本周暂无方法在近7天出现≥2次≥40%命中)\n")

    # --- 多次高命中明细表 ---
    tracked = block.get("tracked", [])
    if tracked:
        shown = min(len(tracked), top)
        lines.append(
            f"### 多次高命中明细 (共 {n_tracked} 个方法符合, 前 {shown}; "
            "每格 `50+/45+/40+` 次数)\n\n"
            "> 同一命中率门槛对不同大小的池难度差 10–100 倍 (≥45%: 20 号池随机 2.1%, "
            "35 号池 0.02%)。「随机期望」= 同样大小的随机池在近1月的期望次数 (精确超几何); "
            "排序按 实际−随机期望, 依次比较 50+→45+→40+ (E153)。\n"
        )
        head = "| 方法 | 类别 | " + " | ".join(w["label"] for w in windows)
        head += f" | {windows[-1]['label']}随机期望 | 命中趋势(7v30) | 历史均 | CI下界 | 判定 |"
        sep = "|------|------|" + "|".join([":---:"] * len(windows))
        sep += "|:---:|------|------:|------:|------|"
        lines.append(head)
        lines.append(sep)
        _lab = {
            "spiky": "🎲尖峰",
            "consistent": "历史较高(待验)",
            "ignore": "🗑️忽略",
            "normal": "—",
        }
        for e in tracked[:top]:
            cells = []
            for w in windows:
                wc = e["windows"].get(w["label"], {})
                cc = wc.get("counts", {})
                coverage = (
                    f" [{wc['n']}/{wc['expected_n']}]" if "expected_n" in wc else ""
                )
                cells.append(
                    f"{cc.get('50+', 0)}/{cc.get('45+', 0)}/{cc.get('40+', 0)}{coverage}"
                )
            ne = e["windows"].get(windows[-1]["label"], {}).get("null_expected", {})
            null_cell = (
                f"{ne.get('50+', 0):.2f}/{ne.get('45+', 0):.2f}/{ne.get('40+', 0):.2f}"
                if ne
                else "—"
            )
            tr = e.get("trend", {})
            trend_cell = (
                (
                    f"{tr.get('direction', '→')} {tr.get('rate_short', 0):.0%}"
                    f"(Δ{tr.get('delta', 0):+.0%})"
                )
                if tr.get("rate_short") is not None and tr.get("delta") is not None
                else "— (窗口缺报)"
            )
            lines.append(
                f"| {e['method'][:34]} | {e.get('category', '')} | "
                + " | ".join(cells)
                + f" | {null_cell} | {trend_cell} | {e.get('hit_rate', 0):.1%} | "
                f"{e.get('ci_lo', 0):.1%} | "
                f"{_lab.get(e.get('label', ''), e.get('label', ''))} |"
            )
        lines.append("")
    return "\n".join(lines)


_HH_BEGIN = "<!-- E108_HIGH_HIT_BEGIN -->"
_HH_END = "<!-- E108_HIGH_HIT_END -->"
