"""E108 — High-hit / next-day / ignore profiling for METHOD_STATS.

Implements the user's spec (2026-06-02): mark in METHOD_STATS which methods hit
45+/50+ multiple times, **what they do the next day** (the honest regression
check), and which long-history methods are chronically low and should be ignored.

Why this matters — and why it is NOT a way to beat 0.25:
  E106/E107 proved KL8 ≈ i.i.d. Bernoulli(0.25): a method's 45+/50+ day is a
  lone spike, and the day-after mean collapses straight back to ~0.25 (94-day
  panel: per-day winner reshuffles, lag-k autocorr≈0). This module makes that
  visible per-method, so the report stops implying yesterday's spike is
  repeatable. The "ignore list" prunes methods whose *full* history sits below
  the random bar with the CI confirming it — the only honest, leakage-free way
  to drop a method.

All functions are pure (operate on history lists / stat dicts); no file IO.
``history`` is the tracker's per-method list of ``(date, hits, size)`` tuples,
already in chronological (global-day) order, so ``history[k+1]`` is the method's
next predicted day.
"""

from __future__ import annotations

BASELINE = 0.25
HIGH = 0.45  # "45+" — i.e. >=9/20
VERY_HIGH = 0.50  # "50+" — i.e. >=10/20
IGNORE_MIN_N = 20  # need a fair sample before declaring a method chronically low
IGNORE_MAX_MEAN = 0.24  # full-history mean below this ...
IGNORE_MAX_CI_HI = 0.25  # ... AND CI upper bound not clearing random => ignore


def hit_rates_from_history(history: list[tuple]) -> list[float]:
    """[(date, hits, size), ...] -> [rate, ...] with rate = hits/size (0 if size 0)."""
    return [(h / s if s else 0.0) for _, h, s in history]


def high_hit_profile(
    history: list[tuple], hi: float = HIGH, vhi: float = VERY_HIGH
) -> dict:
    """Count 45+/50+ days and the mean rate on the method's NEXT day after each 45+ day.

    ``day_after_high_mean`` is ``None`` when no 45+ day has a following appearance
    (e.g. the only spike is the most recent day) — distinguishing "no evidence"
    from "regressed to 0".
    """
    rates = hit_rates_from_history(history)
    n = len(rates)
    n_hi = sum(1 for r in rates if r >= hi)
    n_vhi = sum(1 for r in rates if r >= vhi)
    after = [rates[k + 1] for k in range(n - 1) if rates[k] >= hi]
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
    * consistent — 45+ days, day-after stays elevated (>baseline+5pp on n≥5) AND
                   the FULL-history CI lower bound clears random (ci_lo>0.25).
                   The CI gate is essential: without it, a 4-5 sample fluke gets a
                   falsely reassuring label. E106/E107 show this essentially never
                   holds out-of-sample, so ``consistent`` should be rare-to-empty.
    * spiky      — has 45+ days but no proven carry-over (the common case)
    * normal     — no notable 45+ history
    """
    if ignore_verdict(stat)[0]:
        return "ignore"
    if profile.get("n_high45", 0) >= 2:
        dam = profile.get("day_after_high_mean")
        proven = stat.get("ci_lo", 0.0) > BASELINE
        if (
            dam is not None
            and dam >= BASELINE + 0.05
            and profile.get("day_after_high_n", 0) >= 5
            and proven
        ):
            return "consistent"
        return "spiky"
    return "normal"


def pooled_day_after_high(histories, hi: float = HIGH) -> tuple[float | None, int]:
    """Mean next-day rate across ALL methods' 45+ days (the honest headline).

    Expected ≈ 0.25 under i.i.d. — quantifies that a high day predicts nothing.
    ``histories`` is an iterable of per-method history lists.
    """
    after: list[float] = []
    for hist in histories:
        rates = hit_rates_from_history(hist)
        after += [rates[k + 1] for k in range(len(rates) - 1) if rates[k] >= hi]
    if not after:
        return None, 0
    return sum(after) / len(after), len(after)


def build_high_hit_tracking(
    histories: dict[str, list[tuple]],
    stats: dict[str, dict],
    hi: float = HIGH,
    min_high: int = 2,
) -> dict:
    """Assemble the ``high_hit_tracking`` block for method_stats.json.

    ``histories``: method -> [(date, hits, size)]; ``stats``: method -> stat dict
    (must carry n_days/hit_rate/ci_hi/ci_lo/dead/category). Returns a JSON-able
    dict with the pooled headline, the multi-time high-hitters (sorted by 45+
    count then day-after mean), and the ignore list.
    """
    pooled_mean, pooled_n = pooled_day_after_high(histories.values(), hi=hi)

    high_hitters = []
    ignore_list = []
    for method, hist in histories.items():
        stat = stats.get(method, {})
        prof = high_hit_profile(hist, hi=hi)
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
        f"{pooled_str}** (n={pn} 次) — 紧贴 25% 基线。45+/50+ 是孤立尖峰, "
        f"**不预测明天** (E106/E107: 当日赢家每日重排, lag-k 自相关≈0)。下表用于"
        f"识别'多次高命中但次日回落'的方法, 避免追昨日运气。\n",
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
            "spiky": "🎲 尖峰(次日回落)",
            "consistent": "✅ 持续(罕见)",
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


_HH_BEGIN = "<!-- E108_HIGH_HIT_BEGIN -->"
_HH_END = "<!-- E108_HIGH_HIT_END -->"
