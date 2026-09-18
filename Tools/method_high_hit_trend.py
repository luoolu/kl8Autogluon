#!/usr/bin/env python3
"""E114 — 45+/50+ windowed-frequency & AG-quantile high-hit tracking.

User spec (2026-06-15), on top of the E110 trend report:

  1. Track the methods that cleared **45%+** (≥9/20), bucketed by which were the
     most frequent **within 1 week / 2 weeks / 1 month**, and for each show the
     hit situation, the *frequency* (how many draws on average between 45+ days),
     and the *trend / next-period probability*.
  2. Track the per-quantile rows of **WeightedEnsemble / TemporalFusionTransformer
     / DirectTabular** from predictions.csv (q0.1..q0.9, qmean) — especially the
     quantiles that hit 45+ often over the **long term** — as their own block,
     and surface a daily per-family pick.

**Honesty (E104-E112, 13× confirmed i.i.d. Bernoulli(0.25)).** Everything here is
*descriptive*. The honest forward probability of a size-20 pool clearing 45% on
the next draw is the hypergeometric base rate — **P(≥9/20)=2.10%**, **P(≥10/20)
=0.47%** — and it does **not** rise because a method was recently hot (the
pooled day-after-45+ rate collapses to ≈25%). A quantile that shows 5-7×45+ over
153 days looks "elevated" only because it is the max over ~100 AG quantile rows;
that is the expected maximum of many i.i.d. series, not a forward edge. The
"recommendation" is the best *honest* candidate (highest historical 45+
frequency / hottest recent form), explicitly **not** a claim of >25% expected
hit-rate.

Leaf module: imports the honest primitives from ``method_trend_picker`` (which
imports this lazily to avoid a cycle). Pure functions + markdown renderers; no
file IO, no RNG.
"""

from __future__ import annotations

from collections import defaultdict

from method_high_hit_profile import trailing_draw_history, windowed_hit_trend
from method_trend_picker import POOL_SIZE, _category_of, hyper_tail

HIGH = 0.45  # "45+" tier
VERY_HIGH = 0.50  # "50+" tier
HIGH_HITS = 9  # ≥9/20 == 45%
VERY_HIGH_HITS = 10  # ≥10/20 == 50%

# Trailing windows the user named: within 1 week / 2 weeks / 1 month. These are
# trailing *draw* counts on the issue axis (E95: KL8 draws ~daily with
# market-closed gaps), so 1 week ≈ 7 draws, etc.
WINDOWS = (("一周内", 7), ("两周内", 14), ("一个月内", 30))
MULTI = 2  # "多次命中" = appeared at least this many times in a window

TREND_SHORT = 7
TREND_LONG = 30
TREND_EPS = 0.03

# The three AG model families the user wants tracked per-quantile.
AG_FAMILIES = (
    ("WeightedEnsemble", "AG_WeightedEnsemble_"),
    ("TemporalFusionTransformer", "AG_TemporalFusionTransformer_"),
    ("DirectTabular", "AG_DirectTabular_"),
)

Panel = dict[str, dict[str, tuple[set[int], int, int]]]


# --------------------------------------------------------------------------- #
# history extraction                                                          #
# --------------------------------------------------------------------------- #
def method_hit_history(per_day: Panel, dates: list[str]) -> dict[str, list[tuple]]:
    """method -> ``[(date, hits)]`` over size-20 cells, in ``dates`` order.

    Only canonical size-20 pools are kept so rates are apples-to-apples; ``dates``
    is assumed already chronological (and strictly before the target date when the
    caller wants a no-leakage history)."""
    hist: dict[str, list[tuple]] = defaultdict(list)
    for d in dates:
        for m, (_pool, h, s) in per_day.get(d, {}).items():
            if s == POOL_SIZE:
                hist[m].append((d, h))
    return dict(hist)


# --------------------------------------------------------------------------- #
# windowed counts / frequency / trend                                         #
# --------------------------------------------------------------------------- #
def windowed_high_counts(
    hits_seq: list[tuple],
    windows: tuple = WINDOWS,
    hi: int = HIGH_HITS,
    vhi: int = VERY_HIGH_HITS,
    draw_dates: list[str] | None = None,
) -> dict:
    """Per trailing window, count 45+ and 50+ days. Empty-safe.

    Returns ``{label: {"n", "n45", "n50"}}`` where ``n`` is the window's actual
    length (< nominal when history is short)."""
    out: dict = {}
    for label, w in windows:
        seg = [h for _, h in trailing_draw_history(hits_seq, w, draw_dates)]
        expected = min(w, len(draw_dates)) if draw_dates is not None else len(seg)
        out[label] = {
            "n": len(seg),
            "expected_n": expected,
            "missing_n": expected - len(seg),
            "coverage": round(len(seg) / expected, 4) if expected else 0.0,
            "n45": sum(1 for h in seg if h >= hi),
            "n50": sum(1 for h in seg if h >= vhi),
        }
    return out


def high_hit_frequency(
    hits_seq: list[tuple], hi: int = HIGH_HITS, draw_dates: list[str] | None = None
) -> dict:
    """Overall 45+ frequency over the full history.

    ``avg_gap_days`` = days / 45+count (≈ "on average one 45+ every N draws");
    ``draws_since_last`` = 0 if the most recent draw was a 45+, else the count of
    draws since (None if never). Both ``None`` when there are no 45+ days."""
    if draw_dates is not None:
        hits_seq = trailing_draw_history(hits_seq, len(draw_dates), draw_dates)
    hits = [h for _, h in hits_seq]
    n = len(hits)
    n45 = sum(1 for h in hits if h >= hi)
    avg_gap = round(n / n45, 1) if n45 else None
    draws_since_last = None
    axis_indices = {d: i for i, d in enumerate(draw_dates or [])}
    for i, (d, h) in enumerate(reversed(hits_seq)):
        if h >= hi:
            draws_since_last = (
                len(draw_dates) - 1 - axis_indices[d] if draw_dates is not None else i
            )
            break
    return {
        "n_days": n,
        "n45": n45,
        "base_rate": round(n45 / n, 4) if n else 0.0,
        "avg_gap_days": avg_gap,
        "draws_since_last": draws_since_last,
    }


def recent_trend(
    hits_seq: list[tuple],
    short: int = TREND_SHORT,
    long: int = TREND_LONG,
    eps: float = TREND_EPS,
    pool_size: int = POOL_SIZE,
    draw_dates: list[str] | None = None,
) -> dict:
    """Recent form: mean rate over last ``short`` draws vs last ``long`` draws.

    ``arrow`` is 📈 (recently hotter than its monthly form) / 📉 / → (flat).
    DESCRIPTIVE only — recent form does not predict the next draw."""
    trend = windowed_hit_trend(
        [(d, h, pool_size) for d, h in hits_seq], short, long, eps, draw_dates
    )
    return {
        "arrow": trend["direction"],
        "rate_short": trend["rate_short"],
        "rate_long": trend["rate_long"],
        "delta": trend["delta"],
        "n_short": trend["n_short"],
        "n_long": trend["n_long"],
    }


def next_period_high_prob(pool_size: int = POOL_SIZE, hi: int = HIGH_HITS) -> float:
    """Honest i.i.d. next-draw P(hits ≥ ``hi``) for a fixed size-``pool_size`` pool.

    This is the *only* honest "下期大概率": a constant hypergeometric base rate
    that does NOT depend on the method's recent heat."""
    return hyper_tail(hi, pool_size)


# --------------------------------------------------------------------------- #
# Request 1 — 45+ windowed-frequency tracker (bucketed week / 2-week / month)  #
# --------------------------------------------------------------------------- #
def _method_entry(
    method: str, seq: list[tuple], windows: tuple, draw_dates: list[str] | None = None
) -> dict:
    freq = high_hit_frequency(seq, draw_dates=draw_dates)
    return {
        "method": method,
        "category": _category_of(method),
        "windows": windowed_high_counts(seq, windows, draw_dates=draw_dates),
        "n45": freq["n45"],
        "n50": sum(1 for _, h in seq if h >= VERY_HIGH_HITS),
        "n_days": freq["n_days"],
        "avg_gap_days": freq["avg_gap_days"],
        "base_rate": freq["base_rate"],
        "draws_since_last": freq["draws_since_last"],
        "trend": recent_trend(seq, draw_dates=draw_dates),
    }


def build_high_hit_window_tracking(
    per_day: Panel,
    dates: list[str],
    today_methods: set[str] | None = None,
    windows: tuple = WINDOWS,
    multi: int = MULTI,
    max_per_bucket: int = 12,
    draw_dates: list[str] | None = None,
) -> dict:
    """Assemble the 45+ windowed-frequency block.

    For every method that cleared 45% at least once in ``dates`` (optionally
    restricted to ``today_methods`` so the picks are actionable today), compute
    its windowed 45+/50+ counts, overall frequency (avg gap) and recent-form
    trend. Then bucket by window, ranking the methods that cleared 45% **most
    frequently within that window** (week / 2-week / month). Descriptive only."""
    hist = method_hit_history(per_day, dates)
    universe = [m for m in hist if (today_methods is None or m in today_methods)]
    axis = dates if draw_dates is None else draw_dates
    entries = [_method_entry(m, hist[m], windows, axis) for m in universe]
    entries = [e for e in entries if e["n45"] > 0]

    buckets: dict[str, list[dict]] = {}
    for label, _w in windows:
        ranked = sorted(
            (e for e in entries if e["windows"][label]["n45"] >= 1),
            key=lambda e: (
                -e["windows"][label]["n45"],
                -e["windows"][label]["n50"],
                -e["base_rate"],
                e["avg_gap_days"] if e["avg_gap_days"] is not None else 1e9,
                e["method"],
            ),
        )
        buckets[label] = ranked[:max_per_bucket]

    return {
        "windows": [{"label": label, "n": w} for label, w in windows],
        "multi": multi,
        "next_period_high_prob": round(next_period_high_prob(), 6),
        "next_period_veryhigh_prob": round(next_period_high_prob(hi=VERY_HIGH_HITS), 6),
        "n_tracked": len(entries),
        "buckets": buckets,
    }


# --------------------------------------------------------------------------- #
# Request 2 — AG per-quantile tracker (WE / TFT / DirectTabular)              #
# --------------------------------------------------------------------------- #
def _quantile_label(method: str, prefix: str) -> str:
    """``AG_WeightedEnsemble_q0.8`` -> ``q0.8`` (prefix == ``AG_WeightedEnsemble_``)."""
    return method[len(prefix) :] if method.startswith(prefix) else method


def build_quantile_tracking(
    per_day: Panel,
    dates: list[str],
    today_pools: dict[str, set[int]],
    families: tuple = AG_FAMILIES,
    windows: tuple = WINDOWS,
    draw_dates: list[str] | None = None,
) -> dict:
    """Per-family (WE / TFT / DirectTabular) per-quantile 45+ tracking.

    For each family, every quantile row gets its full-history 45+/50+ counts,
    windowed counts, frequency and recent-form trend. The quantile with the most
    45+ over the whole history is flagged ``long_term_high_freq`` (the user's
    "长期高频率多次45+的分位"), and a single ``recommended`` quantile is chosen for
    today — hottest recent form, tie-broken by historical 45+ frequency — carrying
    today's actual 20-number pool. Descriptive: expected rate is still 25%."""
    hist = method_hit_history(per_day, dates)
    out_families: list[dict] = []
    for fam, prefix in families:
        quantiles: list[dict] = []
        for method in sorted(m for m in hist if m.startswith(prefix)):
            seq = hist[method]
            e = _method_entry(
                method, seq, windows, dates if draw_dates is None else draw_dates
            )
            e["quantile"] = _quantile_label(method, prefix)
            e["has_today"] = method in today_pools
            quantiles.append(e)
        if not quantiles:
            continue
        long_term = max(
            quantiles,
            key=lambda e: (e["n45"], e["n50"], -(e["avg_gap_days"] or 1e9)),
        )
        # Daily pick: prefer a quantile we can actually play today, hottest recent
        # form, tie-broken by historical 45+ count (frequency).
        playable = [e for e in quantiles if e["has_today"]] or quantiles
        rec = max(
            playable,
            key=lambda e: (
                e["trend"]["rate_short"]
                if e["trend"]["rate_short"] is not None
                else -1.0,
                e["n45"],
                -(e["avg_gap_days"] or 1e9),
            ),
        )
        recommended = {
            "method": rec["method"],
            "quantile": rec["quantile"],
            "n45": rec["n45"],
            "avg_gap_days": rec["avg_gap_days"],
            "trend": rec["trend"],
            "pool": sorted(today_pools.get(rec["method"], set())),
        }
        out_families.append(
            {
                "family": fam,
                "n_quantiles": len(quantiles),
                "quantiles": sorted(
                    quantiles,
                    key=lambda e: (-e["n45"], -e["n50"], e["quantile"]),
                ),
                "long_term_high_freq": {
                    "method": long_term["method"],
                    "quantile": long_term["quantile"],
                    "n45": long_term["n45"],
                    "n50": long_term["n50"],
                    "avg_gap_days": long_term["avg_gap_days"],
                },
                "recommended": recommended,
            }
        )

    return {
        "windows": [{"label": label, "n": w} for label, w in windows],
        "next_period_high_prob": round(next_period_high_prob(), 6),
        "families": out_families,
    }


# --------------------------------------------------------------------------- #
# Render — 45+ windowed-frequency section                                     #
# --------------------------------------------------------------------------- #
def _trend_cell(tr: dict) -> str:
    if tr.get("rate_short") is None or tr.get("delta") is None:
        return "— (窗口缺报)"
    return f"{tr.get('arrow', '→')} {tr.get('rate_short', 0):.0%}(Δ{tr.get('delta', 0):+.0%})"


def _gap_str(e: dict) -> str:
    g = e.get("avg_gap_days")
    return f"约{g:.0f}个已观测期/次" if g else "—"


def render_high_hit_window_md(block: dict, top: int = 10) -> list[str]:
    """Markdown for the 45+ windowed-frequency tracker (list of lines)."""
    p45 = block.get("next_period_high_prob", 0.0)
    p50 = block.get("next_period_veryhigh_prob", 0.0)
    multi = block.get("multi", MULTI)
    n_tracked = block.get("n_tracked", 0)
    md = [
        "## 🎯 45+ 命中方法追踪 — 按近1周/2周/1月最频繁 (描述性)\n",
        f"> 统计每个方法清过 **45%+ (≥9/20)** 的频率, 按**近1周(7)/近2周(14)/近1月(30)** "
        f"内 45+ 次数分桶排名 (含 50%+=≥10/20 计数)。窗口按完整开奖期轴，缺报不计零、不补旧期；"
        f"覆盖为已观测期/窗口开奖期。并给出*频率*(每多少已观测期一次 45+) 与 "
        f"*下期概率*。⚠️ **诚实**: KL8≈i.i.d. Bernoulli(0.25), 单个 size-20 池**下期** "
        f"清 45% 的概率 = **{p45:.2%}** (i.i.d. 基线), 清 50% = **{p50:.2%}** — "
        f"**不因近期热而升高** (高命中次日回落≈25%, E106/E108)。'最频繁'是历史描述, "
        f"≥{multi}次/周本身就是 i.i.d. 抖动, 不预测明天。当前共 **{n_tracked}** 个方法"
        f"历史上清过 45%。\n",
    ]
    for label, _w in [(w["label"], w["n"]) for w in block.get("windows", [])]:
        rows = block.get("buckets", {}).get(label, [])
        md.append(f"### {label}最频繁清 45% 的方法\n")
        if not rows:
            md.append("(本窗口内暂无方法清过 45%)\n")
            continue
        md.append(
            "| # | 方法 | 类别 | 本窗45+ | 本窗50+ | 覆盖 | 历史45+/天数 | 频率(平均) | 趋势 | 下期45%概率 |"
        )
        md.append(
            "|---|------|------|------:|------:|------|------|------|------|------:|"
        )
        for i, e in enumerate(rows[:top], 1):
            wc = e["windows"][label]
            multi_mark = " 🔁" if wc["n45"] >= multi else ""
            md.append(
                f"| {i} | {e['method'][:34]}{multi_mark} | {e['category']} | "
                f"{wc['n45']} | {wc['n50']} | {wc['n']}/{wc.get('expected_n', wc['n'])} | {e['n45']}/{e['n_days']} | "
                f"{_gap_str(e)} | {_trend_cell(e['trend'])} | {p45:.1%} |"
            )
        md.append("")
    md.append(
        "> 🔁 = 该窗口内 ≥2 次 45+ (用户关注的'多次命中')。'下期45%概率'对所有方法相同 "
        "(=i.i.d. 基线), 因为热度不预测明天 — 这一列恰好说明'频繁 45+'是事后描述, "
        "不是可事前兑现的优势。\n"
    )
    return md


# --------------------------------------------------------------------------- #
# Render — AG per-quantile section                                            #
# --------------------------------------------------------------------------- #
def render_quantile_tracking_md(block: dict, top_q: int = 10) -> list[str]:
    """Markdown for the AG per-quantile high-hit tracker (list of lines)."""
    p45 = block.get("next_period_high_prob", 0.0)
    fams = block.get("families", [])
    md = [
        "## 📊 AG 分位高命中追踪 — WeightedEnsemble / TFT / DirectTabular 各分位 (描述性)\n",
        "> 直接追踪 `predictions.csv` 里 **WeightedEnsemble / TemporalFusionTransformer / "
        "DirectTabular** 的每个分位 (q0.1..q0.9, qmean) 长期清 **45%+ (≥9/20)** 的情况, "
        "标出**长期高频率多次 45+ 的分位**, 并给当日各族一个**诚实推荐分位** (近况最热, "
        f"频率次之)。⚠️ 各分位下期清 45% 概率均 = **{p45:.2%}** (i.i.d., E109 已确认分位组合"
        "无前向 edge); 推荐=近况/历史频率最优的*候选*, **非** >25% 期望命中率的承诺。\n",
    ]
    if not fams:
        md.append("(今日无 AG 分位数据)\n")
        return md
    for f in fams:
        lt = f["long_term_high_freq"]
        rec = f["recommended"]
        md.append(f"### {f['family']} — {f['n_quantiles']} 个分位\n")
        md.append(
            f"- 🏅 **长期高频 45+ 分位**: `{lt['quantile']}` — 历史 **{lt['n45']}×45+** "
            f"({lt['n50']}×50+), 平均 "
            + (f"约{lt['avg_gap_days']:.0f}天/次" if lt["avg_gap_days"] else "—")
            + "。"
        )
        rec_gap = f"约{rec['avg_gap_days']:.0f}天/次" if rec["avg_gap_days"] else "—"
        pool_str = (
            ", ".join(str(n) for n in rec["pool"])
            if rec["pool"]
            else "(今日无此分位池)"
        )
        md.append(
            f"- 🎯 **今日推荐分位**: `{rec['quantile']}` "
            f"(近况 {_trend_cell(rec['trend'])}, "
            f"历史 {rec['n45']}×45+ {rec_gap})"
        )
        md.append(f"  - 池(20号): `{pool_str}`")
        md.append("")
        md.append(
            "| 分位 | 历史45+ | 50+ | 频率(平均) | 近1周45+ | 近1月45+ | 趋势 | 下期45%概率 |"
        )
        md.append("|------|------:|----:|------|------:|------:|------|------:|")
        wk_label = block["windows"][0]["label"]
        mo_label = block["windows"][-1]["label"]
        for e in f["quantiles"][:top_q]:
            md.append(
                f"| {e['quantile']} | {e['n45']} | {e['n50']} | {_gap_str(e)} | "
                f"{e['windows'][wk_label]['n45']} | {e['windows'][mo_label]['n45']} | "
                f"{_trend_cell(e['trend'])} | {p45:.1%} |"
            )
        md.append("")
    return md
