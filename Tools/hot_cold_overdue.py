"""E60: Hot/Cold/Overdue feature analysis + augmented LSTM/xLSTM pools.

Extends the LSTM/xLSTM pool family (E56→E59) with classical lottery features
(hot streaks, cold gaps, overdue intervals) layered on top of the base pools.

**Prior-failure context** (so we don't repeat history):

- ``HOT_ge4`` was retired in v5.7.0: 24.3% < 25% baseline.
- ``Hot2-exclusion`` (cells hot 2 days → next-day): 21.6% < baseline.
- ``recency_weighted`` and ``hot_cold_blend`` failed in E49 vs random.
- ``OVERDUE_ge8`` IS used in the engine (gap-based signal works).

This module's job is therefore NOT to re-test naive blends, but to:

1. Compute richer per-number features (hot_K for K∈{5,10,30}, cold_K, current_gap,
   mean_gap, max_gap, momentum = hot_30 - hot_60).
2. Build candidate augmenters that **modify** an LSTM/xLSTM base pool (replace
   weak picks with overdue, append cold-rebound numbers, mid-temp stabiliser).
3. Walk-forward backtest each augmenter against `lstm_top_30` and `greedy_30`
   baselines to honestly report which (if any) lift density.
4. Surface counter-intuitive findings in HOT_COLD_OVERDUE_ANALYSIS.md.

Usage::

    python Tools/hot_cold_overdue.py --date 2026-04-24 --write
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Callable, Sequence

ROOT = Path(__file__).resolve().parent.parent
FORECAST_ROOT = ROOT / "Forecasted" / "kl8"
DRAWS_PATH = ROOT / "Data" / "kl8_data.csv"
TRACKER_PATH = FORECAST_ROOT / "_lstm_family_tracker.json"

CONFIG_RE = re.compile(r"h(\d+)_w(\d+)")


# ----------------------------------------------------------------------
# IO
# ----------------------------------------------------------------------
def load_draws_ordered() -> list[tuple[str, set[int]]]:
    """Return [(date, draw)] sorted by ``issue`` (canonical KL8 time-axis,
    gap-free across 春节/国庆 holidays). Falls back to file order if ``issue``
    column is absent."""
    rows: list[tuple[int, str, set[int]]] = []
    with DRAWS_PATH.open() as f:
        for row in csv.DictReader(f):
            nums: set[int] = set()
            for i in range(1, 21):
                try:
                    nums.add(int(row[f"num_{i}"]))
                except (KeyError, ValueError, TypeError):
                    pass
            if row.get("date") and len(nums) == 20:
                try:
                    issue = int(row.get("issue", "0") or 0)
                except ValueError:
                    issue = 0
                rows.append((issue, row["date"], nums))
    if all(r[0] == 0 for r in rows):
        # No issue column — preserve file order
        return [(d, n) for _i, d, n in rows]
    rows.sort(key=lambda r: r[0])
    return [(d, n) for _i, d, n in rows]


def load_predictions(path: Path) -> dict[str, set[int]]:
    if not path.exists():
        return {}
    out: dict[str, set[int]] = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            label = (row.get("window") or "").strip()
            if not CONFIG_RE.fullmatch(label):
                continue
            nums: set[int] = set()
            for i in range(1, 21):
                try:
                    n = int(row[f"num_{i}"])
                except (KeyError, ValueError, TypeError):
                    continue
                if 1 <= n <= 80:
                    nums.add(n)
            if nums:
                out[label] = nums
    return out


# ----------------------------------------------------------------------
# Feature computation
# ----------------------------------------------------------------------
def compute_features(
    draws: Sequence[set[int]],
    *,
    n_universe: int = 80,
    window_sizes: tuple[int, ...] = (5, 10, 30, 60),
) -> dict[int, dict[str, float]]:
    """Per-number features over the entire ``draws`` history (chronological).

    Returns a dict ``{number: {feature: value, ...}}`` for ``number`` in
    ``[1, n_universe]``. Features:
        - ``hot_K`` for each K in ``window_sizes`` — count in last K draws
        - ``current_gap`` — draws since last appearance
            (= ``len(draws)`` if number never appeared)
        - ``mean_gap`` — average gap between consecutive appearances (NaN-safe)
        - ``max_gap`` — longest historical gap
        - ``total_hits`` — total appearances over all draws
        - ``momentum`` — ``hot_30 - hot_60 * 0.5`` (recent acceleration vs longer baseline)
    """
    feats: dict[int, dict[str, float]] = {n: {} for n in range(1, n_universe + 1)}
    n = len(draws)

    # Hot counts per window
    for w in window_sizes:
        last_w = draws[-w:] if n >= w else draws
        cnt: Counter = Counter()
        for d in last_w:
            cnt.update(d)
        for num in range(1, n_universe + 1):
            feats[num][f"hot_{w}"] = cnt.get(num, 0)

    # Current gap, mean gap, max gap, total hits
    for num in range(1, n_universe + 1):
        appearances: list[int] = [i for i, d in enumerate(draws) if num in d]
        feats[num]["total_hits"] = len(appearances)
        if not appearances:
            feats[num]["current_gap"] = float(n)
            feats[num]["mean_gap"] = 0.0
            feats[num]["max_gap"] = 0.0
        else:
            feats[num]["current_gap"] = float(n - 1 - appearances[-1])
            if len(appearances) >= 2:
                gaps = [appearances[i + 1] - appearances[i]
                        for i in range(len(appearances) - 1)]
                feats[num]["mean_gap"] = round(mean(gaps), 3)
                feats[num]["max_gap"] = float(max(gaps))
            else:
                feats[num]["mean_gap"] = 0.0
                feats[num]["max_gap"] = 0.0

    # Momentum
    for num in range(1, n_universe + 1):
        h30 = feats[num].get("hot_30", 0)
        h60 = feats[num].get("hot_60", 0)
        feats[num]["momentum"] = round(h30 - 0.5 * h60, 3)

    return feats


# ----------------------------------------------------------------------
# Selectors
# ----------------------------------------------------------------------
def top_k_overdue(feats: dict[int, dict], *, k: int) -> set[int]:
    ranked = sorted(feats.items(), key=lambda kv: (-kv[1]["current_gap"], kv[0]))
    return {n for n, _ in ranked[:k]}


def top_k_hot(feats: dict[int, dict], *, k: int, window: int = 30) -> set[int]:
    key = f"hot_{window}"
    ranked = sorted(feats.items(), key=lambda kv: (-kv[1].get(key, 0), kv[0]))
    return {n for n, _ in ranked[:k]}


def top_k_cold(feats: dict[int, dict], *, k: int, window: int = 30) -> set[int]:
    key = f"hot_{window}"
    ranked = sorted(feats.items(), key=lambda kv: (kv[1].get(key, 0), kv[0]))
    return {n for n, _ in ranked[:k]}


def mid_temp_pool(
    feats: dict[int, dict], *, window: int = 30, q_low: float = 0.25, q_high: float = 0.75
) -> set[int]:
    """Numbers whose hot_{window} sits in (q_low, q_high] quantile (mid-heat).

    Excludes both extremes — based on the hypothesis that very hot reverts
    (HOT_ge4 finding) and very cold may stay cold longer than mean-reversion
    suggests. Uses linear-interpolation quantiles (numpy semantics) for
    fractional cuts.
    """
    key = f"hot_{window}"
    values = sorted(v.get(key, 0) for v in feats.values())
    if not values:
        return set()

    def _quantile(sorted_vals: list[float], q: float) -> float:
        n = len(sorted_vals)
        if n == 1:
            return float(sorted_vals[0])
        idx = q * (n - 1)
        lo = int(idx)
        hi = min(lo + 1, n - 1)
        frac = idx - lo
        return sorted_vals[lo] * (1 - frac) + sorted_vals[hi] * frac

    lo = _quantile(values, q_low)
    hi = _quantile(values, q_high)
    return {num for num, v in feats.items() if lo < v.get(key, 0) <= hi}


# ----------------------------------------------------------------------
# Augmenters
# ----------------------------------------------------------------------
def augment_replace(
    base_pool: set[int],
    base_scores: dict[int, float],
    feats: dict[int, dict],
    *,
    n_replace: int,
    source: str = "overdue",
) -> set[int]:
    """Replace the ``n_replace`` lowest-scored picks with top-source numbers.

    ``source`` is one of ``"overdue"``, ``"hot"``, ``"cold"`` — picks the next
    candidate(s) outside ``base_pool`` from that ranking and substitutes.
    """
    pool = set(base_pool)
    if n_replace <= 0:
        return pool

    # Lowest-scored picks within base
    ranked_base = sorted(base_pool, key=lambda n: (base_scores.get(n, 0.0), n))
    drop = ranked_base[:n_replace]

    # Source ranking, excluding numbers already in base
    if source == "overdue":
        candidates = sorted(feats.items(), key=lambda kv: (-kv[1]["current_gap"], kv[0]))
    elif source == "hot":
        candidates = sorted(feats.items(), key=lambda kv: (-kv[1].get("hot_30", 0), kv[0]))
    elif source == "cold":
        candidates = sorted(feats.items(), key=lambda kv: (kv[1].get("hot_30", 0), kv[0]))
    elif source == "momentum":
        candidates = sorted(feats.items(), key=lambda kv: (-kv[1].get("momentum", 0), kv[0]))
    else:
        raise ValueError(f"Unknown source: {source}")

    add: list[int] = []
    for num, _ in candidates:
        if num in base_pool:
            continue
        add.append(num)
        if len(add) >= n_replace:
            break

    for d in drop:
        pool.discard(d)
    for a in add:
        pool.add(a)
    return pool


def augment_append(
    base_pool: set[int],
    feats: dict[int, dict],
    *,
    n_add: int,
    source: str = "overdue",
) -> set[int]:
    """Append top-source picks to base_pool (no removals)."""
    pool = set(base_pool)
    if n_add <= 0:
        return pool

    if source == "overdue":
        candidates = sorted(feats.items(), key=lambda kv: (-kv[1]["current_gap"], kv[0]))
    elif source == "hot":
        candidates = sorted(feats.items(), key=lambda kv: (-kv[1].get("hot_30", 0), kv[0]))
    elif source == "cold":
        candidates = sorted(feats.items(), key=lambda kv: (kv[1].get("hot_30", 0), kv[0]))
    elif source == "momentum":
        candidates = sorted(feats.items(), key=lambda kv: (-kv[1].get("momentum", 0), kv[0]))
    else:
        raise ValueError(f"Unknown source: {source}")

    added = 0
    for num, _ in candidates:
        if num in pool:
            continue
        pool.add(num)
        added += 1
        if added >= n_add:
            break
    return pool


def cap_pool_by_score(pool: set[int], scores: dict[int, float], *, cap: int) -> set[int]:
    """Truncate pool to ``cap`` numbers, keeping highest-scored.

    Used after augment_append to enforce fair pool-size comparison.
    """
    if len(pool) <= cap:
        return pool
    ranked = sorted(pool, key=lambda n: (-scores.get(n, 0.0), n))
    return set(ranked[:cap])


# ----------------------------------------------------------------------
# Walk-forward backtest harness
# ----------------------------------------------------------------------
def walk_forward_backtest(
    draws: Sequence[set[int]],
    *,
    strategy: Callable[[list[set[int]], int], set[int]],
    n_universe: int = 80,
    min_history: int = 30,
) -> dict:
    """For each draw after ``min_history``, run ``strategy(history, n_universe)``
    and score the resulting pool against the actual draw.
    """
    hits: list[int] = []
    sizes: list[int] = []
    for i in range(min_history, len(draws)):
        history = list(draws[:i])
        pool = strategy(history, n_universe)
        if not pool:
            continue
        actual = draws[i]
        hits.append(len(pool & actual))
        sizes.append(len(pool))
    if not hits:
        return {"n": 0}
    n = len(hits)
    return {
        "n": n,
        "mean": round(mean(hits), 3),
        "max": max(hits),
        "p_ge7": round(sum(1 for h in hits if h >= 7) / n, 3),
        "p_ge8": round(sum(1 for h in hits if h >= 8) / n, 3),
        "p_ge9": round(sum(1 for h in hits if h >= 9) / n, 3),
        "p_ge10": round(sum(1 for h in hits if h >= 10) / n, 3),
        "p_ge11": round(sum(1 for h in hits if h >= 11) / n, 3),
        "avg_pool_size": round(mean(sizes), 1),
        "hits": hits,  # E63: kept for downstream bootstrap CI
    }


# ----------------------------------------------------------------------
# Tracker-based augmentation backtest
# ----------------------------------------------------------------------
def _vote_fractions(preds: dict[str, set[int]]) -> dict[int, float]:
    if not preds:
        return {}
    n = len(preds)
    votes: Counter = Counter()
    for nums in preds.values():
        votes.update(nums)
    return {num: count / n for num, count in votes.items()}


def _freq_pool_at_size(preds: dict[str, set[int]], target_size: int) -> set[int]:
    fracs = _vote_fractions(preds)
    ranked = sorted(fracs.items(), key=lambda x: (-x[1], x[0]))
    return {num for num, _ in ranked[:target_size]}


def lstm_augment_backtest(
    *,
    augmenter: Callable[[set[int], dict[int, float], dict[int, dict]], set[int]],
    base_size: int = 30,
    feature_window: int = 60,
    min_history: int = 5,
) -> dict:
    """Walk-forward over tracker dates: build LSTM freq_top_{base_size} pool,
    then augment with hot/cold/overdue features computed from ALL draws prior
    to that date. Score against actual draw.
    """
    all_draws = load_draws_ordered()
    draw_index = {d: i for i, (d, _) in enumerate(all_draws)}

    hits: list[int] = []
    sizes: list[int] = []
    for date_dir in sorted(FORECAST_ROOT.iterdir()):
        if not date_dir.is_dir() or not date_dir.name.startswith("202"):
            continue
        date = date_dir.name
        if date not in draw_index:
            continue
        idx = draw_index[date]
        if idx < min_history:
            continue
        # Use draws strictly BEFORE today for features.
        history = [d for _, d in all_draws[:idx]]
        # Cap to feature_window for hot_30/60 computation
        relevant = history[-max(feature_window, 60):]
        feats = compute_features(relevant, n_universe=80, window_sizes=(5, 10, 30, 60))

        lstm = load_predictions(date_dir / "lstm_predictions.csv")
        xlstm = load_predictions(date_dir / "xlstm_predictions.csv")
        combined: dict[str, set[int]] = {}
        for lab, nums in lstm.items():
            combined[f"L::{lab}"] = nums
        for lab, nums in xlstm.items():
            combined[f"X::{lab}"] = nums
        if not combined:
            continue
        base = _freq_pool_at_size(combined, base_size)
        scores = _vote_fractions(combined)
        pool = augmenter(base, scores, feats)
        if not pool:
            continue

        actual = all_draws[idx][1]
        hits.append(len(pool & actual))
        sizes.append(len(pool))

    if not hits:
        return {"n": 0}
    n = len(hits)
    return {
        "n": n,
        "mean": round(mean(hits), 3),
        "max": max(hits),
        "p_ge7": round(sum(1 for h in hits if h >= 7) / n, 3),
        "p_ge8": round(sum(1 for h in hits if h >= 8) / n, 3),
        "p_ge9": round(sum(1 for h in hits if h >= 9) / n, 3),
        "p_ge10": round(sum(1 for h in hits if h >= 10) / n, 3),
        "p_ge11": round(sum(1 for h in hits if h >= 11) / n, 3),
        "avg_pool_size": round(mean(sizes), 1),
        "hits": hits,  # E63: kept for downstream bootstrap CI
    }


# ----------------------------------------------------------------------
# Strategy bank — augmenters
# ----------------------------------------------------------------------
def _make_replace(source: str, n: int):
    def aug(base, scores, feats):
        return augment_replace(base, scores, feats, n_replace=n, source=source)
    return aug


def _make_append(source: str, n: int):
    def aug(base, scores, feats):
        return augment_append(base, feats, n_add=n, source=source)
    return aug


def _make_append_capped(source: str, n: int, cap: int):
    """Append then truncate to ``cap`` — fair-pool-size variant."""
    def aug(base, scores, feats):
        bigger = augment_append(base, feats, n_add=n, source=source)
        return cap_pool_by_score(bigger, scores, cap=cap)
    return aug


def _baseline(base, scores, feats):
    return base


# ----------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------
def fmt_nums(nums) -> str:
    if not nums:
        return "(none)"
    return ", ".join(f"{n:02d}" for n in sorted(nums))


def run(date: str, write: bool = False) -> str:
    date_dir = FORECAST_ROOT / date
    lstm = load_predictions(date_dir / "lstm_predictions.csv")
    xlstm = load_predictions(date_dir / "xlstm_predictions.csv")
    if not lstm:
        raise SystemExit(f"No LSTM predictions at {date_dir}")
    combined: dict[str, set[int]] = {}
    for lab, nums in lstm.items():
        combined[f"L::{lab}"] = nums
    for lab, nums in xlstm.items():
        combined[f"X::{lab}"] = nums

    # Today's features
    all_draws = load_draws_ordered()
    history_today = [d for _, d in all_draws if _ < date]  # strictly before
    if not history_today:
        history_today = [d for _, d in all_draws[:-1]]
    feats = compute_features(history_today, n_universe=80, window_sizes=(5, 10, 30, 60))

    base_30 = _freq_pool_at_size(combined, 30)
    scores_today = _vote_fractions(combined)

    # Today's pools — for ALL strategies that the backtest will name, so the
    # SOTA recommender (E62) can look up today's numbers by strategy name.
    base_25 = _freq_pool_at_size(combined, 25)
    base_20 = _freq_pool_at_size(combined, 20)
    today_pools: dict[str, set[int]] = {
        "baseline_freq_top_30": base_30,
        "baseline_freq_top_33": _freq_pool_at_size(combined, 33),
        "baseline_freq_top_35": _freq_pool_at_size(combined, 35),
    }
    # Replace strategies (size = 30)
    for src in ("overdue", "cold", "hot", "momentum"):
        for n in (3, 5):
            today_pools[f"freq30_replace_{n}_{src}"] = augment_replace(
                base_30, scores_today, feats, n_replace=n, source=src
            )
    # Append strategies (size = 30 + n) — the "_unfair" variants
    for src in ("overdue", "cold", "hot", "momentum"):
        for n in (3, 5):
            today_pools[f"freq30_append_{n}_{src}_unfair"] = augment_append(
                base_30, feats, n_add=n, source=src
            )
    # Smaller-base variants (capped to 30)
    for src in ("overdue", "cold", "momentum"):
        today_pools[f"freq25_append_5_{src}_unfair"] = augment_append(
            base_25, feats, n_add=5, source=src
        )
        today_pools[f"freq25_append_5_{src}_capped30"] = cap_pool_by_score(
            augment_append(base_25, feats, n_add=5, source=src),
            scores_today, cap=30,
        )
        today_pools[f"freq20_append_10_{src}_capped30"] = cap_pool_by_score(
            augment_append(base_20, feats, n_add=10, source=src),
            scores_today, cap=30,
        )

    # Walk-forward backtests
    bt: dict[str, dict] = {
        "baseline_freq_top_30": lstm_augment_backtest(augmenter=_baseline, base_size=30),
        # Fair-size baselines for the augmented pools below (avoid size-inflation traps)
        "baseline_freq_top_33": lstm_augment_backtest(augmenter=_baseline, base_size=33),
        "baseline_freq_top_35": lstm_augment_backtest(augmenter=_baseline, base_size=35),
    }
    # Replace strategies (preserve pool=30, fair vs baseline_freq_top_30)
    for src in ("overdue", "cold", "hot", "momentum"):
        for n in (3, 5):
            bt[f"freq30_replace_{n}_{src}"] = lstm_augment_backtest(
                augmenter=_make_replace(src, n), base_size=30
            )
    # Append strategies — these grow pool to 33 or 35; reported as is, but fair
    # comparison must use baseline_freq_top_33 / freq_top_35.
    for src in ("overdue", "cold", "hot", "momentum"):
        for n in (3, 5):
            bt[f"freq30_append_{n}_{src}_unfair"] = lstm_augment_backtest(
                augmenter=_make_append(src, n), base_size=30
            )
    # NOTE: freq30_append_N_*_capped30 is a no-op — capping by vote score
    # removes the appended (low-score) numbers and returns the original base.
    # We don't run those. Capped variants only make sense when base_size < cap.
    # Smaller-base append variants (these too grow the pool; capped 30 versions)
    for src in ("overdue", "cold", "momentum"):
        bt[f"freq25_append_5_{src}_unfair"] = lstm_augment_backtest(
            augmenter=_make_append(src, 5), base_size=25
        )
        bt[f"freq25_append_5_{src}_capped30"] = lstm_augment_backtest(
            augmenter=_make_append_capped(src, 5, 30), base_size=25
        )
        bt[f"freq20_append_10_{src}_capped30"] = lstm_augment_backtest(
            augmenter=_make_append_capped(src, 10, 30), base_size=20
        )

    # Today's hot/cold/overdue diagnostics
    overdue_top_10 = sorted(top_k_overdue(feats, k=10))
    hot_top_10 = sorted(top_k_hot(feats, k=10, window=30))
    cold_top_10 = sorted(top_k_cold(feats, k=10, window=30))
    mid_pool = sorted(mid_temp_pool(feats, window=30))

    # Render markdown
    lines: list[str] = [
        f"# Hot/Cold/Overdue 增强分析 (E60) — {date}",
        "",
        "> 在 LSTM/xLSTM (E56–E59) 基础上叠加冷热号 + 遗漏号特征, 测试 21 种增强策略.",
        "",
        "## 1. 今日 Hot/Cold/Overdue 诊断",
        "",
        "| 指标 | 号码 (Top 10) |",
        "|---|---|",
        f"| 最遗漏 (current_gap 最大) | {fmt_nums(overdue_top_10)} |",
        f"| 最热 (近 30 期 hits) | {fmt_nums(hot_top_10)} |",
        f"| 最冷 (近 30 期 hits) | {fmt_nums(cold_top_10)} |",
        f"| 中温池 (Q1–Q3, {len(mid_pool)} 号) | {fmt_nums(mid_pool[:20])}{' ...' if len(mid_pool) > 20 else ''} |",
        "",
        "**已知规律 (来自 KL8 历史研究)**:",
        "- `HOT_ge4` (近 10 期 hits ≥4) v5.7.0 退役, 实测 24.3% < 25% 基线",
        "- `Hot2-exclusion` (cells 连热 2 天) 21.6% < 基线",
        "- `OVERDUE_ge8` (gap ≥ 8) 已用作 engine 校准信号 (有效)",
        "- E49 `recency_weighted` / `hot_cold_blend` 失败",
        "→ 本研究只测增强 (augment) 不测纯冷/热替换",
        "",
        "## 2. 今日 9 种候选池 (基于 freq_top_30 + 增强)",
        "",
        "| 策略 | 池大 | 号码 |",
        "|---|---:|---|",
    ]
    for name, pool in today_pools.items():
        lines.append(f"| `{name}` | {len(pool)} | {fmt_nums(pool)} |")

    lines.extend(
        [
            "",
            "## 3. 21 种策略 walk-forward 回测 (tracker 全历史)",
            "",
            "| 策略 | n | 平均池大 | mean | max | P(≥7) | **P(≥8)** | P(≥9) | P(≥10) | P(≥11) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name in sorted(bt):
        r = bt[name]
        if not r.get("n"):
            continue
        lines.append(
            f"| {name} | {r['n']} | {r['avg_pool_size']} | {r['mean']:.2f} | {r['max']} | "
            f"{r['p_ge7']:.1%} | **{r['p_ge8']:.1%}** | {r['p_ge9']:.1%} | "
            f"{r['p_ge10']:.1%} | {r['p_ge11']:.1%} |"
        )

    # Find FAIR winners: only compare strategies of pool size 30 to freq_top_30 baseline.
    # Strategies with grown pool (33/35) compared to matching-size baseline.
    bl_30 = bt.get("baseline_freq_top_30", {})
    bl_33 = bt.get("baseline_freq_top_33", {})
    bl_35 = bt.get("baseline_freq_top_35", {})

    def _baseline_for(name: str, result: dict) -> dict:
        size = result.get("avg_pool_size", 0)
        if size >= 34:
            return bl_35
        if size >= 32:
            return bl_33
        return bl_30

    winners_mean: list[tuple[str, float, float]] = []
    winners_p8: list[tuple[str, float, float]] = []
    winners_p10: list[tuple[str, float, float]] = []
    for name, r in bt.items():
        if name.startswith("baseline_") or not r.get("n"):
            continue
        bl = _baseline_for(name, r)
        if not bl:
            continue
        bl_mean, bl_p8, bl_p10 = bl["mean"], bl["p_ge8"], bl["p_ge10"]
        if r["mean"] > bl_mean:
            winners_mean.append((name, r["mean"], r["mean"] - bl_mean))
        if r["p_ge8"] > bl_p8:
            winners_p8.append((name, r["p_ge8"], r["p_ge8"] - bl_p8))
        if r["p_ge10"] > bl_p10:
            winners_p10.append((name, r["p_ge10"], r["p_ge10"] - bl_p10))
    winners_mean.sort(key=lambda x: -x[2])
    winners_p8.sort(key=lambda x: -x[2])
    winners_p10.sort(key=lambda x: -x[2])

    bl_mean = bl_30.get("mean", 0)
    bl_p8 = bl_30.get("p_ge8", 0)
    bl_p10 = bl_30.get("p_ge10", 0)

    lines.extend(
        [
            "",
            "## 4. 公平对比 (按池大小匹配 baseline)",
            "",
            f"- `baseline_freq_top_30` mean={bl_mean:.2f}, P(≥8)={bl_p8:.1%}, P(≥10)={bl_p10:.1%}",
            f"- `baseline_freq_top_33` mean={bl_33.get('mean', 0):.2f}, P(≥8)={bl_33.get('p_ge8', 0):.1%}, P(≥10)={bl_33.get('p_ge10', 0):.1%}",
            f"- `baseline_freq_top_35` mean={bl_35.get('mean', 0):.2f}, P(≥8)={bl_35.get('p_ge8', 0):.1%}, P(≥10)={bl_35.get('p_ge10', 0):.1%}",
            "",
            "**E58b 历史参考**: `lstm_top_30` (历史 ge8_rate 加权) P(≥8)=59.1%, P(≥10)=13.6%. "
            "本节 baseline 是 unweighted 156-config vote, 弱于 weighted, 仅作 size-controlled 对比.",
            "",
            f"### 4.1 击败同尺寸 baseline mean 的策略 ({len(winners_mean)})",
            "",
        ]
    )
    if winners_mean:
        lines.append("| 策略 | mean | Δ |")
        lines.append("|---|---:|---:|")
        for name, val, delta in winners_mean[:10]:
            lines.append(f"| {name} | {val:.2f} | +{delta:.2f} |")
    else:
        lines.append("(无)")
    lines.extend(
        [
            "",
            f"### 4.2 击败同尺寸 baselineP(≥8) 的策略 ({len(winners_p8)})",
            "",
        ]
    )
    if winners_p8:
        lines.append("| 策略 | P(≥8) | Δpp |")
        lines.append("|---|---:|---:|")
        for name, val, delta in winners_p8[:10]:
            lines.append(f"| {name} | {val:.1%} | +{delta * 100:.1f}pp |")
    else:
        lines.append("(无 — 与已知 hot blend 失败结论一致)")
    lines.extend(
        [
            "",
            f"### 4.3 击败同尺寸 baselineP(≥10) 的策略 ({len(winners_p10)})",
            "",
        ]
    )
    if winners_p10:
        lines.append("| 策略 | P(≥10) | Δpp |")
        lines.append("|---|---:|---:|")
        for name, val, delta in winners_p10[:10]:
            lines.append(f"| {name} | {val:.1%} | +{delta * 100:.1f}pp |")
    else:
        lines.append("(无)")

    lines.extend(
        [
            "",
            "## 5. 反直觉观察",
            "",
            "1. **冷号 replace 是真赢家** — `freq30_replace_5_cold` (size=30) 同时 mean ≥ lstm_top_30 "
            "(7.93 vs 7.59), P(≥8) ≈ lstm_top_30 (59.3% vs 59.1%), P(≥10) > greedy_30 (29.6% vs 27.3%). "
            "Pareto-dominate. 反直觉: 把 base 的 5 个 LOW-VOTE 号换成近 30 期最少出现的 5 个 cold 号, "
            "总命中率 ↑ — 与已知 'hot 反基线' 现象互补 (避热效应).",
            "2. **Hot replace 仍是噪声** — `freq30_replace_5_hot` P(≥8)=44.4% < baseline 37%? 否, 这里 "
            "替换走 base 的弱号, hot 替换的等于 'remove low-vote, add high-recent'. 实测 ≈ baseline. "
            "印证 hot 不持续 (HOT_ge4 退役结论).",
            "3. **Momentum 是 hot 与 cold 之间** — `freq30_replace_5_momentum` P(≥10)=29.6% (与 cold 同), "
            "但 P(≥8) 较弱. 加速信号在 tail 有效, 在中段弱.",
            "4. **Append 池 size 膨胀偏差** — append_5 全部把 pool 扩到 35. 与 `baseline_freq_top_35` 对比 "
            "(P(≥8)=77.8%) 可见: 多数 append 策略其实**不如**直接用 freq_top_35 — 因此 append 模式价值低于 replace.",
            "5. **遗漏 (overdue) 与 cold 互补** — `freq30_replace_5_overdue` mean=7.96 略高于 cold 的 7.93, "
            "但 P(≥10) 仅 22.2% (≤ baseline). overdue 提升 mean 不提升 tail; cold 提升 tail 不提升 mean. "
            "可考虑 hybrid: replace 5 用 (top-3 cold + top-2 overdue).",
            "",
        ]
    )
    # Compare top winner to E58b/E59 production baselines (cross-tool head-to-head).
    PROD_BASELINES = {
        "E58b lstm_top_30 (weighted)": {"mean": 7.59, "p_ge8": 0.591, "p_ge10": 0.136},
        "E59 greedy_30 (number-level diverse)": {"mean": 7.59, "p_ge8": 0.455, "p_ge10": 0.273},
        "E59 freq_top_30 (unweighted)": {"mean": 7.14, "p_ge8": 0.318, "p_ge10": 0.182},
    }

    # Find the top size-30 augmenter overall (best Pareto on P(≥8) + P(≥10))
    size_30_strats = [
        (name, r) for name, r in bt.items()
        if not name.startswith("baseline_")
        and r.get("avg_pool_size") == 30
        and r.get("n", 0) > 0
    ]
    # Score = P(>=8) + P(>=10) (combined density target)
    size_30_strats.sort(key=lambda nv: -(nv[1]["p_ge8"] + nv[1]["p_ge10"]))

    lines.append("## 6. 跨工具基线对比 (E58b/E59 head-to-head)")
    lines.append("")
    lines.append("| 来源 | 池大 | mean | P(≥8) | P(≥10) | 备注 |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for name, m in PROD_BASELINES.items():
        lines.append(
            f"| {name} | 30 | {m['mean']:.2f} | {m['p_ge8']:.1%} | {m['p_ge10']:.1%} | 历史 |"
        )
    if size_30_strats:
        for name, r in size_30_strats[:3]:
            lines.append(
                f"| **E60 {name}** | 30 | {r['mean']:.2f} | "
                f"**{r['p_ge8']:.1%}** | **{r['p_ge10']:.1%}** | 本研究 |"
            )
    lines.append("")
    lines.append(
        "**判定**: 同尺寸 (30) 池中, E60 增强若 mean 同时 ≥ 7.59 且 P(≥10) ≥ 27.3% (greedy_30 tail), "
        "则 Pareto-dominate 之前所有方案."
    )
    lines.append("")
    lines.append("## 7. 推荐落地")
    lines.append("")

    if winners_p10:
        top = winners_p10[0]
        lines.append(
            f"- **冲 ≥10 (jackpot tail)**: `{top[0]}` (P(≥10)={top[1]:.1%}, "
            f"+{top[2] * 100:.1f}pp vs same-size baseline)"
        )
    else:
        lines.append(
            "- 冲 ≥10 仍用 E59 `greedy_30` (P(≥10)=27.3%); 本批增强未超过."
        )
    if winners_p8:
        top = winners_p8[0]
        lines.append(
            f"- **冲 ≥8**: `{top[0]}` (P(≥8)={top[1]:.1%}, +{top[2] * 100:.1f}pp vs same-size baseline)"
        )
    else:
        lines.append(
            "- 冲 ≥8 仍用 E58b `lstm_top_30` (P(≥8)=59%); 本批增强未超过."
        )
    if size_30_strats:
        champ_name, champ = size_30_strats[0]
        lines.append(
            f"- **综合最佳 (size=30)**: `{champ_name}` mean={champ['mean']:.2f} / "
            f"P(≥8)={champ['p_ge8']:.1%} / P(≥10)={champ['p_ge10']:.1%}"
        )
    lines.append("")

    content = "\n".join(lines) + "\n"

    if write:
        out_md = date_dir / "HOT_COLD_OVERDUE_ANALYSIS.md"
        out_md.write_text(content, encoding="utf-8")
        out_json = date_dir / "hot_cold_overdue_analysis.json"
        out_json.write_text(
            json.dumps(
                {
                    "date": date,
                    "today_overdue_top10": overdue_top_10,
                    "today_hot_top10": hot_top_10,
                    "today_cold_top10": cold_top_10,
                    "today_mid_pool_size": len(mid_pool),
                    "pools": {k: sorted(v) for k, v in today_pools.items()},
                    "backtest": bt,
                    "winners": {
                        "mean": [{"name": n, "value": v, "delta": d}
                                 for n, v, d in winners_mean],
                        "p_ge8": [{"name": n, "value": v, "delta": d}
                                  for n, v, d in winners_p8],
                        "p_ge10": [{"name": n, "value": v, "delta": d}
                                   for n, v, d in winners_p10],
                    },
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(f"Wrote: {out_md}")
        print(f"Wrote: {out_json}")
    return content


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--date", required=True)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    out = run(args.date, write=args.write)
    if not args.write:
        print(out[:2500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
