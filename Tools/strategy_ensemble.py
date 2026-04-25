"""E64: Strategy ensemble — combine top-K SOTA strategies for higher density.

Hypothesis: independent strategies (different optimization criteria) make
**different errors**. Ensembling via union/intersection/majority-vote may
Pareto-dominate the singles.

The ensemble takes a fixed list of strategy specs and, for each historical
date, builds each strategy's daily pool, combines them via the chosen method,
truncates to ``target_size``, and scores against actual draw.

3 ensemble methods tested:

1. **union_truncate** — union of all K pools, truncated to target_size by
   total vote count across the constituents
2. **intersection_pad** — intersection of all K pools, padded to target_size
   from the union if too small
3. **majority_vote** — numbers picked by ≥ ⌈K/2⌉ pools, padded similarly

Reuses primitives from E60/E61 (no new strategy logic).

Usage::

    python Tools/strategy_ensemble.py --date 2026-04-24 --write
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
FORECAST_ROOT = ROOT / "Forecasted" / "kl8"
TRACKER_PATH = FORECAST_ROOT / "_lstm_family_tracker.json"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Tools.hot_cold_overdue import (  # noqa: E402
    compute_features,
    load_draws_ordered,
    load_predictions,
    augment_replace,
)
from Tools.hybrid_replace_explorer import (  # noqa: E402
    augment_replace_hybrid,
    base_resolver,
    _build_lstm_weights,
)
from Tools.lstm_xlstm_pool_advanced import (  # noqa: E402
    greedy_complementarity_pool,
)


DEFAULT_TARGET_SIZE = 30


# ----------------------------------------------------------------------
# Strategy spec → builder closure
# ----------------------------------------------------------------------
def make_strategy_builder(base_name: str, recipe: dict[str, int]) -> Callable:
    """Return a closure that takes (combined, weights, feats) and returns the pool.

    Special builders (no replace step) are dispatched on ``base_name``:
    - ``"greedy_30"`` → E59 number-level greedy complementarity pool
    """
    if base_name == "greedy_30_native":
        def builder(combined, weights, feats):
            return greedy_complementarity_pool(combined, target_size=30, weights=weights)
        return builder

    def builder(combined, weights, feats):
        try:
            base, scores = base_resolver(base_name, combined, weights)
        except Exception:
            return set()
        return augment_replace_hybrid(base, scores, feats, recipe=recipe)
    return builder


# Known top strategies — refreshed in E66 (v4.18.0) after the wider N sweep
# discovered N=10 mixes Pareto-dominate the previous N=7 SOTA on weighted_top_30.
DEFAULT_STRATEGY_SPECS: list[tuple[str, dict[str, int]]] = [
    # name → (base, recipe)
    ("weighted_top_30__3c+6o", {"cold": 3, "overdue": 6}),     # E66: best mean 8.21 + best P(≥8) 71.4%
    ("weighted_top_30__4c+6o", {"cold": 4, "overdue": 6}),     # E66: best combined + best P(≥10) 35.7%
    ("weighted_top_30__5c+4o", {"cold": 5, "overdue": 4}),     # E66: balanced Pareto member
]
# v4.17.0: uncorrelated triple — different algorithms, different errors.
UNCORRELATED_STRATEGY_SPECS: list[tuple[str, dict[str, int]]] = [
    ("weighted_top_30__3c+6o", {"cold": 3, "overdue": 6}),     # weighted vote + cold/overdue
    ("freq_top_30__4c+5o", {"cold": 4, "overdue": 5}),         # cold + overdue on raw vote
    ("greedy_30_native", {}),                                   # number-level diversity
]
# Mapping spec name → base
SPEC_BASES = {
    "weighted_top_30__3c+6o": "weighted_top_30",
    "weighted_top_30__4c+6o": "weighted_top_30",
    "weighted_top_30__5c+4o": "weighted_top_30",
    "freq_top_30__4c+5o": "freq_top_30",
    # Legacy specs retained so old configs still resolve.
    "weighted_top_30__7o": "weighted_top_30",
    "freq_top_30__4c+3o": "freq_top_30",
    "freq30_replace_5_cold": "freq_top_30",
    "greedy_30_native": "greedy_30_native",
}


# ----------------------------------------------------------------------
# Ensemble combine functions
# ----------------------------------------------------------------------
def ensemble_union_truncate(
    pools: list[set[int]], *, target_size: int
) -> set[int]:
    """Union of pools, truncated to target_size by vote count."""
    if not pools:
        return set()
    votes: Counter = Counter()
    for p in pools:
        votes.update(p)
    ranked = sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))
    return {n for n, _ in ranked[:target_size]}


def ensemble_intersection_pad(
    pools: list[set[int]], *, target_size: int
) -> set[int]:
    """Intersection of pools, padded from union by vote count if too small."""
    if not pools:
        return set()
    inter = set.intersection(*pools)
    if len(inter) >= target_size:
        # Already big enough; rank intersection by vote count for consistency.
        votes: Counter = Counter()
        for p in pools:
            votes.update(p)
        ranked = sorted(inter, key=lambda n: (-votes.get(n, 0), n))
        return set(ranked[:target_size])
    # Pad from union
    union = set.union(*pools)
    extras = union - inter
    votes2: Counter = Counter()
    for p in pools:
        votes2.update(p)
    ranked_extras = sorted(extras, key=lambda n: (-votes2.get(n, 0), n))
    pool = set(inter)
    for n in ranked_extras:
        if len(pool) >= target_size:
            break
        pool.add(n)
    return pool


def ensemble_majority_vote(
    pools: list[set[int]], *, target_size: int, min_votes: int | None = None
) -> set[int]:
    """Numbers picked by >= min_votes pools (default ⌈K/2⌉), padded if needed."""
    if not pools:
        return set()
    K = len(pools)
    threshold = min_votes if min_votes is not None else (K + 1) // 2
    votes: Counter = Counter()
    for p in pools:
        votes.update(p)
    base = {n for n, c in votes.items() if c >= threshold}
    if len(base) >= target_size:
        ranked = sorted(base, key=lambda n: (-votes[n], n))
        return set(ranked[:target_size])
    # Pad with next-highest-voted
    extras = [(n, c) for n, c in votes.items() if n not in base and c < threshold]
    extras.sort(key=lambda kv: (-kv[1], kv[0]))
    pool = set(base)
    for n, _ in extras:
        if len(pool) >= target_size:
            break
        pool.add(n)
    return pool


ENSEMBLE_METHODS = {
    "union_truncate": ensemble_union_truncate,
    "intersection_pad": ensemble_intersection_pad,
    "majority_vote": ensemble_majority_vote,
}


# ----------------------------------------------------------------------
# Walk-forward ensemble backtest
# ----------------------------------------------------------------------
def ensemble_backtest(
    *,
    specs: list[tuple[str, dict[str, int]]],
    method: str,
    target_size: int = DEFAULT_TARGET_SIZE,
    feature_window: int = 60,
    min_history: int = 5,
) -> dict:
    """Walk-forward across tracker dates: build each spec's pool, combine via
    method, score against actual draw.
    """
    all_draws = load_draws_ordered()
    draw_index = {d: i for i, (d, _) in enumerate(all_draws)}
    tracker = json.loads(TRACKER_PATH.read_text()) if TRACKER_PATH.exists() else {}

    builders = [make_strategy_builder(SPEC_BASES[name], recipe)
                for name, recipe in specs]
    combine = ENSEMBLE_METHODS[method]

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
        history = [d for _, d in all_draws[:idx]]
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
        weights = _build_lstm_weights(tracker, date, lstm, xlstm)

        spec_pools = [b(combined, weights, feats) for b in builders]
        # Skip if any builder returned empty
        if any(not p for p in spec_pools):
            continue
        ensemble_pool = combine(spec_pools, target_size=target_size)
        if not ensemble_pool:
            continue

        actual = all_draws[idx][1]
        hits.append(len(ensemble_pool & actual))
        sizes.append(len(ensemble_pool))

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
        "hits": hits,
    }


def today_ensemble_pool(
    date: str, *, specs: list[tuple[str, dict[str, int]]], method: str,
    target_size: int = DEFAULT_TARGET_SIZE, feature_window: int = 60,
) -> set[int]:
    """Build today's ensemble pool (no scoring)."""
    date_dir = FORECAST_ROOT / date
    lstm = load_predictions(date_dir / "lstm_predictions.csv")
    xlstm = load_predictions(date_dir / "xlstm_predictions.csv")
    combined: dict[str, set[int]] = {}
    for lab, nums in lstm.items():
        combined[f"L::{lab}"] = nums
    for lab, nums in xlstm.items():
        combined[f"X::{lab}"] = nums
    tracker = json.loads(TRACKER_PATH.read_text()) if TRACKER_PATH.exists() else {}
    weights = _build_lstm_weights(tracker, date, lstm, xlstm)
    all_draws = load_draws_ordered()
    history = [d for date_, d in all_draws if date_ < date]
    if not history:
        history = [d for _, d in all_draws[:-1]]
    relevant = history[-max(feature_window, 60):]
    feats = compute_features(relevant, n_universe=80, window_sizes=(5, 10, 30, 60))

    builders = [make_strategy_builder(SPEC_BASES[name], recipe)
                for name, recipe in specs]
    spec_pools = [b(combined, weights, feats) for b in builders]
    return ENSEMBLE_METHODS[method](spec_pools, target_size=target_size)


# ----------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------
def fmt_nums(nums) -> str:
    if not nums:
        return "(none)"
    return ", ".join(f"{n:02d}" for n in sorted(nums))


def run(date: str, write: bool = False, target_size: int = DEFAULT_TARGET_SIZE) -> str:
    bt: dict[str, dict] = {}
    today_pools: dict[str, set[int]] = {}
    SPEC_GROUPS = {
        "top3": DEFAULT_STRATEGY_SPECS,
        "uncorr": UNCORRELATED_STRATEGY_SPECS,  # v4.17.0
    }
    for group_name, specs in SPEC_GROUPS.items():
        for method in ENSEMBLE_METHODS:
            key = f"ensemble_{method}_{group_name}"
            bt[key] = ensemble_backtest(
                specs=specs, method=method, target_size=target_size,
            )
            today_pools[key] = today_ensemble_pool(
                date, specs=specs, method=method, target_size=target_size,
            )

    # Reference baselines
    SINGLES = {
        "weighted_top_30__7o (E61)": {"mean": 8.11, "p_ge8": 0.667, "p_ge10": 0.259},
        "freq_top_30__4c+3o (E61)": {"mean": 8.07, "p_ge8": 0.556, "p_ge10": 0.333},
        "freq30_replace_5_cold (E60)": {"mean": 7.93, "p_ge8": 0.593, "p_ge10": 0.296},
    }

    lines = [
        f"# E64 Strategy Ensemble — {date}",
        "",
        f"> 组合 top-3 SOTA 策略 (`weighted_top_30__7o` ∪ `freq_top_30__4c+3o` ∪ "
        f"`freq30_replace_5_cold`) 测 3 种 ensemble 方法 × walk-forward.",
        "",
        "## 1. 今日 ensemble 池 (size={})".format(target_size),
        "",
        "| 方法 | 池大 | 号码 |",
        "|---|---:|---|",
    ]
    for name, pool in today_pools.items():
        lines.append(f"| `{name}` | {len(pool)} | {fmt_nums(pool)} |")

    lines.extend(
        [
            "",
            "## 2. Ensemble 回测 vs 单一 SOTA",
            "",
            "| 来源 | mean | P(≥7) | **P(≥8)** | P(≥9) | **P(≥10)** | P(≥11) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, m in SINGLES.items():
        lines.append(
            f"| {name} | {m['mean']:.2f} | — | **{m['p_ge8']:.1%}** | — | "
            f"**{m['p_ge10']:.1%}** | — |"
        )
    for name, r in bt.items():
        if not r.get("n"):
            continue
        lines.append(
            f"| **{name}** | {r['mean']:.2f} | {r['p_ge7']:.1%} | "
            f"**{r['p_ge8']:.1%}** | {r['p_ge9']:.1%} | "
            f"**{r['p_ge10']:.1%}** | {r['p_ge11']:.1%} |"
        )

    # Find any ensemble that Pareto-dominates the strongest single
    best_single_p8 = max(m["p_ge8"] for m in SINGLES.values())
    best_single_p10 = max(m["p_ge10"] for m in SINGLES.values())
    winners: list[str] = []
    for name, r in bt.items():
        if not r.get("n"):
            continue
        if r["p_ge8"] >= best_single_p8 and r["p_ge10"] >= best_single_p10:
            winners.append(name)

    lines.extend(
        [
            "",
            "## 3. 是否 Pareto-dominate 单一 SOTA?",
            "",
        ]
    )
    if winners:
        lines.append(f"✅ 以下 ensemble 同时 ≥ 最强单 P(≥8) ({best_single_p8:.1%}) "
                     f"和最强单 P(≥10) ({best_single_p10:.1%}):")
        for w in winners:
            r = bt[w]
            lines.append(f"- `{w}`: mean={r['mean']:.2f}, P(≥8)={r['p_ge8']:.1%}, P(≥10)={r['p_ge10']:.1%}")
    else:
        lines.append("❌ 无 ensemble 同时击败最强单 P(≥8) 和 P(≥10) — 单一 SOTA 仍最强.")
        lines.append("")
        lines.append("**反直觉 #1**: 多策略组合常被认为 robust, 但当单一策略已 Pareto-frontier 时, "
                     "组合通常稀释 (union 加噪声号, intersection 丢 tail 号).")

    # v4.17.0 — top3 vs uncorr comparison
    top3_avg_p8 = mean(
        bt[f"ensemble_{m}_top3"]["p_ge8"] for m in ENSEMBLE_METHODS
        if bt.get(f"ensemble_{m}_top3", {}).get("n")
    )
    uncorr_avg_p8 = mean(
        bt[f"ensemble_{m}_uncorr"]["p_ge8"] for m in ENSEMBLE_METHODS
        if bt.get(f"ensemble_{m}_uncorr", {}).get("n")
    )
    lines.append("")
    lines.append("**反直觉 #2 (v4.17.0)**: uncorrelated 三元组 (含 greedy_30) "
                 f"avg P(≥8) = {uncorr_avg_p8:.1%}, **低于** correlated 三元组的 {top3_avg_p8:.1%}. "
                 "假设 'uncorrelated → 误差互消 → 增益' **被拒**: 加入弱 constituent (greedy_30 mean=7.59 vs "
                 "其他~8.0) 反而稀释 ensemble. **Ensemble = 加权平均, 不是 max** — "
                 "弱策略拉低强策略, 即使 \"diversity\" 看起来好.")
    lines.append("")

    lines.extend(
        [
            "## 4. 集成方法语义",
            "",
            "- **union_truncate**: 三池 union, 按总投票数截断到 size=30. 倾向覆盖广.",
            "- **intersection_pad**: 三池交集 (强共识), 不够 30 时按 union 投票补.",
            "- **majority_vote**: ≥ ⌈K/2⌉ = ≥2 池支持的号, 不够 30 时按下一档投票补.",
            "",
        ]
    )

    content = "\n".join(lines) + "\n"

    if write:
        date_dir = FORECAST_ROOT / date
        out_md = date_dir / "ENSEMBLE_ANALYSIS.md"
        out_md.write_text(content, encoding="utf-8")
        out_json = date_dir / "ensemble_analysis.json"
        out_json.write_text(
            json.dumps(
                {
                    "date": date,
                    "target_size": target_size,
                    "specs": [{"name": n, "recipe": r} for n, r in DEFAULT_STRATEGY_SPECS],
                    "today_pools": {k: sorted(v) for k, v in today_pools.items()},
                    "backtest": bt,
                    "winners_vs_singles": winners,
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
    ap.add_argument("--target-size", type=int, default=DEFAULT_TARGET_SIZE)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    out = run(args.date, write=args.write, target_size=args.target_size)
    if not args.write:
        print(out[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
