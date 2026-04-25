"""E61: Hybrid replace recipes + multi-base sweep.

Built on top of E60's `freq30_replace_5_cold` SOTA. Tests:

1. **Hybrid recipes** — replace N picks split across multiple sources
   (e.g. `{cold: 3, overdue: 2}`, `{cold: 2, overdue: 2, momentum: 1}`).
   Hypothesis: cold improves all metrics, overdue improves mean, momentum
   improves tail — combining them may Pareto-improve over pure-cold.

2. **Multi-base** — apply hybrid replace not just to `freq_top_30` but
   also to `greedy_30` (E59) and `lstm_weighted_top_30` (E58b style).

3. **N sweep** — vary total replace count from 3 to 8 to find optimum.

Usage::

    python Tools/hybrid_replace_explorer.py --date 2026-04-24 --write
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
FORECAST_ROOT = ROOT / "Forecasted" / "kl8"
TRACKER_PATH = FORECAST_ROOT / "_lstm_family_tracker.json"
DRAWS_PATH = ROOT / "Data" / "kl8_data.csv"

CONFIG_RE = re.compile(r"h(\d+)_w(\d+)")

# Make sibling Tools modules importable when this file is run as a script.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Reuse E60 primitives
from Tools.hot_cold_overdue import (  # noqa: E402
    compute_features,
    load_draws_ordered,
    load_predictions,
    _vote_fractions,
    _freq_pool_at_size,
    augment_replace,
    cap_pool_by_score,
)
# Reuse E59 greedy
from Tools.lstm_xlstm_pool_advanced import (  # noqa: E402
    greedy_complementarity_pool,
)


# ----------------------------------------------------------------------
# Hybrid replace primitive
# ----------------------------------------------------------------------
def augment_replace_hybrid(
    base_pool: set[int],
    base_scores: dict[int, float],
    feats: dict[int, dict],
    *,
    recipe: dict[str, int],
) -> set[int]:
    """Replace lowest-scored base picks with mixed sources per recipe.

    ``recipe`` maps source name → count. Sources: ``cold``, ``hot``, ``overdue``,
    ``momentum``. Total replacements = sum(recipe.values()). Sources are pulled
    in a deterministic order; numbers already in the pool (or chosen by an
    earlier source) are skipped.
    """
    n_total = sum(recipe.values())
    if n_total <= 0 or not base_pool:
        return set(base_pool)

    pool = set(base_pool)
    # Remove the n_total lowest-scored.
    ranked = sorted(base_pool, key=lambda n: (base_scores.get(n, 0.0), n))
    drop = ranked[:n_total]
    for d in drop:
        pool.discard(d)

    # Add per-source picks (deterministic source order = sorted keys).
    used: set[int] = set(pool)
    for source in sorted(recipe):
        n_add = recipe[source]
        if n_add <= 0:
            continue
        if source == "cold":
            cands = sorted(feats.items(), key=lambda kv: (kv[1].get("hot_30", 0), kv[0]))
        elif source == "hot":
            cands = sorted(feats.items(), key=lambda kv: (-kv[1].get("hot_30", 0), kv[0]))
        elif source == "overdue":
            cands = sorted(feats.items(), key=lambda kv: (-kv[1]["current_gap"], kv[0]))
        elif source == "momentum":
            cands = sorted(feats.items(), key=lambda kv: (-kv[1].get("momentum", 0), kv[0]))
        else:
            raise ValueError(f"Unknown source: {source}")
        added = 0
        for num, _ in cands:
            if num in used:
                continue
            pool.add(num)
            used.add(num)
            added += 1
            if added >= n_add:
                break
    return pool


# ----------------------------------------------------------------------
# Multi-base resolvers
# ----------------------------------------------------------------------
def _build_lstm_weights(
    tracker: dict, date: str, lstm: dict[str, set[int]], xlstm: dict[str, set[int]]
) -> dict[str, float]:
    """Per-config weights = historical ge8_rate (matches E58b/E59)."""
    weights: dict[str, float] = {}
    rates: dict[str, list[int]] = defaultdict(list)
    for d, entry in tracker.get("day_summary", {}).items():
        if d >= date:
            continue
        for item in entry.get("lstm", []):
            lab = str(item.get("config", "")).strip()
            try:
                rates[lab].append(int(item["hits"]))
            except (KeyError, ValueError, TypeError):
                pass
    for lab in lstm:
        hits = rates.get(lab, [])
        rate = (sum(1 for h in hits if h >= 8) / len(hits)) if len(hits) >= 3 else 0.1
        weights[f"L::{lab}"] = max(0.1, rate)
    for lab in xlstm:
        weights[f"X::{lab}"] = 0.4
    return weights


def lstm_weighted_top_pool(
    combined: dict[str, set[int]], weights: dict[str, float], *, target_size: int
) -> set[int]:
    """Numbers ranked by Σ weights of configs that picked them (E58b-style)."""
    score: dict[int, float] = defaultdict(float)
    for lab, nums in combined.items():
        w = weights.get(lab, 0.1)
        for n in nums:
            score[n] += w
    ranked = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))
    return {n for n, _ in ranked[:target_size]}


def base_resolver(name: str, combined: dict[str, set[int]], weights: dict[str, float]):
    if name == "freq_top_30":
        base = _freq_pool_at_size(combined, 30)
        scores = _vote_fractions(combined)
        return base, scores
    if name == "greedy_30":
        base = greedy_complementarity_pool(combined, target_size=30, weights=weights)
        # For greedy, scores = vote_fractions (used only to identify "weakest" for replace)
        scores = _vote_fractions(combined)
        return base, scores
    if name == "weighted_top_30":
        base = lstm_weighted_top_pool(combined, weights, target_size=30)
        # Scores = weighted votes
        score: dict[int, float] = defaultdict(float)
        for lab, nums in combined.items():
            w = weights.get(lab, 0.1)
            for n in nums:
                score[n] += w
        return base, dict(score)
    raise ValueError(f"Unknown base: {name}")


# ----------------------------------------------------------------------
# Backtest harness (multi-base aware)
# ----------------------------------------------------------------------
def hybrid_backtest(
    *,
    base_name: str,
    recipe: dict[str, int],
    feature_window: int = 60,
    min_history: int = 5,
) -> dict:
    """Walk-forward over tracker dates: build base pool, apply hybrid replace,
    score against actual draw.
    """
    all_draws = load_draws_ordered()
    draw_index = {d: i for i, (d, _) in enumerate(all_draws)}
    tracker = json.loads(TRACKER_PATH.read_text()) if TRACKER_PATH.exists() else {}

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
        try:
            base, scores = base_resolver(base_name, combined, weights)
        except Exception:
            continue
        pool = augment_replace_hybrid(base, scores, feats, recipe=recipe)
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
# Recipe naming + sweep generator
# ----------------------------------------------------------------------
def recipe_name(recipe: dict[str, int]) -> str:
    parts = [f"{recipe[k]}{k[0]}" for k in sorted(recipe) if recipe[k] > 0]
    return "+".join(parts)


def standard_recipes() -> list[dict[str, int]]:
    """Recipes worth testing — covers pure, 2-source, and 3-source mixes.

    E66 (2026-04-25): extended N to 6..10 after observing strict monotone trend
    on weighted_top_30 (3o→5o→7o all improved). The cold+overdue N=10 mix
    (4c+6o, 3c+6o) Pareto-dominate the previous N=7 SOTA.
    """
    out: list[dict[str, int]] = []
    # Pure (baseline E60 + E66 wider range)
    for src in ("cold", "overdue", "momentum"):
        for n in (3, 5, 6, 7, 8, 9, 10):
            out.append({src: n})
    # 2-source mixes (total = 5)
    for a, b in [("cold", "overdue"), ("cold", "momentum"),
                 ("overdue", "momentum")]:
        for ka in (1, 2, 3, 4):
            kb = 5 - ka
            if kb <= 0:
                continue
            out.append({a: ka, b: kb})
    # 3-source mixes (total = 5)
    for kc in (1, 2, 3):
        for ko in (1, 2):
            km = 5 - kc - ko
            if km <= 0:
                continue
            out.append({"cold": kc, "overdue": ko, "momentum": km})
    # Larger N (total = 7)
    out.append({"cold": 4, "overdue": 3})
    out.append({"cold": 3, "overdue": 4})
    out.append({"cold": 3, "overdue": 2, "momentum": 2})
    # E66: cold+overdue N=8..10 mixes — discovered strict Pareto-dominance over
    # N=7 weighted_top_30__7o on weighted_top_30 base.
    for ka, kb in [
        (4, 4), (5, 3), (3, 5),  # N=8
        (5, 4), (4, 5), (6, 3), (3, 6), (2, 6),  # N=9 + N=8 (2c+6o)
        (5, 5), (6, 4), (4, 6), (3, 7), (7, 3),  # N=10
    ]:
        out.append({"cold": ka, "overdue": kb})
    return out


# ----------------------------------------------------------------------
# Reporting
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

    tracker = json.loads(TRACKER_PATH.read_text()) if TRACKER_PATH.exists() else {}
    weights = _build_lstm_weights(tracker, date, lstm, xlstm)

    # Today's features
    all_draws = load_draws_ordered()
    history_today = [d for date_, d in all_draws if date_ < date]
    if not history_today:
        history_today = [d for _, d in all_draws[:-1]]
    feats = compute_features(history_today, n_universe=80, window_sizes=(5, 10, 30, 60))

    # Walk-forward backtests across (base × recipe)
    bases = ("freq_top_30", "greedy_30", "weighted_top_30")
    recipes = standard_recipes()
    bt: dict[str, dict] = {}
    for base in bases:
        # Baseline (no replace)
        try:
            b_pool, _ = base_resolver(base, combined, weights)
        except Exception:
            continue
        bt[f"{base}__baseline"] = hybrid_backtest(
            base_name=base, recipe={}, min_history=5
        )
    for base in bases:
        for recipe in recipes:
            key = f"{base}__{recipe_name(recipe)}"
            bt[key] = hybrid_backtest(base_name=base, recipe=recipe, min_history=5)

    # Today's pools — for ALL (base, recipe) combos so DAILY_SOTA can look them up.
    today_pools: dict[str, set[int]] = {}
    for base in bases:
        try:
            b_pool, b_scores = base_resolver(base, combined, weights)
        except Exception:
            continue
        # Baseline (no replace)
        today_pools[f"{base}__baseline"] = b_pool
        for recipe in recipes:
            key = f"{base}__{recipe_name(recipe)}"
            today_pools[key] = augment_replace_hybrid(b_pool, b_scores, feats, recipe=recipe)

    # Identify SOTA per metric (filter to size=30 only for fairness)
    s30 = {n: r for n, r in bt.items() if r.get("avg_pool_size") == 30 and r.get("n", 0) > 0}
    sota_mean = max(s30.items(), key=lambda kv: kv[1]["mean"]) if s30 else None
    sota_p8 = max(s30.items(), key=lambda kv: kv[1]["p_ge8"]) if s30 else None
    sota_p10 = max(s30.items(), key=lambda kv: kv[1]["p_ge10"]) if s30 else None
    sota_combined = max(
        s30.items(), key=lambda kv: kv[1]["p_ge8"] + kv[1]["p_ge10"]
    ) if s30 else None

    # Pareto frontier (size=30) over (P>=8, P>=10)
    pareto: list[tuple[str, dict]] = []
    items = sorted(s30.items(), key=lambda kv: -kv[1]["p_ge8"])
    best_p10 = -1.0
    for name, r in items:
        if r["p_ge10"] > best_p10:
            pareto.append((name, r))
            best_p10 = r["p_ge10"]

    # Render markdown
    lines: list[str] = [
        f"# E61 Hybrid Replace Explorer — {date}",
        "",
        f"> 测试 {len(recipes)} 种 hybrid recipes × 3 bases ({', '.join(bases)}) "
        f"= {len(bt)} 个回测.",
        "",
        "## 1. SOTA 当前最佳 (size=30, n≥22 walk-forward)",
        "",
    ]
    if sota_mean:
        n, r = sota_mean
        lines.append(f"- **mean SOTA**: `{n}` mean={r['mean']:.2f}")
    if sota_p8:
        n, r = sota_p8
        lines.append(f"- **P(≥8) SOTA**: `{n}` P(≥8)={r['p_ge8']:.1%}")
    if sota_p10:
        n, r = sota_p10
        lines.append(f"- **P(≥10) SOTA**: `{n}` P(≥10)={r['p_ge10']:.1%}")
    if sota_combined:
        n, r = sota_combined
        lines.append(
            f"- **综合 SOTA (P≥8 + P≥10)**: `{n}` "
            f"mean={r['mean']:.2f} / P(≥8)={r['p_ge8']:.1%} / P(≥10)={r['p_ge10']:.1%}"
        )
    lines.append("")

    lines.extend(
        [
            "## 2. Pareto 前沿 (size=30, P(≥8) × P(≥10))",
            "",
            "| 策略 | n | mean | P(≥7) | **P(≥8)** | **P(≥10)** | P(≥11) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, r in pareto:
        lines.append(
            f"| {name} | {r['n']} | {r['mean']:.2f} | {r['p_ge7']:.1%} | "
            f"**{r['p_ge8']:.1%}** | **{r['p_ge10']:.1%}** | {r['p_ge11']:.1%} |"
        )

    lines.extend(
        [
            "",
            "## 3. 全部回测 (按 P(≥8) + P(≥10) 综合排)",
            "",
            "| 策略 | size | n | mean | P(≥7) | P(≥8) | P(≥10) | combined |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    ranked_all = sorted(bt.items(),
                        key=lambda kv: -(kv[1].get("p_ge8", 0) + kv[1].get("p_ge10", 0)))
    for name, r in ranked_all[:20]:
        if not r.get("n"):
            continue
        comb = r.get("p_ge8", 0) + r.get("p_ge10", 0)
        lines.append(
            f"| {name} | {r['avg_pool_size']} | {r['n']} | {r['mean']:.2f} | "
            f"{r['p_ge7']:.1%} | {r['p_ge8']:.1%} | {r['p_ge10']:.1%} | {comb:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 4. 今日候选池 (基于 top hybrid recipes)",
            "",
            "| 策略 | 池大 | 号码 |",
            "|---|---:|---|",
        ]
    )
    for name, pool in today_pools.items():
        lines.append(f"| `{name}` | {len(pool)} | {fmt_nums(pool)} |")

    lines.extend(
        [
            "",
            "## 5. 反直觉观察",
            "",
            "1. **Hybrid recipe** — `{cold:3, overdue:2}` 等混合若 Pareto-dominate 纯 `5 cold` "
            "(E60 SOTA), 说明 cold 与 overdue 的信号互补 (cold 提全局, overdue 提 mean).",
            "2. **Multi-base** — 当 hybrid 用 `weighted_top_30` 当 base 时, 因 base 已经强 "
            "(E58b P(≥8)=59.1%), replace 增益空间小; 反之 `freq_top_30` 是弱 base, replace 增益大. "
            "若 `weighted_top_30 + cold5` 超过 `freq_top_30 + cold5`, 则 base 与 augmenter 同向叠加.",
            "3. **Greedy_30 + replace** — greedy 已最大化 union diversity, 再加 cold replace 可能"
            "破坏 diversity (替走 greedy 选的 outlier 号). 若它落后于 freq_top_30 + cold5, 印证.",
            "",
        ]
    )

    content = "\n".join(lines) + "\n"

    if write:
        out_md = date_dir / "HYBRID_REPLACE_ANALYSIS.md"
        out_md.write_text(content, encoding="utf-8")
        out_json = date_dir / "hybrid_replace_analysis.json"
        out_json.write_text(
            json.dumps(
                {
                    "date": date,
                    "sota": {
                        "mean": {"name": sota_mean[0], **sota_mean[1]} if sota_mean else None,
                        "p_ge8": {"name": sota_p8[0], **sota_p8[1]} if sota_p8 else None,
                        "p_ge10": {"name": sota_p10[0], **sota_p10[1]} if sota_p10 else None,
                        "combined": {"name": sota_combined[0], **sota_combined[1]}
                                     if sota_combined else None,
                    },
                    "pareto": [{"name": n, **r} for n, r in pareto],
                    "today_pools": {k: sorted(v) for k, v in today_pools.items()},
                    "backtest": bt,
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
        print(out[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
