"""E40 Phase 2: Pool-based group selection backtest.

Pool = (A-H allhit-3 groups union) ∪ (LSTM numbers appearing in >= 60% of the 40 windows).
For each historical date, generate N groups of size k ∈ {10, 9} from the pool using:
  Strategy A: random sampling (seeded, multiple seeds averaged)
  Strategy B: exhaustive enumeration + greedy diversity (symmetric-diff >= threshold)
Score every group vs that date's actual draw. Aggregate across dates.

Outputs:
  experiments/e40_results/per_day.csv       — one row per (date, k, strategy, n_groups)
  experiments/e40_results/summary.csv       — aggregated across dates
  experiments/e40_results/POOL_QUALITY.md   — pool size & hit-rate diagnostic
  experiments/e40_results/OPTIMAL_N.md      — best N under 3 objectives (max≥8, mean, ratio)
  experiments/e40_results/REPORT.md         — full writeup
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import random
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRED_BASE = PROJECT_ROOT / "Forecasted" / "kl8"
DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"
RESULTS_DIR = PROJECT_ROOT / "experiments" / "e40_results"

N_SCAN = [5, 10, 15, 20, 30, 50, 100]
K_CHOICES = [10, 9]
K_HITS = [3, 4, 5, 6, 7, 8, 9, 10]
LSTM_CONSENSUS_THRESH = 0.60
RANDOM_SEEDS = [0, 1, 2, 3, 4]  # average over 5 seeds for Strategy A
SYMDIFF_THRESHOLD = 6  # Strategy B diversity (matches E35 convention)


@dataclass
class PoolInfo:
    date: str
    ah_union: list[int]
    lstm_hi: list[int]
    pool: list[int]
    actual: set[int]

    @property
    def pool_size(self) -> int:
        return len(self.pool)

    @property
    def pool_hits(self) -> int:
        return len(set(self.pool) & self.actual)

    @property
    def pool_hit_rate(self) -> float:
        return self.pool_hits / self.pool_size if self.pool_size else 0.0


def load_actuals() -> dict[str, set[int]]:
    df = pd.read_csv(DATA_FILE)
    out: dict[str, set[int]] = {}
    for _, row in df.iterrows():
        d = str(row["date"])
        nums = {int(row[f"num_{i}"]) for i in range(1, 21)}
        if len(nums) == 20:
            out[d] = nums
    return out


def build_pool(date: str, actuals: dict[str, set[int]]) -> PoolInfo | None:
    day_dir = PRED_BASE / date
    pj = day_dir / "daily_report.json"
    lstm_csv = day_dir / "lstm_predictions.csv"
    if not (pj.exists() and lstm_csv.exists() and date in actuals):
        return None
    try:
        report = json.loads(pj.read_text())
    except Exception:
        return None
    ah = report.get("grid_picks", {}).get("allhit_groups", {})
    if not all(k in ah and ah[k] for k in "ABCDEFGH"):
        return None
    ah_union: set[int] = set()
    for k in "ABCDEFGH":
        ah_union.update(int(x) for x in ah[k])

    df = pd.read_csv(lstm_csv)
    df.columns = [c.strip() for c in df.columns]
    num_cols = [c for c in df.columns if c.startswith("num_")]
    cnt: Counter[int] = Counter()
    for _, row in df.iterrows():
        for col in num_cols:
            try:
                cnt[int(row[col])] += 1
            except (ValueError, TypeError):
                continue
    total = len(df)
    threshold = int(total * LSTM_CONSENSUS_THRESH + 0.999)  # >= 60% → ceil
    lstm_hi = {n for n, c in cnt.items() if c >= threshold}

    pool_set = ah_union | lstm_hi
    return PoolInfo(
        date=date,
        ah_union=sorted(ah_union),
        lstm_hi=sorted(lstm_hi),
        pool=sorted(pool_set),
        actual=actuals[date],
    )


@dataclass
class GroupStats:
    strategy: str
    k: int
    n_groups: int
    max_hit: int
    mean_hit: float
    dist: dict[int, int]  # k -> count of groups with hits >= k
    full_hit: int  # groups where hits == k


def score_groups(groups: list[list[int]], actual: set[int], k: int) -> GroupStats | None:
    if not groups:
        return None
    hit_counts = [len(set(g) & actual) for g in groups]
    dist = {t: sum(1 for h in hit_counts if h >= t) for t in K_HITS}
    full = sum(1 for h in hit_counts if h == k)
    return GroupStats(
        strategy="",
        k=k,
        n_groups=len(groups),
        max_hit=max(hit_counts),
        mean_hit=sum(hit_counts) / len(hit_counts),
        dist=dist,
        full_hit=full,
    )


# ── Strategy A: random sampling averaged over seeds ─────────────────────────
def strategy_random(pool: list[int], k: int, n: int, seeds: list[int]) -> list[list[list[int]]]:
    """Return one list of groups per seed."""
    if len(pool) < k:
        return []
    runs: list[list[list[int]]] = []
    for s in seeds:
        rng = random.Random(s)
        seen: set[tuple[int, ...]] = set()
        groups: list[list[int]] = []
        # cap attempts to avoid infinite loop when pool too small for n unique groups
        max_unique = 1
        for i in range(len(pool), len(pool) - k, -1):
            max_unique *= i
        for j in range(1, k + 1):
            max_unique //= j
        n_target = min(n, max_unique)
        attempts = 0
        while len(groups) < n_target and attempts < n_target * 20:
            attempts += 1
            g = tuple(sorted(rng.sample(pool, k)))
            if g not in seen:
                seen.add(g)
                groups.append(list(g))
        runs.append(groups)
    return runs


# ── Strategy B: exhaust + diversity (symmetric-diff) ────────────────────────
def strategy_diverse(pool: list[int], k: int, n: int, symdiff: int = SYMDIFF_THRESHOLD) -> list[list[int]]:
    """Enumerate C(|pool|, k), keep up to n groups where each new group has
    symmetric-difference >= `symdiff` from every already-kept group."""
    if len(pool) < k:
        return []
    combos = list(itertools.combinations(pool, k))
    rng = random.Random(0)
    rng.shuffle(combos)  # stable randomization so selection isn't lexicographic
    kept: list[set[int]] = []
    out: list[list[int]] = []
    # Reduce symdiff if pool is too tight to find n diverse groups
    eff = symdiff
    while eff >= 2:
        kept.clear()
        out.clear()
        for c in combos:
            s = set(c)
            if all(len(s ^ k2) >= eff for k2 in kept):
                kept.append(s)
                out.append(sorted(s))
                if len(out) >= n:
                    return out
        if len(out) >= n:
            return out
        eff -= 2  # relax
    return out


# ── per-day runner ──────────────────────────────────────────────────────────
def run_day(info: PoolInfo) -> list[dict]:
    rows: list[dict] = []
    for k in K_CHOICES:
        for n in N_SCAN:
            # Strategy A
            runs = strategy_random(info.pool, k, n, RANDOM_SEEDS)
            if runs:
                agg_max, agg_mean, agg_full = 0.0, 0.0, 0.0
                agg_dist = {t: 0.0 for t in K_HITS}
                valid = 0
                for g in runs:
                    s = score_groups(g, info.actual, k)
                    if s is None:
                        continue
                    valid += 1
                    agg_max += s.max_hit
                    agg_mean += s.mean_hit
                    agg_full += s.full_hit
                    for t in K_HITS:
                        agg_dist[t] += s.dist[t]
                if valid:
                    rows.append({
                        "date": info.date, "strategy": "random", "k": k, "n_groups": n,
                        "pool_size": info.pool_size, "pool_hits": info.pool_hits,
                        "max_hit": agg_max / valid,
                        "mean_hit": agg_mean / valid,
                        "full_hit": agg_full / valid,
                        **{f"ge_{t}": agg_dist[t] / valid for t in K_HITS},
                    })
            # Strategy B
            gb = strategy_diverse(info.pool, k, n)
            sb = score_groups(gb, info.actual, k)
            if sb is not None:
                rows.append({
                    "date": info.date, "strategy": "diverse", "k": k, "n_groups": len(gb),
                    "pool_size": info.pool_size, "pool_hits": info.pool_hits,
                    "max_hit": float(sb.max_hit),
                    "mean_hit": sb.mean_hit,
                    "full_hit": float(sb.full_hit),
                    **{f"ge_{t}": float(sb.dist[t]) for t in K_HITS},
                })
    return rows


# ── aggregation & rendering ─────────────────────────────────────────────────
def aggregate(per_day: pd.DataFrame) -> pd.DataFrame:
    metric_cols = ["max_hit", "mean_hit", "full_hit"] + [f"ge_{t}" for t in K_HITS]
    grp = per_day.groupby(["strategy", "k", "n_groups"], as_index=False)
    agg = grp[metric_cols].mean()
    agg["n_days"] = grp.size()["size"].values
    # hit rate per group & efficiency
    agg["hit_rate"] = agg["mean_hit"] / agg["k"]
    agg["efficiency"] = agg["mean_hit"] / agg["n_groups"]
    # P(max_hit ≥ 8) empirical: fraction of days where max_hit ≥ 8
    p_max_ge = []
    for (s, k, n), g in per_day.groupby(["strategy", "k", "n_groups"]):
        p_max_ge.append({"strategy": s, "k": k, "n_groups": n,
                         "p_max_ge_8": (g["max_hit"] >= 8).mean(),
                         "p_max_ge_9": (g["max_hit"] >= 9).mean(),
                         "p_max_ge_10": (g["max_hit"] >= 10).mean()})
    pmax_df = pd.DataFrame(p_max_ge)
    agg = agg.merge(pmax_df, on=["strategy", "k", "n_groups"])
    return agg


def render_pool_quality(pools: list[PoolInfo]) -> str:
    lines = ["# Pool 质量诊断 (E40)\n"]
    lines.append(f"**样本天数**: {len(pools)}\n")
    sizes = [p.pool_size for p in pools]
    hit_rates = [p.pool_hit_rate for p in pools]
    hits = [p.pool_hits for p in pools]
    lines.append(f"**Pool size**: mean={sum(sizes)/len(sizes):.1f}, min={min(sizes)}, max={max(sizes)}")
    lines.append(f"**Pool 命中率**: mean={100*sum(hit_rates)/len(hit_rates):.1f}%, min={100*min(hit_rates):.1f}%, max={100*max(hit_rates):.1f}%")
    lines.append(f"**Pool 命中数**: mean={sum(hits)/len(hits):.2f}, min={min(hits)}, max={max(hits)} (基线 pool_size × 25%)\n")
    lines.append("| 日期 | AH并 | LSTM≥60% | pool | 命中 | 命中率 |")
    lines.append("|---|---|---|---|---|---|")
    for p in pools:
        lines.append(f"| {p.date} | {len(p.ah_union)} | {len(p.lstm_hi)} | {p.pool_size} | {p.pool_hits} | {100*p.pool_hit_rate:.1f}% |")
    return "\n".join(lines) + "\n"


def render_optimal_n(agg: pd.DataFrame) -> str:
    lines = ["# 最优组数 N (E40)\n"]
    for k in K_CHOICES:
        lines.append(f"## 选 {k} 号")
        for strat in ["random", "diverse"]:
            sub = agg[(agg["strategy"] == strat) & (agg["k"] == k)].copy()
            if sub.empty:
                continue
            lines.append(f"\n### Strategy: {strat}\n")
            lines.append("| n_groups | mean_hit | hit_rate | p(max≥8) | p(max≥9) | full_hit | efficiency |")
            lines.append("|---|---|---|---|---|---|---|")
            for _, r in sub.sort_values("n_groups").iterrows():
                lines.append(f"| {int(r['n_groups'])} | {r['mean_hit']:.2f} | {100*r['hit_rate']:.1f}% | "
                             f"{100*r['p_max_ge_8']:.1f}% | {100*r['p_max_ge_9']:.1f}% | "
                             f"{r['full_hit']:.2f} | {r['efficiency']:.3f} |")
            # pick winners
            objectives = [
                ("爆款 (max p(≥8))", "p_max_ge_8"),
                ("稳定 (mean_hit)", "mean_hit"),
                ("性价比 (efficiency)", "efficiency"),
            ]
            lines.append("")
            for name, col in objectives:
                best = sub.loc[sub[col].idxmax()]
                lines.append(f"- **{name}**: N={int(best['n_groups'])} → {col}={best[col]:.3f}")
            lines.append("")
    return "\n".join(lines) + "\n"


def render_report(pools: list[PoolInfo], agg: pd.DataFrame) -> str:
    lines = ["# E40 回测报告: A-H 并 LSTM 高共识 池化选号\n"]
    lines.append(f"- **样本天数**: {len(pools)}")
    lines.append(f"- **日期范围**: {pools[0].date} ~ {pools[-1].date}")
    lines.append(f"- **Pool 定义**: A-H 8组选3全中号码并集 ∪ LSTM 40 窗口中出现率 ≥60% 的号码")
    lines.append(f"- **组生成**: Strategy A 随机采样 ({len(RANDOM_SEEDS)} seeds 平均) / Strategy B 对角多样性 (symdiff≥{SYMDIFF_THRESHOLD})")
    lines.append(f"- **N 扫描**: {N_SCAN}\n")
    lines.append("## 综合排行 Top-10 (按 mean_hit 降序)\n")
    top = agg.sort_values("mean_hit", ascending=False).head(10)
    lines.append("| strategy | k | n_groups | mean_hit | hit_rate | p(max≥8) | efficiency |")
    lines.append("|---|---|---|---|---|---|---|")
    for _, r in top.iterrows():
        lines.append(f"| {r['strategy']} | {int(r['k'])} | {int(r['n_groups'])} | "
                     f"{r['mean_hit']:.2f} | {100*r['hit_rate']:.1f}% | "
                     f"{100*r['p_max_ge_8']:.1f}% | {r['efficiency']:.3f} |")
    lines.append("")
    lines.append("详见: [POOL_QUALITY.md](POOL_QUALITY.md) · [OPTIMAL_N.md](OPTIMAL_N.md) · [per_day.csv](per_day.csv) · [summary.csv](summary.csv)\n")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-03-25")
    ap.add_argument("--end", default="2026-04-14")
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    actuals = load_actuals()

    pools: list[PoolInfo] = []
    for d in sorted(p.name for p in PRED_BASE.iterdir() if p.is_dir() and p.name.startswith("2")):
        if d < args.start or d > args.end:
            continue
        info = build_pool(d, actuals)
        if info is not None and info.pool_size > 0:
            pools.append(info)

    if not pools:
        print("No eligible dates with A-H + LSTM + actual. Run e40_backfill_lstm.py first.")
        return 1
    print(f"Backtest {len(pools)} days: {pools[0].date} ~ {pools[-1].date}")

    per_day_rows: list[dict] = []
    for info in pools:
        per_day_rows.extend(run_day(info))
        print(f"  [{info.date}] pool={info.pool_size} hits={info.pool_hits} ({100*info.pool_hit_rate:.1f}%)")
    per_day = pd.DataFrame(per_day_rows)
    per_day.to_csv(RESULTS_DIR / "per_day.csv", index=False)
    print(f"wrote {RESULTS_DIR / 'per_day.csv'} ({len(per_day)} rows)")

    agg = aggregate(per_day)
    agg.to_csv(RESULTS_DIR / "summary.csv", index=False)
    print(f"wrote {RESULTS_DIR / 'summary.csv'} ({len(agg)} rows)")

    (RESULTS_DIR / "POOL_QUALITY.md").write_text(render_pool_quality(pools), encoding="utf-8")
    (RESULTS_DIR / "OPTIMAL_N.md").write_text(render_optimal_n(agg), encoding="utf-8")
    (RESULTS_DIR / "REPORT.md").write_text(render_report(pools, agg), encoding="utf-8")
    print(f"wrote markdown reports to {RESULTS_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
