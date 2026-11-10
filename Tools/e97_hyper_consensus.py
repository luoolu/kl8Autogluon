"""E97 — Hyper-Consensus pool builder.

Two-pillar contribution toward the 50%+/60%+ goal:

1. **Intersection anchor** — top-K SOTA pools agree on ``M`` numbers (M ≈ 4-16).
   These ``M`` numbers historically hit at 40-75% rate (well above the
   single-pool 32% ceiling). The pool is small but high-density.

2. **Anchor + statistical supplement** — pad the anchor to a target size
   (e.g. 20 or 25) by adding the highest-scoring non-anchor numbers from
   a fused statistical signal (cold / overdue / cycle / tail-balance /
   zone-balance).

Outputs:
  Forecasted/kl8/<date>/e97_hyper_consensus.json
  Forecasted/kl8/<date>/E97_HYPER.md

Honest disclaimer
-----------------
Single-pool size=20 sustained >50% hit-rate is empirically not attainable
under the current information set (see E89 negative findings, E80 staple
penalty bound). What hyper-consensus delivers:

* **Small-pool tickets** (size 4-16) where the per-number hit rate is
  routinely 40-75%. Useful as a "high-density" supplementary bet.
* **Standard-size** (20/25) variants that are at least as good as the
  current density-optimizer SOTA, with a structurally different
  selection logic (less overfitting risk).

Math (corrected)
----------------
The "40-75%" figures above came from a 6-day sample. Under a uniform draw every
pool hits at 25% per number whatever its size; a small pool only has a larger
variance. Three disjoint 20-number tickets have at least one >=50% on about
1.4% of draws (``p_any_of_three_disjoint_ge10``). ``render_md`` states these
facts instead of the old figures.

See: experiments/e97_validation.md for 30-day backtest.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"
PRED_BASE = PROJECT_ROOT / "Forecasted" / "kl8"

POOL_SIZE = 80
TARGET_SIZES_DEFAULT = (16, 20, 25)
TOP_K_VALUES = (3, 5)


# ---------------------------------------------------------------------------
# Ranking + intersection / union primitives
# ---------------------------------------------------------------------------
def rank_candidates(
    candidates: Mapping[str, Mapping],
    min_hit_rate: float = 0.30,
    target_size: int | None = 20,
    backtests: Mapping[str, Mapping] | None = None,
) -> list[str]:
    """Return candidate names ranked by historical ``mean_hit_rate`` descending.

    Stats lookup order: inline ``entry["stats"]`` → side-loaded ``backtests[name]``.
    Either or both can be supplied; tests use the inline form, production reads
    ``pool_backtests`` from ``lstm_density_optimizer.json``.

    * Only keeps strategies with mean_hit_rate > min_hit_rate.
    * If target_size is provided, filters to pools of exactly that size.
    * If no stats available, the candidate is excluded (we need provenance).
    """
    scored: list[tuple[str, float]] = []
    for name, entry in candidates.items():
        if not isinstance(entry, Mapping):
            continue
        pool = entry.get("pool")
        if not isinstance(pool, Sequence) or not pool:
            continue
        if target_size is not None and len(pool) != target_size:
            continue
        stats = entry.get("stats")
        if not isinstance(stats, Mapping) and backtests is not None:
            stats = backtests.get(name)
        if not isinstance(stats, Mapping):
            stats = {}
        rate = stats.get("mean_hit_rate")
        if rate is None:
            mean = stats.get("mean")
            if mean is not None and len(pool) > 0:
                rate = float(mean) / len(pool)
        if rate is None:
            continue
        if rate <= min_hit_rate:
            continue
        scored.append((name, float(rate)))
    scored.sort(key=lambda x: -x[1])
    return [name for name, _ in scored]


def top_k_intersection(
    candidates: Mapping[str, Mapping],
    ranked: Sequence[str],
    k: int,
) -> set[int]:
    """Return the intersection of the top-k pools."""
    if not ranked or k < 1:
        return set()
    head = ranked[:k]
    pools = []
    for name in head:
        entry = candidates.get(name) or {}
        pool = entry.get("pool")
        if isinstance(pool, Sequence):
            pools.append({int(n) for n in pool})
    if not pools:
        return set()
    common = pools[0].copy()
    for p in pools[1:]:
        common &= p
    return common


def top_k_union(
    candidates: Mapping[str, Mapping],
    ranked: Sequence[str],
    k: int,
) -> set[int]:
    """Return the union of the top-k pools."""
    out: set[int] = set()
    for name in ranked[:k]:
        entry = candidates.get(name) or {}
        pool = entry.get("pool")
        if isinstance(pool, Sequence):
            out |= {int(n) for n in pool}
    return out


# ---------------------------------------------------------------------------
# Statistical features (history → score dict for 1..80)
# ---------------------------------------------------------------------------
def cold_score(history: Sequence[Sequence[int]], window: int = 30) -> dict[int, float]:
    """Higher score = number seen less often in last ``window`` draws."""
    counter: Counter[int] = Counter()
    for draw in history[-window:]:
        for n in draw:
            counter[int(n)] += 1
    max_c = max(counter.values()) if counter else 1
    return {n: float(max_c - counter.get(n, 0)) for n in range(1, POOL_SIZE + 1)}


def overdue_score(history: Sequence[Sequence[int]], cap: int = 30) -> dict[int, float]:
    """Higher score = longer gap since last appearance (capped)."""
    last_seen: dict[int, int] = {n: -1 for n in range(1, POOL_SIZE + 1)}
    for j, draw in enumerate(history):
        for n in draw:
            last_seen[int(n)] = j
    cur = len(history)
    return {n: float(min(cap, cur - last_seen[n])) for n in range(1, POOL_SIZE + 1)}


def tail_underweight(
    history: Sequence[Sequence[int]], window: int = 30
) -> dict[int, float]:
    """Each number's score = how many slots the tail-digit class is short of expected."""
    tail_counter: Counter[int] = Counter()
    for draw in history[-window:]:
        for n in draw:
            tail_counter[int(n) % 10] += 1
    expected = max(1.0, window * 20 / 10)
    return {
        n: max(0.0, expected - tail_counter[n % 10]) for n in range(1, POOL_SIZE + 1)
    }


def zone_underweight(
    history: Sequence[Sequence[int]], window: int = 30
) -> dict[int, float]:
    """Each number's score = how many slots the zone-of-10 class is short of expected."""
    zone_counter: Counter[int] = Counter()
    for draw in history[-window:]:
        for n in draw:
            zone_counter[(int(n) - 1) // 10] += 1
    expected = max(1.0, window * 20 / 8)
    return {
        n: max(0.0, expected - zone_counter[(n - 1) // 10])
        for n in range(1, POOL_SIZE + 1)
    }


def cycle_score(
    history: Sequence[Sequence[int]], min_appearances: int = 3
) -> dict[int, float]:
    """Cycle-overdue score: (last_gap / mean_gap) - 1.

    Numbers that have not appeared in their typical interval get positive
    scores; numbers ahead of schedule get negative scores. Returns 0 if
    fewer than min_appearances historical occurrences (not enough signal).
    """
    appearances: dict[int, list[int]] = {n: [] for n in range(1, POOL_SIZE + 1)}
    for j, draw in enumerate(history):
        for n in draw:
            appearances[int(n)].append(j)
    cur = len(history)
    out: dict[int, float] = {}
    for n in range(1, POOL_SIZE + 1):
        ap = appearances[n]
        if len(ap) < min_appearances:
            out[n] = 0.0
            continue
        gaps = [ap[i] - ap[i - 1] for i in range(1, len(ap))]
        if not gaps:
            out[n] = 0.0
            continue
        mean_gap = sum(gaps) / len(gaps)
        if mean_gap < 1:
            out[n] = 0.0
            continue
        last_gap = cur - ap[-1]
        out[n] = (last_gap / mean_gap) - 1.0
    return out


def _zscore(scores: Mapping[int, float]) -> dict[int, float]:
    """Standard z-score; constant input returns all zeros."""
    if not scores:
        return {}
    vals = list(scores.values())
    mu = sum(vals) / len(vals)
    var = sum((v - mu) ** 2 for v in vals) / len(vals)
    sd = math.sqrt(var)
    if sd < 1e-9:
        return {k: 0.0 for k in scores}
    return {k: (v - mu) / sd for k, v in scores.items()}


def grand_supplement_score(
    history: Sequence[Sequence[int]],
    weights: Mapping[str, float] | None = None,
) -> dict[int, float]:
    """Fused statistical supplement: cold + overdue + cycle + tail + zone."""
    w = dict(
        weights
        or {"cold": 0.25, "overdue": 0.30, "cycle": 0.20, "tail": 0.10, "zone": 0.15}
    )
    s_c = _zscore(cold_score(history, 30))
    s_o = _zscore(overdue_score(history))
    s_y = _zscore(cycle_score(history))
    s_t = _zscore(tail_underweight(history, 30))
    s_z = _zscore(zone_underweight(history, 30))
    return {
        n: w["cold"] * s_c[n]
        + w["overdue"] * s_o[n]
        + w["cycle"] * s_y[n]
        + w["tail"] * s_t[n]
        + w["zone"] * s_z[n]
        for n in range(1, POOL_SIZE + 1)
    }


# ---------------------------------------------------------------------------
# Pool construction
# ---------------------------------------------------------------------------
def pad_anchor(
    anchor: set[int],
    supp_scores: Mapping[int, float],
    target_size: int,
) -> set[int]:
    """Pad ``anchor`` up to ``target_size`` using highest-scoring non-anchor numbers.

    Anchor is never shrunk: if ``len(anchor) >= target_size`` the anchor is
    returned untouched.
    """
    if len(anchor) >= target_size:
        return set(anchor)
    remaining = [
        (n, supp_scores.get(n, 0.0)) for n in range(1, POOL_SIZE + 1) if n not in anchor
    ]
    remaining.sort(key=lambda x: -x[1])
    out = set(anchor)
    for n, _ in remaining:
        if len(out) >= target_size:
            break
        out.add(n)
    return out


def compute_pool_hits(pool: set[int], draw: set[int]) -> int:
    """Number-of-elements intersection (the only metric that matters)."""
    return len(pool & draw)


def p_any_of_three_disjoint_ge10() -> float:
    """P(三张互不重号的 20 号票里至少一张命中 ≥10): 80 选 20 均匀开奖的精确值 (≈1.42%).

    容斥: 3·P(单张 ≥10) − 3·P(两张同时 ≥10)。一期只开 20 个号, 两张同时 ≥10
    只能各中 10 个, 三张同时 ≥10 不可能。
    """
    total = math.comb(POOL_SIZE, 20)
    single = (
        sum(math.comb(20, k) * math.comb(POOL_SIZE - 20, 20 - k) for k in range(10, 21))
        / total
    )
    both = math.comb(20, 10) ** 2 / total
    return 3 * single - 3 * both


# ---------------------------------------------------------------------------
# Historical draw loader
# ---------------------------------------------------------------------------
def load_history_through(date_str: str) -> list[list[int]]:
    """Load all draws up to (not including) ``date_str``, ordered by ``issue``."""
    if not DATA_FILE.exists():
        return []
    df = pd.read_csv(
        DATA_FILE, usecols=["issue", "date"] + [f"num_{i}" for i in range(1, 21)]
    )
    df = df[df["date"] < date_str].sort_values("issue").reset_index(drop=True)
    return [[int(row[f"num_{i}"]) for i in range(1, 21)] for _, row in df.iterrows()]


def load_actual_draw(date_str: str) -> set[int] | None:
    """Read the draw for ``date_str``; return None if not available yet."""
    if not DATA_FILE.exists():
        return None
    df = pd.read_csv(DATA_FILE, usecols=["date"] + [f"num_{i}" for i in range(1, 21)])
    rows = df[df["date"] == date_str]
    if rows.empty:
        return None
    row = rows.iloc[0]
    nums = {int(row[f"num_{i}"]) for i in range(1, 21)}
    return nums if len(nums) == 20 else None


# ---------------------------------------------------------------------------
# Top-level orchestration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HyperConsensusOutput:
    date: str
    ranked_seeds: list[str]
    intersections: dict[str, list[int]]  # "top_3" / "top_5"
    unions: dict[str, list[int]]
    supplement_pools: dict[str, list[int]]  # e.g. "top3_pad_grand_20"
    diagnostic: dict[str, object]


def build_hyper_consensus(
    date_str: str,
    density_json_path: Path,
    history: Sequence[Sequence[int]] | None = None,
    target_sizes: Sequence[int] = TARGET_SIZES_DEFAULT,
    min_hit_rate: float = 0.30,
) -> HyperConsensusOutput:
    """Read today's density-optimizer candidates and build the E97 hyper-consensus output."""
    if not density_json_path.exists():
        return HyperConsensusOutput(
            date=date_str,
            ranked_seeds=[],
            intersections={},
            unions={},
            supplement_pools={},
            diagnostic={"error": f"missing {density_json_path}"},
        )

    data = json.loads(density_json_path.read_text(encoding="utf-8"))
    cands = data.get("today_candidates") or {}
    # Build name → stats dict from pool_backtests (the production layout).
    backtests_list = data.get("pool_backtests") or []
    backtests = {
        entry["name"]: entry
        for entry in backtests_list
        if isinstance(entry, Mapping) and entry.get("name")
    }
    ranked = rank_candidates(
        cands, min_hit_rate=min_hit_rate, target_size=20, backtests=backtests
    )
    # 恰为 20 号且带历史回测的候选数 (不设命中率门槛): 区分"无人过线"与"没有候选"。
    n_size20 = len(
        rank_candidates(cands, min_hit_rate=-1.0, target_size=20, backtests=backtests)
    )

    intersections: dict[str, list[int]] = {}
    unions: dict[str, list[int]] = {}
    for k in TOP_K_VALUES:
        i_set = top_k_intersection(cands, ranked, k)
        u_set = top_k_union(cands, ranked, k)
        intersections[f"top_{k}"] = sorted(i_set)
        unions[f"top_{k}"] = sorted(u_set)

    if history is None:
        history = load_history_through(date_str)
    supp = (
        grand_supplement_score(history) if history else {n: 0.0 for n in range(1, 81)}
    )

    supplement_pools: dict[str, list[int]] = {}
    if intersections.get("top_3"):
        anchor3 = set(intersections["top_3"])
        for size in target_sizes:
            padded = pad_anchor(anchor3, supp, target_size=size)
            supplement_pools[f"top3_pad_grand_{size}"] = sorted(padded)
    if intersections.get("top_5"):
        anchor5 = set(intersections["top_5"])
        for size in target_sizes:
            padded = pad_anchor(anchor5, supp, target_size=size)
            supplement_pools[f"top5_pad_grand_{size}"] = sorted(padded)

    diagnostic = {
        "n_ranked": len(ranked),
        "n_size20_candidates": n_size20,
        "top3_intersection_size": len(intersections.get("top_3", [])),
        "top5_intersection_size": len(intersections.get("top_5", [])),
        "top3_union_size": len(unions.get("top_3", [])),
        "top5_union_size": len(unions.get("top_5", [])),
        "min_hit_rate": min_hit_rate,
        "history_draws": len(history),
    }
    return HyperConsensusOutput(
        date=date_str,
        ranked_seeds=ranked[:15],
        intersections=intersections,
        unions=unions,
        supplement_pools=supplement_pools,
        diagnostic=diagnostic,
    )


# ---------------------------------------------------------------------------
# Output rendering
# ---------------------------------------------------------------------------
def render_md(out: HyperConsensusOutput) -> str:
    lines: list[str] = []
    lines.append(f"# 🔍 E97 Hyper-Consensus Pool — {out.date}")
    lines.append("")
    lines.append(
        "> 思路: 取 today_candidates 中历史命中率 >30% 的 SOTA 池, 计算 **top-3 / top-5 交集** 作为"
        "高密度锚池, 用统计特征 (cold + overdue + cycle + tail/zone-balance) 补足到目标 size."
    )
    lines.append("")
    lines.append("**期望**: 任何大小的池每号命中率都是 25%; 小池只是方差更大.")
    lines.append("")
    lines.append(
        f"**top-30 SOTA 种子** (mean hit-rate > 30%): {len(out.ranked_seeds)} 个"
    )
    lines.append("")

    if out.diagnostic.get("error"):
        lines.append(
            f"> 今日无种子: 输入缺失 ({out.diagnostic['error']}), 未生成任何池."
        )
        lines.append("")
    elif not out.ranked_seeds:
        # 诚实回测下各策略的历史命中率都在 25% 附近, 过不了 30% 门槛是常态:
        # 说明原因, 不打印空表。
        n_cand = out.diagnostic.get("n_size20_candidates")
        if n_cand == 0:
            # 不是"无人过线": 连候选都没有, 多半是上游密度优化器出了问题。
            lines.append(
                "> 今日无种子: 没有恰为 20 号且带历史回测的候选策略 "
                "(请检查 `lstm_density_optimizer.json`), 未生成任何池."
            )
        else:
            scope = f"今日 {n_cand} 个候选里" if n_cand else "今日候选里"
            lines.append(
                "> 今日无种子入选: 种子只从恰为 20 号、历史平均命中率 >30% 的策略中选, "
                f"{scope}没有一个过线 —— 诚实回测的种子都在 25% 左右 (i.i.d. 下的预期), "
                "所以交集锚池、并集覆盖池和补足池今天都是空的."
            )
        lines.append("")
    else:
        # Intersection / union
        lines.append("## 🎯 高密度锚池 (交集 — 全部 SOTA 同意的号码)")
        lines.append("")
        lines.append("| K | 交集 size | 号码 |")
        lines.append("|---:|---:|---|")
        for k_label, nums in out.intersections.items():
            k = k_label.replace("top_", "")
            nums_str = ", ".join(f"{n:02d}" for n in nums) if nums else "_(空)_"
            lines.append(f"| {k} | {len(nums)} | {nums_str} |")
        lines.append("")

        lines.append("## 🌐 覆盖池 (并集 — 任一 SOTA 推荐的号码)")
        lines.append("")
        lines.append("| K | 并集 size | 号码 |")
        lines.append("|---:|---:|---|")
        for k_label, nums in out.unions.items():
            k = k_label.replace("top_", "")
            nums_str = ", ".join(f"{n:02d}" for n in nums) if nums else "_(空)_"
            lines.append(f"| {k} | {len(nums)} | {nums_str} |")
        lines.append("")

        lines.append(
            "## 🧩 锚 + 统计补足池 (cold + overdue + cycle + tail/zone balance)"
        )
        lines.append("")
        lines.append("| 池名 | size | 号码 |")
        lines.append("|---|---:|---|")
        for name, nums in sorted(out.supplement_pools.items()):
            nums_str = ", ".join(f"{n:02d}" for n in nums) if nums else "_(空)_"
            lines.append(f"| `{name}` | {len(nums)} | {nums_str} |")
        lines.append("")

    lines.append("## 📊 诊断")
    lines.append("")
    lines.append("```")
    for k, v in out.diagnostic.items():
        lines.append(f"  {k}: {v}")
    lines.append("```")
    lines.append("")
    lines.append("## ⚠️ 诚实免责")
    lines.append("")
    lines.append("- KL8 单池 size=20 稳定 >50% **不可达** (信息论上界 + E89 实证).")
    lines.append(
        "- E97 hyper-consensus 提供**两种使用方式**: (a) 小锚池 (4-16 号): 每号命中率的期望仍是 25%, "
        "池越小单期命中率波动越大; (b) 标准 size=20/25 与现有 SOTA 同级互为对照."
    )
    lines.append(
        "- 多注 (`E97_MULTITICKET.md`) 也到不了稳定的高命中: 三张互不重号的 20 号票, "
        f"至少一张 ≥50% (≥10 中) 的概率约 {p_any_of_three_disjoint_ge10():.1%} "
        "(均匀开奖的精确值); 每张票的期望命中不变."
    )
    return "\n".join(lines) + "\n"


def run(date_str: str, write: bool = True) -> int:
    out_dir = PRED_BASE / date_str
    density_json = out_dir / "lstm_density_optimizer.json"
    out = build_hyper_consensus(date_str, density_json)
    if write:
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / "e97_hyper_consensus.json"
        md_path = out_dir / "E97_HYPER.md"
        # JSON
        payload = asdict(out)
        json_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        # MD
        md_path.write_text(render_md(out), encoding="utf-8")
        print(f"[e97_hyper_consensus] wrote {json_path}")
        print(f"[e97_hyper_consensus] wrote {md_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="E97 Hyper-Consensus pool generator")
    parser.add_argument("--date", type=str, required=True, help="YYYY-MM-DD")
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()
    return run(args.date, write=not args.no_write)


if __name__ == "__main__":
    sys.exit(main())
