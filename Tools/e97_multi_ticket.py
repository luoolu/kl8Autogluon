"""E97 — Multi-Ticket anti-correlated 3-pool strategy.

Goal: deliver an empirically realistic path to 50%+ effective hit rate by
**buying 3 differentiated tickets** instead of one. Max(hits) across 3
anti-correlated pools structurally beats the single-pool 32-50% ceiling.

The three pools are:
* **P1 — LSTM-anchor**: highest-ranked density-optimizer SOTA pool.
* **P2 — Selectivity (anti-staple)**: best density pool that **does not**
  rely on the LSTM-7-pool consensus staples (penalises numbers that appear
  in ≥7 historical SOTA picks).
* **P3 — Pure statistical**: cold + overdue + cycle + tail/zone balance,
  no LSTM signal whatsoever. Built to be anti-correlated with the
  LSTM-driven pools.

Hard constraint: pairwise Jaccard < 0.35 (else two pools are essentially
the same ticket and max-of-K collapses).

Outputs:
  Forecasted/kl8/<date>/e97_multi_ticket.json
  Forecasted/kl8/<date>/E97_MULTITICKET.md

Math (corrected, E148)
----------------------
The original sketch assumed P(>=10/20) ~ 20% per pool and hence ~49% for
max-of-3. Under a uniform draw every 20-number pool has P(>=10/20) = 0.474%
and P(>=8/20) = 7.09% whatever its numbers; three disjoint pools reach only
1.42% / 21.10%. ``render_md`` prints the exact value for the actual pools
(``ticket_overlap.any_hit_probability``). Low overlap raises the chance that
at least one ticket hits; it never raises any ticket's expected hits.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence


# Import the shared statistical helpers from e97_hyper_consensus
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e97_hyper_consensus as hc  # noqa: E402
from ticket_overlap import any_hit_probability  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"
PRED_BASE = PROJECT_ROOT / "Forecasted" / "kl8"

POOL_SIZE = 80
JACCARD_THRESHOLD = 0.35  # max pairwise Jaccard for the 3-pool ensemble


# ---------------------------------------------------------------------------
# Jaccard / anti-correlation utilities
# ---------------------------------------------------------------------------
def jaccard(a: set[int], b: set[int]) -> float:
    """Jaccard similarity: |A∩B| / |A∪B|."""
    if not a and not b:
        return 0.0
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def select_anti_correlated_triplet(
    pools: Sequence[tuple[str, set[int]]],
) -> list[tuple[str, set[int]]]:
    """Pick the 3 pools with the lowest average pairwise Jaccard.

    Falls back to all pools (2 or 1) when fewer than 3 are available.
    Greedy: tries all triplets (O(N^3)) — fine for N ≤ 100.
    """
    if len(pools) <= 3:
        return list(pools)
    best_score = float("inf")
    best_triplet: list[tuple[str, set[int]]] | None = None
    for combo in itertools.combinations(range(len(pools)), 3):
        pairs = [(combo[i], combo[j]) for i in range(3) for j in range(i + 1, 3)]
        avg_j = sum(jaccard(pools[i][1], pools[j][1]) for i, j in pairs) / 3
        if avg_j < best_score:
            best_score = avg_j
            best_triplet = [pools[i] for i in combo]
    return best_triplet or []


# ---------------------------------------------------------------------------
# P3 — pure statistical pool (no LSTM)
# ---------------------------------------------------------------------------
def statistical_pool(
    history: Sequence[Sequence[int]],
    target_size: int = 20,
    weights: Mapping[str, float] | None = None,
) -> list[int]:
    """Build a 20-number pool using only cold/overdue/cycle/tail/zone signals.

    No LSTM, no AG, no NF — by construction anti-correlated with the
    LSTM-derived pools.
    """
    w = dict(
        weights
        or {"cold": 0.30, "overdue": 0.30, "cycle": 0.15, "tail": 0.10, "zone": 0.15}
    )
    s_c = hc._zscore(hc.cold_score(history, 30))
    s_o = hc._zscore(hc.overdue_score(history))
    s_y = hc._zscore(hc.cycle_score(history))
    s_t = hc._zscore(hc.tail_underweight(history, 30))
    s_z = hc._zscore(hc.zone_underweight(history, 30))
    combined = {
        n: w["cold"] * s_c[n]
        + w["overdue"] * s_o[n]
        + w["cycle"] * s_y[n]
        + w["tail"] * s_t[n]
        + w["zone"] * s_z[n]
        for n in range(1, POOL_SIZE + 1)
    }
    ranked = sorted(combined.items(), key=lambda x: -x[1])
    return sorted(n for n, _ in ranked[:target_size])


# ---------------------------------------------------------------------------
# Anti-staple score (E80 style — for P2)
# ---------------------------------------------------------------------------
def anti_staple_score(historical_pools: Sequence[Sequence[int]]) -> dict[int, float]:
    """Score = max_staple_count − times-this-number-appears-in-historical-SOTA.

    Numbers that appear in nearly every historical SOTA pool get a low score
    (so they get penalised by selection). The opposite of LSTM-7-pool consensus.
    """
    counter: Counter[int] = Counter()
    for pool in historical_pools:
        for n in pool:
            counter[int(n)] += 1
    max_c = max(counter.values()) if counter else 1
    return {n: float(max_c - counter.get(n, 0)) for n in range(1, POOL_SIZE + 1)}


# ---------------------------------------------------------------------------
# Max-of-K
# ---------------------------------------------------------------------------
def max_of_k_hits(
    pools: Sequence[tuple[str, set[int]]],
    draw: set[int],
) -> tuple[int, str]:
    """Return (max_hits, name_of_best_pool). (0, '') when pools is empty."""
    if not pools:
        return 0, ""
    best_name = ""
    best_hits = -1
    for name, pool in pools:
        h = len(pool & draw)
        if h > best_hits:
            best_hits = h
            best_name = name
    return best_hits, best_name


# ---------------------------------------------------------------------------
# Top-level orchestration
# ---------------------------------------------------------------------------
@dataclass
class MultiTicketOutput:
    date: str
    p1_name: str
    p1_pool: list[int]
    p2_name: str
    p2_pool: list[int]
    p3_name: str
    p3_pool: list[int]
    pairwise_jaccards: dict[str, float]
    union_size: int
    intersection_size: int
    diagnostic: dict[str, object]


def build_multi_ticket(
    date_str: str,
    density_json_path: Path,
    history: Sequence[Sequence[int]] | None = None,
    min_hit_rate: float = 0.30,
    target_size: int = 20,
) -> MultiTicketOutput:
    """Construct the 3-pool ensemble for ``date_str``.

    P1 = top-ranked SOTA pool.
    P2 = SOTA pool with lowest staple-overlap with P1.
    P3 = pure statistical pool (no LSTM).
    """
    if history is None:
        history = hc.load_history_through(date_str)

    cands: Mapping[str, Mapping] = {}
    backtests: Mapping[str, Mapping] = {}
    if density_json_path.exists():
        data = json.loads(density_json_path.read_text(encoding="utf-8"))
        cands = data.get("today_candidates") or {}
        bt_list = data.get("pool_backtests") or []
        backtests = {
            entry["name"]: entry
            for entry in bt_list
            if isinstance(entry, Mapping) and entry.get("name")
        }
    ranked = hc.rank_candidates(
        cands,
        min_hit_rate=min_hit_rate,
        target_size=target_size,
        backtests=backtests,
    )

    # === P1: top-ranked SOTA ===
    p1_name = ranked[0] if ranked else ""
    p1_pool = set(int(n) for n in cands[p1_name]["pool"]) if p1_name else set()

    # === P2: anti-correlated SOTA ===
    p2_name = ""
    p2_pool: set[int] = set()
    if p1_pool:
        best_jacc = 1.0
        for name in ranked[1:]:
            pool = {int(n) for n in cands[name]["pool"]}
            j = jaccard(p1_pool, pool)
            if j < best_jacc and j <= JACCARD_THRESHOLD:
                best_jacc = j
                p2_name = name
                p2_pool = pool
        # Fallback: just pick the next-ranked even if above threshold
        if not p2_name and len(ranked) >= 2:
            p2_name = ranked[1]
            p2_pool = {int(n) for n in cands[p2_name]["pool"]}

    # === P3: pure statistical (no LSTM) ===
    p3_name = "statistical_cold_overdue_cycle_tail_zone"
    p3_pool = set(statistical_pool(history, target_size=target_size))

    pairwise = {
        "p1_p2": round(jaccard(p1_pool, p2_pool), 4),
        "p1_p3": round(jaccard(p1_pool, p3_pool), 4),
        "p2_p3": round(jaccard(p2_pool, p3_pool), 4),
    }

    union = p1_pool | p2_pool | p3_pool
    intersection = p1_pool & p2_pool & p3_pool

    diagnostic = {
        "n_ranked_seeds": len(ranked),
        "history_draws": len(history),
        "jaccard_threshold": JACCARD_THRESHOLD,
        "target_size": target_size,
    }
    return MultiTicketOutput(
        date=date_str,
        p1_name=p1_name,
        p1_pool=sorted(p1_pool),
        p2_name=p2_name,
        p2_pool=sorted(p2_pool),
        p3_name=p3_name,
        p3_pool=sorted(p3_pool),
        pairwise_jaccards=pairwise,
        union_size=len(union),
        intersection_size=len(intersection),
        diagnostic=diagnostic,
    )


def exact_odds_lines(pools: Sequence[Sequence[int]]) -> list[str]:
    """Exact uniform-draw odds that at least one non-empty pool reaches 8/10 hits."""
    live = [list(pool) for pool in pools if pool]
    single8 = any_hit_probability([range(1, 21)], 8)
    single10 = any_hit_probability([range(1, 21)], 10)
    if not live:
        return ["> 今日无有效池。"]
    return [
        f"> 精确概率（均匀开奖）：这 {len(live)} 注至少一注 ≥8中 **{any_hit_probability(live, 8):.2%}**，"
        f"至少一注 ≥10中 **{any_hit_probability(live, 10):.2%}**；"
        f"单个20号池恒为 {single8:.2%} / {single10:.2%}，与选号无关。",
        "> 注间重号越少，“至少一注”概率越接近各注之和；每注期望命中不变（20号池恒为5中）。",
    ]


def render_md(out: MultiTicketOutput) -> str:
    lines: list[str] = []
    lines.append(f"# 🎫 E97 Multi-Ticket — {out.date}")
    lines.append("")
    lines.append(
        f"> 3 注差异化策略；目标为非空池两两 jaccard ≤ {JACCARD_THRESHOLD}，候选不足时会回退并在下表标 ⚠️."
    )
    lines += exact_odds_lines([out.p1_pool, out.p2_pool, out.p3_pool])
    empty = [
        label for label, pool in (("P1", out.p1_pool), ("P2", out.p2_pool)) if not pool
    ]
    if empty:
        lines.append(
            f"> {'/'.join(empty)} 为空：P1/P2 只从恰为20号、历史平均命中率 >30% 的种子策略中选，"
            "而诚实回测的种子都在 25% 左右（i.i.d. 下的预期），因此无种子入选；空池不是 0 中票，也不计入上面的概率。"
        )
    lines.append("")

    lines.append("## 🎯 三注池")
    lines.append("")
    lines.append("| # | 名称 | size | 号码 |")
    lines.append("|---:|---|---:|---|")
    for label, name, pool in [
        ("P1", out.p1_name, out.p1_pool),
        ("P2", out.p2_name, out.p2_pool),
        ("P3", out.p3_name, out.p3_pool),
    ]:
        nums = ", ".join(f"{n:02d}" for n in pool) if pool else "_(空)_"
        lines.append(f"| {label} | `{name or '-'}` | {len(pool)} | {nums} |")
    lines.append("")

    lines.append("## 🔗 池间相关性")
    lines.append("")
    lines.append("| 配对 | Jaccard | 评估 |")
    lines.append("|---|---:|---|")
    sizes = {"p1": out.p1_pool, "p2": out.p2_pool, "p3": out.p3_pool}
    for k, v in out.pairwise_jaccards.items():
        if not all(sizes.get(part) for part in k.split("_")):
            lines.append(f"| {k} | — | 含空池，未参与 |")
            continue
        mark = "✅" if v <= JACCARD_THRESHOLD else "⚠️"
        lines.append(f"| {k} | {v:.3f} | {mark} (上限 {JACCARD_THRESHOLD}) |")
    lines.append("")

    lines.append("## 📊 集合统计")
    lines.append("")
    lines.append(f"- **并集 size**: {out.union_size} (3 注覆盖的总号码数)")
    lines.append(f"- **交集 size**: {out.intersection_size} (3 池都包含的号码)")
    lines.append("")

    lines.append("## 💡 用法")
    lines.append("")
    lines.append(
        "1. 有效注各 ¥2，看 max(hits)；概率见页首精确值，期望回报与单注相同（返奖率约 57.5%）。"
    )
    lines.append(
        f"2. 并集 size={out.union_size} 仅是覆盖统计，不是可投注票型；平均命中恒为 size×25%。"
    )
    lines.append("")

    lines.append("## 📊 诊断")
    lines.append("")
    lines.append("```")
    for k, v in out.diagnostic.items():
        lines.append(f"  {k}: {v}")
    lines.append("```")
    lines.append("")
    return "\n".join(lines) + "\n"


def run(date_str: str, write: bool = True) -> int:
    out_dir = PRED_BASE / date_str
    density_json = out_dir / "lstm_density_optimizer.json"
    out = build_multi_ticket(date_str, density_json)
    if write:
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / "e97_multi_ticket.json"
        md_path = out_dir / "E97_MULTITICKET.md"
        payload = asdict(out)
        json_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        md_path.write_text(render_md(out), encoding="utf-8")
        print(f"[e97_multi_ticket] wrote {json_path}")
        print(f"[e97_multi_ticket] wrote {md_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="E97 Multi-Ticket 3-pool generator")
    parser.add_argument("--date", type=str, required=True)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()
    return run(args.date, write=not args.no_write)


if __name__ == "__main__":
    sys.exit(main())
