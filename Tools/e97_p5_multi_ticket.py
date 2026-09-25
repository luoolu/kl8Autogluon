"""E97 — Phase 3 Track B: extend Multi-Ticket from 3 to 5 anti-correlated pools.

Adds two new pool sources that are genuinely independent of the existing
LSTM-baseline aggregations:

* **P4 — LSTM-cov consensus**: top-voted numbers from the Phase-2
  ``lstm_predictions_cov.csv`` (covariate-augmented LSTM). Even though
  E98 showed cov does not lift the family-level hit rate, the **per-config
  jaccard against baseline is only 0.65**, so P4 is structurally
  uncorrelated and can carry max-of-K diversification value.
* **P5 — AG-Bonferroni top-20**: read from ``high_prob_report.json`` —
  the AutoGluon q-band concentration signal that powered OPT_55+. This
  source is fully independent of every LSTM/xLSTM/NF model.

Output: ``e97_p5_multi_ticket.json`` + ``E97_P5_MULTITICKET.md``.

Odds (corrected, E148)
----------------------
The original sketch assumed P(>=10/20) ~ 10% per pool (~40% for max-of-5).
Under a uniform draw it is 0.474% per 20-number pool whatever the numbers;
even four fully disjoint pools reach only 1.90%. ``render_md`` prints the
exact any-pool odds for the actual pools.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e97_hyper_consensus as hc  # noqa: E402
import e97_multi_ticket as mt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRED_BASE = PROJECT_ROOT / "Forecasted" / "kl8"

POOL_SIZE = 80
TARGET_SIZE = 20
JACCARD_CAP_P5 = 0.40  # 5 anti-correlated pools is harder; slightly looser cap


# ---------------------------------------------------------------------------
# Pool builders for the two new sources
# ---------------------------------------------------------------------------
def lstm_cov_consensus_pool(date_dir: Path, target_size: int = TARGET_SIZE) -> set[int]:
    """Top ``target_size`` numbers by vote count across LSTM-cov configs."""
    csv_path = date_dir / "lstm_predictions_cov.csv"
    if not csv_path.exists():
        return set()
    df = pd.read_csv(csv_path)
    num_cols = [c for c in df.columns if c.startswith("num_")]
    votes: Counter[int] = Counter()
    for _, row in df.iterrows():
        for c in num_cols:
            v = row[c]
            if pd.notna(v):
                votes[int(v)] += 1
    return {n for n, _ in votes.most_common(target_size)}


def ag_bonferroni_pool(date_dir: Path, target_size: int = TARGET_SIZE) -> set[int]:
    """Top-K numbers from high_prob_report.json (AG Bonferroni 154-predictor consensus)."""
    fp = date_dir / "high_prob_report.json"
    if not fp.exists():
        return set()
    try:
        data = json.loads(fp.read_text(encoding="utf-8"))
    except Exception:
        return set()
    table = data.get("score_table") or data.get("scores") or []
    if not table:
        return set()
    scored: list[tuple[int, float]] = []
    for row in table:
        n = int(row.get("number") or row.get("num") or 0)
        score = float(row.get("score", 0.0))
        if 1 <= n <= 80:
            scored.append((n, score))
    scored.sort(key=lambda x: -x[1])
    return {n for n, _ in scored[:target_size]}


def xlstm_cov_consensus_pool(
    date_dir: Path, target_size: int = TARGET_SIZE
) -> set[int]:
    """Fallback signal source — xLSTM-cov top vote."""
    csv_path = date_dir / "xlstm_predictions_cov.csv"
    if not csv_path.exists():
        return set()
    df = pd.read_csv(csv_path)
    num_cols = [c for c in df.columns if c.startswith("num_")]
    votes: Counter[int] = Counter()
    for _, row in df.iterrows():
        for c in num_cols:
            v = row[c]
            if pd.notna(v):
                votes[int(v)] += 1
    return {n for n, _ in votes.most_common(target_size)}


# ---------------------------------------------------------------------------
# Anti-correlated 5-pool selector
# ---------------------------------------------------------------------------
def jaccard(a: set[int], b: set[int]) -> float:
    return mt.jaccard(a, b)


def select_with_p5_fallback(base, p5_options, cap):
    """Select with the first P5 option the capped selector accepts.

    AG-Bonferroni is preferred; when it duplicates or nearly duplicates an
    earlier ticket (rejected by the cap), the xLSTM-cov alternate is tried.
    """
    for option in p5_options:
        selected = select_anti_correlated_five([*base, option], jaccard_cap=cap)
        if option[0] in {name for name, _ in selected}:
            return selected
    return select_anti_correlated_five(list(base), jaccard_cap=cap)


def select_anti_correlated_five(
    candidates: list[tuple[str, set[int]]],
    *,
    jaccard_cap: float = JACCARD_CAP_P5,
) -> list[tuple[str, set[int]]]:
    """Pick up to 5 pools whose average pairwise Jaccard is minimised.

    Greedy: start with the highest-priority pool (first), then add the
    candidate whose mean-Jaccard against the current set is lowest. A
    candidate identical to a selected pool, or whose mean Jaccard exceeds
    ``jaccard_cap``, is never added (a repeated ticket adds no coverage).
    """
    if not candidates:
        return []
    selected: list[tuple[str, set[int]]] = [candidates[0]]
    remaining = candidates[1:]
    while remaining and len(selected) < 5:
        best_idx = -1
        best_score = float("inf")
        for i, cand in enumerate(remaining):
            if any(cand[1] == s[1] for s in selected):
                continue
            avg_j = (
                sum(jaccard(cand[1], s[1]) for s in selected) / len(selected)
                if selected
                else 0.0
            )
            if avg_j > jaccard_cap:
                continue
            if avg_j < best_score:
                best_score = avg_j
                best_idx = i
        if best_idx < 0:
            break
        selected.append(remaining.pop(best_idx))
    return selected


# ---------------------------------------------------------------------------
# Top-level output
# ---------------------------------------------------------------------------
@dataclass
class P5MultiTicketOutput:
    date: str
    pools: list[dict]  # each {"label","name","size","pool":[...]}
    pairwise_jaccards: dict[str, float]
    union_size: int
    intersection_size: int
    pairwise_jaccard_mean: float
    diagnostic: dict[str, object]


def build_p5_multi_ticket(
    date_str: str,
    history: Sequence[Sequence[int]] | None = None,
    target_size: int = TARGET_SIZE,
) -> P5MultiTicketOutput:
    """Construct a 5-pool ensemble for ``date_str``."""
    if history is None:
        history = hc.load_history_through(date_str)

    date_dir = PRED_BASE / date_str
    density_json = date_dir / "lstm_density_optimizer.json"

    # Build candidate pools with priority order.
    candidates: list[tuple[str, set[int]]] = []

    # P1+P2: pull from existing 3-pool builder (it already gives an anti-correlated pair)
    base3 = mt.build_multi_ticket(
        date_str, density_json, history=history, target_size=target_size
    )
    p1_pool = set(base3.p1_pool)
    p2_pool = set(base3.p2_pool)
    p3_pool = set(base3.p3_pool)
    if p1_pool:
        candidates.append((f"P1_{base3.p1_name or 'lstm_top_sota'}", p1_pool))
    if p2_pool:
        candidates.append((f"P2_{base3.p2_name or 'lstm_anti_sota'}", p2_pool))
    if p3_pool:
        candidates.append(("P3_statistical_no_lstm", p3_pool))

    # P4: LSTM-cov consensus
    p4_pool = lstm_cov_consensus_pool(date_dir, target_size=target_size)
    if p4_pool:
        candidates.append(("P4_lstm_cov_consensus", p4_pool))

    # P5: AG-Bonferroni top, else xLSTM-cov consensus when AG is rejected
    p5_options = [
        (label, pool)
        for label, pool in (
            ("P5_ag_bonferroni", ag_bonferroni_pool(date_dir, target_size=target_size)),
            (
                "P5_xlstm_cov_consensus",
                xlstm_cov_consensus_pool(date_dir, target_size=target_size),
            ),
        )
        if pool
    ]

    # Anti-correlated selection — keeps the first (P1) anchor, picks 4 more
    selected = select_with_p5_fallback(candidates, p5_options, JACCARD_CAP_P5)

    # Pool list
    pools = [
        {
            "label": label.split("_", 1)[0],
            "name": label.split("_", 1)[1] if "_" in label else label,
            "size": len(pool),
            "pool": sorted(pool),
        }
        for label, pool in selected
    ]

    # Pairwise jaccards
    pairwise: dict[str, float] = {}
    j_values: list[float] = []
    for (i, a), (j, b) in combinations(enumerate(selected), 2):
        key = f"{pools[i]['label']}_{pools[j]['label']}"
        v = round(jaccard(a[1], b[1]), 4)
        pairwise[key] = v
        j_values.append(v)
    pairwise_mean = float(np.mean(j_values)) if j_values else 0.0

    union_set: set[int] = set()
    intersection_set: set[int] | None = None
    for _, p in selected:
        union_set |= p
        intersection_set = (
            p.copy() if intersection_set is None else intersection_set & p
        )
    intersection_set = intersection_set or set()

    diagnostic = {
        "n_candidates": len(candidates),
        "n_selected": len(selected),
        "history_draws": len(history),
        "jaccard_cap": JACCARD_CAP_P5,
        "pairwise_jaccard_mean": pairwise_mean,
    }
    return P5MultiTicketOutput(
        date=date_str,
        pools=pools,
        pairwise_jaccards=pairwise,
        union_size=len(union_set),
        intersection_size=len(intersection_set),
        pairwise_jaccard_mean=pairwise_mean,
        diagnostic=diagnostic,
    )


def render_md(out: P5MultiTicketOutput) -> str:
    lines: list[str] = []
    lines.append(f"# 🎫 E97 P5 Multi-Ticket — {out.date}")
    lines.append("")
    lines.append(
        f"> 多注差异化策略：有效 {len([p for p in out.pools if p['pool']])} 注，"
        f"平均 jaccard = {out.pairwise_jaccard_mean:.3f} (上限 {JACCARD_CAP_P5})."
    )
    lines += mt.exact_odds_lines([p["pool"] for p in out.pools])
    lines.append("")

    lines.append("## 🎯 五注池")
    lines.append("")
    lines.append("| # | 名称 | size | 号码 |")
    lines.append("|---|---|---:|---|")
    for p in out.pools:
        nums = ", ".join(f"{n:02d}" for n in p["pool"]) if p["pool"] else "_(空)_"
        lines.append(f"| {p['label']} | `{p['name']}` | {p['size']} | {nums} |")
    lines.append("")

    lines.append("## 🔗 池间相关性 (pairwise Jaccard)")
    lines.append("")
    lines.append("| 配对 | Jaccard | 评估 |")
    lines.append("|---|---:|---|")
    for k, v in out.pairwise_jaccards.items():
        mark = "✅" if v <= JACCARD_CAP_P5 else "⚠️"
        lines.append(f"| {k} | {v:.3f} | {mark} (上限 {JACCARD_CAP_P5}) |")
    lines.append("")

    lines.append("## 📊 集合统计")
    lines.append("")
    lines.append(f"- **并集 size**: {out.union_size} (5 注覆盖的总号码数)")
    lines.append(f"- **交集 size**: {out.intersection_size}")
    lines.append("")

    lines.append("## 💡 用法")
    lines.append("")
    labels = "+".join(p["label"] for p in out.pools if p["pool"])
    lines.append(
        f"1. 有效注 {labels} 各 ¥2，看 max(hits)；概率见页首精确值，期望回报与单注相同。"
    )
    lines.append(f"2. 并集 size={out.union_size} 仅是覆盖统计，不是可投注票型。")
    lines.append("")

    lines.append("## 📊 诊断")
    lines.append("")
    lines.append("```")
    for k, v in out.diagnostic.items():
        lines.append(f"  {k}: {v}")
    lines.append("```")
    return "\n".join(lines) + "\n"


def run(date_str: str, write: bool = True) -> int:
    out = build_p5_multi_ticket(date_str)
    if write:
        out_dir = PRED_BASE / date_str
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / "e97_p5_multi_ticket.json"
        md_path = out_dir / "E97_P5_MULTITICKET.md"
        json_path.write_text(
            json.dumps(asdict(out), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        md_path.write_text(render_md(out), encoding="utf-8")
        print(f"[e97_p5_multi_ticket] wrote {json_path}")
        print(f"[e97_p5_multi_ticket] wrote {md_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="E97 P5 Multi-Ticket generator")
    parser.add_argument("--date", type=str, required=True)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()
    return run(args.date, write=not args.no_write)


if __name__ == "__main__":
    sys.exit(main())
