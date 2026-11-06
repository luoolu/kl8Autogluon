"""E101 honest headline — evidence-based, CI-grounded daily KL8 recommendation.

Motivation (E101, 2026-05-30): an 8-dimension signal dig + 4-model audit found
**no exploitable per-number signal** — KL8 is statistically indistinguishable
from i.i.d. Bernoulli(0.25). An independent day-level re-check (10 scored days,
2026-05-20..29) further showed:

* the LSTM **density family** (`*_core15_cold5`, `*_core17_cold5_22`) is the best
  *available* construction — ~0.30 hit-rate point estimate — but its bootstrap
  CI_lo dips to ~0.245, i.e. it is **not statistically proven** above random;
* the raw **staple consensus** (`top5_vote20` / 7-pool hard vote) sits at/below
  random (~0.235) — the E80 "negative-edge staple" problem; leading the headline
  with it was a recommendation-quality bug.

So the honest headline (a) leads with the density family, (b) reports day-level
walk-forward CI rather than inflated small-n point estimates, (c) demotes the
staple consensus, (d) surfaces the de-correlated max-of-3 multi-ticket as the
only "more hits" lever (a mechanical max-over-k effect, not a per-ticket edge),
and (e) caps expectations (KL8 long-run return ~57.5%; entertainment-grade).

This module keeps pure logic (scoring / de-correlation / markdown) separate from
IO so the recommendation construction is unit-tested.
"""

from __future__ import annotations

from dataclasses import dataclass, field

RANDOM_HIT_RATE = 0.25


# ── pure scoring / construction ─────────────────────────────────────────────


def score_pool(pool: list[int], actual: set[int]) -> int:
    """How many numbers in ``pool`` were actually drawn."""
    return len(set(pool) & actual)


def jaccard(a: list[int], b: list[int]) -> float:
    """Jaccard similarity of two pools (0 = disjoint, 1 = identical)."""
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    union = sa | sb
    return len(sa & sb) / len(union) if union else 0.0


@dataclass(frozen=True)
class BacktestStat:
    pool_name: str
    n: int
    size: int
    mean_hits: float
    hit_rate: float
    ci_lo: float
    ci_hi: float
    hits: tuple[int, ...]

    @property
    def beats_random(self) -> bool:
        """CI lower bound strictly above the 0.25 random baseline."""
        return self.ci_lo > RANDOM_HIT_RATE

    @property
    def verdict(self) -> str:
        if self.ci_lo > RANDOM_HIT_RATE:
            return "above-random (CI-clear)"
        if self.hit_rate > RANDOM_HIT_RATE:
            return "best-available (point>0.25, CI includes random)"
        return "at/below random"


def _bootstrap_ci(
    rates: list[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 12345
) -> tuple[float, float]:
    import numpy as np

    arr = np.asarray(rates, dtype=float)
    if arr.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    boot = rng.choice(arr, size=(n_boot, arr.size), replace=True).mean(axis=1)
    return (
        float(np.quantile(boot, alpha / 2)),
        float(np.quantile(boot, 1 - alpha / 2)),
    )


def backtest_pool(
    pool_name: str,
    daily_pools: list[list[int]],
    daily_actuals: list[set[int]],
) -> BacktestStat:
    """Day-level walk-forward stats: each ``daily_pools[i]`` was the pool
    recommended for the draw whose result is ``daily_actuals[i]``.

    This is the honest evaluation — the pool for day *i* is scored only against
    day *i*'s real draw, exactly as it would have been played.
    """
    if len(daily_pools) != len(daily_actuals):
        raise ValueError("daily_pools and daily_actuals length mismatch")
    hits = [score_pool(p, a) for p, a in zip(daily_pools, daily_actuals)]
    size = len(daily_pools[0]) if daily_pools else 0
    rates = [h / size for h in hits] if size else [0.0] * len(hits)
    lo, hi = _bootstrap_ci(rates)
    mean_hits = sum(hits) / len(hits) if hits else 0.0
    return BacktestStat(
        pool_name=pool_name,
        n=len(hits),
        size=size,
        mean_hits=mean_hits,
        hit_rate=(mean_hits / size) if size else 0.0,
        ci_lo=lo,
        ci_hi=hi,
        hits=tuple(hits),
    )


@dataclass
class MultiTicket:
    chosen: list[str] = field(default_factory=list)
    tickets: list[list[int]] = field(default_factory=list)
    union: list[int] = field(default_factory=list)
    mean_pairwise_jaccard: float = 1.0


def decorrelated_max_of_3(
    source_pools: dict[str, list[int]],
    max_jaccard: float = 0.9,
    k: int = 3,
) -> MultiTicket:
    """Greedily pick ``k`` maximally de-correlated source pools.

    Start from the pool with the lowest mean Jaccard to the others, then keep
    adding the candidate whose max Jaccard to the already-chosen set is smallest
    (and below ``max_jaccard`` when possible). Returns the chosen names, their
    tickets, the de-duplicated union pool, and the mean pairwise Jaccard.

    The union of de-correlated tickets is the only validated "more hits" lever:
    a mechanical max-over-k-draws effect, NOT a per-ticket edge.
    """
    names = [n for n, p in source_pools.items() if p]
    if not names:
        return MultiTicket()
    if len(names) <= k:
        chosen = names
    else:
        # seed: pool with lowest average similarity to the rest
        def avg_sim(n: str) -> float:
            others = [m for m in names if m != n]
            return sum(jaccard(source_pools[n], source_pools[m]) for m in others) / len(
                others
            )

        chosen = [min(names, key=avg_sim)]
        while len(chosen) < k:
            rest = [n for n in names if n not in chosen]
            # candidate minimising the worst-case similarity to chosen set
            nxt = min(
                rest,
                key=lambda n: max(
                    jaccard(source_pools[n], source_pools[c]) for c in chosen
                ),
            )
            chosen.append(nxt)

    tickets = [sorted(source_pools[n]) for n in chosen]
    union = sorted(set().union(*[set(t) for t in tickets]))
    pairs = [
        jaccard(tickets[i], tickets[j])
        for i in range(len(tickets))
        for j in range(i + 1, len(tickets))
    ]
    mpj = sum(pairs) / len(pairs) if pairs else 1.0
    return MultiTicket(
        chosen=chosen, tickets=tickets, union=union, mean_pairwise_jaccard=mpj
    )


def format_pool(pool: list[int]) -> str:
    return ", ".join(f"{n:02d}" for n in sorted(pool))


# ── markdown ────────────────────────────────────────────────────────────────

_BEGIN = "<!-- E101-HONEST-HEADLINE-BEGIN -->"
_END = "<!-- E101-HONEST-HEADLINE-END -->"


def build_headline_md(
    date: str,
    primary: BacktestStat,
    primary_pool_today: list[int],
    others: list[BacktestStat],
    multiticket: MultiTicket,
) -> str:
    """Render the honest E101 headline block (idempotent markers included)."""
    lines: list[str] = [_BEGIN, f"# 🎯 KL8 E101 诚实头版 — {date}", ""]
    lines += [
        "> **E101 结论 (8 维信号挖掘 + 4 模型审计, 全部 negative)**: KL8 每号 ≈ i.i.d. "
        "Bernoulli(0.25); 因果 walk-forward 下**无任何构造 CI 下界 > 0.25**。下方为"
        "**最佳可得**构造 (点估计 > 随机) 而非已证实的 edge。",
        "",
        "## ⭐ 主推 (size-20, 密度家族 — 非 staple 共识)",
        "",
        "```",
        format_pool(primary_pool_today),
        "```",
        "",
        f"- 策略: `{primary.pool_name}`",
        f"- 全部历史日级回测: 均值 **{primary.mean_hits:.2f}/{primary.size}** "
        f"(命中率 {primary.hit_rate:.1%}), 95%CI [{primary.ci_lo:.1%}, {primary.ci_hi:.1%}] — "
        f"**{primary.verdict}**",
        f"- 逐日命中: {list(primary.hits)} (高方差; 单日范围 {min(primary.hits)}–{max(primary.hits)})",
        "",
        "## 🌐 “更多命中” = 去相关 max-of-3 多注 (唯一有据的杠杆)",
        "",
        "> 机械的 max-over-3-draws 效应, **不是 per-ticket edge**。三注跨类别去相关 "
        f"(平均成对 Jaccard {multiticket.mean_pairwise_jaccard:.2f}):",
        "",
    ]
    for nm, tk in zip(multiticket.chosen, multiticket.tickets):
        lines += [f"- **{nm}**: `{format_pool(tk)}`"]
    lines += [
        "",
        f"- **3 注并集 ({len(multiticket.union)} 号, 尾部覆盖)**: `{format_pool(multiticket.union)}`",
        "",
        "## 📊 其它构造 (全部历史日级回测对照)",
        "",
        "| 策略 | size | 均值 | 命中率 | 95%CI | 判定 |",
        "|---|---:|---:|---:|---|---|",
    ]
    for s in [primary, *others]:
        lines += [
            f"| `{s.pool_name}` | {s.size} | {s.mean_hits:.2f} | {s.hit_rate:.1%} | "
            f"[{s.ci_lo:.1%}, {s.ci_hi:.1%}] | {s.verdict} |"
        ]
    lines += [
        "| 随机基线 | 20 | 5.00 | 25.0% | — | — |",
        "",
        "## 💡 诚实说明",
        "",
        "- **不推 staple 共识**: 原 `top5_vote20` / 7-池硬投票 早期样本命中率 ≈ 23.5% **低于随机** "
        "(E80 负 edge 常客问题) — 已从头版降级。",
        "- **小样本警告**: 报告中 n=5 的 “P(≥8)=80%” 类数字是噪声, 勿当真。",
        "- **EV 上限**: KL8 长期返奖率 ≈57.5%, 任何构造净负 EV; 这是娱乐级方差塑形, 不是投资 edge。",
        _END,
        "",
    ]
    return "\n".join(lines)


def prepend_block(
    existing: str, block: str, begin: str = _BEGIN, end: str = _END
) -> str:
    """Idempotently prepend ``block`` to ``existing``, replacing any prior block
    delimited by ``begin``/``end``.
    """
    if begin in existing and end in existing:
        pre = existing.split(begin, 1)[0]
        post = existing.split(end, 1)[1]
        existing = pre + post
    return block.rstrip() + "\n\n" + existing.lstrip("\n")


# ── IO layer (kept thin; pure logic above is unit-tested) ────────────────────

PRIMARY_POOL = "lstm_h256w50_core15_cold5"
OTHER_POOLS = ["lstm_core15_cold5_vote20", "lstm_core17_cold5_22", "top5_vote20"]


def load_actuals_by_date(data_path: str) -> dict[str, set[int]]:
    """Map ``YYYY-MM-DD`` -> set of 20 drawn numbers (issue-ordered, de-duped)."""
    import pandas as pd

    cols = ["issue", "date", *[f"num_{i}" for i in range(1, 21)]]
    df = pd.read_csv(data_path, usecols=cols)
    df = df.sort_values("issue").drop_duplicates("issue", keep="last")
    out: dict[str, set[int]] = {}
    numc = [f"num_{i}" for i in range(1, 21)]
    for _, row in df.iterrows():
        d = str(pd.Timestamp(row["date"]).date())
        out[d] = {int(row[c]) for c in numc}
    return out


def ag_vote_top20(predictions_csv: str, k: int = 20) -> list[int]:
    """AG top-``k`` by vote frequency across all model×quantile rows."""
    import csv
    from collections import Counter

    cnt: Counter[int] = Counter()
    with open(predictions_csv) as f:
        for row in csv.DictReader(f):
            for c, v in row.items():
                if c.startswith("number_") and v not in (None, ""):
                    n = int(float(v))
                    if 1 <= n <= 80:
                        cnt[n] += 1
    return sorted(n for n, _ in cnt.most_common(k))


def nf_patchtst_top20(nf_predictions_csv: str) -> list[int]:
    """The PatchTST (non-degenerate) NF top-20; falls back to first row."""
    import csv

    rows = list(csv.DictReader(open(nf_predictions_csv)))
    chosen = next(
        (r for r in rows if "PatchTST" in r.get("window", "")),
        rows[0] if rows else None,
    )
    if not chosen:
        return []
    return sorted(int(v) for c, v in chosen.items() if c.startswith("num_") and v)


def _candidate_pool(date_dir: str, name: str) -> list[int] | None:
    import json
    import os

    p = os.path.join(date_dir, "lstm_density_optimizer.json")
    if not os.path.exists(p):
        return None
    tc = json.load(open(p)).get("today_candidates", {})
    entry = tc.get(name)
    return list(entry["pool"]) if entry and "pool" in entry else None


def collect_daily(
    pred_base: str, name: str, actuals: dict[str, set[int]]
) -> tuple[list, list]:
    """Gather (pool, actual) pairs across every past date dir that has both a
    recommended pool for ``name`` and a known real draw."""
    import glob
    import os

    pools, acts = [], []
    for date_dir in sorted(glob.glob(os.path.join(pred_base, "20*-*-*"))):
        date = os.path.basename(date_dir)
        if date not in actuals:
            continue
        pool = _candidate_pool(date_dir, name)
        if pool:
            pools.append(pool)
            acts.append(actuals[date])
    return pools, acts


def main(argv: list[str] | None = None) -> int:
    import argparse
    import os

    ap = argparse.ArgumentParser(description="E101 honest headline generator")
    ap.add_argument("--date", required=True, help="target date YYYY-MM-DD")
    ap.add_argument("--pred-base", default="Forecasted/kl8")
    ap.add_argument("--data", default="Data/kl8_data.csv")
    args = ap.parse_args(argv)

    date_dir = os.path.join(args.pred_base, args.date)
    # E152: only draws before the target, so a re-run after the draw cannot leak it.
    actuals = {
        d: a for d, a in load_actuals_by_date(args.data).items() if d < args.date
    }

    primary_today = _candidate_pool(date_dir, PRIMARY_POOL) or []
    pools, acts = collect_daily(args.pred_base, PRIMARY_POOL, actuals)
    primary_stat = backtest_pool(PRIMARY_POOL, pools, acts)
    others = []
    for nm in OTHER_POOLS:
        p, a = collect_daily(args.pred_base, nm, actuals)
        if p:
            others.append(backtest_pool(nm, p, a))

    sources = {"LSTM-density": primary_today}
    ag = ag_vote_top20(os.path.join(date_dir, "predictions.csv"))
    if ag:
        sources["AG-vote"] = ag
    nf = nf_patchtst_top20(os.path.join(date_dir, "nf_predictions.csv"))
    if nf:
        sources["NF-PatchTST"] = nf
    joint = _candidate_pool(date_dir, "joint_lstm_xlstm_all_vote20")
    if joint:
        sources["xLSTM-joint"] = joint
    mt = decorrelated_max_of_3(sources, max_jaccard=0.9, k=3)

    md = build_headline_md(args.date, primary_stat, primary_today, others, mt)
    out_path = os.path.join(date_dir, "E101_HONEST_HEADLINE.md")
    with open(out_path, "w") as f:
        f.write(md)
    print(f"wrote {out_path}")

    for report in ("PRECISION_REPORT.md", "DAILY_SOTA.md"):
        rp = os.path.join(date_dir, report)
        if os.path.exists(rp):
            existing = open(rp).read()
            open(rp, "w").write(prepend_block(existing, md))
            print(f"prepended honest headline to {rp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
