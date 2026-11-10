#!/usr/bin/env python3
"""E118 — 选5/6/7/8/9/10 全中方案与高密度方案规划器 (kl8, 模型后处理).

用户 2026-07-07: 模型后处理、选号优化空间还很大, 研究选5..10 的全中方案和高密度方案。

诚实数学 (i.i.d. Bernoulli(0.25), E106..E117 共 20 次独立确认):
- 单注选k全中概率固定: P = C(20,k)/C(80,k), 与选号方法无关;
- 唯一可操作的杠杆是**组合学**: 把 m 个候选号"全包"成 C(m,k) 注, 则
  P(至少一注全中) = P(池内命中数 X ≥ k), X ~ Hypergeom(80, 20, m) —
  用钱换概率, EV 不变 (KL8 返奖率 ~57.5%);
- 本工具做三件事: ① 每档 k 给出当日单式推荐 (全方法投票 top-k, drop_yesterday,
  与 CONFIDENCE_CORE 同源); ② 给出全包池成本-概率表 (m 从 k 到 k+8);
  ③ 对全部历史预测日做快照回放 (回放各日目录里现存的预测快照, 并非前瞻封存),
  展示该策略各命中数的频率 vs 理论值, 并给出对精确超几何零假设的 z 值。

输出: Forecasted/kl8/<date>/PICK_K_PLANNER.md + pick_k_planner.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import date
from math import comb, sqrt
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = PROJECT_ROOT / "Data" / "kl8_data.csv"
FORECAST_DIR = PROJECT_ROOT / "Forecasted" / "kl8"

N_UNIVERSE = 80
N_DRAWN = 20
K_RANGE = range(5, 11)
TICKET_PRICE = 2  # 元
# 全中奖金 (单注, 元; 选十为最高浮动奖)
PRIZE = {5: 1000, 6: 3000, 7: 10000, 8: 50000, 9: 300000, 10: 5_000_000}


# ---------------------------------------------------------------------------
# 诚实数学
# ---------------------------------------------------------------------------
def p_single_all_k(k: int) -> float:
    """单注选 k 全中概率 = C(20,k)/C(80,k)."""
    return comb(N_DRAWN, k) / comb(N_UNIVERSE, k)


def hypergeom_pmf(x: int, m: int) -> float:
    """P(池大小 m 内命中数 = x), X ~ Hypergeom(80, 20, m)."""
    if x < 0 or x > min(m, N_DRAWN):
        return 0.0
    return comb(N_DRAWN, x) * comb(N_UNIVERSE - N_DRAWN, m - x) / comb(N_UNIVERSE, m)


def p_pool_at_least(k: int, m: int) -> float:
    """P(池内命中数 ≥ k) = 全包 C(m,k) 注时至少一注全中的概率."""
    return sum(hypergeom_pmf(x, m) for x in range(k, min(m, N_DRAWN) + 1))


def null_mean_hits_z(k: int, mean_hits: float, n_days: int) -> float:
    """z of a k-number pick's mean hits over ``n_days`` draws vs the exact null.

    Hits of any fixed k-set are Hypergeom(80, 20, k): mean 0.25·k, variance
    k·0.25·0.75·(80-k)/79 per draw; draws are independent, so the mean over
    ``n_days`` has that variance divided by ``n_days``."""
    if n_days <= 0:
        return 0.0
    rate = N_DRAWN / N_UNIVERSE
    var = k * rate * (1 - rate) * (N_UNIVERSE - k) / (N_UNIVERSE - 1)
    return (mean_hits - rate * k) / sqrt(var / n_days)


# ---------------------------------------------------------------------------
# 数据
# ---------------------------------------------------------------------------
def load_draws(data_csv: Path = DATA_CSV) -> dict[str, frozenset[int]]:
    df = pd.read_csv(data_csv).sort_values("issue").drop_duplicates("issue")
    cols = [f"num_{i}" for i in range(1, 21)]
    return {
        str(r["date"]): frozenset(int(r[c]) for c in cols) for _, r in df.iterrows()
    }


def load_votes(day: str, forecast_dir: Path = FORECAST_DIR) -> Counter:
    f = forecast_dir / day / "ALL_METHODS_PREDICTIONS.json"
    votes: Counter = Counter()
    if not f.exists():
        return votes
    seen: set[tuple[int, ...]] = set()
    for p in json.load(open(f)).get("predictions", []):
        pool = []
        for x in p.get("numbers", []):
            try:
                v = int(round(float(x)))
            except (TypeError, ValueError):
                continue
            if 1 <= v <= N_UNIVERSE:
                pool.append(v)
        key = tuple(sorted(set(pool)))
        # E152: byte-identical pools under different names are one vote, not many
        # (492 entries held 419 distinct pools; 73 aliases were double-counted).
        if not key or key in seen:
            continue
        seen.add(key)
        for v in key:
            votes[v] += 1
    return votes


def yesterday_of(draws: dict[str, frozenset[int]], day: str) -> frozenset[int]:
    prev = sorted(d for d in draws if d < day)
    return draws[prev[-1]] if prev else frozenset()


def top_k(votes: Counter, k: int, exclude: frozenset[int]) -> list[int]:
    ranked = [
        n
        for n in sorted(range(1, N_UNIVERSE + 1), key=lambda n: (-votes.get(n, 0), n))
        if n not in exclude
    ]
    if len(ranked) < k:
        ranked = sorted(range(1, N_UNIVERSE + 1), key=lambda n: (-votes.get(n, 0), n))
    return ranked[:k]


# ---------------------------------------------------------------------------
# 快照回放: 每个历史预测日的 vote-top-k (drop_yesterday) 命中分布.
# 回放的是各日目录里现存的预测快照 (未核验是否在开奖前封存), 不是前瞻封存的记录.
# ---------------------------------------------------------------------------
# The rule replayed here (all-method vote top-k, minus yesterday's numbers) was
# fixed on 2026-07-07 (E116/E118) after five "lottery law" filters were compared
# on the history up to that day. Scoring it on that same history flatters it, so
# the replay counts later draws only (E155).
RULE_CHOSEN = "2026-07-07"


def backtest(
    draws: dict[str, frozenset[int]],
    forecast_dir: Path = FORECAST_DIR,
    since: str | None = RULE_CHOSEN,
) -> dict[int, dict]:
    """Replay the rule on snapshot days after ``since`` (``None`` = every day)."""
    days = sorted(
        p.parent.name
        for p in forecast_dir.glob("*/ALL_METHODS_PREDICTIONS.json")
        if p.parent.name in draws and (since is None or p.parent.name > since)
    )
    out: dict[int, dict] = {}
    hists: dict[int, Counter] = {k: Counter() for k in K_RANGE}
    for day in days:
        votes = load_votes(day, forecast_dir)
        if not votes:
            continue
        actual = draws[day]
        ycut = yesterday_of(draws, day)
        for k in K_RANGE:
            pick = top_k(votes, k, ycut)
            hists[k][sum(1 for n in pick if n in actual)] += 1
    for k in K_RANGE:
        h = hists[k]
        n = sum(h.values())
        mean_hits = sum(x * c for x, c in h.items()) / n if n else 0.0
        out[k] = {
            "n_days": n,
            "since": since,
            "hist": {str(x): h.get(x, 0) for x in range(k + 1)},
            "mean_hits": round(mean_hits, 3),
            "expected_hits": round(0.25 * k, 3),
            "z_vs_null": round(null_mean_hits_z(k, mean_hits, n), 2),
            "full_hits": h.get(k, 0),
            "expected_full_hits": round(sum(h.values()) * p_single_all_k(k), 4),
        }
    return out


# ---------------------------------------------------------------------------
# 生成
# ---------------------------------------------------------------------------
def build(target_date: str, forecast_dir: Path = FORECAST_DIR) -> dict | None:
    draws = load_draws()
    votes = load_votes(target_date, forecast_dir)
    if not votes:
        print(f"[pick_k_planner] no predictions for {target_date}; skip")
        return None
    ycut = yesterday_of(draws, target_date)
    bt = backtest(draws, forecast_dir)
    plans = {}
    for k in K_RANGE:
        pool_rows = []
        for m in range(k, min(k + 9, 21)):
            n_tickets = comb(m, k)
            pool_rows.append(
                {
                    "m": m,
                    "tickets": n_tickets,
                    "cost": n_tickets * TICKET_PRICE,
                    "p_full": p_pool_at_least(k, m),
                }
            )
        plans[k] = {
            "single": top_k(votes, k, ycut),
            "p_single_full": p_single_all_k(k),
            "prize_full": PRIZE[k],
            "pools": pool_rows,
            "backtest": bt[k],
        }
    return {"date": target_date, "plans": plans}


def _backtest_z(k: int, bt: dict) -> float:
    """z from the stored value, or recomputed for blocks written before it existed."""
    if "z_vs_null" in bt:
        return bt["z_vs_null"]
    return null_mean_hits_z(k, bt["mean_hits"], bt["n_days"])


def _replay_scope(bt: dict) -> str:
    since = bt.get("since")
    if since:
        return f"前向回放 (规则选定于 {since} 之后的 {bt['n_days']} 天, 快照回放)"
    return f"全部快照日 ({bt['n_days']} 天, 快照回放)"


def render_md(block: dict) -> str:
    d = block["date"]
    lines = [
        f"# 选5–选10 全中方案与高密度方案 (E118) — {d}",
        "",
        "> **诚实声明**: 每号 i.i.d. Bernoulli(0.25) (20 次独立确认, 含 E117 出球顺序、"
        "E118 多彩种迁移)。单注选 k 全中概率与选号方法无关, 固定为 C(20,k)/C(80,k)。"
        "**唯一可操作的杠杆是组合学**: 全包一个 m 号小池, 用 C(m,k) 注把『池内命中 ≥ k』"
        "全部兑换成全中 —— 概率按下表用钱购买, EV 不变 (KL8 返奖率 ~57.5%, 任何暗示 "
        "EV>57.5% 的方案都是错的)。",
        "",
        "> **回放读法**: 各档单式推荐是**嵌套**的 (同一投票排序的前 k 个, 选5 ⊂ 选6 ⊂ … ⊂ "
        "选10), 所以下面六行回放是**同一次检验**的六种切法, 不是六份独立证据。z 值对照"
        "精确超几何零假设 (单期均值 0.25k, 方差 k·0.25·0.75·(80-k)/79, 再除以天数), "
        "未做多重校正; 回放的是各日目录里现存的预测快照, 不是前瞻封存的记录, "
        "不能据此声称优于随机。这条规则 (全方法投票前 k 个、去掉昨日号) 是 "
        f"{RULE_CHOSEN} 从五条“彩票规律”过滤器里按当时的历史挑出来的, 那段历史不计入回放。",
        "",
    ]
    for k, plan in sorted(block["plans"].items(), key=lambda kv: int(kv[0])):
        k = int(k)
        p1 = plan["p_single_full"]
        bt = plan["backtest"]
        lines += [
            f"## 选{k} — 单注全中 P = {p1:.2e} (≈ 1/{round(1 / p1):,}), 全中奖金 "
            f"{plan['prize_full']:,} 元",
            "",
            f"**当日单式推荐** (全方法投票 top-{k}, 去昨日号, 与置信核同源): "
            f"`{'  '.join(f'{n:02d}' for n in plan['single'])}`",
            "",
            f"- {_replay_scope(bt)}: 平均命中 {bt['mean_hits']} / 理论 "
            f"{bt['expected_hits']} (z={_backtest_z(k, bt):+.2f}); 全中 "
            f"{bt['full_hits']} 次 / 理论期望 {bt['expected_full_hits']} 次",
            "- 命中分布: "
            + ", ".join(
                f"{x}中={c}"
                for x, c in sorted(bt["hist"].items(), key=lambda t: int(t[0]))
                if c
            ),
            "",
            f"**高密度全包池** (m 号全包 C(m,{k}) 注 → 至少一注全中的概率):",
            "",
            "| 池大小 m | 注数 | 成本(元) | P(全中) | 约 1/n |",
            "|---:|---:|---:|---:|---:|",
        ]
        for row in plan["pools"]:
            inv = round(1 / row["p_full"]) if row["p_full"] > 0 else 0
            lines.append(
                f"| {row['m']} | {row['tickets']:,} | {row['cost']:,} | "
                f"{row['p_full']:.3%} | 1/{inv:,} |"
            )
        lines.append("")
    lines += [
        "---",
        "- 单式推荐只是**排序/缩池参考** (事前逐号命中率恒 25%), 全包池表才是"
        "唯一诚实的『概率-成本』兑换表; 池号请优先从置信核 / HIGH_DENSITY_POOLS 取。",
        f"*generated by pick_k_planner.py (E118) — {date.today().isoformat()}*",
    ]
    return "\n".join(lines) + "\n"


def generate(target_date: str, forecast_dir: Path = FORECAST_DIR) -> Path | None:
    block = build(target_date, forecast_dir)
    if block is None:
        return None
    out_dir = forecast_dir / target_date
    out_dir.mkdir(parents=True, exist_ok=True)
    md = out_dir / "PICK_K_PLANNER.md"
    md.write_text(render_md(block), encoding="utf-8")
    json.dump(
        block, open(out_dir / "pick_k_planner.json", "w"), ensure_ascii=False, indent=1
    )
    print(f"[pick_k_planner] k=5..10 plans -> {md}")
    return md


def main() -> None:
    ap = argparse.ArgumentParser(description="E118 选k全中方案与高密度方案")
    ap.add_argument("--date", default=date.today().isoformat())
    args = ap.parse_args()
    generate(args.date)


if __name__ == "__main__":
    main()
