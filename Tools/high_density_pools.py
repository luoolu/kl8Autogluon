#!/usr/bin/env python3
"""E115 — 高密度去相关多池组合器 (kl8).

用户 2026-07-06: 提升 50+ 命中频率和推荐质量 — 池子小, 命中密度高于 50% 甚至 60%。

诚实数学 (E105/E112/E115: 号码 i.i.d., 池子成分无 edge, 只有组合学有杠杆):
1. 池子越小, P(命中率 ≥ 50%) 的尾概率越高 (相对方差上升):
   size-20 ≈ 0.47%, size-12 ≈ 4.04%, size-10 ≈ 6.47%, size-8 ≈ 10.23%。
2. N 个两两不相交的池子, 未命中概率相乘:
   P(当日至少一池 ≥ 50%) = 1 - Π(1 - p_i), 随 N 严格上升。
   例: 5 × size-12 → 1-(1-0.0404)^5 ≈ 18.6% —— 单池 size-20 (0.47%) 的 ~39 倍。

池子成分按当日全方法投票热度排序 (不声称有预测力, 仅作确定性且可复现的
排序依据), round-robin 分发保证去相关 (两两不相交)。

输出: Forecasted/kl8/<date>/HIGH_DENSITY_POOLS.md + high_density_pools.json。
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import date
from math import ceil, comb
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FORECAST_DIR = PROJECT_ROOT / "Forecasted" / "kl8"

N_UNIVERSE = 80
N_DRAWN = 20
DEFAULT_N_POOLS = 5
DEFAULT_POOL_SIZE = 12


# ---------------------------------------------------------------------------
# 精确概率原语 (整数组合数, 无 scipy)
# ---------------------------------------------------------------------------
def p_rate_ge(size: int, rate: float) -> float:
    """P(命中率 ≥ rate) — 任意固定 size 池的精确超几何尾概率。"""
    if size <= 0:
        return 0.0
    need = ceil(rate * size)
    if need > min(size, N_DRAWN):
        return 0.0
    need = max(need, 0)
    denom = comb(N_UNIVERSE, size)
    lo = max(0, size - (N_UNIVERSE - N_DRAWN))
    return (
        sum(
            comb(N_DRAWN, h) * comb(N_UNIVERSE - N_DRAWN, size - h)
            for h in range(max(need, lo), min(size, N_DRAWN) + 1)
        )
        / denom
    )


def p_any(probs: list[float]) -> float:
    """P(至少一池达标) = 1 - Π(1-p)。对不相交池是保守下界 (实际为负相关,
    一池未中反而略抬高其余池的条件命中率)。"""
    miss = 1.0
    for p in probs:
        miss *= 1.0 - p
    return 1.0 - miss if probs else 0.0


# 用户可选的池大小/池数梯度: 越小的池 → 单池 P(≥50%) 越高 (方差杠杆),
# 但期望命中数越少; 越多不相交池 → P(至少一池≥50%) 越高, 但成本 (注数) 越高。
SIZE_CHOICES = (20, 16, 12, 10, 8)
N_UNIVERSE_MAX_POOLS = N_UNIVERSE  # 号码上限约束


def size_tradeoff(
    sizes: tuple[int, ...] = SIZE_CHOICES, n_pools: int = DEFAULT_N_POOLS
) -> list[dict]:
    """便于用户选择: 每个候选池大小的单池尾概率 + N 个不相交池的组合概率 + 成本。

    纯组合学 (i.i.d.), 不承诺 EV; 只帮用户在 '池小=高方差' 与 '池大=高期望命中数'
    之间做知情选择。``max_pools`` = 80 // size (号码宇宙约束)。"""
    rows: list[dict] = []
    for size in sizes:
        max_pools = max(1, N_UNIVERSE_MAX_POOLS // max(size, 1))
        n = min(n_pools, max_pools)
        p50 = p_rate_ge(size, 0.5)
        p60 = p_rate_ge(size, 0.6)
        rows.append(
            {
                "pool_size": size,
                "expected_hits": round(0.25 * size, 2),
                "p_single_50": p50,
                "p_single_60": p60,
                "n_pools": n,
                "max_pools": max_pools,
                "p_any_50": p_any([p50] * n),
                "p_any_60": p_any([p60] * n),
                "total_numbers": size * n,
            }
        )
    return rows


# ---------------------------------------------------------------------------
# 去相关拆池
# ---------------------------------------------------------------------------
def build_disjoint_pools(
    votes: dict[int, int], n_pools: int, pool_size: int
) -> list[set[int]]:
    """按票数降序 round-robin 分发 → n_pools 个两两不相交的 size 池。

    总需求超过 80 个号码时截断池数/池长, 绝不重复号码。平票按号码升序,
    保证同输入同输出 (可复现)。"""
    order = sorted(range(1, N_UNIVERSE + 1), key=lambda n: (-votes.get(n, 0), n))
    n_pools = max(1, min(n_pools, N_UNIVERSE // max(pool_size, 1)) or 1)
    pools: list[set[int]] = [set() for _ in range(n_pools)]
    i = 0
    for num in order:
        if all(len(p) >= pool_size for p in pools):
            break
        while len(pools[i % n_pools]) >= pool_size:
            i += 1
        pools[i % n_pools].add(num)
        i += 1
    return [p for p in pools if len(p) == pool_size]


def load_today_votes(target_date: str, forecast_dir: Path = FORECAST_DIR) -> Counter:
    """当日 ALL_METHODS_PREDICTIONS.json 全方法号码票数 (早晨产出, 无泄漏)。"""
    f = forecast_dir / target_date / "ALL_METHODS_PREDICTIONS.json"
    votes: Counter = Counter()
    if not f.exists():
        return votes
    for p in json.load(open(f)).get("predictions", []):
        for x in p.get("numbers", []):
            try:
                v = int(round(float(x)))
            except (ValueError, TypeError):
                continue
            if 1 <= v <= N_UNIVERSE:
                votes[v] += 1
    return votes


# ---------------------------------------------------------------------------
# 报告块
# ---------------------------------------------------------------------------
def build_block(
    votes: dict[int, int],
    n_pools: int = DEFAULT_N_POOLS,
    pool_size: int = DEFAULT_POOL_SIZE,
) -> dict:
    pools = build_disjoint_pools(votes, n_pools, pool_size)
    p50 = p_rate_ge(pool_size, 0.5)
    p60 = p_rate_ge(pool_size, 0.6)
    entries = [
        {
            "name": f"HD-{chr(65 + i)}",
            "numbers": sorted(p),
            "p_50": p50,
            "p_60": p60,
        }
        for i, p in enumerate(pools)
    ]
    return {
        "n_pools": len(pools),
        "pool_size": pool_size,
        "p_single_50": p50,
        "p_single_60": p60,
        "p_any_50": p_any([p50] * len(pools)),
        "p_any_60": p_any([p60] * len(pools)),
        "p_single_50_size20": p_rate_ge(20, 0.5),
        "pools": entries,
        "size_tradeoff": size_tradeoff(n_pools=n_pools),
    }


def _pct(x: float) -> str:
    return f"{100 * x:.2f}%"


def _render_tradeoff(rows: list[dict]) -> list[str]:
    """‘按偏好选择池大小/池数’ 指南表 (帮用户在方差 vs 期望命中数 vs 成本间选)。"""
    out = [
        "",
        "## 🎛️ 选择指南 — 按你的偏好挑池大小/注数",
        "",
        "> 池越小 → 单池 P(≥50%) 越高 (方差杠杆), 但期望命中数越少; 不相交池越多 → "
        "P(至少一池≥50%) 越高, 但要买的号 (成本) 越多。**期望命中率恒 25%, 以下全为精确"
        "组合概率, 不是 EV 承诺**。挑一行照做即可:",
        "",
        "| 池大小 | 期望命中 | 单池 P(≥50%) | 单池 P(≥60%) | 不相交池数 | 至少一池 P(≥50%) | 至少一池 P(≥60%) | 需买号数 |",
        "|-------:|--------:|-------------:|-------------:|----------:|-----------------:|-----------------:|--------:|",
    ]
    for r in rows:
        out.append(
            f"| {r['pool_size']} | {r['expected_hits']} | {_pct(r['p_single_50'])} | "
            f"{_pct(r['p_single_60'])} | {r['n_pools']} | **{_pct(r['p_any_50'])}** | "
            f"{_pct(r['p_any_60'])} | {r['total_numbers']} |"
        )
    out += [
        "",
        "- **想博单日高命中率 (50+/60+)** → 选**小池** (size 8-12): 单池尾概率最高, "
        "配多个不相交池更容易‘至少中一池’; 代价是每池期望命中数低。",
        "- **想稳拿命中数** → 选**大池** (size 20): 期望命中 5.0 最高, 但很难到 50%。",
    ]
    return out


def render_md(block: dict, target_date: str) -> str:
    n, size = block["n_pools"], block["pool_size"]
    lines = [
        f"# 高密度去相关多池 (E115) — {target_date}",
        "",
        f"> **{n} 个两两不相交的 size-{size} 小池** — 提升 50%+ 观测频率的唯一诚实杠杆:",
        f"> 单池 P(≥50%) = **{_pct(block['p_single_50'])}** (size-20 仅 "
        f"{_pct(block['p_single_50_size20'])}), 单池 P(≥60%) = {_pct(block['p_single_60'])};",
        f"> **当日至少一池 ≥50% 的概率 ≈ {_pct(block['p_any_50'])}**, "
        f"至少一池 ≥60% ≈ {_pct(block['p_any_60'])} (不相交 → 乘法下界)。",
        ">",
        "> 号码按当日全方法投票热度 round-robin 分发 (i.i.d. 下成分无 edge, "
        "热度仅作可复现排序; 概率与成分无关, 全部为精确超几何)。",
        "",
        f"| 池 | 号码 (size-{size}) | P(≥50%) | P(≥60%) | 期望命中 |",
        "|----|-------------------|---------|---------|----------|",
    ]
    for e in block["pools"]:
        nums = " ".join(f"{x:02d}" for x in e["numbers"])
        lines.append(
            f"| **{e['name']}** | `{nums}` | {_pct(e['p_50'])} | {_pct(e['p_60'])} "
            f"| {0.25 * size:.1f} |"
        )
    lines += [
        "",
        f"- 数学: P(至少一池≥50%) = 1 - (1-{_pct(block['p_single_50'])})^{n} "
        f"= {_pct(block['p_any_50'])} — 是单个 size-20 池 "
        f"({_pct(block['p_single_50_size20'])}) 的 "
        f"~{block['p_any_50'] / max(block['p_single_50_size20'], 1e-12):.0f} 倍。",
        "- 诚实声明: 期望命中率恒为 25%, 这里提升的是 **观测到 50+/60+ 的频率** "
        "(方差杠杆), 不是期望值; KL8 长期返奖率 ~71%, 任何 EV>71% 的暗示都是错的。",
    ]
    if block.get("size_tradeoff"):
        lines += _render_tradeoff(block["size_tradeoff"])
    lines += [
        "",
        f"*generated by high_density_pools.py (E115) — {date.today().isoformat()}*",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 输出
# ---------------------------------------------------------------------------
def write_outputs(block: dict, target_date: str, forecast_dir: Path = FORECAST_DIR):
    out_dir = forecast_dir / target_date
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "HIGH_DENSITY_POOLS.md"
    md_path.write_text(render_md(block, target_date), encoding="utf-8")
    json.dump(
        {"date": target_date, **block},
        open(out_dir / "high_density_pools.json", "w"),
        ensure_ascii=False,
        indent=1,
    )
    return md_path


def generate(
    target_date: str,
    forecast_dir: Path = FORECAST_DIR,
    n_pools: int = DEFAULT_N_POOLS,
    pool_size: int = DEFAULT_POOL_SIZE,
) -> Path | None:
    votes = load_today_votes(target_date, forecast_dir)
    if not votes:
        print(f"[high_density_pools] no predictions for {target_date}; skip")
        return None
    block = build_block(votes, n_pools=n_pools, pool_size=pool_size)
    path = write_outputs(block, target_date, forecast_dir)
    print(
        f"[high_density_pools] {block['n_pools']}×size-{pool_size} pools; "
        f"P(any≥50%)={_pct(block['p_any_50'])} -> {path}"
    )
    return path


def main():
    ap = argparse.ArgumentParser(description="E115 高密度去相关多池组合器")
    ap.add_argument("--date", default=date.today().isoformat())
    ap.add_argument("--pools", type=int, default=DEFAULT_N_POOLS)
    ap.add_argument("--size", type=int, default=DEFAULT_POOL_SIZE)
    args = ap.parse_args()
    generate(args.date, n_pools=args.pools, pool_size=args.size)


if __name__ == "__main__":
    main()
