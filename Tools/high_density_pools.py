#!/usr/bin/env python3
"""E115 — 高密度去相关多池组合器 (kl8).

用户 2026-07-06: 提升 50+ 命中频率和推荐质量 — 池子小, 命中密度高于 50% 甚至 60%。

诚实数学 (E105/E112/E115: 号码 i.i.d., 池子成分无 edge, 只有组合学有杠杆):
1. 池子越小, P(命中率 ≥ 50%) 的尾概率越高 (相对方差上升):
   size-20 ≈ 0.47%, size-12 ≈ 4.04%, size-10 ≈ 6.47%, size-8 ≈ 10.23%。
2. N 个两两不相交的池子, 未命中概率相乘:
   P(当日至少一池 ≥ 50%) 用精确多项式系数算 (p_any_disjoint), 随 N 严格上升。
   例: 5 × size-12 → 19.72% —— 单池 size-20 (0.47%) 的 ~42 倍 (E152 前用独立近似 18.6%)。

池子成分按当日全方法投票热度排序 (不声称有预测力, 仅作确定性且可复现的
排序依据), round-robin 分发保证去相关 (两两不相交)。

输出: Forecasted/kl8/<date>/HIGH_DENSITY_POOLS.md + high_density_pools.json。
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import date
from math import ceil, comb
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FORECAST_DIR = PROJECT_ROOT / "Forecasted" / "kl8"
DATA_CSV = PROJECT_ROOT / "Data" / "kl8_data.csv"

N_UNIVERSE = 80
N_DRAWN = 20
DEFAULT_N_POOLS = 5
DEFAULT_POOL_SIZE = 12
# E121: 实体化的进一步缩池尺寸 (排序特征已证无 edge, 缩池是唯一诚实杠杆)
SHRINK_SIZES = (10, 8)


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


def p_any_disjoint(size: int, n_pools: int, rate: float) -> float:
    """Exact P(at least one of n disjoint size-``size`` pools reaches ``rate``).

    E152: disjoint pools are negatively correlated, so 1-Π(1-p) understates
    this (18.61% vs the exact 19.72% for 5 x size-12). The count of draws where
    no pool reaches the threshold is the x^20 coefficient of
    (Σ_{h<t} C(size,h) x^h)^n (1+x)^(80-n·size).
    """
    if n_pools <= 0 or size <= 0:
        return 0.0
    t = ceil(rate * size)
    rest = N_UNIVERSE - size * n_pools
    if rest < 0:
        raise ValueError("pools do not fit in the universe")
    poly = [comb(rest, k) if k <= rest else 0 for k in range(N_DRAWN + 1)]
    block = [comb(size, h) if h < t and h <= size else 0 for h in range(N_DRAWN + 1)]
    for _ in range(n_pools):
        next_poly = [0] * (N_DRAWN + 1)
        for i, a in enumerate(poly):
            if a:
                for j, b in enumerate(block):
                    if b and i + j <= N_DRAWN:
                        next_poly[i + j] += a * b
        poly = next_poly
    return 1.0 - poly[N_DRAWN] / comb(N_UNIVERSE, N_DRAWN)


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
                "p_any_50": p_any_disjoint(size, n, 0.5),
                "p_any_60": p_any_disjoint(size, n, 0.6),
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


def load_draws(data_csv: Path = DATA_CSV) -> dict[str, frozenset[int]]:
    """date -> 当日 20 个开奖号 (回放审计用)。

    遵循 E95 issue 轴惯例: 按 issue 去重 (首次为准); 缺列/坏行安全跳过。"""
    out: dict[str, frozenset[int]] = {}
    seen_issues: set[str] = set()
    try:
        fh = open(data_csv)
    except OSError:
        return out
    with fh:
        for r in csv.DictReader(fh):
            issue = str(r.get("issue", "")).strip()
            if issue and issue in seen_issues:
                continue
            try:
                nums = frozenset(int(r[f"num_{i}"]) for i in range(1, 21))
            except (KeyError, ValueError, TypeError):
                continue
            if len(nums) == 20:
                seen_issues.add(issue)
                out[str(r.get("date", "")).strip()] = nums
    return out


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


def replay_history(
    target_date: str,
    forecast_dir: Path = FORECAST_DIR,
    data_csv: Path = DATA_CSV,
    n_pools: int = DEFAULT_N_POOLS,
    pool_size: int = DEFAULT_POOL_SIZE,
) -> dict | None:
    """无泄漏历史回放审计: 对每个早于 ``target_date`` 的历史日, 用该日早晨的
    全方法投票按**完全相同的规则**构建不相交多池, 对照当晚开奖, 统计
    '至少一池 ≥50%/60%' 的观测频率。

    组合数学正确 ⇒ 观测频率应与理论吻合 (E115: 174 天 19.0% vs 精确理论 19.72%);
    若明显偏离, 说明构建或数据出了问题 — 这是对报表声称概率的持续审计,
    不是任何形式的 edge。"""
    draws = load_draws(data_csv)
    n_days = any50 = any60 = 0
    best_sum = 0.0
    for d in sorted(draws):
        if d >= target_date:
            continue
        votes = load_today_votes(d, forecast_dir)
        if not votes:
            continue
        pools = build_disjoint_pools(votes, n_pools, pool_size)
        if not pools:
            continue
        drawn = draws[d]
        best = max(len(p & drawn) / len(p) for p in pools)
        n_days += 1
        best_sum += best
        if best >= 0.5:
            any50 += 1
        if best >= 0.6:
            any60 += 1
    if n_days == 0:
        return None
    return {
        "n_days": n_days,
        "n_any_50": any50,
        "n_any_60": any60,
        "obs_any_50": round(any50 / n_days, 4),
        "obs_any_60": round(any60 / n_days, 4),
        "mean_best_rate": round(best_sum / n_days, 4),
    }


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
        "p_any_50": p_any_disjoint(pool_size, len(pools), 0.5),
        "p_any_60": p_any_disjoint(pool_size, len(pools), 0.6),
        "p_single_50_size20": p_rate_ge(20, 0.5),
        "pools": entries,
        "size_tradeoff": size_tradeoff(n_pools=n_pools),
    }


def build_shrink_blocks(
    votes: dict[int, int],
    n_pools: int = DEFAULT_N_POOLS,
    sizes: tuple[int, ...] = SHRINK_SIZES,
) -> list[dict]:
    """E121 — 实体化进一步缩池块 (size-10 / size-8), 与主池同规则.

    E121 回放 (177 天 × 8 排序策略 × 3 尺寸) 证实: 热/冷/遗漏/趋势排序均不改变
    多池 any≥50% 尾概率 (唯一过 Bonferroni-CI 的 vote_cold_blend@12 经
    Monte-Carlo max-of-24 审计 p=0.0685 → fluke, 第 22 次 i.i.d. 确认);
    而所有尺寸的观测频率都与超几何理论吻合 → 继续缩池是唯一诚实杠杆,
    因此把权衡表中的小池直接实体化为可照抄的号码.
    """
    blocks: list[dict] = []
    for size in sizes:
        pools = build_disjoint_pools(votes, n_pools, size)
        p50 = p_rate_ge(size, 0.5)
        p60 = p_rate_ge(size, 0.6)
        blocks.append(
            {
                "pool_size": size,
                "n_pools": len(pools),
                "p_single_50": p50,
                "p_single_60": p60,
                "p_any_50": p_any_disjoint(size, len(pools), 0.5),
                "p_any_60": p_any_disjoint(size, len(pools), 0.6),
                "pools": [
                    {
                        "name": f"S{size}-{chr(65 + i)}",
                        "numbers": sorted(p),
                        "p_50": p50,
                        "p_60": p60,
                    }
                    for i, p in enumerate(pools)
                ],
            }
        )
    return blocks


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


def _render_replay(replay: dict, block: dict) -> list[str]:
    """历史回放审计段: 观测频率 vs 理论概率 (持续正确性检查, 非 edge)。"""
    theo50, theo60 = block["p_any_50"], block["p_any_60"]
    return [
        "",
        "## 📈 历史回放审计 (无泄漏)",
        "",
        f"> 用与今日**完全相同**的构建规则回放历史 **{replay['n_days']} 天** "
        "(每日早晨投票建池 → 当晚开奖对账):",
        "",
        "| 指标 | 观测频率 | 理论概率 | 判读 |",
        "|------|--------:|--------:|------|",
        f"| 至少一池 ≥50% | **{_pct(replay['obs_any_50'])}** "
        f"({replay['n_any_50']}/{replay['n_days']}天) | {_pct(theo50)} | "
        f"{'吻合 ✅' if abs(replay['obs_any_50'] - theo50) < 0.05 else '偏离 ⚠️ (检查数据/构建)'} |",
        f"| 至少一池 ≥60% | {_pct(replay['obs_any_60'])} "
        f"({replay['n_any_60']}/{replay['n_days']}天) | {_pct(theo60)} | "
        f"{'吻合 ✅' if abs(replay['obs_any_60'] - theo60) < 0.03 else '偏离 ⚠️ (检查数据/构建)'} |",
        "",
        f"- 历史单日最佳池命中率均值 {_pct(replay['mean_best_rate'])} — 观测与理论吻合"
        "说明这些概率**真实可兑现** (方差杠杆如实发生), 但也仅此而已: 期望恒 25%。",
    ]


def _render_shrink(blocks: list[dict]) -> list[str]:
    """E121 缩池段: 实体化 size-10/8 池 + 每档独立回放审计 (若有)."""
    out = [
        "",
        "## 🔬 进一步缩池 (E121) — 更小的池, 更高的 50%+ 尾概率",
        "",
        "> E121 无泄漏回放 (177 天 × 8 排序策略: 热/冷/遗漏/动量/混合 × 3 尺寸) 判决:",
        "> **热号/冷号/遗漏/趋势排序都不改变多池尾概率** (唯一疑似信号经 Monte-Carlo",
        "> max-of-24 校正 p=0.0685 → fluke; 第 22 次 i.i.d. 独立确认)。",
        "> 缩池 (纯组合学) 是唯一诚实杠杆, 故直接给出可照抄的小池号码; 成分排序沿用",
        "> 全方法投票 (仅作可复现排序, 无 edge 声称)。",
    ]
    for b in blocks:
        size, n = b["pool_size"], b["n_pools"]
        out += [
            "",
            f"### size-{size} × {n} 不相交池 — 单池 P(≥50%) = {_pct(b['p_single_50'])}, "
            f"至少一池 ≥50% ≈ **{_pct(b['p_any_50'])}** (≥60% ≈ {_pct(b['p_any_60'])})",
            "",
            f"| 池 | 号码 (size-{size}) | P(≥50%) | P(≥60%) | 期望命中 |",
            "|----|-------------------|---------|---------|----------|",
        ]
        for e in b["pools"]:
            nums = " ".join(f"{x:02d}" for x in e["numbers"])
            out.append(
                f"| **{e['name']}** | `{nums}` | {_pct(e['p_50'])} | "
                f"{_pct(e['p_60'])} | {0.25 * size:.1f} |"
            )
        rep = b.get("replay")
        if rep:
            out += [
                "",
                f"- 回放审计 ({rep['n_days']} 天): 至少一池 ≥50% 观测 "
                f"**{_pct(rep['obs_any_50'])}** ({rep['n_any_50']}/{rep['n_days']}) "
                f"vs 理论 {_pct(b['p_any_50'])}; ≥60% 观测 {_pct(rep['obs_any_60'])} "
                f"vs {_pct(b['p_any_60'])}; 单日最佳池命中率均值 "
                f"{_pct(rep['mean_best_rate'])}。",
            ]
    out += [
        "",
        "- 代价提醒: 池越小期望命中数越少 (size-8 仅 2.0), 提升的只是观测到高命中率"
        "的频率 (方差杠杆), 期望命中率恒 25%。",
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
        f"> **当日至少一池 ≥50% 的概率 = {_pct(block['p_any_50'])}**, "
        f"至少一池 ≥60% = {_pct(block['p_any_60'])} (两两不相交池的精确值)。",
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
    independent_50 = p_any([block["p_single_50"]] * n)
    lines += [
        "",
        f"- 数学: 独立近似 1 - (1-{_pct(block['p_single_50'])})^{n} "
        f"= {_pct(independent_50)}; {n} 个不相交池的精确值 "
        f"P(至少一池≥50%) = {_pct(block['p_any_50'])} (不相交池是负相关的, 精确值更高) — "
        f"是单个 size-20 池 ({_pct(block['p_single_50_size20'])}) 的 "
        f"~{block['p_any_50'] / max(block['p_single_50_size20'], 1e-12):.0f} 倍。",
        "- 诚实声明: 期望命中率恒为 25%, 这里提升的是 **观测到 50+/60+ 的频率** "
        "(方差杠杆), 不是期望值; KL8 长期返奖率 ~57.5%, 任何 EV>57.5% 的暗示都是错的。",
    ]
    if block.get("replay"):
        lines += _render_replay(block["replay"], block)
    if block.get("shrink"):
        lines += _render_shrink(block["shrink"])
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
    data_csv: Path = DATA_CSV,
) -> Path | None:
    votes = load_today_votes(target_date, forecast_dir)
    if not votes:
        print(f"[high_density_pools] no predictions for {target_date}; skip")
        return None
    block = build_block(votes, n_pools=n_pools, pool_size=pool_size)
    block["replay"] = replay_history(
        target_date,
        forecast_dir,
        data_csv=data_csv,
        n_pools=n_pools,
        pool_size=pool_size,
    )
    # E121: 实体化缩池块 (size-10/8) + 每档独立回放审计
    shrink = build_shrink_blocks(votes, n_pools=n_pools)
    for b in shrink:
        b["replay"] = replay_history(
            target_date,
            forecast_dir,
            data_csv=data_csv,
            n_pools=n_pools,
            pool_size=b["pool_size"],
        )
    block["shrink"] = shrink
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
