#!/usr/bin/env python3
"""E132 — 长周期『全中组』时间-预算-概率与全包覆盖规划器 (kl8).

用户 (2026-07-16, 任务 2): 从今天起选 10/9/8, 五组以内, 坚持一周/一月/半年,
"一定" 会开出全中组 (一直买一个或多个固定组合)。

数学诚实 (E106-E130, i.i.d. Bernoulli(0.25); 复用 pick_k_planner 的组合学基座):
- 单注选 k 全中概率固定 P1 = C(20,k)/C(80,k), 与选号方法无关, **无法真正保证**;
- 唯一诚实的杠杆是**组合学**: 用时间 (多期) 或全包 (多注) 把『至少一次全中』的
  累计概率推高 —— 用钱/时间换概率, EV 不变 (KL8 返奖率 ~57.5%, 长期为负);
- 『全中』的诚实措辞: ①『坚持 T 期内至少一次全中』累计概率 P=1-(1-p)^T;
  ②全包一个 m 号池时『池内实际命中 ≥ k 必出全中』(组合学保证, 超几何 P(X≥k))。

本工具三件事:
  1. group_full_hit_prob(k, g): g 组独立固定组合下单期『至少一组全中』概率;
  2. time_to_hit_table: 一周(≈7期)/一月(≈30期)/半年(≈180期)累计概率 + 期望等待
     期数 (1/p) + 期望花费 + 对照 57.5% 返奖率的期望回本;
  3. covering_design(k, m_range): 全包 m 号池 C(m,k) 注数/成本/P(池内≥k)。
  4. fixed_groups(target_date): 从置信核 / 高密度池取号给出 ≤5 组 10/9/8 具体组合。

输出: Forecasted/kl8/<date>/GUARANTEED_PICK_PLAN.md + guaranteed_pick_plan.json
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from math import comb
from pathlib import Path

from pick_k_planner import (
    FORECAST_DIR,
    PRIZE,
    TICKET_PRICE,
    p_pool_at_least,
    p_single_all_k,
)

K_TARGETS = (10, 9, 8)  # 用户要的三档
MAX_GROUPS = 5  # 五组以内
HORIZONS = (("一周", 7), ("一月", 30), ("半年", 180))
RETURN_RATE = 0.575  # KL8 长期返奖率 (E139 实测 57.48%; 旧值 0.71 有误)


# --------------------------------------------------------------------------- #
# FR4 — 单期至少一组全中 & time-to-hit                                        #
# --------------------------------------------------------------------------- #
def group_full_hit_prob(k: int, g: int) -> float:
    """g 个固定单式组合下, 单期『至少一组全中』的概率.

    每组单注全中概率恒 P1=C(20,k)/C(80,k) (i.i.d.)。g 组视为 g 次近似独立试验
    (不同组合覆盖不同号, 实际微弱负相关, 此处用独立近似作上界):
        P(至少一组全中) = 1 - (1-P1)^g.
    g=1 时精确等于 p_single_all_k(k)。"""
    p1 = p_single_all_k(k)
    return 1.0 - (1.0 - p1) ** g


def time_to_hit_table(k: int, g: int, horizons: tuple = HORIZONS) -> dict:
    """坚持 g 组 × T 期的『至少一次全中』累计概率 / 期望等待 / 花费 / 回本.

    p = 单期至少一组全中概率; T 期累计 P=1-(1-p)^T (几何分布尾)。
    期望等待期数 = 1/p; 期望花费 = g × TICKET_PRICE × 期数; 期望回本按 57.5%
    返奖率 (EV = 花费 × 0.575, 长期为负)。"""
    p = group_full_hit_prob(k, g)
    exp_periods = (1.0 / p) if p > 0 else float("inf")
    cost_per_period = g * TICKET_PRICE
    exp_cost = cost_per_period * exp_periods if p > 0 else float("inf")
    rows = {}
    for label, t in horizons:
        rows[label] = {
            "periods": t,
            "cum_prob": 1.0 - (1.0 - p) ** t,
            "spend": cost_per_period * t,
        }
    return {
        "k": k,
        "g": g,
        "p_period": p,
        "exp_periods": exp_periods,
        "cost_per_period": cost_per_period,
        "exp_cost_to_hit": exp_cost,
        "exp_return": (exp_cost * RETURN_RATE) if p > 0 else float("inf"),
        "prize_full": PRIZE[k],
        "horizons": rows,
    }


# --------------------------------------------------------------------------- #
# FR5 — 全包覆盖设计                                                          #
# --------------------------------------------------------------------------- #
def covering_design(k: int, m_max_extra: int = 6) -> list[dict]:
    """全包一个 m 号池 (m 从 k 到 k+m_max_extra) 的注数/成本/P(池内≥k) 表.

    全包 = 把 m 号池里所有 C(m,k) 个 k-子集都买下; 只要**池内实际命中 ≥ k**,
    必有一注全中 (组合学保证)。P(池内≥k) = P(X≥k), X~Hypergeom(80,20,m) —
    复用 pick_k_planner.p_pool_at_least。"""
    rows: list[dict] = []
    for m in range(k, min(k + m_max_extra + 1, 21)):
        tickets = comb(m, k)
        rows.append(
            {
                "m": m,
                "tickets": tickets,
                "cost": tickets * TICKET_PRICE,
                "p_pool_ge_k": p_pool_at_least(k, m),
            }
        )
    return rows


# --------------------------------------------------------------------------- #
# FR6 — 五组固定组合建议 (从置信核 / 高密度池取号)                            #
# --------------------------------------------------------------------------- #
def _load_source_numbers(target_date: str, forecast_dir: Path) -> list[int]:
    """Ordered candidate numbers: confidence core first, then high-density pool
    numbers by appearance. Falls back to an empty list so fixed_groups can skip
    gracefully when a date has no snapshot (parity with pick_k_planner)."""
    out: list[int] = []
    seen: set[int] = set()
    d = forecast_dir / target_date

    core_f = d / "confidence_core.json"
    if core_f.exists():
        try:
            core = json.loads(core_f.read_text(encoding="utf-8")).get("core", [])
            for n in core:
                if isinstance(n, int) and n not in seen:
                    out.append(n)
                    seen.add(n)
        except Exception:
            pass

    hd_f = d / "high_density_pools.json"
    if hd_f.exists():
        try:
            for pool in json.loads(hd_f.read_text(encoding="utf-8")).get("pools", []):
                for n in pool.get("numbers", []):
                    if isinstance(n, int) and n not in seen:
                        out.append(n)
                        seen.add(n)
        except Exception:
            pass
    return out


def fixed_groups(
    target_date: str, forecast_dir: Path = FORECAST_DIR, max_groups: int = MAX_GROUPS
) -> dict[int, list[list[int]]]:
    """≤ max_groups 具体固定组合 per k (10/9/8), 号取自置信核 / 高密度池.

    Groups are built as sliding windows over the candidate list so they stay
    distinct yet all anchored on the highest-confidence numbers — a long-term
    tracking set, NOT a probability edge (per-number stays 25%)."""
    nums = _load_source_numbers(target_date, forecast_dir)
    out: dict[int, list[list[int]]] = {}
    for k in K_TARGETS:
        groups: list[list[int]] = []
        if len(nums) >= k:
            # sliding windows shifted by 1; cap at max_groups & availability
            for g in range(max_groups):
                start = g
                if start + k > len(nums):
                    break
                groups.append(sorted(nums[start : start + k]))
        out[k] = groups
    return out


# --------------------------------------------------------------------------- #
# assemble                                                                     #
# --------------------------------------------------------------------------- #
def build(target_date: str, forecast_dir: Path = FORECAST_DIR) -> dict:
    fg = fixed_groups(target_date, forecast_dir)
    plans: dict[str, dict] = {}
    for k in K_TARGETS:
        group_plans = [time_to_hit_table(k, g) for g in range(1, MAX_GROUPS + 1)]
        plans[str(k)] = {
            "p_single_full": p_single_all_k(k),
            "prize_full": PRIZE[k],
            "group_plans": group_plans,
            "covering": covering_design(k),
            "fixed_groups": fg[k],
        }
    return {
        "date": target_date,
        "return_rate": RETURN_RATE,
        "plans": plans,
        "honesty": (
            "单注全中 P=C(20,k)/C(80,k) 固定, 无法真正保证; 组合学只能用时间/钱把"
            "『至少一次全中』累计概率推高, EV≈57.5% 长期为负; '全中'=①坚持 T 期累计 "
            "P=1-(1-p)^T, 或 ②全包 m 号池时池内命中≥k 的组合学保证。"
        ),
    }


# --------------------------------------------------------------------------- #
# rendering                                                                    #
# --------------------------------------------------------------------------- #
def _fmt_money(x: float) -> str:
    if x == float("inf"):
        return "∞"
    return f"{round(x):,}"


def render_md(block: dict) -> str:
    d = block["date"]
    lines = [
        f"# 长周期『全中组』时间-预算-概率与全包覆盖规划 (E132) — {d}",
        "",
        "> **诚实声明**: 单注选 k 全中概率固定 **P=C(20,k)/C(80,k)** (i.i.d. "
        "Bernoulli(0.25), E106-E130 共 20+ 次确认), 与选号方法无关, **无法真正"
        "『保证』**。唯一诚实的杠杆是**组合学**: 用时间 (坚持多期) 或全包 (多注) 把"
        "『至少一次全中』的累计概率 **P=1-(1-p)^T** 推高 —— 用钱/时间换概率, "
        f"**EV 不变** (KL8 返奖率 **~{int(block['return_rate'] * 100)}%**, 长期为负, "
        "任何暗示 EV>57.5% 的方案都是错的)。『全中』的两种诚实含义: ①坚持 T 期内至少"
        "一次; ②全包一个 m 号池时**池内实际命中 ≥ k 必出全中**。",
        "",
    ]
    for k in K_TARGETS:
        plan = block["plans"][str(k)]
        p1 = plan["p_single_full"]
        lines += [
            "---",
            "",
            f"## 选{k} — 单注全中 P = {p1:.3e} (≈ 1/{round(1 / p1):,}), 全中奖金 "
            f"{plan['prize_full']:,} 元",
            "",
            "### 时间-预算-概率表 (坚持 g 组固定组合)",
            "",
            "| 组数 g | 单期至少一组全中 p | 一周(7期)累计 | 一月(30期)累计 | "
            "半年(180期)累计 | 期望等待(期) | 期望花费到中(元) | 对照57.5%回本(元) |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for gp in plan["group_plans"]:
            h = gp["horizons"]
            lines.append(
                f"| {gp['g']} | {gp['p_period']:.2e} | {h['一周']['cum_prob']:.3%} "
                f"| {h['一月']['cum_prob']:.3%} | {h['半年']['cum_prob']:.3%} "
                f"| {_fmt_money(gp['exp_periods'])} "
                f"| {_fmt_money(gp['exp_cost_to_hit'])} "
                f"| {_fmt_money(gp['exp_return'])} |"
            )
        lines += [
            "",
            f"> ⚠️ 即便坚持半年 (≈180 期) × 5 组, 选{k} 的累计全中概率仍极小 —— "
            "表中数字诚实反映了这一点。k 越小累计概率越高, 但全中奖金越低。",
            "",
            "### 全包覆盖设计 (全包 m 号池 → 池内命中≥k 必出全中)",
            "",
            "| 池大小 m | 注数 C(m,k) | 成本(元) | P(池内命中≥k) | 约 1/n |",
            "|---:|---:|---:|---:|---:|",
        ]
        for row in plan["covering"]:
            inv = round(1 / row["p_pool_ge_k"]) if row["p_pool_ge_k"] > 0 else 0
            lines.append(
                f"| {row['m']} | {row['tickets']:,} | {row['cost']:,} "
                f"| {row['p_pool_ge_k']:.3%} | 1/{inv:,} |"
            )
        lines += [
            "",
            f"### 可长期复用的 ≤{MAX_GROUPS} 组固定组合 (号取自置信核/高密度池)",
            "",
        ]
        if plan["fixed_groups"]:
            for i, grp in enumerate(plan["fixed_groups"]):
                lines.append(f"- 组{i + 1}: `{'  '.join(f'{n:02d}' for n in grp)}`")
        else:
            lines.append("- (当日无置信核/高密度池快照, 跳过)")
        lines.append("")
    lines += [
        "---",
        "- 固定组合只是**长期追踪参考** (逐号事前命中率恒 25%); 全包表才是唯一"
        "诚实的『概率-成本』兑换。请理性控制预算, 切勿因『坚持够久必中』的直觉超支。",
        f"*generated by guaranteed_pick_planner.py (E132) — {date.today().isoformat()}*",
    ]
    return "\n".join(lines) + "\n"


def write_outputs(block: dict, forecast_dir: Path = FORECAST_DIR) -> Path:
    out_dir = forecast_dir / block["date"]
    out_dir.mkdir(parents=True, exist_ok=True)
    md = out_dir / "GUARANTEED_PICK_PLAN.md"
    md.write_text(render_md(block), encoding="utf-8")
    with open(out_dir / "guaranteed_pick_plan.json", "w") as f:
        json.dump(block, f, ensure_ascii=False, indent=1)
    return md


def generate(target_date: str, forecast_dir: Path = FORECAST_DIR) -> Path | None:
    block = build(target_date, forecast_dir)
    md = write_outputs(block, forecast_dir)
    print(f"[guaranteed_pick_planner] k=10/9/8 plans -> {md}")
    return md


def main() -> None:
    ap = argparse.ArgumentParser(description="E132 长周期全中组规划器")
    ap.add_argument("--date", default=date.today().isoformat())
    args = ap.parse_args()
    generate(args.date)


if __name__ == "__main__":
    main()
