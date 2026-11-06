#!/usr/bin/env python3
"""E137 — 方法库多样性审计 (kl8): 你以为的 N 个池, 其实只有 K_eff 个。

用户 2026-07-27: "方法之间注意融合、优缺点互补等"。

诚实数学 (承 E105/E115/E121, 第 24 次 i.i.d. 确认之上):
1. **期望不可动**: 任何无泄漏 size-S 池, E[命中] = 0.25 × S, 与成分无关。
   融合 (投票/概率平均/专家路由) 一律不改期望 —— E137 实测 6 种融合规则
   全部 CI 含 0.25, 无一通过 BH-FDR。
2. **可动的是组合几何**: N 个**两两不相交**的池, 未命中概率相乘 →
   P(至少一池 ≥ 50%) 随 N 上升 (E115: 5×size-12 → 19.72%)。
3. **本模块要解决的坑**: 推荐 N 个方法池 ≠ N 次独立机会。E137 实测
   LSTM 家族**内部**平均两两 Jaccard = 0.478 —— 8 个 LSTM 配置只值约
   **1.5 个**独立池; 8 个跨架构配置值约 **3.6 个**。不做这个折算,
   "今天推了 8 个方法" 会把实际覆盖面高估 2 倍以上。

所以本模块**只做度量, 不做预测**: 给定当日各方法的号码池, 报告
有效独立池数 K_eff、并集覆盖、以及按 K_eff 折算后的真实组合尾概率。

输出: Forecasted/kl8/<date>/METHOD_DIVERSITY.md + method_diversity.json。
"""

from __future__ import annotations

import argparse
import json
from math import ceil, comb
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FORECAST_DIR = PROJECT_ROOT / "Forecasted" / "kl8"

N_UNIVERSE = 80
N_DRAWN = 20
BASELINE = N_DRAWN / N_UNIVERSE  # 0.25
# 两两 Jaccard ≥ 该值即视为"冗余对" (同一注买两遍, 不增加覆盖)。
REDUNDANT_JACCARD = 0.60
DEFAULT_RATES = (0.5, 0.6)


# --------------------------------------------------------------------------- #
# 集合原语
# --------------------------------------------------------------------------- #
def jaccard(a: set, b: set) -> float:
    """|a∩b| / |a∪b|; 两个空集返回 0.0 (而非 NaN)。"""
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def mean_pairwise_jaccard(pools: list[set]) -> float:
    """所有无序配对的平均 Jaccard。少于 2 个池时为 0.0。"""
    n = len(pools)
    if n < 2:
        return 0.0
    total = 0.0
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            total += jaccard(pools[i], pools[j])
            count += 1
    return total / count if count else 0.0


def effective_pool_count(pools: list[set]) -> float:
    """有效独立池数 ``K_eff = K / (1 + (K-1)·J̄)`` —— 抽样设计效应的集合版。

    * 两两不相交 (J̄=0) → K_eff = K (每个池都是一次独立机会);
    * 完全相同 (J̄=1) → K_eff = 1 (买了 K 遍同一注);
    * 部分重叠 → 介于两者之间。
    """
    k = len(pools)
    if k == 0:
        return 0.0
    if k == 1:
        return 1.0
    jbar = mean_pairwise_jaccard(pools)
    return k / (1 + (k - 1) * jbar)


def union_coverage(pools: list[set]) -> dict:
    """并集覆盖: 实际要买多少号、按 size 定律该中多少、冗余程度多少。"""
    if not pools:
        return {
            "union_size": 0,
            "numbers_bought": 0,
            "expected_hits": 0.0,
            "nominal_size": 0,
            "coverage_efficiency": 0.0,
        }
    union = set().union(*pools)
    nominal = sum(len(p) for p in pools)
    return {
        "union_size": len(union),
        "numbers_bought": len(union),
        # E105 size 定律: 期望命中恒 = 0.25 × 并集大小, 与选号方式无关。
        "expected_hits": BASELINE * len(union),
        "nominal_size": nominal,
        # 1.0 = 完全不相交; 越低说明各池买的是同一批号。
        "coverage_efficiency": len(union) / nominal if nominal else 0.0,
    }


# --------------------------------------------------------------------------- #
# 精确超几何尾概率 (整数组合数, 无 scipy 依赖 —— 与 high_density_pools 一致)
# --------------------------------------------------------------------------- #
def p_rate_ge(size: int, rate: float) -> float:
    """P(命中率 ≥ rate) —— 任意固定 size 池的精确超几何尾概率。"""
    if size <= 0:
        return 0.0
    need = ceil(rate * size)
    if need > min(size, N_DRAWN):
        return 0.0
    denom = comb(N_UNIVERSE, size)
    return (
        sum(
            comb(N_DRAWN, h) * comb(N_UNIVERSE - N_DRAWN, size - h)
            for h in range(need, min(size, N_DRAWN) + 1)
        )
        / denom
    )


MC_DRAWS = 20_000
MC_SEED = 20261106


def p_any_monte_carlo(
    pools: list[set], rate: float, n_draws: int = MC_DRAWS, seed: int = MC_SEED
) -> float:
    """P(at least one pool reaches ``rate``) for these exact pools, by simulation.

    E152: the K_eff interpolation said 1.75% for >=50% across today's pools;
    in the last 100 real draws some pool reached 50% on 53 days. Overlap does
    not shrink the union the way K_eff assumes, so the answer must come from
    the pools themselves: draw uniform 20-of-80 sets and check every pool.
    """
    import numpy as np

    if not pools:
        return 0.0
    member = np.zeros((len(pools), N_UNIVERSE), dtype=np.int16)
    for i, pool in enumerate(pools):
        member[i, [n - 1 for n in pool]] = 1
    need = np.array([ceil(rate * len(p)) for p in pools])
    rng = np.random.default_rng(seed)
    hits_any = 0
    for lo in range(0, n_draws, 2000):
        m = min(2000, n_draws - lo)
        draws = np.zeros((m, N_UNIVERSE), dtype=np.int16)
        idx = rng.random((m, N_UNIVERSE)).argsort(axis=1)[:, :N_DRAWN]
        np.put_along_axis(draws, idx, 1, axis=1)
        hits = draws @ member.T  # (m, n_pools)
        hits_any += int((hits >= need).any(axis=1).sum())
    return hits_any / n_draws


def portfolio_tail(pools: list[set], rate: float = 0.5) -> dict:
    """按 **有效** 池数折算的组合尾概率, 并给出未折算的名义值作对照。

    名义值 ``p_any_naive`` 假装 K 个池两两独立 —— 池子高度重叠时它是虚高的,
    两者之差就是"以为分散了、其实没分散"的部分。

    **近似说明 (勿当精确值)**: ``p_any = 1 - (1-p̄)^K_eff`` 是把设计效应
    ``K_eff`` 当作"等效独立试验次数"的插值, 不是精确解析式。两个端点是精确的
    —— 两两不相交时 ``K_eff = K``, 退化为 E115 生产用的 ``1-Π(1-p_i)``;
    完全相同时 ``K_eff = 1``, 退化为单池概率。中间是单调插值, 用于给出
    "名义 K 高估了多少" 的量级, 不宜当作可下注的精确概率。
    """
    if not pools:
        return {
            "n_pools": 0,
            "k_eff": 0.0,
            "mean_jaccard": 0.0,
            "rate": rate,
            "p_single_pool": 0.0,
            "p_any": 0.0,
            "p_any_naive": 0.0,
            "p_any_mc": 0.0,
        }
    per_pool = [p_rate_ge(len(p), rate) for p in pools]
    p_bar = sum(per_pool) / len(per_pool)
    k_eff = effective_pool_count(pools)
    p_any = 1 - (1 - p_bar) ** k_eff
    p_any_naive = 1.0
    for p in per_pool:
        p_any_naive *= 1 - p
    p_any_naive = 1 - p_any_naive
    return {
        "n_pools": len(pools),
        "k_eff": k_eff,
        "mean_jaccard": mean_pairwise_jaccard(pools),
        "rate": rate,
        "p_single_pool": p_bar,
        "p_any": p_any,
        "p_any_naive": p_any_naive,
        "p_any_mc": p_any_monte_carlo(pools, rate),
    }


# --------------------------------------------------------------------------- #
# 多样性优先选择
# --------------------------------------------------------------------------- #
def greedy_diverse_select(pools_by_tag: dict, n_select: int) -> list[str]:
    """贪心挑出彼此最不重叠的 n_select 个方法 (确定性: 以字典序首个为种子)。

    对照组是"按历史命中率取前 N" —— E107/E110 已证那样挑出来的方法彼此高度
    相关 (同族同窗), 名义 N 个池实际只有 1-2 个独立机会。
    """
    tags = sorted(pools_by_tag)
    if len(tags) <= n_select:
        return tags
    chosen = [tags[0]]
    while len(chosen) < n_select:
        best_tag, best_j = None, None
        for tag in tags:
            if tag in chosen:
                continue
            j = sum(jaccard(pools_by_tag[tag], pools_by_tag[c]) for c in chosen) / len(
                chosen
            )
            if best_j is None or j < best_j:
                best_tag, best_j = tag, j
        chosen.append(best_tag)
    return chosen


# --------------------------------------------------------------------------- #
# 报告组装
# --------------------------------------------------------------------------- #
def build_diversity_audit(
    bank: dict,
    rates: tuple[float, ...] = DEFAULT_RATES,
    n_select: int = 5,
    skipped_empty: int = 0,
) -> dict:
    """``bank``: ``{tag: {"pool": set[int], "group": str}}`` → 审计字典。

    ``n_select`` 是"互补优选子集"的注数 —— 报告里唯一可直接执行的建议。
    ``skipped_empty`` 是源文件里被丢掉的空池条目数, 原样带进报告做对账。
    """
    tags = sorted(bank)
    pools = [set(bank[t]["pool"]) for t in tags]
    if not tags:
        return {
            "n_methods": 0,
            "n_skipped_empty": skipped_empty,
            "k_eff": 0.0,
            "mean_jaccard": 0.0,
            "groups": {},
            "union": union_coverage([]),
            "tails": {},
            "optimal_subset": {
                "n_select": 0,
                "tags": [],
                "groups": [],
                "k_eff": 0.0,
                "mean_jaccard": 0.0,
                "union_size": 0,
                "expected_hits": 0.0,
                "tails": {},
                "naive_tags": [],
                "naive_k_eff": 0.0,
                "naive_union_size": 0,
            },
            "redundant_pairs": [],
            "most_complementary_pairs": [],
        }

    # 分组统计: 组内冗余度决定"多加一个同族方法"值不值。
    groups: dict[str, dict] = {}
    for tag in tags:
        groups.setdefault(bank[tag]["group"], {"tags": []})["tags"].append(tag)
    for gname, ginfo in groups.items():
        gpools = [set(bank[t]["pool"]) for t in ginfo["tags"]]
        ginfo["n"] = len(gpools)
        ginfo["mean_jaccard"] = round(mean_pairwise_jaccard(gpools), 4)
        ginfo["k_eff"] = round(effective_pool_count(gpools), 3)
        ginfo["union_size"] = union_coverage(gpools)["union_size"]

    pairs = []
    for i in range(len(tags)):
        for j in range(i + 1, len(tags)):
            pairs.append(
                {
                    "a": tags[i],
                    "b": tags[j],
                    "jaccard": round(jaccard(pools[i], pools[j]), 4),
                }
            )
    pairs.sort(key=lambda p: -p["jaccard"])

    # 互补优选子集: 真正可执行的建议 —— 要打 N 注就打这 N 个方法。
    # 对照组 = 从最拥挤的那一组里取同样多的方法 (即"多推同族"的默认做法)。
    chosen = greedy_diverse_select({t: bank[t]["pool"] for t in tags}, n_select)
    chosen_pools = [set(bank[t]["pool"]) for t in chosen]
    biggest_group = max(groups.items(), key=lambda kv: (kv[1]["n"], kv[0]))[1]["tags"]
    naive_tags = sorted(biggest_group)[: len(chosen)]
    naive_pools = [set(bank[t]["pool"]) for t in naive_tags]
    optimal_subset = {
        "n_select": len(chosen),
        "tags": chosen,
        "tag_groups": {t: bank[t]["group"] for t in chosen},
        "groups": sorted({bank[t]["group"] for t in chosen}),
        "k_eff": round(effective_pool_count(chosen_pools), 3),
        "mean_jaccard": round(mean_pairwise_jaccard(chosen_pools), 4),
        "union_size": union_coverage(chosen_pools)["union_size"],
        "expected_hits": round(union_coverage(chosen_pools)["expected_hits"], 3),
        "tails": {
            f"ge{int(r * 100)}": portfolio_tail(chosen_pools, rate=r) for r in rates
        },
        # 同样注数、但按"同族多推"选出来的对照。
        "naive_tags": naive_tags,
        "naive_k_eff": round(effective_pool_count(naive_pools), 3),
        "naive_union_size": union_coverage(naive_pools)["union_size"],
    }

    return {
        "n_methods": len(tags),
        "n_skipped_empty": skipped_empty,
        "k_eff": round(effective_pool_count(pools), 3),
        "mean_jaccard": round(mean_pairwise_jaccard(pools), 4),
        "groups": {
            g: {
                "n": info["n"],
                "mean_jaccard": info["mean_jaccard"],
                "k_eff": info["k_eff"],
                "union_size": info["union_size"],
            }
            for g, info in sorted(groups.items())
        },
        "union": union_coverage(pools),
        "tails": {f"ge{int(r * 100)}": portfolio_tail(pools, rate=r) for r in rates},
        "optimal_subset": optimal_subset,
        "redundant_pairs": [p for p in pairs if p["jaccard"] >= REDUNDANT_JACCARD][:10],
        "most_complementary_pairs": pairs[-10:][::-1],
    }


def render_diversity_audit_md(report: dict, target_date: str) -> str:
    """渲染 METHOD_DIVERSITY.md —— 纯描述性, 不承诺任何超额收益。"""
    lines = [
        f"# 🧬 方法库多样性审计 — {target_date}",
        "",
        "> **这份报告不预测号码**, 只回答一个问题: 今天推荐的这些方法池,",
        "> 到底相当于**几次真正独立的机会**。",
        "",
        "> 诚实底线 (E105/E115/E137): 任何无泄漏 size-S 池的期望命中恒为",
        "> `0.25 × S`, 与选号方式无关; 融合/投票/专家路由都改不了这个期望",
        "> (E137 实测 6 种融合规则全部 CI 含 25%)。**唯一能动的是组合几何** ——",
        "> 池子越不重叠, 当日「至少一池高命中」的观测频率才越高。",
        "",
    ]
    if not report.get("n_methods"):
        lines += ["_今日无可审计的方法池。_", ""]
        return "\n".join(lines)

    k_eff = report["k_eff"]
    n = report["n_methods"]
    shrink = (1 - k_eff / n) * 100 if n else 0.0
    lines += [
        "## 📌 结论速读",
        "",
        f"- 名义方法数 **{n}** → **有效独立池 {k_eff}** "
        f"(平均两两 Jaccard {report['mean_jaccard']:.3f}, 折损 {shrink:.0f}%)",
        f"- 并集实际要买 **{report['union']['union_size']} 个号** "
        f"(名义 {report['union']['nominal_size']} 号次, "
        f"去重效率 {report['union']['coverage_efficiency']:.2f})",
        f"- 按 size 定律, 该并集期望命中 **{report['union']['expected_hits']:.2f}** 个",
    ]
    if report.get("n_skipped_empty"):
        lines.append(
            f"- 源文件另有 **{report['n_skipped_empty']}** 条空池条目已跳过 "
            f"(size=0, 不买任何覆盖) —— 与源文件方法总数对账用"
        )
    lines += [
        "",
        "## 🎯 组合尾概率",
        "",
        "| 门槛 | 单池概率 | 名义 K (假装独立) | **真实 (按今日池模拟)** | K_eff 插值 (已弃用) |",
        "|------|---------|------------------|------------------------|--------------------|",
    ]
    for key, t in report["tails"].items():
        pct = int(t["rate"] * 100)
        lines.append(
            f"| ≥{pct}% | {t['p_single_pool'] * 100:.2f}% | "
            f"{t['p_any_naive'] * 100:.2f}% | **{t.get('p_any_mc', 0.0) * 100:.2f}%** | "
            f"{t['p_any'] * 100:.2f}% |"
        )
    lines += [
        "",
        f"> 「真实」= 用今日这些池对 {MC_DRAWS:,} 次均匀随机开奖逐一判定, 是可直接引用的数。",
        "> 「名义 K」假装各池独立, 偏高; 「K_eff 插值」严重偏低 (E152: 它给 ≥50% 1.75%,",
        "> 实测近 100 期有 53 期至少一池 ≥50%), 只保留作对照, 勿引用。",
        "> 无论哪一列, 都是**随机开奖下**的概率: 池子多所以总有一个高, 不代表任何池有优势。",
        "",
        "## 🏷 分组冗余度",
        "",
        "| 组 | 方法数 | 组内平均 Jaccard | 组内有效池 | 并集号数 |",
        "|----|-------|-----------------|-----------|---------|",
    ]
    for g, info in report["groups"].items():
        lines.append(
            f"| {g} | {info['n']} | {info['mean_jaccard']:.3f} | "
            f"{info['k_eff']} | {info['union_size']} |"
        )
    lines += [
        "",
        "> 组内 Jaccard 越高 = 同族方法越像, 多推一个同族方法几乎不增加覆盖。",
        "",
    ]
    sub = report.get("optimal_subset") or {}
    if sub.get("tags"):
        gain = sub["k_eff"] - sub["naive_k_eff"]
        lines += [
            f"## ✅ 互补优选 {sub['n_select']} 注 (要打几注就打这几个)",
            "",
            "| # | 方法 | 组 |",
            "|---|------|-----|",
        ]
        for i, tag in enumerate(sub["tags"], 1):
            grp = sub.get("tag_groups", {}).get(tag, "-")
            lines.append(f"| {i} | `{tag}` | {grp} |")
        lines += [
            "",
            f"- 该子集有效独立池 **{sub['k_eff']}** / 名义 {sub['n_select']} "
            f"(组内平均 Jaccard {sub['mean_jaccard']:.3f})",
            f"- 并集 **{sub['union_size']} 个号**, 按 size 定律期望命中 "
            f"**{sub['expected_hits']:.2f}** 个",
        ]
        for key, t in sub["tails"].items():
            lines.append(
                f"- P(至少一池 ≥{int(t['rate'] * 100)}%) = **{t.get('p_any_mc', 0.0) * 100:.2f}%** (模拟)"
            )
        lines += [
            "",
            f"> 对照: 从最拥挤的一组里取同样 {len(sub['naive_tags'])} 个方法, "
            f"有效独立池只有 **{sub['naive_k_eff']}** (并集 {sub['naive_union_size']} 号)"
            f" —— 互补优选多买到 **{gain:+.2f}** 个有效池。",
            "> 注意: 这不改变每注的期望 (仍是 `0.25 × size`), 改变的只是"
            "当日至少一池高命中的观测频率。",
            "",
        ]
    if report["redundant_pairs"]:
        lines += [
            "## ♻️ 冗余对 (Jaccard ≥ %.2f, 别当两注买)" % REDUNDANT_JACCARD,
            "",
            "| 方法 A | 方法 B | Jaccard |",
            "|--------|--------|---------|",
        ]
        for p in report["redundant_pairs"]:
            lines.append(f"| {p['a']} | {p['b']} | {p['jaccard']:.3f} |")
        lines.append("")
    if report["most_complementary_pairs"]:
        lines += [
            "## 🤝 最互补对 (Jaccard 最低, 覆盖最广)",
            "",
            "| 方法 A | 方法 B | Jaccard |",
            "|--------|--------|---------|",
        ]
        for p in report["most_complementary_pairs"]:
            lines.append(f"| {p['a']} | {p['b']} | {p['jaccard']:.3f} |")
        lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# CLI —— 从当日 ALL_METHODS_PREDICTIONS.json 读取号码池
# --------------------------------------------------------------------------- #
def load_bank_with_stats(path: Path, max_methods: int = 0) -> tuple[dict, dict]:
    """同 :func:`load_bank_from_predictions`, 但额外返回对账统计。

    真实文件里会有空池条目 (如 ``E97_ranked_seeds`` size=0)。丢掉它们是对的 ——
    空池不买任何覆盖 —— 但**丢了多少必须报出来**, 否则报告里的方法总数
    和源文件对不上, 看起来像审计漏了东西。
    """
    if not path.exists():
        return {}, {"n_entries": 0, "n_skipped_empty": 0}
    data = json.loads(path.read_text())
    if isinstance(data, dict):
        entries = data.get("predictions", data.get("methods", []))
    else:
        entries = data
    items = list(entries.items() if isinstance(entries, dict) else enumerate(entries))
    bank: dict[str, dict] = {}
    skipped = 0
    for key, val in items:
        if isinstance(val, dict):
            name = str(val.get("method", val.get("name", key)))
            nums = val.get("numbers", val.get("pool", []))
            group = str(
                val.get("category") or (name.split("_")[0] if "_" in name else name)
            )
        else:
            name, nums = str(key), val
            group = name.split("_")[0] if "_" in name else name
        pool = {int(x) for x in nums if 1 <= int(x) <= N_UNIVERSE}
        if not pool:
            skipped += 1
            continue
        bank[name] = {"pool": pool, "group": group}
        if 0 < max_methods <= len(bank):
            break
    return bank, {"n_entries": len(items), "n_skipped_empty": skipped}


def load_bank_from_predictions(path: Path, max_methods: int = 0) -> dict:
    """从 ALL_METHODS_PREDICTIONS.json 读方法池。

    实际格式 (E110 起稳定): ``{"predictions": [{"method", "category",
    "size", "numbers"}, ...]}``。``category`` 直接作为分组 —— 分组冗余度正是
    要回答"多推一个同族方法值不值"。``max_methods<=0`` 表示不设上限。
    也兼容裸 list / ``{"methods": ...}`` 两种早期写法。
    """
    return load_bank_with_stats(path, max_methods)[0]


def main() -> int:
    ap = argparse.ArgumentParser(description="kl8 方法库多样性审计 (E137)")
    ap.add_argument("--date", default=None, help="目标日期 YYYY-MM-DD")
    ap.add_argument("--max-methods", type=int, default=0, help="0 = 不限")
    args = ap.parse_args()

    from datetime import date as _date

    target = args.date or _date.today().isoformat()
    out_dir = FORECAST_DIR / target
    bank, stats = load_bank_with_stats(
        out_dir / "ALL_METHODS_PREDICTIONS.json", args.max_methods
    )
    report = build_diversity_audit(bank, skipped_empty=stats["n_skipped_empty"])
    md = render_diversity_audit_md(report, target)
    if out_dir.exists():
        (out_dir / "METHOD_DIVERSITY.md").write_text(md, encoding="utf-8")
        (out_dir / "method_diversity.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"✅ 写出 {out_dir / 'METHOD_DIVERSITY.md'}")
    else:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
