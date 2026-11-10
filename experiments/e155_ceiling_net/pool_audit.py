"""E155: 第三轮快照审计 — 近 N 份全方法快照的池体检。

五项检查 (前四项沿用 E152/E153, 第五项新增):
  1. 合法性: 号码 1..80, 无重复, 非空
  2. 复读上期: 池与上一期开奖的重合率 (随机 0.25), 给出 z
  3. 相邻日稳定度: 同一方法相邻两天池的 Jaccard
  4. 冒名: 与其他方法逐号相同的天数
  5. 长期命中: 平均命中率与 0.25 的偏离 (z), 仅作体检不作信号

只读; 结果写入 experiments/e155_ceiling_net/results/pool_audit.json。
"""

from __future__ import annotations

import collections
import csv
import glob
import json
import math
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "results" / "pool_audit.json"
POOL = 80
DRAWN = 20


def load_draws() -> dict[str, frozenset[int]]:
    draws: dict[str, frozenset[int]] = {}
    with open(ROOT / "Data" / "kl8_data.csv") as fh:
        for row in csv.DictReader(fh):
            draws[row["date"]] = frozenset(
                int(row[f"num_{i}"]) for i in range(1, DRAWN + 1)
            )
    return draws


def hyper_var(size: int) -> float:
    """Var of |pool ∩ draw| for a fixed pool of `size` numbers."""
    p = DRAWN / POOL
    return size * p * (1 - p) * (POOL - size) / (POOL - 1)


def main(n_snap: int) -> None:
    draws = load_draws()
    dates = sorted(draws)
    snaps = sorted(
        glob.glob(str(ROOT / "Forecasted/kl8/2026-*/ALL_METHODS_PREDICTIONS.json"))
    )[-n_snap:]
    pools: dict[str, dict[str, frozenset[int]]] = collections.defaultdict(dict)
    cat: dict[str, str] = {}
    invalid: list[tuple[str, str, str]] = []
    for f in snaps:
        day = Path(f).parent.name
        for p in json.load(open(f))["predictions"]:
            nums = p["numbers"]
            if not nums:
                invalid.append((day, p["method"], "empty"))
                continue
            if len(set(nums)) != len(nums) or min(nums) < 1 or max(nums) > POOL:
                invalid.append((day, p["method"], "dup-or-range"))
            pools[p["method"]][day] = frozenset(nums)
            cat[p["method"]] = p["category"]

    def prev_draw(day: str) -> frozenset[int] | None:
        earlier = [x for x in dates if x < day]
        return draws[earlier[-1]] if earlier else None

    # alias: for each day group methods by identical pool
    alias_days: dict[str, int] = collections.Counter()
    alias_with: dict[str, collections.Counter] = collections.defaultdict(
        collections.Counter
    )
    for f in snaps:
        day = Path(f).parent.name
        groups: dict[frozenset[int], list[str]] = collections.defaultdict(list)
        for m, dd in pools.items():
            if day in dd:
                groups[dd[day]].append(m)
        for members in groups.values():
            if len(members) > 1:
                for m in members:
                    alias_days[m] += 1
                    for o in members:
                        if o != m:
                            alias_with[m][o] += 1

    rows = []
    for m, dd in pools.items():
        days = sorted(dd)
        if len(days) < 3:
            continue
        echo_obs = echo_exp = echo_var = 0.0
        hit_obs = hit_exp = hit_var = 0.0
        n_hit_days = 0
        for d in days:
            s = len(dd[d])
            pd_ = prev_draw(d)
            if pd_ is not None:
                echo_obs += len(dd[d] & pd_)
                echo_exp += s * DRAWN / POOL
                echo_var += hyper_var(s)
            if d in draws:
                hit_obs += len(dd[d] & draws[d])
                hit_exp += s * DRAWN / POOL
                hit_var += hyper_var(s)
                n_hit_days += 1
        stab = st.mean(
            len(dd[a] & dd[b]) / len(dd[a] | dd[b]) for a, b in zip(days, days[1:])
        )
        sizes = sorted({len(v) for v in dd.values()})
        top_alias = alias_with[m].most_common(1)
        rows.append(
            {
                "method": m,
                "category": cat[m],
                "days": len(days),
                "sizes": sizes,
                "echo_rate": round(echo_obs / echo_exp * 0.25, 4) if echo_exp else None,
                "echo_z": round((echo_obs - echo_exp) / math.sqrt(echo_var), 2)
                if echo_var
                else None,
                "stability": round(stab, 3),
                "alias_days": alias_days.get(m, 0),
                "alias_top": top_alias[0] if top_alias else None,
                "hit_rate": round(hit_obs / hit_exp * 0.25, 4) if hit_exp else None,
                "hit_z": round((hit_obs - hit_exp) / math.sqrt(hit_var), 2)
                if hit_var
                else None,
                "hit_days": n_hit_days,
            }
        )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(
        {
            "snapshots": [Path(f).parent.name for f in snaps],
            "invalid": invalid,
            "rows": rows,
        },
        open(OUT, "w"),
        indent=1,
        ensure_ascii=False,
    )
    print(
        f"snapshots {Path(snaps[0]).parent.name}..{Path(snaps[-1]).parent.name} ({len(snaps)}), methods {len(rows)}, invalid {len(invalid)}"
    )
    for x in invalid[:20]:
        print("  INVALID", x)
    by_cat = collections.defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    print("\n== 按类别: 方法数 / 平均复读率 / 平均稳定度 / 平均命中率 / 有冒名的方法数")
    for c, rs in sorted(by_cat.items()):
        print(
            f"  {c:18s} n={len(rs):3d} echo={st.mean(r['echo_rate'] for r in rs):.3f} "
            f"stab={st.mean(r['stability'] for r in rs):.3f} hit={st.mean(r['hit_rate'] for r in rs if r['hit_rate'] is not None):.4f} "
            f"alias={sum(1 for r in rs if r['alias_days'] >= max(3, r['days'] // 2))}"
        )
    print("\n== |echo_z| 最大 (复读/回避上期)")
    for r in sorted(rows, key=lambda r: -abs(r["echo_z"] or 0))[:25]:
        print(
            f"  {r['method']:45s} {r['category']:16s} days={r['days']:3d} echo={r['echo_rate']:.3f} z={r['echo_z']:+.1f} stab={r['stability']:.2f}"
        )
    print("\n== 最稳定 (Jaccard; 随机 size-20 约 0.14)")
    for r in sorted(rows, key=lambda r: -r["stability"])[:25]:
        print(
            f"  {r['method']:45s} {r['category']:16s} sizes={r['sizes']} stab={r['stability']:.3f} echo={r['echo_rate']:.3f}"
        )
    print("\n== 最不稳定")
    for r in sorted(rows, key=lambda r: r["stability"])[:10]:
        print(
            f"  {r['method']:45s} {r['category']:16s} sizes={r['sizes']} stab={r['stability']:.3f}"
        )
    print("\n== 非 DensityOptimizer 的冒名 (≥ 一半天数与他人逐号相同)")
    for r in rows:
        if r["category"] != "DensityOptimizer" and r["alias_days"] >= max(
            3, r["days"] // 2
        ):
            print(
                f"  {r['method']:45s} {r['category']:16s} alias_days={r['alias_days']}/{r['days']} with={r['alias_top']}"
            )
    print("\n== |hit_z| ≥ 2.5 (体检; 499 个方法下期望约 6 个)")
    for r in sorted(rows, key=lambda r: -abs(r["hit_z"] or 0))[:12]:
        print(
            f"  {r['method']:45s} {r['category']:16s} days={r['hit_days']:3d} hit={r['hit_rate']:.4f} z={r['hit_z']:+.2f}"
        )


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 30)
