"""E128 — 最佳命中号码当天预测策略研究 (walk-forward, no leakage).

用户观察: YESTERDAY_HITS 主表里总是有几个方法有很好的命中数量, 目标是把
榜首方法的「最佳命中号码」列在当天提前预测出来。

E126 已上线一个版本 (昨日Top-8 size-20 池投票 → 前10号), 本实验系统对比
更多策略与两种目标口径, 找出最优组合:

目标 (target):
  T1  size-20 canonical 冠军的最佳命中号码 (E126 现行口径)
  T2  全尺寸 (含 DensityOpt 20-25) 最高命中率冠军的最佳命中号码
      (= YESTERDAY_HITS 主表榜首的「最佳命中号码」列)

策略 (全部只用 d 日早晨可得信息: 历史 ≤ prev 日 + d 日各池):
  A_votes_top8    E126 现行: prev 日 top-8 去重 size-20 池投票
  B_votes_all     d 日全部去重池投票 (confidence-core 风格)
  C_votes_ge35    prev 日命中率 ≥35% 的方法今日池投票 (用户观察的直接形式)
  D_votes_trail7  近 7 期平均命中率 top-20 方法今日池投票 (持续性好方法)
  E_hot30         近 30 期开出频率最高的号 (不看池)
  F_prev_best     昨日冠军最佳命中号码原样重复
  G_votes_top8_all prev 日 top-8 (全尺寸) 去重池投票

指标 (top-N 预测, N ∈ {8, 10, 12}):
  best_rate   预测号落入目标最佳命中列的比例 (要最大化)
  drawn_rate  预测号实际开出的比例 (诚实检查, i.i.d. 预期 ≈25%)
  pool_rate   预测号落在冠军池内的比例 (覆盖通道)
  base        随机号进入目标列的基线 = |目标列|/80

运行:  .venv/bin/python experiments/e128_best_hit_precall/analyze.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Tools"))

from method_trend_picker import N_UNIVERSE, POOL_SIZE, load_panel  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "results"
TOP_NS = (8, 10, 12)
TRAIL_WINDOW = 7
TRAIL_TOP = 20
GE35 = 0.35


# --------------------------------------------------------------------------- #
# Targets                                                                      #
# --------------------------------------------------------------------------- #
def champion(day: dict, draw: frozenset, size20_only: bool) -> dict | None:
    """Highest-hit (T1: hits, size-20 only) / highest-rate (T2: any size)."""
    if size20_only:
        scored = [(m, p, h, s) for m, (p, h, s) in day.items() if s == POOL_SIZE]
        if not scored:
            return None
        m, p, h, s = min(scored, key=lambda t: (-t[2], t[0]))
    else:
        scored = [(m, p, h, s) for m, (p, h, s) in day.items() if s > 0]
        if not scored:
            return None
        m, p, h, s = min(scored, key=lambda t: (-t[2] / t[3], -t[2], t[0]))
    return {"method": m, "pool": set(p), "best": set(p) & set(draw)}


# --------------------------------------------------------------------------- #
# Strategies — each returns an ordered candidate list for day ``d``            #
# --------------------------------------------------------------------------- #
def _vote_order(pools: list[frozenset[int]]) -> list[int]:
    counts: Counter[int] = Counter()
    for p in pools:
        for n in p:
            counts[n] += 1
    return [n for n, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]


def _dedup(pools: list[frozenset[int]]) -> list[frozenset[int]]:
    seen: set[frozenset[int]] = set()
    out = []
    for p in pools:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def s_votes_top8(prev: dict, day: dict, **_) -> list[int]:
    """E126 现行: prev 日 top-8 (hits 降序, size-20) 去重今日池投票."""
    pools = {m: frozenset(p) for m, (p, _h, s) in day.items() if s == POOL_SIZE}
    ranked = sorted(
        (m for m in prev if prev[m][2] == POOL_SIZE and m in pools),
        key=lambda m: (-prev[m][1], m),
    )
    picked: list[frozenset[int]] = []
    seen: set[frozenset[int]] = set()
    for m in ranked:
        if len(seen) >= 8:
            break
        if pools[m] in seen:
            continue
        seen.add(pools[m])
        picked.append(pools[m])
    return _vote_order(picked)


def s_votes_top8_all(prev: dict, day: dict, **_) -> list[int]:
    """prev 日 top-8 (rate 降序, 全尺寸) 去重今日池投票."""
    pools = {m: frozenset(p) for m, (p, _h, s) in day.items() if s > 0}
    ranked = sorted(
        (m for m in prev if prev[m][2] > 0 and m in pools),
        key=lambda m: (-prev[m][1] / prev[m][2], m),
    )
    picked: list[frozenset[int]] = []
    seen: set[frozenset[int]] = set()
    for m in ranked:
        if len(seen) >= 8:
            break
        if pools[m] in seen:
            continue
        seen.add(pools[m])
        picked.append(pools[m])
    return _vote_order(picked)


def s_votes_all(prev: dict, day: dict, **_) -> list[int]:
    return _vote_order(_dedup([frozenset(p) for p, _h, s in day.values() if s > 0]))


def s_votes_ge35(prev: dict, day: dict, **_) -> list[int]:
    keep = {m for m, (_p, h, s) in prev.items() if s > 0 and h / s >= GE35}
    pools = [frozenset(p) for m, (p, _h, s) in day.items() if s > 0 and m in keep]
    return _vote_order(_dedup(pools))


def s_votes_trail7(
    prev: dict, day: dict, per_day: dict, hist_dates: list[str], **_
) -> list[int]:
    window = hist_dates[-TRAIL_WINDOW:]
    acc: dict[str, list[float]] = {}
    for dd in window:
        for m, (_p, h, s) in (per_day.get(dd) or {}).items():
            if s > 0:
                acc.setdefault(m, []).append(h / s)
    ranked = sorted(
        (m for m, rs in acc.items() if len(rs) >= min(5, len(window))),
        key=lambda m: (-sum(acc[m]) / len(acc[m]), m),
    )[:TRAIL_TOP]
    pools = [frozenset(day[m][0]) for m in ranked if m in day and day[m][2] > 0]
    return _vote_order(_dedup(pools))


def s_hot30(prev: dict, day: dict, draws_hist: list[frozenset], **_) -> list[int]:
    counts: Counter[int] = Counter()
    for draw in draws_hist[-30:]:
        for n in draw:
            counts[n] += 1
    return [n for n, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]


def s_prev_best(prev: dict, day: dict, prev_draw: frozenset | None, **_) -> list[int]:
    if prev_draw is None:
        return []
    champ = champion(prev, prev_draw, size20_only=False)
    if not champ:
        return []
    return sorted(champ["best"])


def s_votes_weighted(prev: dict, day: dict, **_) -> list[int]:
    """全部去重池投票, 每池按 prev 日命中率加权 (无 prev 记录按基线 0.25)."""
    weights: dict[frozenset[int], float] = {}
    for m, (p, _h, s) in day.items():
        if s <= 0:
            continue
        key = frozenset(p)
        ph, psz = (prev[m][1], prev[m][2]) if m in prev else (None, None)
        w = ph / psz if psz else 0.25
        weights[key] = max(weights.get(key, 0.0), w)
    scores: Counter[int] = Counter()
    for pool, w in weights.items():
        for n in pool:
            scores[n] += w
    return [n for n, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]


def s_votes_top30(prev: dict, day: dict, **_) -> list[int]:
    """prev 日 rate 降序 top-30 去重池投票 (top-8 与全量之间的折中)."""
    pools = {m: frozenset(p) for m, (p, _h, s) in day.items() if s > 0}
    ranked = sorted(
        (m for m in prev if prev[m][2] > 0 and m in pools),
        key=lambda m: (-prev[m][1] / prev[m][2], m),
    )
    picked: list[frozenset[int]] = []
    seen: set[frozenset[int]] = set()
    for m in ranked:
        if len(seen) >= 30:
            break
        if pools[m] in seen:
            continue
        seen.add(pools[m])
        picked.append(pools[m])
    return _vote_order(picked)


STRATEGIES = {
    "A_votes_top8": s_votes_top8,
    "B_votes_all": s_votes_all,
    "C_votes_ge35": s_votes_ge35,
    "D_votes_trail7": s_votes_trail7,
    "E_hot30": s_hot30,
    "F_prev_best": s_prev_best,
    "G_votes_top8_all": s_votes_top8_all,
    "H_votes_weighted": s_votes_weighted,
    "I_votes_top30": s_votes_top30,
}


# --------------------------------------------------------------------------- #
# Walk-forward replay                                                          #
# --------------------------------------------------------------------------- #
def replay() -> dict:
    dates, per_day, draws = load_panel()
    results: dict[str, dict] = {}
    for target_name, size20_only in (("T1_size20", True), ("T2_all_size", False)):
        for strat_name, fn in STRATEGIES.items():
            for top_n in TOP_NS:
                stat = {"n": 0, "best": 0.0, "drawn": 0.0, "pool": 0.0, "base": 0.0}
                for i in range(1, len(dates)):
                    prev_d, d = dates[i - 1], dates[i]
                    draw = draws.get(d)
                    if not draw:
                        continue
                    champ = champion(per_day[d], draw, size20_only)
                    if not champ or not champ["best"]:
                        continue
                    cand = fn(
                        per_day[prev_d],
                        per_day[d],
                        per_day=per_day,
                        hist_dates=dates[:i],
                        draws_hist=[draws[x] for x in dates[:i] if x in draws],
                        prev_draw=draws.get(prev_d),
                    )
                    pred = cand[:top_n]
                    if not pred:
                        continue
                    ps = set(pred)
                    stat["n"] += 1
                    stat["best"] += len(champ["best"] & ps) / len(pred)
                    stat["drawn"] += len(set(draw) & ps) / len(pred)
                    stat["pool"] += len(champ["pool"] & ps) / len(pred)
                    stat["base"] += len(champ["best"]) / N_UNIVERSE
                if stat["n"]:
                    n = stat["n"]
                    results[f"{target_name}|{strat_name}|top{top_n}"] = {
                        "n_days": n,
                        "best_rate": round(stat["best"] / n, 4),
                        "drawn_rate": round(stat["drawn"] / n, 4),
                        "pool_rate": round(stat["pool"] / n, 4),
                        "base": round(stat["base"] / n, 4),
                        "lift": round(stat["best"] / max(stat["base"], 1e-9), 3),
                    }
    return results


def main() -> None:
    results = replay()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "e128_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for target in ("T1_size20", "T2_all_size"):
        print(f"\n=== target {target} ===")
        rows = [(k, v) for k, v in results.items() if k.startswith(target)]
        rows.sort(key=lambda kv: -kv[1]["best_rate"])
        print(
            f"{'strategy':<28} {'N':>3} {'days':>5} {'best%':>7} "
            f"{'base%':>7} {'lift':>6} {'drawn%':>7} {'pool%':>7}"
        )
        for k, v in rows:
            _t, strat, topn = k.split("|")
            print(
                f"{strat:<28} {topn[3:]:>3} {v['n_days']:>5} "
                f"{v['best_rate']:>7.1%} {v['base']:>7.1%} {v['lift']:>6.2f} "
                f"{v['drawn_rate']:>7.1%} {v['pool_rate']:>7.1%}"
            )
    print(f"\nsaved -> {OUT_DIR / 'e128_results.json'}")


if __name__ == "__main__":
    main()
