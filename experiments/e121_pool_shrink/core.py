"""E121 — 进一步缩池研究: 热/冷/遗漏/趋势排序能否改变高密度多池的观测频率.

用户 2026-07-09: HIGH_DENSITY_POOLS — 研究探索进一步缩小号码池, 提升多预测+
后处理质量, 结合历史开奖、彩票规律、热号规律、冷号规律、遗漏规律、趋势等.

设计 (无泄漏 walk-forward, 与生产 high_density_pools.py 完全同规则):
- 对每个历史日 d: 特征只用严格早于 d 的开奖 (热度 hot_K / 当前遗漏 gap /
  遗漏比 omission_ratio = gap/mean_gap / 动量 momentum = 短窗率-长窗率);
  投票用 d 日早晨的 ALL_METHODS_PREDICTIONS.json (早于当晚开奖, 无泄漏).
- 多种排序策略生成 1..80 的全排列 → round-robin 拆成不相交多池 →
  对照当晚开奖统计 best_rate / any≥50% / any≥60%.
- i.i.d. 零假设下所有策略的 any≥50% 频率都应落在同一理论值的二项 CI 内;
  只有 CI 下界越过理论值 (且过 Bonferroni) 才算真信号 (E41/E60/E112 的 bar).

诚实底线: 期望命中率恒 25%; 超几何概率与池子成分无关; 本实验是对
"排序特征无 edge" 论断的又一次正面检验, 预期 null, 但必须做实.
"""

from __future__ import annotations

from math import sqrt

N_UNIVERSE = 80
DEFAULT_WINDOW = 30
DEFAULT_SHORT_WINDOW = 10

# 全部候选排序策略 (每个都输出 1..80 的确定性全排列)
STRATEGIES: tuple[str, ...] = (
    "vote",  # 生产基线: 当日全方法票数降序 (E115 round-robin 现状)
    "hot30",  # 近 30 期热号优先 (热号规律)
    "cold30",  # 近 30 期冷号优先 (冷号规律, E60 曾在 LSTM base 上有效)
    "overdue",  # 遗漏比 gap/mean_gap 降序 (遗漏规律)
    "momentum",  # 短窗率-长窗率 降序 (趋势/动量)
    "anti_momentum",  # 动量升序 (反趋势)
    "vote_cold_blend",  # 票数 z + 冷度 z 各半 (多预测+后处理混合)
    "vote_overdue_blend",  # 票数 z + 遗漏 z 各半
)


# --------------------------------------------------------------------------- #
# 特征 (只吃"严格早于当日"的开奖序列, 由调用方保证)
# --------------------------------------------------------------------------- #
def compute_features(
    history: list[frozenset[int]],
    window: int = DEFAULT_WINDOW,
    short_window: int = DEFAULT_SHORT_WINDOW,
) -> dict[int, dict[str, float]]:
    """对 1..80 每个号码计算 hot/gap/mean_gap/omission_ratio/momentum.

    ``history`` 按时间升序 (最后一个元素 = 最近一期). 空历史返回空 dict.
    """
    if not history:
        return {}
    n_hist = len(history)
    win = history[-window:]
    short = history[-short_window:]
    feats: dict[int, dict[str, float]] = {}
    for num in range(1, N_UNIVERSE + 1):
        hot = sum(1 for d in win if num in d)
        # 当前遗漏: 距最近一次出现的期数 (从未出现 = 全历史长度)
        gap = 0
        for d in reversed(history):
            if num in d:
                break
            gap += 1
        # 平均遗漏间隔: 出现次数的倒数近似 (i.i.d. 下 ≈ 4)
        total_hits = sum(1 for d in history if num in d)
        mean_gap = n_hist / total_hits if total_hits else float(n_hist)
        short_rate = sum(1 for d in short if num in d) / max(len(short), 1)
        long_rate = hot / max(len(win), 1)
        feats[num] = {
            "hot": float(hot),
            "gap": float(gap),
            "mean_gap": mean_gap,
            "omission_ratio": gap / mean_gap if mean_gap else 0.0,
            "momentum": short_rate - long_rate,
            "total_hits": float(total_hits),
        }
    return feats


# --------------------------------------------------------------------------- #
# 排序策略
# --------------------------------------------------------------------------- #
def _zscores(values: dict[int, float]) -> dict[int, float]:
    xs = list(values.values())
    mu = sum(xs) / len(xs)
    sd = sqrt(sum((x - mu) ** 2 for x in xs) / len(xs)) or 1.0
    return {k: (v - mu) / sd for k, v in values.items()}


def order_numbers(
    strategy: str,
    votes: dict[int, int],
    feats: dict[int, dict[str, float]],
) -> list[int]:
    """给定策略返回 1..80 的确定性全排列 (分数降序, 平分按号码升序)."""
    nums = list(range(1, N_UNIVERSE + 1))

    def by(score: dict[int, float]) -> list[int]:
        return sorted(nums, key=lambda n: (-score.get(n, 0.0), n))

    if strategy == "vote" or not feats:
        return by({n: float(votes.get(n, 0)) for n in nums})
    if strategy == "hot30":
        return by({n: feats[n]["hot"] for n in nums})
    if strategy == "cold30":
        return by({n: -feats[n]["hot"] for n in nums})
    if strategy == "overdue":
        return by({n: feats[n]["omission_ratio"] for n in nums})
    if strategy == "momentum":
        return by({n: feats[n]["momentum"] for n in nums})
    if strategy == "anti_momentum":
        return by({n: -feats[n]["momentum"] for n in nums})
    if strategy == "vote_cold_blend":
        vz = _zscores({n: float(votes.get(n, 0)) for n in nums})
        cz = _zscores({n: -feats[n]["hot"] for n in nums})
        return by({n: 0.5 * vz[n] + 0.5 * cz[n] for n in nums})
    if strategy == "vote_overdue_blend":
        vz = _zscores({n: float(votes.get(n, 0)) for n in nums})
        oz = _zscores({n: feats[n]["omission_ratio"] for n in nums})
        return by({n: 0.5 * vz[n] + 0.5 * oz[n] for n in nums})
    raise ValueError(f"unknown strategy: {strategy}")


def build_disjoint_pools_from_order(
    order: list[int], n_pools: int, pool_size: int
) -> list[set[int]]:
    """与生产 high_density_pools.build_disjoint_pools 相同的 round-robin 拆池."""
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


# --------------------------------------------------------------------------- #
# 逐日评估 + 回放聚合
# --------------------------------------------------------------------------- #
def evaluate_day(
    strategy: str,
    votes: dict[int, int],
    feats: dict[int, dict[str, float]],
    drawn: frozenset[int],
    n_pools: int,
    pool_size: int,
) -> dict:
    order = order_numbers(strategy, votes, feats)
    pools = build_disjoint_pools_from_order(order, n_pools, pool_size)
    best = max((len(p & drawn) / len(p) for p in pools), default=0.0)
    return {
        "n_pools": len(pools),
        "best_rate": best,
        "any50": best >= 0.5,
        "any60": best >= 0.6,
    }


def replay(
    days: list[str],
    draws: dict[str, frozenset[int]],
    votes_by_day: dict[str, dict[int, int]],
    strategies: tuple[str, ...] = STRATEGIES,
    sizes: tuple[int, ...] = (12, 10, 8),
    n_pools: int = 5,
    window: int = DEFAULT_WINDOW,
    short_window: int = DEFAULT_SHORT_WINDOW,
) -> dict[tuple[str, int], dict]:
    """无泄漏 walk-forward: 日 d 的特征只用 d 之前的开奖.

    返回 {(strategy, pool_size): {n_days, n_any_50, n_any_60, obs_any_50,
    obs_any_60, mean_best_rate}}.
    """
    days = sorted(days)
    all_dates = sorted(draws)
    agg: dict[tuple[str, int], dict] = {
        (s, sz): {"n_days": 0, "n_any_50": 0, "n_any_60": 0, "best_sum": 0.0}
        for s in strategies
        for sz in sizes
    }
    for d in days:
        if d not in draws or d not in votes_by_day:
            continue
        votes = votes_by_day[d]
        if not votes:
            continue
        history = [draws[x] for x in all_dates if x < d]
        feats = compute_features(history, window=window, short_window=short_window)
        drawn = draws[d]
        for s in strategies:
            if s != "vote" and not feats:
                continue  # 特征策略在无历史日跳过
            for sz in sizes:
                res = evaluate_day(s, votes, feats, drawn, n_pools, sz)
                a = agg[(s, sz)]
                a["n_days"] += 1
                a["best_sum"] += res["best_rate"]
                a["n_any_50"] += int(res["any50"])
                a["n_any_60"] += int(res["any60"])
    out: dict[tuple[str, int], dict] = {}
    for key, a in agg.items():
        n = a["n_days"]
        out[key] = {
            "n_days": n,
            "n_any_50": a["n_any_50"],
            "n_any_60": a["n_any_60"],
            "obs_any_50": a["n_any_50"] / n if n else 0.0,
            "obs_any_60": a["n_any_60"] / n if n else 0.0,
            "mean_best_rate": a["best_sum"] / n if n else 0.0,
        }
    return out


# --------------------------------------------------------------------------- #
# 统计
# --------------------------------------------------------------------------- #
def binom_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 二项比例置信区间 (95% 默认), 小样本安全."""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))
