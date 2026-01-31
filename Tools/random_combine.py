import random
import math
from typing import List, Optional, Set


def group_distance(a: Set[int], b: Set[int]) -> int:
    """组间距离：对称差大小。N固定时，距离越大 => 重叠越少"""
    return len(a.symmetric_difference(b))


def generate_more_random_groups(
    numbers: List[int],
    group_count: int,
    numbers_per_group: int,
    seed: Optional[int] = None,
    *,
    candidates: int = 2500,     # 每组随机候选数量（越大越“不同”，但越不“纯随机”）
    top_k: int = 25,            # 从前K个高分候选里再随机挑（越大越随机）
    temperature: float = 1.2,   # 越大越随机；越小越贪心
) -> List[List[int]]:
    """
    只保留：
    - 组数 group_count
    - 每组个数 numbers_per_group

    唯一“偏好”：越靠前的组，倾向于与历史组更不同（新数字更多 / 重叠更少）。
    这是偏好不是硬约束：不会reject到死，也不会强制不重复。
    """
    rng = random.Random(seed)
    pool = sorted(set(numbers))
    if not pool or group_count <= 0:
        return []

    U = len(pool)
    N = min(numbers_per_group, U)

    groups: List[List[int]] = []
    prev_sets: List[Set[int]] = []
    used_union: Set[int] = set()

    for g in range(group_count):
        progress = g / (group_count - 1) if group_count > 1 else 0.0

        # 前期更强调“新数字”和“更不同”，后期逐步放松，让它更随机
        w_new = 6.0 * (1.0 - progress)          # 新数字权重：前强后弱
        w_min = 3.5 * (1.0 - progress) + 0.4    # 最小距离权重：前强后弱但不为0
        w_avg = 0.8                              # 平均距离权重：适中即可

        # 前期多抽样，确保前几组尽量不同；后期少抽样，让随机性更明显
        M = max(200, int(candidates * (1.0 - 0.65 * progress)))

        scored = []
        for _ in range(M):
            cand = rng.sample(pool, N)
            cand_set = set(cand)

            if prev_sets:
                dists = [group_distance(cand_set, ps) for ps in prev_sets]
                min_d = min(dists)
                avg_d = sum(dists) / len(dists)
            else:
                min_d = 2 * N
                avg_d = 2 * N

            new_cnt = len(cand_set - used_union)

            # 分数越大越好；加入少量噪声避免过于“机械最优”
            score = (w_new * new_cnt) + (w_min * min_d) + (w_avg * avg_d) + (rng.random() * 0.35)

            scored.append((score, sorted(cand)))

        scored.sort(key=lambda x: x[0], reverse=True)

        # 从 top_k 里用 softmax 按温度随机选一个（既“更不同”又“更随机”）
        k = min(top_k, len(scored))
        top = scored[:k]

        mx = top[0][0]
        tau = max(1e-9, temperature)
        ws = [math.exp((s - mx) / tau) for s, _ in top]
        total = sum(ws)
        r = rng.random() * total
        cum = 0.0
        chosen = top[-1][1]
        for (s, cand), w in zip(top, ws):
            cum += w
            if cum >= r:
                chosen = cand
                break

        groups.append(chosen)
        cs = set(chosen)
        prev_sets.append(cs)
        used_union |= cs

    return groups


# ===== 示例：直接用你的 numbers / 组数 / 每组个数 =====
if __name__ == "__main__":
    numbers = [
        2,6,9,11,14,17,22,25,27,33,36,39,43,47,51,56,59,64,67,71
]
    group_count = 7
    numbers_per_group = 10
    seed = 2025

    groups = generate_more_random_groups(
        numbers,
        group_count,
        numbers_per_group,
        seed=seed,
        candidates=2500,
        top_k=30,
        temperature=1.35,
    )

    for i, g in enumerate(groups, 1):
        print(f"{i:02d}: {g}")
