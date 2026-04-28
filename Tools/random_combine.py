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

    保证：所有生成的组互不重复（作为集合比较）。
    偏好：越靠前的组，与已有组的不同号码数量越多（新数字更多 / 重叠更少）。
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
    seen: set[frozenset[int]] = set()       # 已选组的指纹，保证不重复

    # 理论最大组合数
    max_possible = math.comb(U, N)

    for g in range(group_count):
        if len(seen) >= max_possible:
            break                           # 所有组合已穷尽

        progress = g / (group_count - 1) if group_count > 1 else 0.0

        # 前期更强调"新数字"和"更不同"，后期逐步放松，让它更随机
        w_new = 6.0 * (1.0 - progress)          # 新数字权重：前强后弱
        w_min = 3.5 * (1.0 - progress) + 0.4    # 最小距离权重：前强后弱但不为0
        w_avg = 0.8                              # 平均距离权重：适中即可

        # 前期多抽样，确保前几组尽量不同；后期少抽样，让随机性更明显
        M = max(200, int(candidates * (1.0 - 0.65 * progress)))

        scored = []
        for _ in range(M):
            cand = rng.sample(pool, N)
            cand_key = frozenset(cand)
            if cand_key in seen:
                continue                    # 跳过已生成的重复组

            cand_set = set(cand)

            if prev_sets:
                dists = [group_distance(cand_set, ps) for ps in prev_sets]
                min_d = min(dists)
                avg_d = sum(dists) / len(dists)
            else:
                min_d = 2 * N
                avg_d = 2 * N

            new_cnt = len(cand_set - used_union)

            # 分数越大越好；加入少量噪声避免过于"机械最优"
            score = (w_new * new_cnt) + (w_min * min_d) + (w_avg * avg_d) + (rng.random() * 0.35)

            scored.append((score, sorted(cand), cand_key))

        # 如果候选全部重复，继续补充采样直到找到至少一个不重复的
        retry = 0
        while not scored and retry < 5000:
            cand = rng.sample(pool, N)
            cand_key = frozenset(cand)
            retry += 1
            if cand_key in seen:
                continue
            cand_set = set(cand)
            if prev_sets:
                dists = [group_distance(cand_set, ps) for ps in prev_sets]
                min_d = min(dists)
                avg_d = sum(dists) / len(dists)
            else:
                min_d = 2 * N
                avg_d = 2 * N
            new_cnt = len(cand_set - used_union)
            score = (w_new * new_cnt) + (w_min * min_d) + (w_avg * avg_d)
            scored.append((score, sorted(cand), cand_key))

        if not scored:
            break                           # 实在找不到不重复的组了

        scored.sort(key=lambda x: x[0], reverse=True)

        # 从 top_k 里用 softmax 按温度随机选一个（既"更不同"又"更随机"）
        k = min(top_k, len(scored))
        top = scored[:k]

        mx = top[0][0]
        tau = max(1e-9, temperature)
        ws = [math.exp((s - mx) / tau) for s, _, _ in top]
        total = sum(ws)
        r = rng.random() * total
        cum = 0.0
        chosen = top[-1][1]
        chosen_key = top[-1][2]
        for (s, cand, ck), w in zip(top, ws):
            cum += w
            if cum >= r:
                chosen = cand
                chosen_key = ck
                break

        groups.append(chosen)
        seen.add(chosen_key)
        cs = set(chosen)
        prev_sets.append(cs)
        used_union |= cs

    return groups


# ===== 示例：直接用你的 numbers / 组数 / 每组个数 =====
if __name__ == "__main__":
    numbers = [
        # ★★★ 追 Jackpot/mean — E72 sel25_25
        # 3, 7, 8, 61, 18, 19, 22, 26, 30, 31, 34, 35, 38, 39, 42, 43, 46, 47, 49, 50, 57, 65, 66, 69, 70
#         ★★★ 追 P(≥8) 密度 — E70 core20_cold5_vote25
#         4, 7, 11, 15, 16, 19, 22, 23, 27, 30, 34, 38, 42, 43, 46, 47, 50, 54, 58, 62, 66, 70, 73, 77, 78
# ★★ 22号紧凑池 — E68 SOTA core17_cold5_22
#         4, 7, 11, 15, 16, 19, 22, 23, 27, 34, 43, 46, 47, 50, 54, 58, 62, 66, 70, 73, 77, 78
#         出现 1 次 (极罕见，共5个)： 18, 22, 26, 57, 61
#         3, 4, 8, 15, 16, 18, 22,23, 26, 27, 30, 31, 35, 38, 39, 42, 49, 54, 57, 58, 61,62, 65, 69, 73, 77, 78
#         今日推荐号码池（2026 - 04 - 28）：
    #                                                                                    - P(≥10) jackpot
    # E72: 03, 07, 0
    # 8, 11, 18, 19, 22, 26, 30, 31, 34, 35, 38, 39, 42, 43, 46, 47, 49, 50, 57, 65, 66, 69, 70

    # - 均值 / P(≥7) E75★:
    1, 3, 7, 8, 11, 18, 19, 22, 30, 31, 34, 35, 38, 39, 42, 43, 46, 47, 49, 57, 65, 66, 69, 70, 74,

]
    group_count = 20
    numbers_per_group = 10
    seed = 2026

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
