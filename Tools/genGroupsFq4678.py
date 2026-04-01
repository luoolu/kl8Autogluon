#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @Time    : 3/30/26
# @Author  : luoolu
# @Github  : https://luoolu.github.io
# @Software: PyCharm
# @File    : genGroupsFq4678.py
"""
从多个分位号码池中生成N组号码，每组10个不同号码。
越靠前的组合，跨分位数量越多。
"""

import itertools
import random
from collections import Counter


def generate_groups(quantile_lists: list[list[int]], group_size: int = 10, n_groups: int = 20, seed: int = None):
    """
    参数:
        quantile_lists: 4个分位的号码列表, 例如 [q04, q06, q07, q08]
        group_size:     每组号码个数 (默认10)
        n_groups:       需要生成的组数 (默认20)
        seed:           随机种子 (可选)
    返回:
        按跨分位数从多到少排序的号码组列表
    """
    if seed is not None:
        random.seed(seed)

    n_q = len(quantile_lists)

    # 建立号码 -> 所属分位集合的映射（一个号码可能出现在多个分位中）
    num_to_quantiles = {}
    for qi, lst in enumerate(quantile_lists):
        for num in lst:
            num_to_quantiles.setdefault(num, set()).add(qi)

    all_nums = sorted(num_to_quantiles.keys())

    if len(all_nums) < group_size:
        raise ValueError(f"总号码池只有 {len(all_nums)} 个，不足 {group_size} 个")

    # ---------- 生成候选组合 ----------
    # 策略：按分位分配方案从"最均匀"到"最集中"枚举
    # 分配方案 = 从每个分位取多少个号码，总和 = group_size

    def partitions(total, bins, max_each=None):
        """枚举将 total 个球分到 bins 个桶的所有非负整数分法（降序排列）"""
        if max_each is None:
            max_each = [total] * bins
        if bins == 1:
            if total <= max_each[0]:
                yield (total,)
            return
        for i in range(min(total, max_each[0]), -1, -1):
            for rest in partitions(total - i, bins - 1, max_each[1:]):
                yield (i,) + rest

    # 每个分位最多能提供多少个号码
    max_per_q = [len(lst) for lst in quantile_lists]

    # 生成所有可行的分配方案，并按"跨分位数"降序、"均匀度"排序
    allocations = []
    for p in partitions(group_size, n_q, max_per_q):
        # 对分配做全排列（分配到不同分位）
        seen = set()
        for perm in itertools.permutations(p):
            if perm in seen:
                continue
            seen.add(perm)
            # 检查每个分位是否有足够号码
            if all(perm[i] <= max_per_q[i] for i in range(n_q)):
                cross = sum(1 for x in perm if x > 0)  # 跨了几个分位
                variance = sum((x - group_size / n_q) ** 2 for x in perm)  # 越小越均匀
                allocations.append((cross, -variance, perm))

    # 按跨分位数降序，均匀度升序（variance 取负已处理）
    allocations.sort(key=lambda x: (-x[0], x[1]))

    # ---------- 按分配方案采样 ----------
    results = []
    seen_groups = set()

    for cross, neg_var, alloc in allocations:
        if len(results) >= n_groups:
            break
        # 对当前分配方案多次采样
        attempts = 0
        while attempts < 50 and len(results) < n_groups:
            attempts += 1
            group = []
            used = set()
            valid = True
            for qi, cnt in enumerate(alloc):
                pool = [x for x in quantile_lists[qi] if x not in used]
                if len(pool) < cnt:
                    valid = False
                    break
                chosen = random.sample(pool, cnt)
                group.extend(chosen)
                used.update(chosen)
            if not valid:
                continue
            group.sort()
            key = tuple(group)
            if key not in seen_groups:
                seen_groups.add(key)
                # 统计实际跨分位信息
                q_coverage = set()
                for num in group:
                    q_coverage.update(num_to_quantiles[num])
                results.append({
                    "numbers": group,
                    "allocation": alloc,
                    "cross_quantiles": len(q_coverage),
                })

    # 最终按跨分位数降序排列
    results.sort(key=lambda x: -x["cross_quantiles"])
    return results


# ======================== 使用示例 ========================
if __name__ == "__main__":
    # --- 输入：4个分位的号码列表 ---
    q04 = [2,5,11,14,18,22,25,28,30,37,42,45,49,51,56,59,63,67,70,74]
    q06 = [3,7,13,18,21,25,29,32,34,40,45,48,52,54,59,62,65,70,72,76]
    q07 = [4,8,14,19,23,27,30,34,36,42,47,49,54,56,60,64,67,71,74,77]
    q08 = [5,9,15,21,25,29,32,36,37,44,49,51,56,58,62,65,68,73,75,79]

    N = 20  # 需要多少组

    groups = generate_groups([q04, q06, q07, q08], group_size=10, n_groups=N, seed=42)

    # --- 输出 ---
    quantile_names = ["q0.4", "q0.6", "q0.7", "q0.8"]
    print(f"共生成 {len(groups)} 组号码 (每组10个):\n")
    for i, g in enumerate(groups, 1):
        alloc_str = " + ".join(f"{quantile_names[j]}×{g['allocation'][j]}"
                               for j in range(4) if g["allocation"][j] > 0)
        # print(f"第{i:2d}组 | 跨{g['cross_quantiles']}个分位 | {alloc_str}")
        print(f"{i:2d}: {g['numbers']}")