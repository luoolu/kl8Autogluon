#!/usr/bin/env python3
"""E150 amendment 1: power and minimum detectable effects at 150 draws.

Normal approximations for the mean and paired-t tests; the McNemar power uses
independent fixed/daily flags, an approximation stated in the amendment.
"""

import numpy as np
from scipy.stats import binom, binomtest, norm

N = 150
POWER = 0.8
P_GE8 = 0.0708856
P_ANY40_THREE = 0.211019
VAR_TICKET = 20 * 0.25 * 0.75 * 60 / 79  # hits of one 20-number ticket
NON_SHARED = 15  # expected numbers of one 60-number union absent from the other


def mean_mde(alpha):
    return (norm.ppf(1 - alpha / 2) + norm.ppf(POWER)) * np.sqrt(VAR_TICKET / N)


def ge8_mde(alpha):
    ks = np.arange(N + 1)
    reject = np.array([binomtest(int(k), N, P_GE8).pvalue < alpha for k in ks])
    for p1 in np.arange(0.08, 0.30, 0.0005):
        if binom.pmf(ks, N, p1)[reject].sum() >= POWER:
            return p1
    return None


def paired_total_mde(alpha):
    # Difference of hits on two disjoint m-number sets under one 20-of-80 draw.
    variance = 2 * 20 * (NON_SHARED / 80) * 60 / 79
    return (norm.ppf(1 - alpha / 2) + norm.ppf(POWER)) * np.sqrt(variance / N)


def mcnemar_power(delta, alpha, sims=20000, seed=1):
    rng = np.random.default_rng(seed)
    fixed = rng.random((sims, N)) < P_ANY40_THREE
    daily = rng.random((sims, N)) < P_ANY40_THREE + delta
    only_fixed, only_daily = (fixed & ~daily).sum(1), (daily & ~fixed).sum(1)
    cache, rejected = {}, 0
    for b, c in zip(only_fixed, only_daily):
        if (b, c) not in cache:
            cache[b, c] = binomtest(int(b), int(b + c), 0.5).pvalue if b + c else 1.0
        rejected += cache[b, c] < alpha
    return rejected / sims


def main():
    primary, secondary = 0.05 / 3, 0.05 / 10  # Holm first steps
    total = paired_total_mde(primary)
    print(f"primary total hits: +{total:.3f}/draw -> {(15 + total) / 60:.2%} vs 25%")
    for delta in (0.10, 0.20):
        print(
            f"primary McNemar any40 +{delta:.0%}: power {mcnemar_power(delta, primary):.2f}"
        )
    mean = mean_mde(secondary)
    print(f"secondary mean hits: +{mean:.3f}/draw -> {(5 + mean) / 20:.2%} vs 25%")
    print(f"secondary >=8 count: {ge8_mde(secondary):.1%} vs {P_GE8:.2%}")


if __name__ == "__main__":
    main()
