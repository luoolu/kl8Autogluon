"""E151 shared constants and exact combinatorics (pure functions, no file IO).

Everything here is a mathematical identity of a uniform 20-of-80 draw. None of
it depends on which numbers a ticket holds, which is the whole point: the only
quantities a chooser can move are ticket size and ticket overlap.
"""

from __future__ import annotations

import itertools
import math
from fractions import Fraction
from functools import lru_cache

import numpy as np
from scipy.stats import hypergeom

UNIVERSE = 80
DRAWN = 20
BASE_RATE = DRAWN / UNIVERSE
HORIZON = 30
SEED = 20261010
AS_OF = "2026-10-10"
LAST_ISSUE = 2026268
TARGET_FIRST_ISSUE = 2026269
N_TICKETS = 8
K = 10
NESTED_KS = (10, 9, 8, 7)
TICKET_PRICE = 2
# 选十 ladder in force since 2025-12-30 (中8 800 -> 720), read back from Data/kl8_data.csv in E150.
PICK10_PRIZES = {10: 5_000_000, 9: 8_000, 8: 720, 7: 80, 6: 5, 5: 3, 0: 2}
# Top prize of each 选k game when all k numbers hit (current ladder, E150 columns).
PICK_K_FULL_PRIZE = {10: 5_000_000, 9: 300_000, 8: 50_000, 7: 8_500, 6: 2_880, 5: 1_000}
NOMINAL_RETURN_PICK10 = (
    0.5698  # E150: current ladder; 28.05pp of it is the 1/8.9M top prize
)


def _validate(ticket) -> list[int]:
    numbers = sorted({int(n) for n in ticket})
    if len(numbers) != len(list(ticket)):
        raise ValueError("ticket has repeated numbers")
    if not numbers or any(not 1 <= n <= UNIVERSE for n in numbers):
        raise ValueError("ticket numbers must be within 1..80")
    return numbers


def p_full_hit(k: int) -> Fraction:
    """P(all k numbers of a fixed pick-k set are among the 20 drawn)."""
    if not 1 <= k <= DRAWN:
        raise ValueError("k must be within 1..20")
    return Fraction(math.comb(DRAWN, k), math.comb(UNIVERSE, k))


def p_full_hit_ticket(ticket) -> float:
    return float(p_full_hit(len(_validate(ticket))))


def p_union_full_hit(tickets, k: int | None = None) -> float:
    """Exact P(at least one ticket is fully drawn), inclusion-exclusion over tickets.

    For any subset S of tickets the joint event needs every number of their
    union among the 20 drawn: P = C(80-|U|, 20-|U|) / C(80, 20) when |U| <= 20.
    """
    sets = [frozenset(_validate(t)) for t in tickets]
    if k is not None and any(len(s) != k for s in sets):
        raise ValueError(f"every ticket must have exactly {k} numbers")
    denominator = math.comb(UNIVERSE, DRAWN)
    total = Fraction(0)
    for r in range(1, len(sets) + 1):
        sign = 1 if r % 2 else -1
        for combo in itertools.combinations(range(len(sets)), r):
            union = frozenset().union(*(sets[i] for i in combo))
            if len(union) > DRAWN:
                continue
            total += sign * Fraction(
                math.comb(UNIVERSE - len(union), DRAWN - len(union)), denominator
            )
    return float(total)


def p_at_least_once(p: float, n_draws: int) -> float:
    return 1.0 - (1.0 - float(p)) ** int(n_draws)


@lru_cache(maxsize=256)
def hits_sum_pmf(n_draws: int, size: int) -> np.ndarray:
    """PMF of total hits of one fixed size-`size` ticket over `n_draws` uniform draws."""
    single = hypergeom.pmf(np.arange(size + 1), UNIVERSE, DRAWN, size)
    dist = np.array([1.0])
    for _ in range(int(n_draws)):
        dist = np.convolve(dist, single)
    return dist


def mean_hits_pvalue(total_hits: int, n_draws: int, size: int) -> float:
    """Exact one-sided P(total >= observed) for a fixed ticket under uniform draws."""
    if n_draws <= 0 or total_hits <= 0:
        return 1.0
    pmf = hits_sum_pmf(int(n_draws), int(size))
    return float(min(1.0, pmf[int(total_hits) :].sum()))


def conditional_pick10_jackpot(pool_hits: int, pool_size: int = 20) -> Fraction:
    """P(10/10) for a pick-10 drawn uniformly from a pool known to hold `pool_hits` hits."""
    if pool_hits < K:
        return Fraction(0)
    return Fraction(math.comb(pool_hits, K), math.comb(pool_size, K))


def hindsight_bound(best_pool_distribution: dict) -> float:
    """E[P(10/10)] when the day's best pool is known in advance (an upper bound)."""
    return float(
        sum(
            float(p) * float(conditional_pick10_jackpot(int(h)))
            for h, p in best_pool_distribution.items()
        )
    )


def max_run(ticket) -> int:
    s = sorted(ticket)
    best = run = 1
    for a, b in zip(s, s[1:]):
        run = run + 1 if b == a + 1 else 1
        best = max(best, run)
    return best


def nested_picks(ticket, score, ks=NESTED_KS) -> dict:
    """Top-k numbers of a ticket by its own group score; smaller k are subsets of larger."""
    numbers = _validate(ticket)
    score = np.asarray(score, dtype=float)
    order = sorted(numbers, key=lambda n: (-score[n - 1], n))
    if any(k > len(order) for k in ks):
        raise ValueError("k larger than the ticket")
    return {int(k): sorted(order[:k]) for k in ks}


def ticket_shape(ticket) -> dict:
    s = _validate(ticket)
    return {
        "max_consecutive_run": max_run(s),
        "n_consecutive_pairs": sum(b == a + 1 for a, b in zip(s, s[1:])),
        "n_le_31": sum(n <= 31 for n in s),
        "sum": int(sum(s)),
        "decade_counts": [sum((n - 1) // 10 == d for n in s) for d in range(8)],
        "n_odd": sum(n % 2 for n in s),
    }
