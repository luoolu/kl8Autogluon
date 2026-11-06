"""E152 exact probabilities for an 8-ticket pick-10 "net" over KL8 draws.

A KL8 draw is 20 distinct numbers from 1..80. A pick-k ticket hits its top prize
when all k of its numbers are among the 20. Everything here is exact rational
arithmetic (math.comb / fractions) under uniform, independent draws, which is the
hypothesis every one of the 34 prior checks in this repo failed to reject.

Theorem (proved in ``partition_is_optimal`` and checked by brute force in the
tests): among all choices of 8 pick-10 tickets, the per-draw probability that at
least one ticket hits 10/10 is maximised exactly by the partitions of 1..80 into
eight disjoint 10-sets, and every partition gives the same value.
"""

from __future__ import annotations

from fractions import Fraction
from math import comb

UNIVERSE = 80
DRAWN = 20
N_TICKETS = 8
TICKET_SIZE = 10
HORIZON = 30
TICKET_PRICE = 2

# Current 选十 table (since 2025-12-30): hits -> prize in yuan. Cross-checked
# against the extra_* payout columns of Data/kl8_data.csv (e.g. issue 2026295).
PRIZE_PICK10 = {10: 5_000_000, 9: 8_000, 8: 720, 7: 80, 6: 5, 5: 3, 0: 2}

TOTAL_DRAWS = comb(UNIVERSE, DRAWN)


def p_all_k_drawn(k: int) -> Fraction:
    """P(a fixed k-set is entirely inside one draw)."""
    if k > DRAWN:
        return Fraction(0)
    return Fraction(comb(UNIVERSE - k, DRAWN - k), TOTAL_DRAWS)


def p_union_disjoint(k: int, n_tickets: int = N_TICKETS) -> Fraction:
    """P(at least one of n pairwise-disjoint k-sets is fully drawn), exact.

    Inclusion-exclusion over j tickets at once; j tickets need j*k drawn
    numbers, so terms with j*k > 20 vanish.
    """
    total = Fraction(0)
    for j in range(1, n_tickets + 1):
        if j * k > DRAWN:
            break
        total += (-1) ** (j + 1) * comb(n_tickets, j) * p_all_k_drawn(j * k)
    return total


def p_at_least_once(p_draw: Fraction, draws: int = HORIZON) -> float:
    return 1.0 - (1.0 - float(p_draw)) ** draws


def partition_is_optimal() -> dict:
    """Why disjoint tickets are optimal, as numbers.

    Count 20-number draws that contain at least one ticket:
        covered = sum_i N_i - E,  E = sum_S (k_S - 1)_+,
    where N_i = C(70,10) is the same for every ticket and k_S is how many
    tickets draw S contains. For a partition, the only draws holding two
    tickets are the C(8,2)=28 unions of two tickets, each holding exactly two,
    so E = 28. If any two tickets overlap, their union u has <= 19 numbers and
    C(80-u, 20-u) >= C(61, 1) = 61 different draws contain both, each adding
    at least 1 to E, so E >= 61 > 28. Hence partitions are strictly optimal.
    """
    n_i = comb(UNIVERSE - TICKET_SIZE, DRAWN - TICKET_SIZE)
    excess_partition = comb(N_TICKETS, 2)
    min_excess_overlap = comb(UNIVERSE - 19, DRAWN - 19)
    covered = N_TICKETS * n_i - excess_partition
    return {
        "draws_containing_a_given_ticket": n_i,
        "excess_partition": excess_partition,
        "min_excess_if_any_overlap": min_excess_overlap,
        "covered_draws_partition": covered,
        "p_draw_partition": Fraction(covered, TOTAL_DRAWS),
        "upper_bound_8_independent_slots": Fraction(N_TICKETS * n_i, TOTAL_DRAWS),
    }


def _poly_mul(a: list[Fraction], b: list[Fraction], cap: int) -> list[Fraction]:
    out = [Fraction(0)] * (cap + 1)
    for i, x in enumerate(a):
        if not x:
            continue
        for j, y in enumerate(b):
            if i + j > cap:
                break
            out[i + j] += x * y
    return out


def max_hits_distribution(
    n_tickets: int = N_TICKETS, size: int = TICKET_SIZE
) -> dict[int, Fraction]:
    """Exact law of max_i(hits on ticket i) for a partition of 1..80.

    Hits across the 8 blocks follow a multivariate hypergeometric; P(max <= m)
    is the x^20 coefficient of (sum_{h<=m} C(10,h) x^h)^8 over C(80,20).
    """
    assert n_tickets * size == UNIVERSE, "only defined for a full partition"
    cdf = {}
    for m in range(size + 1):
        block = [
            Fraction(comb(size, h)) if h <= m else Fraction(0) for h in range(size + 1)
        ]
        poly = [Fraction(1)]
        for _ in range(n_tickets):
            poly = _poly_mul(poly, block, DRAWN)
        coeff = poly[DRAWN] if len(poly) > DRAWN else Fraction(0)
        cdf[m] = coeff / TOTAL_DRAWS
    pmf = {}
    prev = Fraction(0)
    for m in range(size + 1):
        pmf[m] = cdf[m] - prev
        prev = cdf[m]
    return pmf


def single_ticket_pmf(size: int = TICKET_SIZE) -> dict[int, Fraction]:
    """Hypergeometric hits of one pick-k ticket."""
    return {
        h: Fraction(comb(size, h) * comb(UNIVERSE - size, DRAWN - h), TOTAL_DRAWS)
        for h in range(size + 1)
    }


def expected_return_per_ticket() -> Fraction:
    pmf = single_ticket_pmf()
    return sum(pmf[h] * PRIZE_PICK10.get(h, 0) for h in pmf)


def net_prize_distribution() -> dict[int, Fraction]:
    """Exact per-draw law of the total prize paid to the 8 partition tickets."""
    # state: hits used so far -> {prize so far: weight}; weights are counts of
    # number-subsets, normalised at the end.
    states: dict[int, dict[int, int]] = {0: {0: 1}}
    for _ in range(N_TICKETS):
        nxt: dict[int, dict[int, int]] = {}
        for used, prizes in states.items():
            for h in range(min(TICKET_SIZE, DRAWN - used) + 1):
                w = comb(TICKET_SIZE, h)
                bucket = nxt.setdefault(used + h, {})
                add = PRIZE_PICK10.get(h, 0)
                for prize, cnt in prizes.items():
                    bucket[prize + add] = bucket.get(prize + add, 0) + cnt * w
        states = nxt
    final = states[DRAWN]
    return {prize: Fraction(cnt, TOTAL_DRAWS) for prize, cnt in sorted(final.items())}
