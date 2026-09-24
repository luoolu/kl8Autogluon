#!/usr/bin/env python3
"""Ticket overlap: the only lever on "at least one ticket hits 40%+".

Under a uniform 20-of-80 draw every 20-number ticket has the same hit
distribution (mean 5, P(>=8) = 7.09%) whatever its numbers. What several
tickets *can* change is how often they succeed together: overlapping tickets
behave like copies of one ticket, disjoint tickets split the outcomes apart.
Expected hits and expected return per ticket never change.
"""

from __future__ import annotations

from collections import Counter
from math import comb

import numpy as np

UNIVERSE = 80
DRAWN = 20
TICKET_SIZE = 20


def any_hit_probability(pools, threshold):
    """Exact P(at least one pool has >= threshold hits) for a uniform draw.

    Numbers are grouped into Venn regions by which pools contain them; a DP over
    regions tracks (numbers drawn so far, per-pool hits capped below threshold).
    Only "no pool reached threshold" states are kept, so the complement is exact.
    """
    pools = [frozenset(pool) for pool in pools]
    if any(not 1 <= n <= UNIVERSE for pool in pools for n in pool):
        raise ValueError("pool numbers must be within 1..80")
    if not pools:
        return 0.0
    if threshold <= 0:
        return 1.0
    k = len(pools)
    regions = Counter(
        tuple(n in pool for pool in pools) for n in range(1, UNIVERSE + 1)
    )
    state = np.zeros((DRAWN + 1,) + (threshold,) * k)
    state[(0,) + (0,) * k] = 1.0
    for mask, size in regions.items():
        members = [axis + 1 for axis, inside in enumerate(mask) if inside]
        new = np.zeros_like(state)
        for a in range(min(size, DRAWN) + 1):
            if members and a >= threshold:
                break
            target = [slice(a, None)] + [slice(None)] * k
            source = [slice(None, DRAWN + 1 - a)] + [slice(None)] * k
            for axis in members:
                target[axis] = slice(a, None)
                source[axis] = slice(None, threshold - a)
            new[tuple(target)] += comb(size, a) * state[tuple(source)]
        state = new
    miss = state[DRAWN].sum() / comb(UNIVERSE, DRAWN)
    return float(min(1.0, max(0.0, 1.0 - miss)))  # clamp float round-off


def disjoint_tickets(sources, vote_pools, k):
    """Build k pairwise-disjoint 20-number tickets, deterministically.

    Ticket i starts from the i-th distinct source pool's still-unused numbers,
    then pads with unused numbers ranked by how many vote pools contain them
    (ties by the smaller number). Composition does not change any single
    ticket's odds; only the absence of overlap matters.
    """
    if not 1 <= k <= UNIVERSE // TICKET_SIZE:
        raise ValueError(f"k must be between 1 and {UNIVERSE // TICKET_SIZE}")
    votes = Counter(n for pool in vote_pools for n in set(pool["numbers"]))
    ranked = sorted(range(1, UNIVERSE + 1), key=lambda n: (-votes[n], n))
    distinct, seen = [], set()
    for source in sources:
        key = frozenset(source["numbers"])
        if key not in seen:
            seen.add(key)
            distinct.append(source)
    used, tickets = set(), []
    for i in range(k):
        source = distinct[i] if i < len(distinct) else None
        own = (
            []
            if source is None
            else [n for n in ranked if n in set(source["numbers"]) and n not in used]
        )
        own = own[:TICKET_SIZE]
        chosen = set(own)
        for n in ranked:
            if len(chosen) == TICKET_SIZE:
                break
            if n not in used and n not in chosen:
                chosen.add(n)
        used |= chosen
        tickets.append(
            {
                "source_method": source["method"] if source else None,
                "n_from_source": len(own),
                "numbers": sorted(chosen),
            }
        )
    return tickets
