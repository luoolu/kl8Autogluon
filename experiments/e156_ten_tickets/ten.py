"""E156 — the optimal ten pick-10 tickets, and how they grow to sixteen.

Question. With m pick-10 tickets on one KL8 draw (20 of 80 numbers), which
tickets maximise the chance that at least one of them hits 10/10?

Every ticket is contained in C(70,10) of the C(80,20) draws, so

    draws containing at least one ticket = m*C(70,10) - E,
    E = sum over draws of (tickets contained in the draw - 1)^+ .

E is what overlap wastes. Two tickets sharing o numbers lie together in
C(60+o, o) draws: 1, 61, 1891, 39711, ... for o = 0, 1, 2, 3.

Theorem (9 <= m <= 16). E >= C(m,2) + 60*(10m - 80), with equality exactly
when (a) every number 1..80 is on one or two tickets and (b) no two tickets
share more than one number.

Proof. E is at least the number of draws holding two given tickets, so a pair
sharing three numbers already costs 39711, more than the bound (at most 4920).
With every pair sharing at most two numbers, three tickets cover at least 24
numbers and never fit in one draw, hence E = sum over pairs of C(60+o, o)
= C(m,2) + 60*a1 + 1890*a2, where a1 (a2) pairs share one (two) numbers. The
shared incidences a1 + 2*a2 equal sum_n C(r_n, 2), r_n = tickets holding
number n; with sum r_n = 10m over 80 numbers this is at least 10m - 80, reached
only when every r_n is 1 or 2. So E >= C(m,2) + 60*(10m - 80) + 1770*a2. QED

The bound is attained for every m from 9 to 16: by the frozen tickets below
for 10..16, and by ``nine_tickets()`` for 9. (Dropping one of the ten does not
give an optimal nine: the numbers only that ticket held would go unused.)

For m <= 8 the optimum is pairwise disjoint tickets (E152). A partition of
1..80 cannot be extended optimally: a ninth ticket would need its ten numbers
on ten different tickets of the partition, and there are only eight. So the
best ten tickets are not "the best eight plus two".

Structure used here. Tickets A1..A5 and B1..B5. Tickets with the same letter
share nothing; A_i and B_j share exactly one number when i != j and none when
i = j. That is 20 shared numbers (4 per ticket) and 60 numbers held by one
ticket (6 per ticket): all 80 numbers, conditions (a) and (b) hold, E = 1245.

Growing to sixteen. Tickets C1..C6 each take one single-ticket number from
every one of the ten tickets. They are disjoint from one another and share one
number with each A/B ticket, so the first 10+q tickets satisfy (a) and (b) for
q = 0..6: optimal for 10, 11, ..., 16 tickets.

Which number sits where does not matter for the chance of winning. A seeded
local search places them so that no ticket holds two consecutive numbers, more
than 3 numbers of one slip row (decade) or more than 3 with one last digit:
the prize-sharing constraints of E152/E155.
"""

from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
E155_FROZEN = ROOT / "experiments" / "e155_ceiling_net" / "layers_frozen.json"
FROZEN = HERE / "tickets_frozen.json"

UNIVERSE = 80
DRAWN = 20
K = 10
HALF = 5  # tickets per letter
BASE = 2 * HALF  # the ten tickets
EXTRA = 6  # C1..C6
TICKET_PRICE = 2
TOTAL_DRAWS = comb(UNIVERSE, DRAWN)
PER_TICKET = comb(UNIVERSE - K, DRAWN - K)
MAX_PER_DECADE = 3
MAX_PER_DIGIT = 3
DRAWS_PER_YEAR = 351


# ───────────────────────────── exact counting ─────────────────────────────


def pair_cost(overlap: int) -> int:
    """Draws containing two pick-10 tickets that share ``overlap`` numbers."""
    union = 2 * K - overlap
    return comb(UNIVERSE - union, DRAWN - union) if union <= DRAWN else 0


def covered_draws(tickets: list[list[int]]) -> int:
    """Draws containing at least one ticket: inclusion-exclusion over every
    set of tickets whose union still fits in a draw (others contribute 0)."""
    sets = [frozenset(t) for t in tickets]
    total = 0

    def extend(start: int, union: frozenset[int], size: int) -> None:
        nonlocal total
        for i in range(start, len(sets)):
            u = union | sets[i]
            if len(u) > DRAWN:
                continue  # no superset fits either
            sign = 1 if (size + 1) % 2 else -1
            total += sign * comb(UNIVERSE - len(u), DRAWN - len(u))
            extend(i + 1, u, size + 1)

    extend(0, frozenset(), 0)
    return total


def excess(tickets: list[list[int]]) -> int:
    """E: what overlap costs, in draws."""
    return len(tickets) * PER_TICKET - covered_draws(tickets)


def optimal_excess(m: int) -> int:
    """Smallest possible E for m tickets (theorem; m <= 8 from E152)."""
    if not 1 <= m <= 16:
        raise ValueError("the theorem covers 1..16 tickets")
    return comb(m, 2) + 60 * max(0, 10 * m - UNIVERSE)


def meets_optimality_conditions(tickets: list[list[int]]) -> bool:
    """(a) every number on one or two tickets, (b) pairs share at most one."""
    count = np.zeros(UNIVERSE + 1, dtype=int)
    for t in tickets:
        for v in t:
            count[v] += 1
    if not ((count[1:] >= 1) & (count[1:] <= 2)).all():
        return False
    return all(len(set(a) & set(b)) <= 1 for a, b in combinations(tickets, 2))


def p_draw(m: int) -> Fraction:
    """Best possible P(at least one 10/10 in one draw) with m tickets."""
    return Fraction(m * PER_TICKET - optimal_excess(m), TOTAL_DRAWS)


def p_within(p: Fraction | float, draws: int) -> float:
    return 1.0 - (1.0 - float(p)) ** draws


# ───────────────────── exhaustive check on a small analogue ─────────────────────


def analogue_exhaustive(
    n: int = 12, k: int = 4, d: int = 8, m: int = 4
) -> dict[str, int | bool]:
    """Try every set of ``m`` k-number tickets on d-of-n draws (first ticket
    fixed by symmetry) and report the best coverage and what the best sets
    look like. Defaults: 12 numbers, 8 drawn, 4-number tickets, 4 tickets —
    one more than the 3 a partition holds, the analogue of "more than eight".

    This checks the statement, not the proof: in so small a model a pair
    sharing two numbers costs 15, less than the optimum 22, so the proof's
    first step does not carry over. The exhaustive result agrees all the same.
    """
    if m != 4:
        raise ValueError("the exhaustive loop is written for four tickets")
    tickets = list(combinations(range(n), k))
    draws = list(combinations(range(n), d))
    words = (len(draws) + 63) // 64
    masks = np.zeros((len(tickets), words), dtype=np.uint64)
    for ti, t in enumerate(tickets):
        st = set(t)
        for di, dr in enumerate(draws):
            if st <= set(dr):
                masks[ti, di // 64] |= np.uint64(1 << (di % 64))
    best, winners = -1, []
    first = masks[0]
    for i in range(1, len(tickets) - 2):
        two = first | masks[i]
        for j in range(i + 1, len(tickets) - 1):
            three = two | masks[j]
            cover = np.bitwise_count(three | masks[j + 1 :]).sum(axis=1)
            top = int(cover.max())
            if top > best:
                best, winners = top, []
            if top == best:
                winners += [
                    (0, i, j, j + 1 + int(x)) for x in np.flatnonzero(cover == top)
                ]

    def conditions(idx: tuple[int, ...]) -> bool:
        chosen = [set(tickets[x]) for x in idx]
        usage = [sum(v in s for s in chosen) for v in range(n)]
        return all(1 <= u <= 2 for u in usage) and all(
            len(a & b) <= 1 for a, b in combinations(chosen, 2)
        )

    per_ticket = comb(n - k, d - k)

    def cost(o: int) -> int:
        return comb(n - 2 * k + o, d - 2 * k + o) if 2 * k - o <= d else 0

    predicted = m * per_ticket - (
        comb(m, 2) * cost(0) + (m * k - n) * (cost(1) - cost(0))
    )
    return {
        "sets_tried": comb(len(tickets) - 1, m - 1),
        "best_coverage": best,
        "predicted_coverage": predicted,
        "optimal_sets": len(winners),
        "all_optimal_sets_meet_conditions": all(conditions(w) for w in winners),
    }


def nine_tickets() -> list[list[int]]:
    """An optimal nine: tickets are the vertices of a 9-cycle with one chord,
    the ten edges are the shared numbers 1..10, the rest are single numbers.
    Shows the bound is attained at m = 9 (E = 636)."""
    edges = [(v, (v + 1) % 9) for v in range(9)] + [(0, 2)]
    tickets: list[list[int]] = [[] for _ in range(9)]
    for number, (x, y) in enumerate(edges, start=1):
        tickets[x].append(number)
        tickets[y].append(number)
    nxt = len(edges) + 1
    for t in tickets:
        while len(t) < K:
            t.append(nxt)
            nxt += 1
    return [sorted(t) for t in tickets]


# ───────────────────────────── construction ─────────────────────────────

# slot layout: 20 shared slots (A_i, B_j), i != j, then 6 single slots per ticket
SHARED = [(i, j) for i in range(HALF) for j in range(HALF) if i != j]


def tickets_from_slots(slots: list[int]) -> tuple[list[list[int]], list[list[int]]]:
    """(the ten tickets A1..A5, B1..B5, the six extension tickets C1..C6)."""
    shared = dict(zip(SHARED, slots[: len(SHARED)]))
    single = [
        slots[len(SHARED) + EXTRA * t : len(SHARED) + EXTRA * (t + 1)]
        for t in range(BASE)
    ]
    a = [
        sorted([shared[(i, j)] for j in range(HALF) if j != i] + single[i])
        for i in range(HALF)
    ]
    b = [
        sorted([shared[(i, j)] for i in range(HALF) if i != j] + single[HALF + j])
        for j in range(HALF)
    ]
    c = [sorted(single[t][q] for t in range(BASE)) for q in range(EXTRA)]
    return a + b, c


def ticket_cost(nums: list[int]) -> int:
    """Prize-sharing violations of one ticket (0 = acceptable)."""
    s = sorted(nums)
    pairs = sum(1 for x, y in zip(s, s[1:]) if y - x == 1)
    decade = [0] * 8
    digit = [0] * 10
    for v in s:
        decade[(v - 1) // 10] += 1
        digit[v % 10] += 1
    return (
        pairs
        + max(0, max(decade) - MAX_PER_DECADE)
        + max(0, max(digit) - MAX_PER_DIGIT)
    )


def total_cost(slots: list[int]) -> int:
    base, extra = tickets_from_slots(slots)
    return sum(ticket_cost(t) for t in base + extra)


def seed_from_e155() -> int:
    """Seed fixed by the already-published E155 hash, not by any draw."""
    sha = json.loads(E155_FROZEN.read_text())["sha256"]
    return int(hashlib.sha256(f"E156-ten:{sha}".encode()).hexdigest()[:16], 16)


def search_slots(seed: int, max_steps: int = 500_000) -> list[int]:
    """Place 1..80 on the 80 slots so all sixteen tickets meet the
    prize-sharing constraints. Seeded hill climbing on slot swaps; sideways
    moves are allowed. Deterministic for a given seed."""
    rng = np.random.default_rng(seed)
    slots = [int(v) for v in rng.permutation(np.arange(1, UNIVERSE + 1))]
    cost = total_cost(slots)
    for _ in range(max_steps):
        if cost == 0:
            return slots
        x, y = (int(v) for v in rng.choice(UNIVERSE, 2, replace=False))
        slots[x], slots[y] = slots[y], slots[x]
        new = total_cost(slots)
        if new <= cost:
            cost = new
        else:
            slots[x], slots[y] = slots[y], slots[x]
    raise RuntimeError(f"no arrangement without violations found (cost {cost})")


# ───────────────────────────── payload ─────────────────────────────

NAMES = [f"A{i + 1}" for i in range(HALF)] + [f"B{j + 1}" for j in range(HALF)]
EXTRA_NAMES = [f"C{q + 1}" for q in range(EXTRA)]


def build(first_issue: int, last_issue: int) -> dict:
    seed = seed_from_e155()
    slots = search_slots(seed)
    base, extra = tickets_from_slots(slots)
    shared = sorted(slots[: len(SHARED)])
    body = {
        "experiment": "E156",
        "scope": (
            "not a prediction: the chance of a 10/10 depends only on how the "
            "tickets overlap, never on which numbers they hold"
        ),
        "seed_source": "sha256('E156-ten:' + E155 layers sha256)",
        "seed": seed,
        "target_issues": [first_issue, last_issue],
        "structure": (
            "A1..A5 pairwise disjoint; B1..B5 pairwise disjoint; A_i and B_j share "
            "exactly one number when i != j, none when i == j; C1..C6 take one "
            "single-ticket number from each of the ten tickets"
        ),
        "tickets": dict(zip(NAMES, base)),
        "extension": dict(zip(EXTRA_NAMES, extra)),
        "numbers_on_two_tickets": shared,
        "constraints": {
            "every_number_on_one_or_two_tickets": True,
            "max_shared_numbers_between_two_tickets": 1,
            "no_consecutive_pair_in_ticket": True,
            "max_per_slip_row_decade": MAX_PER_DECADE,
            "max_per_slip_column_last_digit": MAX_PER_DIGIT,
        },
        "exact_odds": {
            str(m): {
                "tickets": m,
                "excess_draws": optimal_excess(m),
                "covered_draws": m * PER_TICKET - optimal_excess(m),
                "any_10_of_10_per_draw": float(p_draw(m)),
                "any_10_of_10_in_30_draws": p_within(p_draw(m), 30),
            }
            for m in range(BASE, BASE + EXTRA + 1)
        },
    }
    digest = hashlib.sha256(
        json.dumps(body, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()
    return {**body, "sha256": digest}


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--first-issue", type=int, required=True)
    ap.add_argument("--last-issue", type=int, required=True)
    ap.add_argument("--write", action="store_true", help="write tickets_frozen.json")
    args = ap.parse_args()
    if args.write and FROZEN.exists():
        raise SystemExit(f"{FROZEN} already exists; frozen tickets are never rebuilt")
    payload = build(args.first_issue, args.last_issue)
    for name, t in {**payload["tickets"], **payload["extension"]}.items():
        print(name, " ".join(f"{v:02d}" for v in t))
    print("sha256", payload["sha256"])
    if args.write:
        FROZEN.write_text(json.dumps(payload, ensure_ascii=False, indent=1))
        print("wrote", FROZEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
