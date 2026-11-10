"""E155 — a layered pick-10 net: more tickets per draw without wasting any.

E152 proved that eight pick-10 tickets reach the highest possible chance of a
10/10 exactly when they partition 1..80, and that every partition is equally
likely to win. The only way to raise the chance further is to play more
tickets per draw. This module builds up to 64 tickets (eight partitions,
"layers") so that almost none of the added chance is lost to overlap.

Construction. Put the 80 numbers in an 8 x 10 grid. Label rows by the field
GF(8) and give column r a slope f(r) in GF(8), each slope used at most twice.
For a, d in GF(8):

    ticket(a, d) = { grid[a*f(r) + d][r] : r = 0..9 }        (GF(8) arithmetic)

* For fixed a the eight tickets (d = 0..7) partition 1..80: layer a. Layer 0
  is the rows of the grid.
* Two tickets of different layers a != b share the columns r with
  f(r) = (d + e) / (a + b): two numbers for the two doubled slopes, one for
  the six others. No two partitions can do better: ten numbers spread over
  the eight blocks of another partition put two of them in one block, and
  (2,2,1,1,1,1,1,1) is the most even way to do it.
* Three tickets never fit in one 20-number draw (their union has at least 24
  numbers), so inclusion-exclusion stops at pairs and the probability that at
  least one of the 8K tickets of K layers hits 10/10 is exactly

      [ 8K*C(70,10) - 28K - C(K,2)*(16*C(62,2) + 48*C(61,1)) ] / C(80,20),

  within 4e-8 (relative) of the bound 8K*C(70,10)/C(80,20) that no set of 8K
  tickets can exceed.

Which number goes where. Columns with the same slope form a class. Two numbers
of different classes share exactly one of the 64 tickets; two numbers of the
same class never do unless they sit in the same row. Consecutive numbers are
the one crowd pattern that held up in the payout data (E139/E143), so the
classes are intervals of consecutive numbers: 1-16 and 17-32 (two columns
each) and 33-40, ..., 73-80 (one column each). Only the seven pairs that
straddle two intervals (16-17, 32-33, 40-41, 48-49, 56-57, 64-65, 72-73) can
then meet in a ticket, each in exactly one. A seeded local search arranges
the numbers inside each class so that

* those seven pairs fall in seven different tickets of layers 4..7, so layers
  0..3 (32 tickets) contain no consecutive numbers at all;
* every one of the 64 tickets has at most 3 numbers per slip row (decade) and
  at most 3 with the same last digit.

None of this changes the chance of winning; it only concerns how a jackpot
would be shared.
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
E152_FROZEN = ROOT / "experiments" / "e152_audit_net" / "tickets_frozen.json"
FROZEN = HERE / "layers_frozen.json"

UNIVERSE = 80
DRAWN = 20
ROWS = 8
COLS = 10
TICKET_PRICE = 2
TOTAL_DRAWS = comb(UNIVERSE, DRAWN)
PER_TICKET = comb(UNIVERSE - COLS, DRAWN - COLS)  # draws containing a given ticket
DRAWS_PER_YEAR = 351  # 2120 draws in 6.03 years (market-closed gaps included)

# each slope at most twice -> cross-layer overlaps are (2,2,1,1,1,1,1,1)
SLOPES = (0, 1, 2, 3, 4, 5, 6, 7, 0, 1)
# numbers held by each column: slope classes are intervals of consecutive numbers
COLUMN_BLOCK = {
    0: range(1, 17),
    8: range(1, 17),
    1: range(17, 33),
    9: range(17, 33),
    **{c: range(33 + 8 * (c - 2), 41 + 8 * (c - 2)) for c in range(2, 8)},
}
BOUNDARY_PAIRS = ((16, 17), (32, 33), (40, 41), (48, 49), (56, 57), (64, 65), (72, 73))
CLEAN_LAYERS = 4  # layers 0..3 hold no consecutive numbers
MAX_PER_DECADE = 3
MAX_PER_DIGIT = 3


# ───────────────────────────── GF(8) ─────────────────────────────


def gf8_mul(a: int, b: int) -> int:
    """Multiply in GF(8) = GF(2)[x] / (x^3 + x + 1); addition is XOR."""
    out = 0
    for _ in range(3):
        if b & 1:
            out ^= a
        b >>= 1
        a <<= 1
        if a & 0b1000:
            a ^= 0b1011
    return out


SHIFT = [[gf8_mul(a, SLOPES[r]) for r in range(COLS)] for a in range(ROWS)]


def layer_tickets(grid: np.ndarray, layer: int) -> list[list[int]]:
    """The eight tickets of ``layer`` (0..7), each sorted ascending."""
    return [
        sorted(int(grid[SHIFT[layer][r] ^ d][r]) for r in range(COLS))
        for d in range(ROWS)
    ]


def all_layers(grid: np.ndarray, n_layers: int = ROWS) -> list[list[list[int]]]:
    return [layer_tickets(grid, a) for a in range(n_layers)]


# ───────────────────────── exact probabilities ─────────────────────────


def covered_draws_formula(n_layers: int) -> int:
    """Number of 20-number draws containing at least one ticket of the first
    ``n_layers`` layers (closed form, valid for 1..8 layers)."""
    cross = 16 * comb(62, 2) + 48 * comb(61, 1)
    return (
        ROWS * n_layers * PER_TICKET
        - comb(ROWS, 2) * n_layers
        - comb(n_layers, 2) * cross
    )


def covered_draws_bruteforce(tickets: list[list[int]]) -> tuple[int, int, int]:
    """(S1, S2, S3) of inclusion-exclusion as draw counts, from the tickets."""
    sets = [frozenset(t) for t in tickets]
    s1 = len(sets) * PER_TICKET
    s2 = s3 = 0
    for a, b in combinations(sets, 2):
        u = len(a | b)
        if u <= DRAWN:
            s2 += comb(UNIVERSE - u, DRAWN - u)
    for a, b, c in combinations(sets, 3):
        u = len(a | b | c)
        if u <= DRAWN:
            s3 += comb(UNIVERSE - u, DRAWN - u)
    return s1, s2, s3


def p_draw(n_layers: int) -> Fraction:
    """P(at least one 10/10 in one draw) with the first ``n_layers`` layers."""
    return Fraction(covered_draws_formula(n_layers), TOTAL_DRAWS)


def p_within(p: Fraction | float, draws: int) -> float:
    return 1.0 - (1.0 - float(p)) ** draws


def system_bet_efficiency(n_numbers: int, k: int = COLS) -> tuple[int, float]:
    """A 复式 bet on ``n_numbers`` buys C(n, k) tickets. Returns (tickets,
    P(at least one k/k) / (tickets * single-ticket probability))."""
    tickets = comb(n_numbers, k)
    hit = sum(
        comb(n_numbers, j) * comb(UNIVERSE - n_numbers, DRAWN - j)
        for j in range(k, min(n_numbers, DRAWN) + 1)
    )
    single = comb(UNIVERSE - k, DRAWN - k)
    return tickets, hit / (tickets * single)


# ───────────────────────── arrangement search ─────────────────────────


def ticket_cost(nums: list[int], clean: bool) -> tuple[int, int]:
    """(hard, pairs) for one ticket.

    hard counts decade / last-digit excess plus consecutive pairs that the
    layer does not allow (any pair in a clean layer, a second pair elsewhere);
    pairs is the number of consecutive pairs in the ticket.
    """
    s = sorted(nums)
    pairs = sum(1 for a, b in zip(s, s[1:]) if b - a == 1)
    decade = [0] * 8
    digit = [0] * 10
    for v in s:
        decade[(v - 1) // 10] += 1
        digit[v % 10] += 1
    excess = max(0, max(decade) - MAX_PER_DECADE) + max(0, max(digit) - MAX_PER_DIGIT)
    return excess + (pairs if clean else max(0, pairs - 1)), pairs


def grid_hard_cost(grid: np.ndarray) -> int:
    return sum(
        ticket_cost(t, clean=a < CLEAN_LAYERS)[0]
        for a in range(ROWS)
        for t in layer_tickets(grid, a)
    )


def load_e152() -> dict:
    return json.loads(E152_FROZEN.read_text())


def seed_from_e152() -> int:
    """Seed fixed by the already-published E152 hash, not by any draw."""
    sha = load_e152()["sha256"]
    return int(hashlib.sha256(f"E155-layers:{sha}".encode()).hexdigest()[:16], 16)


def search_grid(seed: int, max_steps: int = 2_000_000) -> np.ndarray:
    """Fill the grid class by class and repair it until no hard cost is left.

    Min-conflicts local search at a fixed temperature: pick a ticket that
    still carries cost, pick one of its cells, swap it with another cell of
    the same slope class, accept by the Metropolis rule. Only the tickets
    through the two swapped cells change. Deterministic for a given seed.
    """
    rng = np.random.default_rng(seed)
    class_cells: dict[int, list[tuple[int, int]]] = {}
    for c in range(COLS):
        class_cells.setdefault(SLOPES[c], []).extend((g, c) for g in range(ROWS))
    grid = [[0] * COLS for _ in range(ROWS)]
    for slope, cells in class_cells.items():
        block = list(COLUMN_BLOCK[cells[0][1]])
        for (g, c), v in zip(cells, rng.permutation(block)):
            grid[g][c] = int(v)

    def cost_at(a: int, d: int) -> int:
        nums = [grid[SHIFT[a][r] ^ d][r] for r in range(COLS)]
        return ticket_cost(nums, clean=a < CLEAN_LAYERS)[0]

    def through(g: int, c: int) -> set[tuple[int, int]]:
        return {(a, g ^ SHIFT[a][c]) for a in range(ROWS)}

    cost_of = {(a, d): cost_at(a, d) for a in range(ROWS) for d in range(ROWS)}
    cost = sum(cost_of.values())
    temp = 0.35
    for _ in range(max_steps):
        if cost == 0:
            break
        bad = sorted(key for key, v in cost_of.items() if v)
        a, d = bad[int(rng.integers(len(bad)))]
        c1 = int(rng.integers(COLS))
        g1 = SHIFT[a][c1] ^ d
        mates = [cell for cell in class_cells[SLOPES[c1]] if cell != (g1, c1)]
        g2, c2 = mates[int(rng.integers(len(mates)))]
        touched = through(g1, c1) | through(g2, c2)
        grid[g1][c1], grid[g2][c2] = grid[g2][c2], grid[g1][c1]
        fresh = {key: cost_at(*key) for key in touched}
        delta = sum(fresh.values()) - sum(cost_of[key] for key in touched)
        if delta <= 0 or rng.random() < np.exp(-delta / temp):
            cost_of.update(fresh)
            cost += delta
        else:
            grid[g1][c1], grid[g2][c2] = grid[g2][c2], grid[g1][c1]
    if cost:
        raise RuntimeError(f"no arrangement without hard cost found (cost {cost})")
    return np.array(grid)


# ───────────────────────────── tables ─────────────────────────────


def schedule_rows() -> list[dict]:
    """Per-draw chance, waiting time and 30-draw chance for 1..8 layers."""
    rows = []
    for k in range(1, ROWS + 1):
        p = p_draw(k)
        rows.append(
            {
                "layers": k,
                "tickets_per_draw": ROWS * k,
                "cost_per_draw": ROWS * k * TICKET_PRICE,
                "one_in_per_draw": float(1 / p),
                "expected_wait_years": float(1 / p) / DRAWS_PER_YEAR,
                "one_in_30_draws": 1 / p_within(p, 30),
                "cost_30_draws": ROWS * k * TICKET_PRICE * 30,
                "relative_loss_vs_bound": float(
                    1 - p / Fraction(ROWS * k * PER_TICKET, TOTAL_DRAWS)
                ),
            }
        )
    return rows


def same_budget_rows(total_tickets: int = 240) -> list[dict]:
    """Spend the same 240 tickets (480 yuan) in fewer draws."""
    rows = []
    for k in range(1, ROWS + 1):
        per_draw = ROWS * k
        if total_tickets % per_draw:
            continue
        draws = total_tickets // per_draw
        rows.append(
            {
                "layers": k,
                "tickets_per_draw": per_draw,
                "draws": draws,
                "cost": total_tickets * TICKET_PRICE,
                "one_in": 1 / p_within(p_draw(k), draws),
            }
        )
    return rows


# ───────────────────────────── payload ─────────────────────────────


def build(first_issue: int, last_issue: int) -> dict:
    seed = seed_from_e152()
    grid = search_grid(seed)
    layers = all_layers(grid)
    body = {
        "experiment": "E155",
        "scope": (
            "not a prediction: every layer is a partition of 1..80 and every "
            "partition has the same jackpot probability; layers only add tickets"
        ),
        "seed_source": "sha256('E155-layers:' + E152 tickets sha256)",
        "seed": seed,
        "target_issues": [first_issue, last_issue],
        "slopes": list(SLOPES),
        "gf8_modulus": "x^3 + x + 1",
        "rule": "ticket(a, d) = { grid[a*f(r) + d][r] : r = 0..9 } over GF(8)",
        "grid": grid.tolist(),
        "layers": layers,
        "consecutive_pairs": [
            [sum(1 for x, y in zip(t, t[1:]) if y - x == 1) for t in layer]
            for layer in layers
        ],
        "constraints": {
            "each_layer_partitions_1_80": True,
            "shared_numbers_between_layers": [2, 2, 1, 1, 1, 1, 1, 1],
            "layers_without_consecutive_numbers": list(range(CLEAN_LAYERS)),
            "max_consecutive_pairs_per_ticket_elsewhere": 1,
            "max_per_slip_row_decade": MAX_PER_DECADE,
            "max_per_slip_column_last_digit": MAX_PER_DIGIT,
        },
        "exact_odds": {
            str(k): {
                "tickets": ROWS * k,
                "covered_draws": covered_draws_formula(k),
                "any_10_of_10_per_draw": float(p_draw(k)),
                "any_10_of_10_in_30_draws": p_within(p_draw(k), 30),
            }
            for k in range(1, ROWS + 1)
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
    ap.add_argument("--write", action="store_true", help="write layers_frozen.json")
    args = ap.parse_args()
    if args.write and FROZEN.exists():
        raise SystemExit(f"{FROZEN} already exists; frozen tickets are never rebuilt")
    payload = build(args.first_issue, args.last_issue)
    for a, layer in enumerate(payload["layers"]):
        print(f"layer {a}")
        for t in layer:
            print("   " + " ".join(f"{v:02d}" for v in t))
    print("sha256", payload["sha256"])
    if args.write:
        FROZEN.write_text(json.dumps(payload, ensure_ascii=False, indent=1))
        print("wrote", FROZEN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
