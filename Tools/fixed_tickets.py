#!/usr/bin/env python3
"""E150 fixed KL8 tickets: one frozen set of numbers from issue 2026259 on.

E149 found that no model beats a fixed ticket, and under a uniform 20-of-80
draw every 20-number ticket has the same hit distribution whatever its
numbers. The numbers are therefore not predicted: they come from a seed fixed
in advance through SHA-256, under constraints that change no probability. The
pick-10 halves take alternate blocks of four, so they never hold consecutive numbers,
the one pattern linked to more top-prize co-winners (E139, E145); the
no-adjacent rule itself only shapes the 20-number tickets (amendment 1).
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import itertools
import json
from math import comb
from pathlib import Path
from zoneinfo import ZoneInfo

try:
    from Tools.ticket_overlap import any_hit_probability
except ModuleNotFoundError:  # Direct execution from Tools/.
    from ticket_overlap import any_hit_probability

ROOT = Path(__file__).resolve().parents[1]
ZONE = ZoneInfo("Asia/Shanghai")
FROZEN_PATH = ROOT / "experiments/e150_fixed_tickets/FROZEN_TICKETS.json"
# Pinned after the one-time freeze; any later edit of the file fails loudly.
FROZEN_SHA256 = "3763c0f9f773ec25195e7aafc0e284bd7481765514f9152d83e291a9d67fdcfb"
SEED = "kl8-e150-fixed-tickets-from-2026259"
START_ISSUE = 2026259
START_DATE = "2026-09-26"
N_TICKETS = 4
BLOCKS = 20  # numbers 4b+1..4b+4; every ticket takes exactly one per block
ORDERS = list(itertools.permutations(range(N_TICKETS)))
MAX_ATTEMPTS = 100_000
PICK10_PRIZES = {10: 5_000_000, 9: 8000, 8: 720, 7: 80, 6: 5, 5: 3, 0: 2}
PICK10_COST = 2
# The freeze and its amendment as GitHub's server-side push log recorded them
# (the repository is private: a third-party timestamp, not publication).
FREEZE_COMMIT = "22dd1cd"
FREEZE_PUSHED_AT = "2026-09-26 18:41:26 +08:00"
AMENDMENT_COMMIT = "c2d4335"
PREREGISTRATION = "experiments/e150_fixed_tickets/PREREGISTRATION.md"
# Amendment 1: one-time analysis of the first 150 settled draws; the primary
# model-vs-fixed family needs at least 100 same-issue pairs pushed before the draw.
CONFIRMATORY_N = 150
CONFIRMATORY_GRACE = 7  # extra draws to wait for push checks of those pairs
MIN_PAIRS = 100
RULE = (
    "partition 1..80 into 4 tickets: each block 4b+1..4b+4 gives one number to "
    "each ticket, in the order ORDERS[SHA-256('seed|attempt|block|trial') first "
    "8 bytes mod 24] (itertools.permutations order), redrawn while the block's "
    "first number would join the ticket holding the previous number; attempts "
    "repeat until every ticket has 10 odd numbers and each pick-10 half "
    "(alternate blocks) 4-6 odd; tickets listed by smallest number"
)
SCOPE = (
    "not a prediction: every 20-number ticket expects 5 hits and P(>=8) = 7.09% "
    "whatever its numbers; the four tickets always total exactly 20 hits; each "
    "pick-10 half has P(10/10) = 1/8,911,711 and a nominal return below 57%"
)


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _hash(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _uniform(seed, *parts):
    digest = hashlib.sha256("|".join(map(str, (seed, *parts))).encode()).digest()
    return int.from_bytes(digest[:8], "big")


def pick10_halves(ticket):
    """Split a ticket by alternate blocks of four into two spread-out pick-10s."""
    halves = ([], [])
    for n in ticket:
        halves[(n - 1) // 4 % 2].append(n)
    return halves


def _balanced(tickets):
    return all(
        sum(n % 2 for n in ticket) == 10
        and all(4 <= sum(n % 2 for n in half) <= 6 for half in pick10_halves(ticket))
        for ticket in tickets
    )


def generate_tickets(seed=SEED):
    """Deterministic partition of 1..80 into four 20-number tickets (see RULE)."""
    for attempt in range(MAX_ATTEMPTS):
        owner = {}
        for block in range(BLOCKS):
            first = 4 * block + 1
            for trial in itertools.count():
                order = ORDERS[_uniform(seed, attempt, block, trial) % len(ORDERS)]
                if block == 0 or order[0] != owner[first - 1]:
                    break
            owner.update(zip(range(first, first + 4), order))
        tickets = sorted(
            sorted(n for n, label in owner.items() if label == ticket)
            for ticket in range(N_TICKETS)
        )
        if _balanced(tickets):
            return tickets
    raise RuntimeError("no balanced partition found")


def _tail(threshold, size=20):
    """Uniform-draw P(hits >= threshold) for a fixed ticket of this size."""
    return sum(
        comb(20, h) * comb(60, size - h) for h in range(threshold, min(size, 20) + 1)
    ) / comb(80, size)


def exact_odds(tickets):
    thresholds = {"p_ge8": 8, "p_ge9": 9, "p_ge10": 10}
    pick10 = {str(h): comb(20, h) * comb(60, 10 - h) / comb(80, 10) for h in range(11)}
    return {
        "ticket": {key: _tail(t) for key, t in thresholds.items()},
        "any_of_first": {
            str(k): {
                key: any_hit_probability(tickets[:k], t)
                for key, t in thresholds.items()
            }
            for k in range(1, len(tickets) + 1)
        },
        "pick10": {
            "p_hits": pick10,
            "p10": pick10["10"],
            "p_any_prize": sum(pick10[str(h)] for h in PICK10_PRIZES),
            "expected_return_per_yuan": sum(
                pick10[str(h)] * prize for h, prize in PICK10_PRIZES.items()
            )
            / PICK10_COST,
            "prizes": {str(h): prize for h, prize in PICK10_PRIZES.items()},
        },
    }


def build_frozen(frozen_at):
    tickets = generate_tickets()
    payload = {
        "schema_version": 1,
        "experiment": "E150",
        "lottery": "kl8",
        "start_issue": START_ISSUE,
        "start_date": START_DATE,
        "frozen_at": frozen_at,
        "seed": SEED,
        "rule": RULE,
        "scope": SCOPE,
        "tickets": [
            {
                "id": i,
                "numbers": ticket,
                "pick10": dict(zip("AB", pick10_halves(ticket))),
            }
            for i, ticket in enumerate(tickets, 1)
        ],
        "exact_odds": exact_odds(tickets),
    }
    return {**payload, "payload_sha256": _hash(payload)}


def freeze(path, frozen_at):
    """Write the frozen tickets once; never overwrite an existing freeze."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} already frozen")
    path.parent.mkdir(parents=True, exist_ok=True)
    frozen = build_frozen(frozen_at)
    path.write_text(json.dumps(frozen, ensure_ascii=False, indent=2) + "\n")
    return frozen


def load_frozen(path=FROZEN_PATH, pinned=FROZEN_SHA256):
    frozen = json.loads(Path(path).read_text())
    payload = {k: v for k, v in frozen.items() if k != "payload_sha256"}
    if frozen.get("payload_sha256") != _hash(payload) or (
        pinned is not None and frozen["payload_sha256"] != pinned
    ):
        raise ValueError("fixed tickets file changed after freezing")
    numbers = [ticket["numbers"] for ticket in frozen["tickets"]]
    if sorted(n for ticket in numbers for n in ticket) != list(range(1, 81)):
        raise ValueError("frozen tickets are not a partition of 1..80")
    return frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true", help="one-time freeze")
    args = parser.parse_args()
    if args.freeze:
        frozen = freeze(FROZEN_PATH, datetime.now(ZONE).isoformat(timespec="seconds"))
        print(frozen["payload_sha256"])


if __name__ == "__main__":
    main()
