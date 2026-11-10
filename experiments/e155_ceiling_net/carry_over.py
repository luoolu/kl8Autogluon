"""E155 — does a ticket or partition optimised on one half of the history keep
any of its advantage in the other half?

The dispersion tests in ``ceiling.py`` look at all 80 numbers and all 3,160
pairs at once. This is the targeted version: build the best structure on one
half exactly as a selection rule would, then score that same structure on the
half it has not seen.

* partition with the largest within-ticket pair-interaction sum
* single ticket with the largest pair-interaction sum
* the ten most frequent numbers (and the ten least frequent)

Held-out scores are compared with random partitions / random tickets scored on
the same held-out half.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from ceiling import (
    LAST_ISSUE,
    N_TICKETS,
    P_NUM,
    TICKET,
    UNIVERSE,
    best_partition_by_pairs,
    best_ticket_by_pairs,
    draw_matrix,
    interaction_matrix,
)

OUT = Path(__file__).resolve().parent / "results" / "carry_over.json"


def within_sum(dev: np.ndarray, labels: np.ndarray) -> float:
    return float(
        sum(dev[np.ix_(labels == k, labels == k)].sum() / 2 for k in range(N_TICKETS))
    )


def ticket_sum(dev: np.ndarray, ticket: np.ndarray) -> float:
    return float(dev[np.ix_(ticket, ticket)].sum() / 2)


def carry_over(train: np.ndarray, test: np.ndarray, rng: np.random.Generator) -> dict:
    d_train, d_test = interaction_matrix(train), interaction_matrix(test)
    w_in, labels = best_partition_by_pairs(d_train, rng, restarts=8)
    s_in, ticket = best_ticket_by_pairs(d_train, rng, restarts=30)
    base = np.repeat(np.arange(N_TICKETS), TICKET)
    null_w = np.array([within_sum(d_test, rng.permutation(base)) for _ in range(4000)])
    null_s = np.array(
        [
            ticket_sum(d_test, rng.choice(UNIVERSE, TICKET, replace=False))
            for _ in range(20000)
        ]
    )
    w_out, s_out = within_sum(d_test, labels), ticket_sum(d_test, ticket)
    f_train, f_test = train.mean(axis=0), test.mean(axis=0)
    hot, cold = np.argsort(-f_train)[:TICKET], np.argsort(f_train)[:TICKET]
    # s.e. of the mean frequency of ten fixed numbers over len(test) draws
    se = math.sqrt(
        P_NUM
        * (1 - P_NUM)
        * (UNIVERSE - TICKET)
        / (UNIVERSE - 1)
        / (TICKET * len(test))
    )
    return {
        "partition_in_sample": w_in,
        "partition_held_out": w_out,
        "partition_null_sd": float(null_w.std()),
        "partition_z": float((w_out - null_w.mean()) / null_w.std()),
        "ticket_in_sample": s_in,
        "ticket_held_out": s_out,
        "ticket_null_sd": float(null_s.std()),
        "ticket_z": float((s_out - null_s.mean()) / null_s.std()),
        "hot10_in_sample_rate": float(f_train[hot].mean()),
        "hot10_held_out_rate": float(f_test[hot].mean()),
        "hot10_held_out_z": float((f_test[hot].mean() - P_NUM) / se),
        "cold10_in_sample_rate": float(f_train[cold].mean()),
        "cold10_held_out_rate": float(f_test[cold].mean()),
        "cold10_held_out_z": float((f_test[cold].mean() - P_NUM) / se),
    }


def main() -> None:
    x = draw_matrix(last_issue=LAST_ISSUE)
    h = len(x) // 2
    rng = np.random.default_rng(15501)
    out = {
        "first_half_to_second": carry_over(x[:h], x[h:], rng),
        "second_half_to_first": carry_over(x[h:], x[:h], rng),
    }
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
