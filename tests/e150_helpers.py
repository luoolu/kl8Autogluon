"""Shared builders for the E150 fixed-ticket tests (imported, not collected)."""

from datetime import date, timedelta

import numpy as np

from Tools.fixed_ticket_tracker import score_draw
from Tools.fixed_tickets import load_frozen
from Tools.high_hit_daily_tracker import _addendum_hash

FROZEN = load_frozen()
DAILY = [list(range(1, 21)), list(range(21, 41)), list(range(41, 61))]


def draw_from(counts, issue=2026259, day="2026-09-26"):
    """A draw taking the first counts[i] numbers of fixed ticket i (sum 20)."""
    numbers = [
        n for ticket, k in zip(FROZEN["tickets"], counts) for n in ticket["numbers"][:k]
    ]
    assert len(numbers) == 20
    return {"issue": issue, "date": day, "numbers": numbers}


def series(rows, first=2026259, start="2026-09-26"):
    """Consecutive issues on consecutive days, one draw per counts row."""
    begin = date.fromisoformat(start)
    return [
        draw_from(counts, issue=first + i, day=(begin + timedelta(i)).isoformat())
        for i, counts in enumerate(rows)
    ]


def random_records(n, seed=0):
    """n settled records of uniform draws, one per day from the start issue."""
    rng = np.random.default_rng(seed)
    begin = date(2026, 9, 26)
    records = []
    for i in range(n):
        numbers = sorted(rng.choice(np.arange(1, 81), 20, replace=False).tolist())
        day = (begin + timedelta(i)).isoformat()
        records.append(
            score_draw(FROZEN, {"issue": 2026259 + i, "date": day, "numbers": numbers})
        )
    return records


def high_hit_entry(
    issue, day, numbers=None, tickets=DAILY, kind="local_pre_draw", **extra
):
    """An E148 ledger entry; settled when the draw numbers are given."""
    addendum = {
        "recorded_at": f"{day}T05:35:00+08:00",
        "record_kind": kind,
        "payload": {"k": 3, "tickets": [{"numbers": list(t)} for t in tickets]},
    }
    addendum["record_sha256"] = _addendum_hash(addendum)
    settlement = (
        {"draw": {"issue": issue, "date": day, "numbers": sorted(numbers)}}
        if numbers is not None
        else None
    )
    return {
        "record_kind": kind,
        "analysis": {"target_issue": issue, "target_date": day},
        "disjoint_tickets": addendum,
        "settlement": settlement,
        **extra,
    }


def checked(entries, before_draw=True):
    """Publication checks for these entries, keyed by their record hash."""
    return {
        entry["disjoint_tickets"]["record_sha256"]: {
            "record_sha256": entry["disjoint_tickets"]["record_sha256"],
            "target_date": entry["analysis"]["target_date"],
            "commit": "c",
            "pushed_at": "x",
            "pushed_before_draw": before_draw,
        }
        for entry in entries
    }
