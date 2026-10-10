"""E151 forward audit of earlier frozen deliveries — the only selection-free evidence.

E143 (one pick-10, from 2026236), E144 (eight pick-10, from 2026243), E145 (four
pick-10, from 2026247) and E150 (four 20-number tickets, from 2026259) were all
fixed before their first draw. Scoring them on every draw since is the one
comparison in this series that contains no after-the-fact choice.

Custody caveat: E143's ticket reached git in commit d3ca596 on 2026-09-04 09:05,
*after* the 2026236 draw (2026-09-03 21:30); its analysis data ended at 2026235,
so the first draw is reported but the confirmatory window starts at 2026237.
E144/E145/E150 were committed before their first draw. E150 has a preregistered
150-draw rule: it is reported descriptively, without p-values.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.e149_pwc_sota.metrics import bh_qvalues  # noqa: E402
from experiments.e151_jackpot_45plus.archive import random_draw_matrix  # noqa: E402
from experiments.e151_jackpot_45plus.common import mean_hits_pvalue  # noqa: E402
from Tools.fixed_tickets import load_frozen  # noqa: E402

E143_TICKET = (7, 16, 23, 31, 39, 45, 54, 56, 64, 70)
DELIVERIES = {
    "E143": {
        "first_issue": 2026236,
        "horizon": 30,
        "kind": "pick10",
        "custody_from": 2026237,
        "custody_note": (
            "ticket committed in d3ca596 at 2026-09-04 09:05, after the 2026236 draw; "
            "analysis data ended at 2026235"
        ),
    },
    "E144": {"first_issue": 2026243, "horizon": 30, "kind": "pick10"},
    "E145": {"first_issue": 2026247, "horizon": 30, "kind": "pick10"},
    "E150": {"first_issue": 2026259, "horizon": 150, "kind": "ticket20"},
}
N_NULL = 20000
SEED = 20261010


def _parse_numbers(text: str) -> list[int]:
    numbers = [int(x) for x in text.split()]
    if len(set(numbers)) != len(numbers) or any(not 1 <= n <= 80 for n in numbers):
        raise ValueError(f"invalid ticket text: {text}")
    return numbers


def _read_csv_tickets(path: Path) -> list[list[int]]:
    with path.open(newline="") as handle:
        return [_parse_numbers(row["numbers"]) for row in csv.DictReader(handle)]


def load_prior_deliveries(root: Path = ROOT) -> dict:
    """Frozen tickets of E143/E144/E145/E150, read from their experiment folders."""
    e143 = json.loads(
        (root / "experiments/e143_jackpot_10/e143_results.json").read_text()
    )
    if tuple(int(n) for n in e143["recommended_pick"]) != E143_TICKET:
        raise ValueError("E143 recommended_pick does not match the frozen ticket")
    frozen = load_frozen()  # verifies the pinned SHA-256 of FROZEN_TICKETS.json
    e150 = [sorted(int(n) for n in t["numbers"]) for t in frozen["tickets"]]
    out = {
        "E143": {"tickets": [list(E143_TICKET)], **DELIVERIES["E143"]},
        "E144": {
            "tickets": _read_csv_tickets(
                root / "experiments/e144_eight_tickets/tickets.csv"
            ),
            **DELIVERIES["E144"],
        },
        "E145": {
            "tickets": _read_csv_tickets(
                root / "experiments/e145_four_tickets/tickets.csv"
            ),
            **DELIVERIES["E145"],
        },
        "E150": {"tickets": e150, **DELIVERIES["E150"]},
    }
    for name, item in out.items():
        sizes = {len(t) for t in item["tickets"]}
        expected = {10} if item["kind"] == "pick10" else {20}
        if sizes != expected:
            raise ValueError(f"{name}: unexpected ticket sizes {sizes}")
    return out


def _best_per_draw_null_mean(tickets, n_null=N_NULL, seed=SEED) -> float:
    rng = np.random.default_rng(seed)
    draws = random_draw_matrix(rng, n_null).astype(np.int16)
    m = np.zeros((len(tickets), 80), dtype=np.int16)
    for i, t in enumerate(tickets):
        m[i, np.asarray(t, dtype=int) - 1] = 1
    return float((draws @ m.T).max(axis=1).mean())


def ticket_audit(tickets, draws, first_issue: int, horizon: int) -> dict:
    """Hits of fixed tickets on the first `horizon` real draws from `first_issue`."""
    tickets = [sorted({int(n) for n in t}) for t in tickets]
    ordered = sorted(draws, key=lambda d: int(d["issue"]))
    window = [d for d in ordered if int(d["issue"]) >= int(first_issue)][: int(horizon)]
    per_draw = [
        [len(set(t) & set(int(n) for n in d["numbers"])) for t in tickets]
        for d in window
    ]
    n = len(window)
    arr = np.asarray(per_draw, dtype=int).reshape(n, len(tickets))
    sizes = [len(t) for t in tickets]
    totals = arr.sum(axis=0) if n else np.zeros(len(tickets), dtype=int)
    result = {
        "first_issue": int(first_issue),
        "horizon": int(horizon),
        "n_settled": n,
        "issues": [int(d["issue"]) for d in window],
        "dates": [d.get("date") for d in window],
        "ticket_sizes": sizes,
        "per_draw_hits": per_draw,
        "mean_hits": [float(t / n) if n else None for t in totals],
        "expected_mean": [0.25 * s for s in sizes],
        "max_hits": [int(arr[:, i].max()) if n else None for i in range(len(tickets))],
        "full_hits": [int((arr[:, i] == sizes[i]).sum()) for i in range(len(tickets))],
        "mean_hits_p": [
            mean_hits_pvalue(int(totals[i]), n, sizes[i]) if n else None
            for i in range(len(tickets))
        ],
        "hits_ge": {
            str(k): [int((arr[:, i] >= k).sum()) for i in range(len(tickets))]
            for k in range(5, 11)
        },
    }
    if n:
        best = arr.max(axis=1)
        result["best_per_draw"] = best.tolist()
        result["best_per_draw_mean"] = float(best.mean())
        result["best_per_draw_null_mean"] = _best_per_draw_null_mean(tickets)
        result["total_hits_per_draw"] = arr.sum(axis=1).tolist()
    return result


def audit_all(draws, root: Path = ROOT) -> dict:
    deliveries = load_prior_deliveries(root)
    out = {}
    for name, item in deliveries.items():
        res = ticket_audit(item["tickets"], draws, item["first_issue"], item["horizon"])
        res["tickets"] = item["tickets"]
        res["kind"] = item["kind"]
        if item.get("custody_from"):
            offset = item["custody_from"] - item["first_issue"]
            res["custody_note"] = item["custody_note"]
            res["verified_custody"] = ticket_audit(
                item["tickets"], draws, item["custody_from"], item["horizon"] - offset
            )
        if name == "E150":
            # Preregistered: no inferential statistics before 150 settled draws.
            res["mean_hits_p"] = None
            res["note"] = "descriptive only; preregistered 150-draw rule"
        if name == "E144":
            res["note"] = (
                "eight disjoint tickets tile 01-80: total hits are 20 every draw, "
                "so the per-ticket mean of 2.5 is an identity, not evidence"
            )
        out[name] = res
    # One BH family over every pick-10 ticket (E143 on its custody-verified window).
    family = []
    for name in ("E143", "E144", "E145"):
        res = out[name].get("verified_custody") or out[name]
        for i, p in enumerate(res["mean_hits_p"]):
            family.append((name, i, p))
    q = bh_qvalues([p for _, _, p in family])
    for (name, i, _), qv in zip(family, q):
        target = out[name].get("verified_custody") or out[name]
        target.setdefault("mean_hits_q", [None] * len(target["mean_hits_p"]))[i] = (
            float(qv)
        )
    out["_family"] = {
        "n_tests": len(family),
        "min_q": float(min(q)) if family else None,
    }
    return out
