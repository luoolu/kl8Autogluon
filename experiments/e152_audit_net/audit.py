"""E152 forward audit of every frozen pick-10 ticket set (E143-E151).

Only draws after each set was frozen count; nothing here is chosen after the
fact. For the 8-ticket partitions (E144, E150 halves, E151) the "net" statistic
is the per-draw maximum hits over the 8 tickets, whose exact law under uniform
draws is exact.max_hits_distribution(); a net that really concentrated the draw
would push that maximum up. One-sided p-values use the exact convolution of
the per-draw law over the observed number of draws.
"""

from __future__ import annotations

import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import exact as E  # noqa: E402

DATA = ROOT / "Data" / "kl8_data.csv"
OUT = HERE / "results" / "forward_audit.json"


def load_draws() -> dict[int, frozenset[int]]:
    df = pd.read_csv(DATA, dtype={"issue": int})
    cols = [f"num_{i}" for i in range(1, 21)]
    vals = df[cols].to_numpy(int)
    out = {}
    for issue, row in zip(df["issue"].to_numpy(int), vals):
        assert len(set(row)) == 20
        out[int(issue)] = frozenset(int(v) for v in row)
    return out


def _nums(v) -> list[int]:
    if isinstance(v, str):
        return [int(x) for x in v.split()]
    return [int(x) for x in v]


def ticket_sets() -> dict[str, dict]:
    ex = ROOT / "experiments"
    e143 = json.loads((ex / "e143_jackpot_10" / "e143_results.json").read_text())
    e144 = json.loads((ex / "e144_eight_tickets" / "e144_results.json").read_text())
    e145 = pd.read_csv(ex / "e145_four_tickets" / "tickets.csv")
    e150 = json.loads((ex / "e150_fixed_tickets" / "FROZEN_TICKETS.json").read_text())
    e151 = json.loads((ex / "e151_jackpot_45plus" / "tickets_frozen.json").read_text())
    e150_halves = [
        _nums(t["pick10"][h]) for t in e150["tickets"] for h in sorted(t["pick10"])
    ]
    return {
        "E143": {
            "first": 2026237,
            "last": 2026265,
            "tickets": [_nums(e143["recommended_pick"])],
        },
        "E144": {
            "first": 2026243,
            "last": 2026272,
            "tickets": [_nums(t["numbers"]) for t in e144["tickets"]],
        },
        "E145": {
            "first": 2026247,
            "last": 2026276,
            "tickets": [_nums(v) for v in e145["numbers"]],
        },
        "E150_pick10_halves": {
            "first": 2026259,
            "last": 2026408,
            "tickets": e150_halves,
        },
        "E151": {
            "first": 2026269,
            "last": 2026298,
            "tickets": [_nums(t["pick10"]) for t in e151["tickets"]],
            "nested": {
                k: [_nums(t[f"pick{k}"]) for t in e151["tickets"]] for k in (9, 8, 7)
            },
        },
    }


def upper_p_sum(pmf: dict[int, Fraction], n: int, observed: int) -> float:
    """P(sum of n iid draws from pmf >= observed), exact convolution in floats."""
    support = np.zeros(max(pmf) + 1)
    for k, v in pmf.items():
        support[k] = float(v)
    dist = np.array([1.0])
    for _ in range(n):
        dist = np.convolve(dist, support)
    return float(dist[observed:].sum())


def audit() -> dict:
    draws = load_draws()
    max_pmf = E.max_hits_distribution()
    mean_max = float(sum(k * v for k, v in max_pmf.items()))
    out = {}
    for name, spec in ticket_sets().items():
        issues = [i for i in range(spec["first"], spec["last"] + 1) if i in draws]
        tickets = spec["tickets"]
        hits = np.array([[len(draws[i] & set(t)) for t in tickets] for i in issues])
        n_td = hits.size
        is_partition = sorted(v for t in tickets for v in t) == list(range(1, 81))
        row = {
            "draws_scored": len(issues),
            "issue_range": [issues[0], issues[-1]] if issues else None,
            "n_tickets": len(tickets),
            "partition": is_partition,
            "mean_hits_per_ticket": round(float(hits.mean()), 4),
            "expected_mean": 2.5,
            "best_single_ticket_hits": int(hits.max()),
            "ticket_draws": int(n_td),
            "jackpots_10_of_10": int((hits == 10).sum()),
            "expected_jackpots": n_td * float(E.p_all_k_drawn(10)),
            "ticket_draws_ge8": int((hits >= 8).sum()),
            "expected_ge8": n_td
            * float(sum(v for k, v in E.single_ticket_pmf().items() if k >= 8)),
            "ticket_draws_ge7": int((hits >= 7).sum()),
            "expected_ge7": n_td
            * float(sum(v for k, v in E.single_ticket_pmf().items() if k >= 7)),
        }
        # mean hits: one-sided binomial-free z via exact per-ticket hypergeometric variance
        var1 = float(sum(v * (k - 2.5) ** 2 for k, v in E.single_ticket_pmf().items()))
        if not is_partition:
            row["z_mean_hits"] = round((hits.mean() - 2.5) / np.sqrt(var1 / n_td), 3)
        if is_partition:
            per_draw_max = hits.max(axis=1)
            row["net_max_hits_per_draw"] = [int(v) for v in per_draw_max]
            row["net_mean_max"] = round(float(per_draw_max.mean()), 4)
            row["net_expected_mean_max"] = round(mean_max, 4)
            row["net_p_upper"] = round(
                upper_p_sum(max_pmf, len(per_draw_max), int(per_draw_max.sum())), 4
            )
            p_ge7 = float(sum(v for k, v in max_pmf.items() if k >= 7))
            k7 = int((per_draw_max >= 7).sum())
            row["net_draws_max_ge7"] = k7
            row["net_expected_draws_max_ge7"] = round(len(per_draw_max) * p_ge7, 3)
            row["net_p_upper_ge7"] = round(
                binomtest(k7, len(per_draw_max), p_ge7, alternative="greater").pvalue, 4
            )
        if "nested" in spec:
            row["nested_full_hits"] = {
                str(k): int(
                    sum(
                        len(draws[i] & set(t)) == k
                        for i in issues
                        for t in spec["nested"][k]
                    )
                )
                for k in spec["nested"]
            }
            row["nested_expected_full_hits"] = {
                str(k): round(len(issues) * 8 * float(E.p_all_k_drawn(k)), 4)
                for k in spec["nested"]
            }
        out[name] = row
    total_td = sum(r["ticket_draws"] for r in out.values())
    out["_all"] = {
        "ticket_draws": total_td,
        "jackpots": sum(
            r["jackpots_10_of_10"] for r in out.values() if isinstance(r, dict)
        ),
        "expected_jackpots": total_td * float(E.p_all_k_drawn(10)),
        "note": "E144/E150/E151 share some draws, so the rows are not independent; no pooled test",
    }
    return out


def main() -> int:
    res = audit()
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    for k, v in res.items():
        print(k, {kk: vv for kk, vv in v.items() if kk != "net_max_hits_per_draw"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
