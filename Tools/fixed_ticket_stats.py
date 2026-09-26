#!/usr/bin/env python3
"""Exact statistics for the E150 fixed tickets (pure functions, no I/O).

Two-sided p conventions: the mean-hit test doubles the smaller exact tail of
the n-draw sum; binomial counts use scipy's exact default. Every family uses
Holm, which stays valid under the negative dependence of four tickets whose
hits always total 20.
"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache
from math import comb

import numpy as np
from scipy.stats import binomtest, ttest_rel

try:
    from Tools.fixed_tickets import (
        CONFIRMATORY_N,
        MIN_PAIRS,
        PICK10_COST,
        PICK10_PRIZES,
    )
except ModuleNotFoundError:  # Direct execution from Tools/.
    from fixed_tickets import CONFIRMATORY_N, MIN_PAIRS, PICK10_COST, PICK10_PRIZES

THRESHOLDS = {"ge8": 8, "ge9": 9, "ge10": 10}
HIT_PMF = np.array([comb(20, h) * comb(60, 20 - h) / comb(80, 20) for h in range(21)])


@lru_cache(maxsize=None)
def _sum_pmf(n):
    pmf = np.ones(1)
    for _ in range(n):
        pmf = np.convolve(pmf, HIT_PMF)
    return pmf


def mean_hits_pvalue(hits):
    """Exact two-sided p (doubled smaller tail) for one ticket's total hits."""
    pmf, total = _sum_pmf(len(hits)), sum(hits)
    lower, upper = pmf[: total + 1].sum(), pmf[total:].sum()
    return float(min(1.0, 2 * min(lower, upper)))


def holm(pvalues):
    """Holm step-down adjustment; valid under any dependence between tests."""
    order = sorted(range(len(pvalues)), key=pvalues.__getitem__)
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def _count(flags, n, p):
    count = sum(flags)
    return {
        "count": count,
        "expected": n * p,
        "p": binomtest(count, n, p).pvalue if n else None,
    }


def summarize(records, frozen):
    n, odds = len(records), frozen["exact_odds"]
    tickets = []
    for i, ticket in enumerate(frozen["tickets"]):
        hits = [record["tickets"][i]["hits"] for record in records]
        row = {
            "id": ticket["id"],
            "mean_hits": sum(hits) / n if n else None,
            "p_mean": mean_hits_pvalue(hits) if n else None,
        }
        for key, need in THRESHOLDS.items():
            row[key] = _count([h >= need for h in hits], n, odds["ticket"]["p_" + key])
        tickets.append(row)
    any_of_first = {
        k: {
            key: _count(
                [record["any_of_first"][k][key] for record in records],
                n,
                odds["any_of_first"][k]["p_" + key],
            )
            for key in ("ge8", "ge9")
        }
        for k in ("3", "4")
    }
    bets = [bet for record in records for bet in record["pick10"]]
    tiers = Counter(bet["hits"] for bet in bets)
    cost, prize = len(bets) * PICK10_COST, sum(bet["prize"] for bet in bets)
    nominal = odds["pick10"]["expected_return_per_yuan"]
    return {
        "n": n,
        "tickets": tickets,
        "any_of_first": any_of_first,
        "pick10": {
            "bets": len(bets),
            "cost": cost,
            "prize": prize,
            "return_rate": prize / cost if cost else None,
            "nominal_return_rate": nominal,
            "nominal_without_top": nominal
            - odds["pick10"]["p10"] * PICK10_PRIZES[10] / PICK10_COST,
            "tiers": {
                str(h): {
                    "count": tiers.get(h, 0),
                    "expected": len(bets) * odds["pick10"]["p_hits"][str(h)],
                }
                for h in sorted(PICK10_PRIZES, reverse=True)
            },
            "needs_audit": sum(
                bet.get("top_prize_source") == "nominal_cap_needs_audit" for bet in bets
            ),
        },
    }


def compare(pairs):
    """Exact McNemar for the any-ticket flags, paired t for total hits."""
    n = len(pairs)
    result = {"n": n}
    if not n:
        return result
    for key in ("any40", "any45"):
        only_fixed = sum(p["fixed_" + key] and not p["daily_" + key] for p in pairs)
        only_daily = sum(p["daily_" + key] and not p["fixed_" + key] for p in pairs)
        discordant = only_fixed + only_daily
        result[key] = {
            "fixed": sum(p["fixed_" + key] for p in pairs),
            "daily": sum(p["daily_" + key] for p in pairs),
            "fixed_only": only_fixed,
            "daily_only": only_daily,
            "p": binomtest(only_fixed, discordant, 0.5).pvalue if discordant else 1.0,
        }
    fixed = [p["fixed_hits"] for p in pairs]
    daily = [p["daily_hits"] for p in pairs]
    difference = np.subtract(fixed, daily)
    varied = n > 1 and difference.std(ddof=1) > 0
    result["hits"] = {
        "fixed_mean": float(np.mean(fixed)),
        "daily_mean": float(np.mean(daily)),
        "p": float(ttest_rel(fixed, daily).pvalue) if varied else None,
    }
    return result


def _holm_family(tests):
    # An untestable item cannot reject; it stays in the family at p = 1.
    raw = [1.0 if p is None else float(p) for _, p in tests]
    return [
        {"name": name, "p": p, "p_holm": adjusted, "untestable": original is None}
        for (name, original), p, adjusted in zip(tests, raw, holm(raw))
    ]


def confirmatory(records, frozen, pairs):
    """Amendment 1: primary 3 comparison tests and secondary 10, each Holm."""
    if len(records) < CONFIRMATORY_N:
        return None
    first = records[:CONFIRMATORY_N]
    issues = [record["issue"] for record in first]
    window = set(issues)
    eligible = [pair for pair in pairs if pair["eligible"] and pair["issue"] in window]
    primary = None
    if len(eligible) >= MIN_PAIRS:
        comparison = compare(eligible)
        primary = _holm_family(
            [
                ("至少一张40%+（McNemar）", comparison["any40"]["p"]),
                ("至少一张45%+（McNemar）", comparison["any45"]["p"]),
                ("三张总命中（配对 t）", comparison["hits"]["p"]),
            ]
        )
    summary = summarize(first, frozen)
    secondary = [(f"票{t['id']} 平均命中", t["p_mean"]) for t in summary["tickets"]]
    secondary += [(f"票{t['id']} ≥8 中次数", t["ge8"]["p"]) for t in summary["tickets"]]
    secondary += [
        (f"票1–{k} 至少一张 ≥8", summary["any_of_first"][k]["ge8"]["p"])
        for k in ("3", "4")
    ]
    return {
        "n": CONFIRMATORY_N,
        "issues": issues,
        "pair_issues": [pair["issue"] for pair in eligible],
        "n_pairs": len(eligible),
        "primary": primary,
        "secondary": _holm_family(secondary),
    }
