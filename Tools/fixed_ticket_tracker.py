#!/usr/bin/env python3
"""Settle the E150 fixed KL8 tickets on every real draw from issue 2026259.

The tickets never change, so every record is a pure function of the frozen
file and the draw; each run re-derives the stored records from their own
numbers and refuses a draw series with gaps, renumbered issues or rewritten
outcomes. Results are read against exact uniform-draw odds and, on the same
issues, against the E148 tickets the daily report builds from model
candidates, counted only when GitHub's server-side push log shows them public
before the draw (preregistration amendment 1). No p-value is shown before the
one-time analysis of the first 150 settled draws, which is frozen in the
ledger once computed. Two-sided p conventions: the mean-hit test doubles the
smaller exact tail; binomial counts use scipy's exact default.
"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import csv
from datetime import datetime
import fcntl
from functools import lru_cache
import json
from math import comb
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.stats import binomtest, ttest_rel

try:
    from Tools.fixed_ticket_report import (
        DAILY_FILE,
        TRACKER_FILE,
        render_daily,
        render_failure,
        render_tracker,
    )
    from Tools.fixed_tickets import (
        CONFIRMATORY_GRACE,
        CONFIRMATORY_N,
        MIN_PAIRS,
        PICK10_COST,
        PICK10_PRIZES,
        ROOT,
        ZONE,
        load_frozen,
    )
    from Tools.github_publication import (
        first_commit_with,
        first_push_containing,
        push_log,
    )
    from Tools.high_hit_daily_tracker import _addendum_hash, _atomic_write
    from Tools.high_hit_research import load_draws
except ModuleNotFoundError:  # Direct execution from Tools/.
    from fixed_ticket_report import (
        DAILY_FILE,
        TRACKER_FILE,
        render_daily,
        render_failure,
        render_tracker,
    )
    from fixed_tickets import (
        CONFIRMATORY_GRACE,
        CONFIRMATORY_N,
        MIN_PAIRS,
        PICK10_COST,
        PICK10_PRIZES,
        ROOT,
        ZONE,
        load_frozen,
    )
    from github_publication import first_commit_with, first_push_containing, push_log
    from high_hit_daily_tracker import _addendum_hash, _atomic_write
    from high_hit_research import load_draws

HISTORY_FILE = "fixed_tickets_history.json"
HIGH_HIT_HISTORY = "high_hit_40_45_history.json"
THRESHOLDS = {"ge8": 8, "ge9": 9, "ge10": 10}
HIT_PMF = np.array([comb(20, h) * comb(60, 20 - h) / comb(80, 20) for h in range(21)])
# Lower tiers pay at most 8,000; a smaller "top prize" means shifted columns (E145).
TOP_PRIZE_FLOOR = 100_000


def load_top_prizes(path):
    """Announced pick-10 top prize by issue, for draws that had a winner."""
    prizes = {}
    with Path(path).open(newline="") as handle:
        for row in csv.DictReader(handle):
            try:
                winners = int(float(row["extra_3"]))
                amount = float(row["extra_4"].replace(",", ""))
                issue = int(row["issue"])
            except (KeyError, TypeError, AttributeError, ValueError):
                continue
            if winners > 0 and TOP_PRIZE_FLOOR <= amount <= PICK10_PRIZES[10]:
                prizes[issue] = amount
    return prizes


def score_draw(frozen, draw, top_prize=None):
    """Per-ticket hits, any-of-first-k flags and pick-10 prizes for one draw."""
    actual = set(draw["numbers"])
    if len(actual) != 20 or not actual <= set(range(1, 81)):
        raise ValueError(f"invalid draw {draw['issue']}")
    tickets = []
    for ticket in frozen["tickets"]:
        matched = sorted(actual & set(ticket["numbers"]))
        tickets.append(
            {"id": ticket["id"], "hits": len(matched), "hit_numbers": matched}
        )
    if sum(ticket["hits"] for ticket in tickets) != 20:
        raise ValueError("fixed tickets no longer partition 1..80")
    pick10 = []
    for ticket in frozen["tickets"]:
        for half, numbers in sorted(ticket["pick10"].items()):
            hits = len(actual & set(numbers))
            record = {
                "ticket": ticket["id"],
                "half": half,
                "hits": hits,
                "prize": PICK10_PRIZES.get(hits, 0),
            }
            if hits == 10:
                # The top prize floats; use the announced amount when present.
                announced = top_prize is not None
                record["prize"] = top_prize if announced else PICK10_PRIZES[10]
                record["top_prize_source"] = (
                    "announced" if announced else "nominal_cap_needs_audit"
                )
            pick10.append(record)
    return {
        "issue": draw["issue"],
        "date": draw["date"],
        "numbers": sorted(actual),
        "tickets": tickets,
        "any_of_first": {
            str(k): {
                key: any(t["hits"] >= need for t in tickets[:k])
                for key, need in THRESHOLDS.items()
            }
            for k in (3, 4)
        },
        "pick10": pick10,
    }


def _check_sequence(draws):
    """Consecutive issues on increasing dates; a new year restarts at 001.

    Every year so far (2020-2025) ended with a 12-31 draw, so a year that ends
    earlier means its last rows are missing rather than a quiet year end.
    """
    for before, after in zip(draws, draws[1:]):
        year, next_year = before["issue"] // 1000, after["issue"] // 1000
        consecutive = (
            after["issue"] == before["issue"] + 1
            if next_year == year
            else next_year == year + 1
            and after["issue"] % 1000 == 1
            and before["date"].endswith("-12-31")
        )
        if not consecutive or after["date"] <= before["date"]:
            raise ValueError(
                f"draw series broken between {before['issue']} and {after['issue']}; "
                "manual audit required"
            )


def update_history(history, frozen, draws, top_prizes, now):
    """Pure and idempotent: settle every real draw from the start issue once."""
    if now.tzinfo is None:
        raise ValueError("now must carry a timezone")
    history = (
        deepcopy(history)
        if history is not None
        else {
            "schema_version": 1,
            "frozen_sha256": frozen["payload_sha256"],
            "settled": [],
        }
    )
    if (
        history.get("schema_version") != 1
        or history.get("frozen_sha256") != frozen["payload_sha256"]
    ):
        raise ValueError("history does not belong to this freeze")
    settled = {record["issue"]: record for record in history["settled"]}
    # Every stored record must still be what its own draw numbers give.
    for issue, stored in settled.items():
        fresh = score_draw(frozen, stored, top_prizes.get(issue))
        if all(stored.get(key) == value for key, value in fresh.items()):
            continue
        refreshable = (
            issue in top_prizes
            and all(stored.get(key) == fresh[key] for key in fresh if key != "pick10")
            and any(
                bet.get("top_prize_source") == "nominal_cap_needs_audit"
                for bet in stored["pick10"]
            )
        )
        if not refreshable:
            raise ValueError(f"settled record {issue} altered; manual audit required")
        # A floating top prize published after first settlement replaces the cap.
        stored["pick10"] = fresh["pick10"]
    current = sorted(
        (draw for draw in draws if draw["issue"] >= frozen["start_issue"]),
        key=lambda draw: draw["issue"],
    )
    if current and current[0]["issue"] != frozen["start_issue"]:
        raise ValueError(f"draw {frozen['start_issue']} missing; manual audit required")
    _check_sequence(current)
    by_date = {record["date"]: issue for issue, record in settled.items()}
    for draw in current:
        if draw["date"] < frozen["start_date"]:
            raise ValueError(f"draw {draw['issue']} predates the freeze")
        if by_date.get(draw["date"], draw["issue"]) != draw["issue"]:
            raise ValueError(
                f"draw of {draw['date']} renumbered; manual audit required"
            )
        previous = settled.get(draw["issue"])
        if previous is None:
            settled[draw["issue"]] = {
                **score_draw(frozen, draw, top_prizes.get(draw["issue"])),
                "settled_at": now.astimezone(ZONE).isoformat(),
            }
        elif (previous["date"], previous["numbers"]) != (
            draw["date"],
            sorted(draw["numbers"]),
        ):
            raise ValueError(
                f"settled draw {draw['issue']} changed; manual audit required"
            )
    records = sorted(settled.values(), key=lambda r: r["issue"])
    _check_sequence(records)
    history["settled"] = records
    return history


def publication_checks(checks, high_hit_history, start_issue, root, run=subprocess.run):
    """Record when each E148 ticket set first reached GitHub; final once known.

    A set not yet committed or pushed stays unchecked and is retried next run.
    """
    checks = dict(checks or {})
    pending = []
    for entry in (high_hit_history or {}).get("entries", []):
        addendum = entry.get("disjoint_tickets")
        analysis = entry.get("analysis", {})
        issue = analysis.get("target_issue")
        if (
            addendum
            and issue is not None
            and issue >= start_issue
            and str(issue) not in checks
        ):
            pending.append((issue, analysis["target_date"], addendum["record_sha256"]))
    if not pending:
        return checks
    pushes = push_log(root, run)
    for issue, day, record in pending:
        commit = first_commit_with(
            root,
            f"Forecasted/kl8/{day}/high_hit_40_45.json",
            lambda saved, record=record: (saved.get("disjoint_tickets") or {}).get(
                "record_sha256"
            )
            == record,
            run,
        )
        pushed = first_push_containing(root, commit, pushes, run) if commit else None
        if pushed is None:
            continue
        deadline = datetime.fromisoformat(f"{day}T21:30:00").replace(tzinfo=ZONE)
        checks[str(issue)] = {
            "record_sha256": record,
            "commit": commit,
            "pushed_at": pushed.astimezone(ZONE).isoformat(),
            "public_before_draw": pushed < deadline,
        }
    return checks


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


def _daily_tickets(payload):
    """The three frozen E148 tickets, or None unless 3 disjoint 20-number sets."""
    tickets = [set(t.get("numbers", [])) for t in payload.get("tickets", [])]
    valid = (
        len(tickets) == 3
        and all(len(t) == 20 and t <= set(range(1, 81)) for t in tickets)
        and len(set().union(*tickets)) == 60
    )
    return tickets if valid else None


def head_to_head(records, high_hit_history, checks=None):
    """Same-issue pairs with the E148 tickets, rescored from their hashed numbers.

    Every settled pair is listed; only pairs whose tickets GitHub shows public
    before the draw are eligible for the comparison (amendment 1).
    """
    fixed = {record["issue"]: record for record in records}
    checks = checks or {}
    pairs = []
    for entry in (high_hit_history or {}).get("entries", []):
        addendum, settlement = entry.get("disjoint_tickets"), entry.get("settlement")
        issue = entry.get("analysis", {}).get("target_issue")
        if (
            not addendum
            or entry.get("record_kind") != "local_pre_draw"
            or addendum.get("record_kind") != "local_pre_draw"
            or entry.get("target_resolution")
            or not settlement
            or issue not in fixed
        ):
            continue
        if addendum.get("record_sha256") != _addendum_hash(addendum):
            raise ValueError(f"E148 tickets for {issue} fail their hash")
        if sorted(settlement["draw"]["numbers"]) != fixed[issue]["numbers"]:
            raise ValueError(f"draw {issue} differs between the two trackers")
        actual = set(fixed[issue]["numbers"])
        daily = _daily_tickets(addendum["payload"])
        check = checks.get(str(issue))
        if daily is None:
            status, daily_hits = "invalid_tickets", []
        else:
            daily_hits = [len(actual & ticket) for ticket in daily]
            if check is None or check["record_sha256"] != addendum["record_sha256"]:
                status = "unverified"
            elif check["public_before_draw"]:
                status = "public_before_draw"
            else:
                status = "public_after_draw"
        mine = [t["hits"] for t in fixed[issue]["tickets"][:3]]
        pairs.append(
            {
                "issue": issue,
                "status": status,
                "eligible": status == "public_before_draw",
                "fixed_any40": max(mine) >= 8,
                "daily_any40": bool(daily_hits) and max(daily_hits) >= 8,
                "fixed_any45": max(mine) >= 9,
                "daily_any45": bool(daily_hits) and max(daily_hits) >= 9,
                "fixed_hits": sum(mine),
                "daily_hits": sum(daily_hits) if daily_hits else None,
            }
        )
    return sorted(pairs, key=lambda pair: pair["issue"])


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
    eligible = [p for p in pairs if p["eligible"] and p["issue"] in set(issues)]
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
        "pair_issues": [p["issue"] for p in eligible],
        "n_pairs": len(eligible),
        "primary": primary,
        "secondary": _holm_family(secondary),
    }


def settle_confirmatory(history, frozen, pairs, high_hit_history, now):
    """Compute the analysis once, when its pairs are settled and checked."""
    if history.get("confirmatory"):
        return history["confirmatory"]
    records = history["settled"]
    if len(records) < CONFIRMATORY_N:
        return None
    window = {record["issue"] for record in records[:CONFIRMATORY_N]}
    unsettled = [
        entry
        for entry in (high_hit_history or {}).get("entries", [])
        if entry.get("analysis", {}).get("target_issue") in window
        and entry.get("disjoint_tickets")
        and not entry.get("settlement")
        and not entry.get("target_resolution")
    ]
    unverified = [
        p for p in pairs if p["issue"] in window and p["status"] == "unverified"
    ]
    if (unsettled or unverified) and len(records) < CONFIRMATORY_N + CONFIRMATORY_GRACE:
        return None
    result = {
        **confirmatory(records, frozen, pairs),
        "computed_at": now.astimezone(ZONE).isoformat(),
    }
    history["confirmatory"] = result
    return result


def target_issue(draws, report_date):
    """(issue drawn on report_date, whether it is inferred rather than recorded)."""
    known = [draw["issue"] for draw in draws if draw["date"] == report_date]
    if known:
        return known[0], False
    earlier = [draw for draw in draws if draw["date"] < report_date]
    if not earlier:
        return None, True
    last, year = earlier[-1]["issue"], int(report_date[:4])
    return (last + 1 if last // 1000 == year else year * 1000 + 1), True


def _write_json(path, value):
    _atomic_write(
        path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def write_reports(folder, frozen, history, pairs, tests, report_date, target, notice):
    records = history["settled"]
    by_issue = {pair["issue"]: pair for pair in pairs}
    eligible = [pair for pair in pairs if pair["eligible"]]
    excluded = Counter(pair["status"] for pair in pairs if not pair["eligible"])
    summary = summarize(records, frozen)
    _atomic_write(
        folder / TRACKER_FILE,
        render_tracker(
            frozen,
            records,
            summary,
            compare(eligible),
            excluded,
            tests,
            by_issue,
            notice,
        ),
    )
    # Each dated page shows its own draw; refresh them all so none stays pending.
    by_date = {record["date"]: record for record in records}
    for day in sorted({*by_date, report_date}):
        record = by_date.get(day)
        earlier = [r for r in records if r["date"] < day]
        issue, inferred = (
            (record["issue"], False)
            if record
            else target
            if day == report_date
            else (None, True)
        )
        _atomic_write(
            folder / day / DAILY_FILE,
            render_daily(
                frozen,
                day,
                issue,
                inferred,
                record,
                earlier[-1] if earlier else None,
                by_issue,
                notice if day == report_date else None,
            ),
        )


def _load_json(path):
    return json.loads(path.read_text()) if path.exists() else None


def run(report_date, data, forecast_dir, root=ROOT, runner=subprocess.run, now=None):
    folder = Path(forecast_dir)
    folder.mkdir(parents=True, exist_ok=True)
    now = now or datetime.now(ZONE)
    # Same directory lock as the high-hit tracker, whose ledger is read here.
    descriptor = os.open(folder, os.O_RDONLY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        try:
            frozen = load_frozen()
            draws = load_draws(data)
            history = update_history(
                _load_json(folder / HISTORY_FILE),
                frozen,
                draws,
                load_top_prizes(data),
                now,
            )
        except Exception as exc:
            message = f"固定票结算失败：{exc}"
            _atomic_write(
                folder / report_date / DAILY_FILE, render_failure(report_date, exc)
            )
            tracker = folder / TRACKER_FILE
            if tracker.exists():
                body = tracker.read_text().split("\n", 2)
                if len(body) == 3 and not body[2].startswith("> ⚠️"):
                    _atomic_write(tracker, f"{body[0]}\n\n> ⚠️ {message}\n\n{body[2]}")
            raise
        # The fixed tickets' own settlement is stored before anything else can fail.
        _write_json(folder / HISTORY_FILE, history)
        notice, pairs = None, []
        try:
            high_hit = _load_json(folder / HIGH_HIT_HISTORY)
            try:
                history["publication_checks"] = publication_checks(
                    history.get("publication_checks"),
                    high_hit,
                    frozen["start_issue"],
                    root,
                    runner,
                )
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                # Unverified pairs are not counted until a later run can check.
                print(
                    f"GitHub 推送记录暂不可用，沿用已核实结果: {exc}", file=sys.stderr
                )
            pairs = head_to_head(
                history["settled"], high_hit, history.get("publication_checks")
            )
            tests = settle_confirmatory(history, frozen, pairs, high_hit, now)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            notice = f"E148 同期对比暂停：{exc}。固定票自身的结算不受影响，需人工核对 E148 账本。"
            pairs, tests = [], history.get("confirmatory")
        _write_json(folder / HISTORY_FILE, history)
        write_reports(
            folder,
            frozen,
            history,
            pairs,
            tests,
            report_date,
            target_issue(draws, report_date),
            notice,
        )
        if notice:
            raise RuntimeError(notice)
    finally:
        os.close(descriptor)
    return folder / report_date / DAILY_FILE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default=datetime.now(ZONE).date().isoformat())
    parser.add_argument("--data", type=Path, default=ROOT / "Data/kl8_data.csv")
    parser.add_argument("--forecast-dir", type=Path, default=ROOT / "Forecasted/kl8")
    args = parser.parse_args()
    print(run(args.date, args.data, args.forecast_dir))


if __name__ == "__main__":
    main()
