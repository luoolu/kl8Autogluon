#!/usr/bin/env python3
"""Pair the E150 fixed tickets with the E148 daily tickets on the same issue.

A pair counts only when the three daily tickets are valid and the file that
first carried them reached GitHub before 21:30 on the draw day, by GitHub's
server-side push log (preregistration amendment 1). The repository is
private, so the push log is a third-party timestamp, not publication. Daily
hits are rescored from the hashed ticket numbers, never read from the other
tracker's settlement fields.
"""

from __future__ import annotations

from datetime import datetime
import re
import subprocess

try:
    from Tools.fixed_ticket_stats import confirmatory
    from Tools.fixed_tickets import CONFIRMATORY_GRACE, CONFIRMATORY_N, ZONE
    from Tools.github_publication import (
        first_commit_with,
        first_push_containing,
        on_remote_main,
        push_log,
    )
    from Tools.high_hit_daily_tracker import _addendum_hash
except ModuleNotFoundError:  # Direct execution from Tools/.
    from fixed_ticket_stats import confirmatory
    from fixed_tickets import CONFIRMATORY_GRACE, CONFIRMATORY_N, ZONE
    from github_publication import (
        first_commit_with,
        first_push_containing,
        on_remote_main,
        push_log,
    )
    from high_hit_daily_tracker import _addendum_hash

DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
DAILY_JSON = "high_hit_40_45.json"
WAITING = ("unsettled", "unverified")


def _carries(record):
    """Does a committed daily file hold the tickets that hash to this record?"""

    def matches(saved):
        addendum = saved.get("disjoint_tickets") or {}
        return (
            addendum.get("record_sha256") == record
            and _addendum_hash(addendum) == record
        )

    return matches


def publication_checks(
    checks, high_hit_history, start_issue, root, rel_dir, run=subprocess.run
):
    """When each E148 ticket set first reached GitHub, keyed by its record hash.

    Final once known; a set not yet committed or pushed is retried next run.
    Malformed ledger rows are skipped here (head_to_head reports them). Raises
    when the push log cannot be read or misses a commit already on origin/main,
    so a failed or incomplete log never reads as a late or missing push.
    """
    checks = {
        check["record_sha256"]: check
        for check in (checks or {}).values()
        if isinstance(check, dict) and "pushed_before_draw" in check
    }
    entries = (
        high_hit_history.get("entries") if isinstance(high_hit_history, dict) else []
    )
    pending = []
    for entry in entries if isinstance(entries, list) else []:
        analysis = entry.get("analysis") if isinstance(entry, dict) else None
        addendum = entry.get("disjoint_tickets") if isinstance(entry, dict) else None
        if not isinstance(analysis, dict) or not isinstance(addendum, dict):
            continue
        issue, day = analysis.get("target_issue"), analysis.get("target_date")
        record = addendum.get("record_sha256")
        if (
            type(issue) is int
            and issue >= start_issue
            and isinstance(day, str)
            and DAY.fullmatch(day)
            and isinstance(record, str)
            and record not in checks
        ):
            pending.append((day, record))
    if not pending:
        return checks
    if rel_dir is None:
        raise RuntimeError("forecast directory is outside the repository")
    pushes = push_log(root, run)
    for day, record in pending:
        path = f"{rel_dir}/{day}/{DAILY_JSON}"
        commit = first_commit_with(root, path, _carries(record), run)
        pushed = first_push_containing(root, commit, pushes, run) if commit else None
        if pushed is None:
            if commit and on_remote_main(root, commit, run):
                # Pushed, yet absent from the log: the log itself is incomplete.
                raise RuntimeError(
                    f"GitHub push log lacks {commit[:7]}, already on origin/main"
                )
            continue
        deadline = datetime.fromisoformat(f"{day}T21:30:00").replace(tzinfo=ZONE)
        checks[record] = {
            "record_sha256": record,
            "target_date": day,
            "commit": commit,
            "pushed_at": pushed.astimezone(ZONE).isoformat(),
            "pushed_before_draw": pushed < deadline,
        }
    return checks


def _daily_tickets(payload):
    """The three frozen E148 tickets, or None unless 3 disjoint 20-number sets."""
    tickets = payload.get("tickets") if isinstance(payload, dict) else None
    if not isinstance(tickets, list) or len(tickets) != 3:
        return None
    sets = []
    for ticket in tickets:
        numbers = ticket.get("numbers") if isinstance(ticket, dict) else None
        if (
            not isinstance(numbers, list)
            or len(numbers) != 20
            or not all(type(n) is int and 1 <= n <= 80 for n in numbers)
        ):
            return None
        sets.append(set(numbers))
    return sets if len(set().union(*sets)) == 60 else None


def _candidates(high_hit_history, issues):
    """Unresolved E148 entries per settled issue; a malformed ledger raises."""
    if high_hit_history is None:
        return {}
    entries = (
        high_hit_history.get("entries") if isinstance(high_hit_history, dict) else None
    )
    if not isinstance(entries, list):
        raise ValueError("malformed E148 ledger")
    found = {}
    for entry in entries:
        analysis = entry.get("analysis") if isinstance(entry, dict) else None
        if not isinstance(analysis, dict):
            raise ValueError("malformed E148 ledger entry")
        issue = analysis.get("target_issue")
        if issue in issues and not entry.get("target_resolution"):
            found.setdefault(issue, []).append(entry)
    return found


def _status(entry, addendum, daily, check):
    if (
        entry.get("record_kind") != "local_pre_draw"
        or addendum.get("record_kind") != "local_pre_draw"
    ):
        return "not_predraw_record"
    if daily is None:
        return "invalid_tickets"
    if check is None:
        return "unverified"
    return "pushed_before_draw" if check["pushed_before_draw"] else "pushed_after_draw"


def head_to_head(records, high_hit_history, checks=None):
    """One row per settled fixed-ticket draw; only verified pairs are eligible.

    Rows that cannot count are kept with their reason (amendment 1 lists them
    separately); a tampered or inconsistent E148 ledger raises.
    """
    fixed = {record["issue"]: record for record in records}
    found = _candidates(high_hit_history, fixed)
    checks = checks or {}
    pairs = []
    for issue, record in sorted(fixed.items()):
        mine = [t["hits"] for t in record["tickets"][:3]]
        pair = {
            "issue": issue,
            "fixed_any40": max(mine) >= 8,
            "fixed_any45": max(mine) >= 9,
            "fixed_hits": sum(mine),
            "daily_any40": False,
            "daily_any45": False,
            "daily_hits": None,
        }
        settled = [entry for entry in found.get(issue, []) if entry.get("settlement")]
        if len(settled) > 1:
            raise ValueError(f"E148 ledger settles {issue} twice")
        entry = settled[0] if settled else None
        addendum = entry.get("disjoint_tickets") if entry else None
        if not isinstance(addendum, dict):
            waiting = any(
                isinstance(e.get("disjoint_tickets"), dict)
                for e in found.get(issue, [])
            )
            status = "unsettled" if waiting and entry is None else "missing"
            pairs.append({**pair, "status": status, "eligible": False})
            continue
        if addendum.get("record_sha256") != _addendum_hash(addendum):
            raise ValueError(f"E148 tickets for {issue} fail their hash")
        if sorted(entry["settlement"]["draw"]["numbers"]) != record["numbers"]:
            raise ValueError(f"draw {issue} differs between the two trackers")
        daily = _daily_tickets(addendum["payload"])
        if daily is not None:
            actual = set(record["numbers"])
            hits = [len(actual & ticket) for ticket in daily]
            pair.update(
                daily_any40=max(hits) >= 8,
                daily_any45=max(hits) >= 9,
                daily_hits=sum(hits),
            )
        status = _status(entry, addendum, daily, checks.get(addendum["record_sha256"]))
        pairs.append(
            {**pair, "status": status, "eligible": status == "pushed_before_draw"}
        )
    return pairs


def settle_confirmatory(history, frozen, pairs, now, checks_ok):
    """Compute the one-time analysis once its inputs are final, then freeze it.

    Waits while a pair among the first 150 draws is unsettled or unverified,
    for at most CONFIRMATORY_GRACE further draws, and never freezes in a run
    whose GitHub push log could not be read.
    """
    records = history["settled"]
    window = [record["issue"] for record in records[:CONFIRMATORY_N]]
    stored = history.get("confirmatory")
    if stored:
        if stored.get("issues") != window:
            raise ValueError("frozen analysis window changed; manual audit required")
        return stored
    if len(records) < CONFIRMATORY_N or not checks_ok:
        return None
    members = set(window)
    waiting = any(p["issue"] in members and p["status"] in WAITING for p in pairs)
    if waiting and len(records) < CONFIRMATORY_N + CONFIRMATORY_GRACE:
        return None
    result = {
        **confirmatory(records, frozen, pairs),
        "computed_at": now.astimezone(ZONE).isoformat(),
    }
    history["confirmatory"] = result
    return result
