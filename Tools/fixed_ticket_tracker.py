#!/usr/bin/env python3
"""Settle the E150 fixed KL8 tickets on every real draw from issue 2026259.

The tickets never change, so every record is a pure function of the frozen
file and the draw; each run re-derives the stored records from their own
numbers and refuses a draw series with gaps, renumbered issues or rewritten
outcomes. Statistics live in fixed_ticket_stats, the same-issue comparison
with the E148 daily tickets in fixed_ticket_pairs and the pages in
fixed_ticket_report. No p-value is shown before the one-time analysis of the
first 150 settled draws, which is frozen in the ledger once computed.
"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import csv
from datetime import datetime, timedelta
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess

try:
    from Tools.fixed_ticket_pairs import (
        head_to_head,
        publication_checks,
        settle_confirmatory,
    )
    from Tools.fixed_ticket_report import (
        DAILY_FILE,
        TRACKER_FILE,
        render_daily,
        render_failure,
        render_tracker,
    )
    from Tools.fixed_ticket_stats import THRESHOLDS, compare, summarize
    from Tools.fixed_tickets import (
        CONFIRMATORY_N,
        PICK10_PRIZES,
        ROOT,
        START_DATE,
        ZONE,
        load_frozen,
    )
    from Tools.high_hit_daily_tracker import _atomic_write
    from Tools.high_hit_research import load_draws
except ModuleNotFoundError:  # Direct execution from Tools/.
    from fixed_ticket_pairs import head_to_head, publication_checks, settle_confirmatory
    from fixed_ticket_report import (
        DAILY_FILE,
        TRACKER_FILE,
        render_daily,
        render_failure,
        render_tracker,
    )
    from fixed_ticket_stats import THRESHOLDS, compare, summarize
    from fixed_tickets import (
        CONFIRMATORY_N,
        PICK10_PRIZES,
        ROOT,
        START_DATE,
        ZONE,
        load_frozen,
    )
    from high_hit_daily_tracker import _atomic_write
    from high_hit_research import load_draws

HISTORY_FILE = "fixed_tickets_history.json"
HIGH_HIT_HISTORY = "high_hit_40_45_history.json"
DATE_DIR = re.compile(r"\d{4}-\d{2}-\d{2}")
FAILURE_BANNER = "> ⚠️ 固定票结算失败"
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


def _top_prize_refresh(stored, fresh):
    """Only a nominal-cap placeholder may turn into the announced top prize."""
    if len(stored) != len(fresh):
        return False
    for old, new in zip(stored, fresh):
        if old == new:
            continue
        same_bet = all(old.get(key) == new[key] for key in ("ticket", "half", "hits"))
        if not (
            same_bet
            and old.get("top_prize_source") == "nominal_cap_needs_audit"
            and new.get("top_prize_source") == "announced"
        ):
            return False
    return True


def _verified_ledger(records, frozen, top_prizes):
    """Stored records keyed by issue, each re-derived from its own numbers."""
    settled = {}
    for stored in records:
        issue = stored["issue"]
        if issue in settled:
            raise ValueError(f"ledger holds draw {issue} twice; manual audit required")
        if issue < frozen["start_issue"] or stored["date"] < frozen["start_date"]:
            raise ValueError(
                f"ledger record {issue} predates the freeze; manual audit required"
            )
        fresh = score_draw(frozen, stored, top_prizes.get(issue))
        pick10 = stored.get("pick10") or []
        if any(stored.get(key) != fresh[key] for key in fresh if key != "pick10") or (
            pick10 != fresh["pick10"]
            and not _top_prize_refresh(pick10, fresh["pick10"])
        ):
            raise ValueError(f"settled record {issue} altered; manual audit required")
        # A floating top prize published after first settlement replaces the cap.
        stored["pick10"] = fresh["pick10"]
        settled[issue] = stored
    return settled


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
    settled = _verified_ledger(history["settled"], frozen, top_prizes)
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
    if records and records[0]["issue"] != frozen["start_issue"]:
        raise ValueError(
            f"ledger does not start at {frozen['start_issue']}; manual audit required"
        )
    _check_sequence(records)
    history["settled"] = records
    return history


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


def _load_json(path):
    return json.loads(path.read_text()) if path.exists() else None


def write_reports(folder, frozen, history, pairs, tests, report_date, draws, notice):
    folder = Path(folder)
    records = history["settled"]
    window = {record["issue"] for record in records[:CONFIRMATORY_N]}
    by_issue = {
        pair["issue"]: {**pair, "in_window": pair["issue"] in window} for pair in pairs
    }
    eligible = [pair for pair in pairs if pair["eligible"]]
    excluded = Counter(pair["status"] for pair in pairs if not pair["eligible"])
    _atomic_write(
        folder / TRACKER_FILE,
        render_tracker(
            frozen,
            records,
            summarize(records, frozen),
            compare(eligible),
            excluded,
            tests,
            by_issue,
            notice,
        ),
    )
    # Refresh every dated page so none keeps a stale pending or failure notice.
    by_date = {record["date"]: record for record in records}
    pages = {
        path.parent.name
        for path in folder.glob(f"*/{DAILY_FILE}")
        if DATE_DIR.fullmatch(path.parent.name) and path.parent.name >= START_DATE
    }
    for day in sorted({*by_date, *pages, report_date}):
        record = by_date.get(day)
        earlier = [r for r in records if r["date"] < day]
        later = [r for r in records if r["date"] > day]
        issue, inferred = (
            (record["issue"], False) if record else target_issue(draws, day)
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
                later[0] if later and not record else None,
                by_issue,
                notice if day == report_date else None,
            ),
        )


def _flag_failure(folder, report_date, error):
    """Failure page for the day and one current banner atop the tracker."""
    _atomic_write(folder / report_date / DAILY_FILE, render_failure(report_date, error))
    tracker = folder / TRACKER_FILE
    if not tracker.exists():
        return
    title, _, rest = tracker.read_text().partition("\n\n")
    if rest.startswith(FAILURE_BANNER):  # replace an older failure, keep other notes
        rest = rest.partition("\n\n")[2]
    _atomic_write(tracker, f"{title}\n\n{FAILURE_BANNER}：{error}\n\n{rest}")


def _comparison(history, frozen, folder, root, rel_dir, runner, now):
    """E148 pairs and the one-time analysis; any problem becomes a notice.

    The analysis never freezes in a run whose inputs are missing or unreadable:
    a missing ledger or push log would otherwise read as "no eligible pairs".
    """
    try:
        high_hit = _load_json(folder / HIGH_HIT_HISTORY)
    except Exception as exc:
        notice = f"E148 账本无法读取：{exc}。固定票自身的结算不受影响。"
        return [], history.get("confirmatory"), [notice]
    notices, inputs_ok = [], True
    if high_hit is None or (isinstance(high_hit, dict) and not high_hit.get("entries")):
        inputs_ok = False
        notices.append(
            f"E148 账本缺失或为空，无法同期对比；第 {CONFIRMATORY_N} 期分析在恢复前不会冻结。"
        )
    try:
        history["publication_checks"] = publication_checks(
            history.get("publication_checks"),
            high_hit,
            frozen["start_issue"],
            root,
            rel_dir,
            runner,
        )
    except Exception as exc:
        inputs_ok = False
        notices.append(
            f"GitHub 推送记录不可用：{exc}。尚未核实的同期对暂不计入，"
            f"第 {CONFIRMATORY_N} 期分析在恢复前不会冻结。"
        )
    try:
        pairs = head_to_head(
            history["settled"], high_hit, history.get("publication_checks")
        )
        tests = settle_confirmatory(history, frozen, pairs, now, inputs_ok)
    except Exception as exc:
        notices.append(
            f"E148 同期对比暂停：{exc}。固定票自身的结算不受影响，需人工核对 E148 账本。"
        )
        return [], history.get("confirmatory"), notices
    return pairs, tests, notices


def _check_date(report_date, now):
    """Only a canonical YYYY-MM-DD from the start to tomorrow may name a page."""
    try:
        parsed = datetime.strptime(report_date, "%Y-%m-%d").strftime("%Y-%m-%d")
    except (TypeError, ValueError):
        parsed = None
    if parsed != report_date:
        raise ValueError(f"report date must be YYYY-MM-DD, got {report_date!r}")
    if report_date < START_DATE:
        raise ValueError(f"fixed tickets start on {START_DATE}")
    latest = (now.astimezone(ZONE) + timedelta(days=1)).date().isoformat()
    if report_date > latest:
        raise ValueError(f"report date {report_date} is after {latest}")


def run(report_date, data, forecast_dir, root=ROOT, runner=subprocess.run, now=None):
    now = now or datetime.now(ZONE)
    _check_date(report_date, now)  # before anything is written
    folder = Path(forecast_dir)
    folder.mkdir(parents=True, exist_ok=True)
    try:
        rel_dir = folder.resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        rel_dir = None  # outside the repository: pushes cannot be checked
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
            _flag_failure(folder, report_date, exc)
            raise
        # The fixed tickets' own settlement is stored before anything else can fail.
        _write_json(folder / HISTORY_FILE, history)
        pairs, tests, notices = _comparison(
            history, frozen, folder, root, rel_dir, runner, now
        )
        _write_json(folder / HISTORY_FILE, history)
        notice = " ".join(notices) or None
        write_reports(folder, frozen, history, pairs, tests, report_date, draws, notice)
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
