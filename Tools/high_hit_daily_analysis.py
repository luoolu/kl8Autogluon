#!/usr/bin/env python3
"""Issue-ordered daily analysis using the fixed E146 selection protocol.

Markdown hit reports are censored summaries. They establish provenance; complete
ALL_METHODS snapshots and draw outcomes provide the statistical denominators.
Archive replay remains descriptive because aggregate metadata cannot certify
when each individual pool was produced.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from scipy.stats import binomtest, hypergeom

try:
    from Tools.high_hit_research import (
        MIN_OBS,
        PRIOR_STRENGTH,
        WINDOW,
        load_draws,
        load_snapshot,
        null_tail,
        select_pool,
        validate_target,
        walk_forward,
    )
except ModuleNotFoundError:  # Direct execution from Tools/.
    from high_hit_research import (
        MIN_OBS,
        PRIOR_STRENGTH,
        WINDOW,
        load_draws,
        load_snapshot,
        null_tail,
        select_pool,
        validate_target,
        walk_forward,
    )

PRIMARY_RULES = ("shrink40_14", "freq45_14")
DIAGNOSTIC_RULES = ("density14", "yesterday_best")
ARCHIVE_LIMIT = "metadata-checked archive replay; per-pool pre-draw generation and absence of backfill unverified"


def _hit_statistics(rows):
    hits = [row["hits"] for row in rows]
    count = len(hits)
    result = {
        "n_observations": count,
        "mean_hits": sum(hits) / count if count else None,
    }
    for threshold in (8, 9):
        successes = sum(hit >= threshold for hit in hits)
        ci = (
            binomtest(successes, count).proportion_ci(method="exact") if count else None
        )
        result.update(
            {
                f"n_ge{threshold}": successes,
                f"p_ge{threshold}": successes / count if count else None,
                f"p_ge{threshold}_ci95": [float(ci.low), float(ci.high)]
                if ci
                else None,
            }
        )
    return result


def method_statistics(rows, prior_issues):
    """Observed-only denominators in windows of actual draw issues, not days."""
    issues = sorted(set(prior_issues))
    windows = {
        "recent7": issues[-7:],
        "recent14": issues[-14:],
        "recent30": issues[-30:],
        "previous7": issues[-14:-7],
    }
    result = {}
    for name, window in windows.items():
        allowed = set(window)
        result[name] = _hit_statistics([row for row in rows if row["issue"] in allowed])
        result[name]["n_window_issues"] = len(window)
    trend = {"scope": "descriptive recent7 minus previous7; not a forecast probability"}
    for key in ("mean_hits", "p_ge8", "p_ge9"):
        recent, previous = result["recent7"][key], result["previous7"][key]
        trend[key + "_delta"] = (
            recent - previous if recent is not None and previous is not None else None
        )
    result["trend"] = trend
    return result


def intersection_summary(candidates, missing_rules=()):
    """Strict intersection of distinct current pools; duplicate rules add no vote."""
    candidates = [candidate for candidate in candidates if candidate is not None]
    unique = {tuple(sorted(candidate["numbers"])) for candidate in candidates}
    valid = bool(unique) and not missing_rules
    numbers = sorted(set.intersection(*(set(pool) for pool in unique))) if valid else []
    size = len(numbers)
    return {
        "valid": valid,
        "numbers": numbers,
        "size": size,
        "method_count": len(candidates),
        "distinct_pool_count": len(unique),
        "degenerate_same_pool": len(candidates) > 1 and len(unique) == 1,
        "methods": [candidate["method"] for candidate in candidates],
        "missing_rules": list(missing_rules),
        "null_p40": float(hypergeom.sf(math.ceil(0.4 * size) - 1, 80, 20, size))
        if size
        else None,
        "null_p45": float(hypergeom.sf(math.ceil(0.45 * size) - 1, 80, 20, size))
        if size
        else None,
        "null_mean_hits": size / 4 if size else None,
        "scope": "strict intersection; fixed-pool size-matched null, not independent confirmation",
    }


def _candidate(rule, chosen, pools, history, prior_issues):
    if chosen is None:
        return None
    pool = next(pool for pool in pools if pool["method"] == chosen["method"])
    return {
        "rule": rule,
        **chosen,
        "aliases": pool["aliases"],
        "statistics": method_statistics(history[chosen["method"]], prior_issues),
    }


def _shortlist(rule, pools, history, prior_issues, target_issue):
    remaining, result = list(pools), []
    while remaining and len(result) < 3:
        chosen = select_pool(rule, remaining, history, prior_issues, target_issue)
        if chosen is None:
            break
        result.append(_candidate(rule, chosen, pools, history, prior_issues))
        selected = tuple(chosen["numbers"])
        remaining = [pool for pool in remaining if tuple(pool["numbers"]) != selected]
    return result


def _replay_summary(rows):
    statistics = _hit_statistics(rows)
    return {
        "n_draws": statistics["n_observations"],
        "mean_hits": statistics["mean_hits"],
        "n40": statistics["n_ge8"],
        "n45": statistics["n_ge9"],
        "p40": statistics["p_ge8"],
        "p45": statistics["p_ge9"],
        "p40_ci95": statistics["p_ge8_ci95"],
        "p45_ci95": statistics["p_ge9_ci95"],
    }


def _replay_window(rows, issues):
    allowed = set(issues)
    relevant = [row for row in rows if row["issue"] in allowed]
    by_rule = defaultdict(list)
    for row in relevant:
        by_rule[row["rule"]].append(row)
    result = {}
    for rule in (*PRIMARY_RULES, *DIAGNOSTIC_RULES):
        selected = by_rule[rule]
        matched_issues = {row["issue"] for row in selected}
        result[rule] = _replay_summary(selected)
        result[rule]["controls"] = {
            control: _replay_summary(
                [row for row in by_rule[control] if row["issue"] in matched_issues]
            )
            for control in ("fixed20", "random20")
        }
    return result


def _reconstructed_hits(snapshot, draw):
    pools = snapshot["pools"]
    actual = set(draw["numbers"])
    high = {
        threshold: [
            pool for pool in pools if len(set(pool["numbers"]) & actual) >= threshold
        ]
        for threshold in (8, 9)
    }
    return {
        "scope": "strict valid 20-number pools from complete ALL_METHODS snapshot",
        "n_valid_methods": snapshot["audit"]["valid_rows"],
        "n_distinct_pools": len(pools),
        "n40": len(high[8]),
        "n45": len(high[9]),
        "n_methods40": sum(len(pool["aliases"]) for pool in high[8]),
        "n_methods45": sum(len(pool["aliases"]) for pool in high[9]),
        "methods40": [pool["method"] for pool in high[8]],
        "methods45": [pool["method"] for pool in high[9]],
    }


def _yesterday_reports(forecast_dir, target_date, draws, snapshots):
    by_date = {draw["date"]: draw for draw in draws}
    reports, excluded = [], []
    for path in sorted(Path(forecast_dir).glob("*/YESTERDAY_HITS.md")):
        folder_date = path.parent.name
        if folder_date > target_date:
            continue
        try:
            contents = path.read_bytes()
            heading = next(
                (
                    line
                    for line in contents.decode("utf-8").splitlines()
                    if line.startswith("# ")
                ),
                "",
            )
            match = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", heading)
            if not match:
                raise ValueError("no draw date in report heading")
            draw_date = match.group(1)
            if draw_date not in by_date:
                continue
            previous = [draw for draw in draws if draw["date"] < folder_date]
            expected = (
                max(previous, key=lambda draw: draw["issue"]) if previous else None
            )
            linked = expected is not None and expected["date"] == draw_date
            draw = by_date[draw_date]
            snapshot = snapshots.get(draw["issue"])
            reports.append(
                {
                    "path": str(path),
                    "report_folder_date": folder_date,
                    "draw_date": draw_date,
                    "draw_issue": draw["issue"],
                    "sha256": hashlib.sha256(contents).hexdigest(),
                    "heading_matches_previous_draw": linked,
                    "reconstructed": _reconstructed_hits(snapshot, draw)
                    if snapshot
                    else None,
                    "authoritative_snapshot_available": snapshot is not None,
                }
            )
        except (OSError, ValueError, UnicodeError) as exc:
            excluded.append({"path": str(path), "reason": str(exc)})
    reports.sort(
        key=lambda report: (report["draw_issue"], report["report_folder_date"])
    )
    return {
        "scope": "censored Markdown for provenance only; denominators use complete snapshots",
        "n_reports": len(reports),
        "n_unique_draw_dates": len({report["draw_date"] for report in reports}),
        "reports": reports,
        "latest": reports[-1] if reports else None,
        "excluded": excluded,
    }


def build_analysis(data_csv, forecast_dir, target_date):
    """Build a JSON-compatible report without using any target draw outcome."""
    all_draws = load_draws(data_csv)
    target = datetime.strptime(target_date, "%Y-%m-%d").date()
    known = [draw for draw in all_draws if draw["date"] == target_date]
    earlier = [draw for draw in all_draws if draw["date"] < target_date]
    if not earlier:
        raise ValueError("target issue has no preceding draw")
    last_issue = earlier[-1]["issue"]
    target_issue = (
        known[0]["issue"]
        if known
        else last_issue + 1
        if last_issue // 1000 == target.year
        else target.year * 1000 + 1
    )
    draws = validate_target(all_draws, target_date, target_issue)
    loaded_draws = draws[-(90 + WINDOW) :]
    snapshots, audits, excluded = {}, [], []
    for draw in loaded_draws:
        folder = Path(forecast_dir) / draw["date"]
        try:
            snapshot = load_snapshot(folder, draws)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            excluded.append(
                {"issue": draw["issue"], "date": draw["date"], "reason": str(exc)}
            )
            continue
        snapshots[draw["issue"]] = snapshot
        audits.append({"path": str(folder), **snapshot["audit"]})
    today_folder = Path(forecast_dir) / target_date
    today = load_snapshot(today_folder, draws)
    history = defaultdict(list)
    for draw in loaded_draws:
        for pool in snapshots.get(draw["issue"], {}).get("pools", []):
            hits = len(set(pool["numbers"]) & set(draw["numbers"]))
            for method in pool["aliases"]:
                history[method].append({"issue": draw["issue"], "hits": hits})
    prior_issues = [draw["issue"] for draw in draws]
    recent_issues = set(prior_issues[-WINDOW:])
    control_universe = [
        {"method": pool["method"], "numbers": pool["numbers"]}
        for pool in today["pools"]
        if sum(row["issue"] in recent_issues for row in history[pool["method"]])
        >= MIN_OBS
    ]
    selected = {
        rule: _candidate(
            rule,
            select_pool(rule, today["pools"], history, prior_issues, target_issue),
            today["pools"],
            history,
            prior_issues,
        )
        for rule in (*PRIMARY_RULES, *DIAGNOSTIC_RULES)
    }
    shortlist40 = _shortlist(
        "shrink40_14", today["pools"], history, prior_issues, target_issue
    )
    shortlist45 = _shortlist(
        "freq45_14", today["pools"], history, prior_issues, target_issue
    )
    unique_combined = {}
    for candidate in shortlist40 + shortlist45:
        unique_combined.setdefault(tuple(candidate["numbers"]), candidate)
    intersections = {
        "primary": intersection_summary(
            [selected[rule] for rule in PRIMARY_RULES],
            [rule for rule in PRIMARY_RULES if selected[rule] is None],
        ),
        "shortlist40": intersection_summary(shortlist40),
        "shortlist45": intersection_summary(shortlist45),
        "combined": intersection_summary(list(unique_combined.values())),
    }
    replay_rows = walk_forward(loaded_draws, snapshots, draws[-90:][0]["issue"])
    return {
        "target_date": target_date,
        "target_issue": target_issue,
        "latest_draw": draws[-1],
        "protocol": {
            "preset": "E146 fixed rules; no daily optimization or strategy promotion",
            "primary_rules": list(PRIMARY_RULES),
            "size": 20,
            "40_percent_means_hits_ge": 8,
            "45_percent_means_hits_ge": 9,
            "window_issues": WINDOW,
            "min_observations": MIN_OBS,
            "beta_prior_strength": PRIOR_STRENGTH,
            "same_pool_alias_rule": "deduplicate current sets; use lexicographically first alias's history",
            "shortlist_rule": "top 3 distinct current pools using each fixed primary score; ties by canonical method",
            "probability_scope": "empirical frequencies with exact 95% binomial intervals; not calibrated next-draw probabilities",
            "confidence_interval_limit": "pointwise descriptive intervals, not adjusted for method selection or temporal dependence",
            "archive_limit": ARCHIVE_LIMIT,
        },
        "baseline": {"p40": null_tail(8), "p45": null_tail(9), "mean_hits": 5.0},
        "candidates": {rule: selected[rule] for rule in PRIMARY_RULES},
        "diagnostics": {rule: selected[rule] for rule in DIAGNOSTIC_RULES},
        "shortlist40": shortlist40,
        "shortlist45": shortlist45,
        "control_universe": control_universe,
        "intersection": intersections["primary"],
        "intersections": intersections,
        "method_rankings": {
            "scope": "descriptive current-pool rankings, same fixed E146 scores and 7-of-14 eligibility",
            "top40": shortlist40,
            "top45": shortlist45,
        },
        "replay": {
            "scope": ARCHIVE_LIMIT,
            "strict_prospective_verified": False,
            "recent30": _replay_window(replay_rows, prior_issues[-30:]),
            "last90": _replay_window(replay_rows, prior_issues[-90:]),
        },
        "source_audit": {
            "data_csv": str(data_csv),
            "data_sha256": hashlib.sha256(Path(data_csv).read_bytes()).hexdigest(),
            "today": {"path": str(today_folder), **today["audit"]},
            "historical_snapshots": audits,
            "excluded_snapshots": excluded,
            "yesterday_reports": _yesterday_reports(
                forecast_dir, target_date, draws, snapshots
            ),
        },
    }
