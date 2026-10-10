"""E151 orchestrator: archive analysis (A/B), forward audit (D), model scoring (C),
ticket construction (E). Writes results/e151_results.json, tickets.csv and
tickets_frozen.json. Tickets are generated once: an existing tickets.csv is
never overwritten unless --force-tickets is passed (and the reason logged).

Run after fm_runner.py has written results/fm_*.json:
    .venv/bin/python experiments/e151_jackpot_45plus/run.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.e151_jackpot_45plus import (  # noqa: E402
    analysis_45,
    archive,
    audit,
    fm_analyze,
    tickets,
)
from experiments.e151_jackpot_45plus.common import (  # noqa: E402
    AS_OF,
    HORIZON,
    LAST_ISSUE,
    N_TICKETS,
    SEED,
    TARGET_FIRST_ISSUE,
)
from experiments.e151_jackpot_45plus.fm_runner import N_TARGETS, onehot_matrix  # noqa: E402

RESULTS = HERE / "results"
TICKETS_CSV = HERE / "tickets.csv"
TICKETS_FROZEN = HERE / "tickets_frozen.json"
ARCHIVE_START = "2026-01-01"
# First snapshot after the E140 issue-ordinal fix and the E141 AutoGluon 1.6 upgrade (both 2026-08-09).
SENSITIVITY_START = "2026-08-10"


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, float) and np.isnan(value):
        return None
    return value


def _count_reasons(excluded: dict) -> dict:
    reasons = {}
    for text in excluded.values():
        key = text.split(":")[0][:60]
        reasons[key] = reasons.get(key, 0) + 1
    return reasons


def archive_part(draws, n_null: int) -> tuple[dict, archive.Simulation, archive.Panel]:
    panel = archive.load_panel(archive.SNAPSHOT_ROOT, draws, ARCHIVE_START, AS_OF)
    if not panel.days:
        raise RuntimeError("no archive day passed the strict gate")
    if panel.days[-1]["issue"] != LAST_ISSUE:
        raise RuntimeError(
            f"last gated archive day is {panel.days[-1]['issue']}, expected {LAST_ISSUE}"
        )
    rng = np.random.default_rng(SEED)
    sim = archive.simulate(panel.days, rng, n_null)
    ordinals = [d["pos"] for d in panel.days]
    missing = sum(
        v.startswith("no snapshot") or v.startswith("no ALL_")
        for v in panel.excluded.values()
    )
    out = {
        "n_days": len(panel.days),
        "first_day": panel.days[0]["date"],
        "last_day": panel.days[-1]["date"],
        "draws_in_range": panel.draws_in_range,
        "draws_first_to_last_gated": int(
            panel.days[-1]["pos"] - panel.days[0]["pos"] + 1
        ),
        "n_missing_snapshot": int(missing),
        "n_excluded": len(panel.excluded),
        "excluded_reasons": _count_reasons(panel.excluded),
        "n_methods": len(sim.methods),
        "n_null": n_null,
        "exact_tails": analysis_45.exact_tail_note(),
        "yesterday": analysis_45.day_summary(
            panel.days[-1], sim.pool_obs[-1], sim.pool_null[-1]
        ),
        "b1_method_statistics": analysis_45.method_statistics(sim, ordinals),
        "b2_selection_grid": analysis_45.selection_grid(sim, panel.days),
        "b3_hindsight": analysis_45.hindsight(sim),
        "b4_consensus": analysis_45.consensus_series(sim, panel.days),
    }
    subset = [i for i, d in enumerate(panel.days) if d["date"] >= SENSITIVITY_START]
    if len(subset) >= 20:
        sub_days = [panel.days[i] for i in subset]
        sub_sim = archive.simulate(sub_days, np.random.default_rng(SEED + 1), n_null)
        out["sensitivity_post_fix"] = {
            "n_days": len(sub_days),
            "first_day": sub_days[0]["date"],
            "b1_method_statistics": analysis_45.method_statistics(
                sub_sim, [d["pos"] for d in sub_days], min_obs=15
            ),
            "b3_hindsight": analysis_45.hindsight(sub_sim),
            "b4_consensus": analysis_45.consensus_series(sub_sim, sub_days),
        }
    return out, sim, panel


def fm_part(draws) -> dict | None:
    if not any(RESULTS.glob("fm_*.json")):
        return None
    y_all = onehot_matrix(draws)
    return fm_analyze.analyze(RESULTS, y_all, N_TARGETS)


def ticket_part(
    sim, panel, data: pd.DataFrame, fm_rows: dict | None, force: bool
) -> dict:
    if TICKETS_CSV.exists() and not force:
        raise RuntimeError(
            f"{TICKETS_CSV.name} already exists: tickets are generated once "
            "(pass --force-tickets only with a logged reason)"
        )
    if not fm_rows or fm_rows["_family"]["missing_preregistered"]:
        missing = fm_rows["_family"]["missing_preregistered"] if fm_rows else "all"
        raise RuntimeError(f"preregistered model results missing: {missing}")
    snapshot, cutoff_issue, report = tickets.load_today_snapshot(AS_OF, data)
    if cutoff_issue != LAST_ISSUE:
        raise RuntimeError(f"today's snapshot cut-off {cutoff_issue} != {LAST_ISSUE}")
    family, family_meta = tickets.family_stream_scores(snapshot, data, cutoff_issue)
    today_pools = archive.load_snapshot(
        archive.SNAPSHOT_ROOT / AS_OF, archive.load_all_draws()
    )
    consensus = analysis_45.consensus_vote_today(sim, panel.days, today_pools["pools"])
    streams = list(tickets.FAMILY_STREAMS)
    matrix = [row for row in family]
    matrix.append(tickets.rank_stream(consensus["votes"]))
    streams.append("Consensus45")
    fm_models = fm_analyze.load_scores(RESULTS)
    tested = fm_rows["_family"]["tested"]  # BH-tested set: duplicates excluded
    fm_live = [tickets.rank_stream(fm_models[n]["live"]) for n in tested]
    matrix.append(tickets.rank_stream(np.mean(fm_live, axis=0)))
    streams.append("LeaderboardFM")
    matrix = np.array(matrix)
    corr = np.corrcoef(matrix)
    groups = tickets.cluster_streams(corr, n_groups=N_TICKETS)
    group_scores = np.array([matrix[g].mean(axis=0) for g in groups])
    built, info = tickets.build_partition(group_scores, seed=SEED)
    nested = tickets.nested_for_tickets(built, group_scores)
    odds = tickets.exact_odds(nested, HORIZON)
    rows = []
    for g, (ticket, nest) in enumerate(zip(built, nested), start=1):
        rows.append(
            {
                "group": g,
                "camp": "+".join(streams[i] for i in groups[g - 1]),
                "pick10": " ".join(f"{n:02d}" for n in ticket),
                "pick9": " ".join(f"{n:02d}" for n in nest[9]),
                "pick8": " ".join(f"{n:02d}" for n in nest[8]),
                "pick7": " ".join(f"{n:02d}" for n in nest[7]),
                **tickets.ticket_shape(ticket),
            }
        )
    with TICKETS_CSV.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    payload = {
        "as_of": AS_OF,
        "cutoff_issue": cutoff_issue,
        "target_issues": [TARGET_FIRST_ISSUE, TARGET_FIRST_ISSUE + HORIZON - 1],
        "seed": SEED,
        "streams": streams,
        "family_meta": family_meta,
        "consensus45_methods": consensus["methods"],
        "consensus45_pools_today": consensus["n_distinct_pools_today"],
        "fm_models_in_stream": tested,
        "stream_correlation": corr.round(4).tolist(),
        "camps": [[streams[i] for i in g] for g in groups],
        "tickets": rows,
        "construction": info,
        "exact_odds": odds,
        "report_generated_at": report["generated_at"],
        "generated_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(
            timespec="seconds"
        ),
    }
    payload["sha256"] = hashlib.sha256(
        json.dumps(_jsonable(payload["tickets"]), sort_keys=True).encode()
    ).hexdigest()
    TICKETS_FROZEN.write_text(
        json.dumps(_jsonable(payload), ensure_ascii=False, indent=1)
    )
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-null", type=int, default=2000)
    parser.add_argument("--no-tickets", action="store_true")
    parser.add_argument("--force-tickets", action="store_true")
    args = parser.parse_args()
    draws = archive.load_all_draws()
    if draws[-1]["issue"] != LAST_ISSUE:
        raise RuntimeError(
            f"data ends at {draws[-1]['issue']}, preregistered {LAST_ISSUE}"
        )
    data = pd.read_csv(archive.DATA_PATH)
    results = {
        "experiment": "E151",
        "generated_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(
            timespec="seconds"
        ),
        "data_last_issue": LAST_ISSUE,
        "target_issues": [TARGET_FIRST_ISSUE, TARGET_FIRST_ISSUE + HORIZON - 1],
    }
    print("A/B archive ...", flush=True)
    results["archive"], sim, panel = archive_part(draws, args.n_null)
    print("D audit ...", flush=True)
    results["audit"] = audit.audit_all(draws)
    print("C leaderboard models ...", flush=True)
    results["fm"] = fm_part(draws)
    if not args.no_tickets:
        print("E tickets ...", flush=True)
        results["tickets"] = ticket_part(
            sim, panel, data, results["fm"], args.force_tickets
        )
    elif TICKETS_FROZEN.exists():
        results["tickets"] = json.loads(TICKETS_FROZEN.read_text())
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "e151_results.json").write_text(
        json.dumps(_jsonable(results), ensure_ascii=False, indent=1)
    )
    print(f"wrote {RESULTS / 'e151_results.json'}", flush=True)


if __name__ == "__main__":
    main()
