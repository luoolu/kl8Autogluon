"""E97 — Hyper-consensus tracker (rolling 60-day signal health).

For each draw date this tracker persists:
* top-3 / top-5 intersection size + hit count + hit rate
* top-3 / top-5 union size + hit count + hit rate
* Best supplemented pool (size 16 / 20 / 25) hit count
* The same metrics for the E97 multi-ticket trio (P1/P2/P3 + max-of-3)

Storage: ``Forecasted/kl8/_hyper_consensus_tracker.json`` (60-day rolling).

Mirrors `_signal_health_tracker.json`. Usage from daily pipeline:

    python Tools/hyper_consensus_tracker.py --date 2026-05-26

The script reads:
    Forecasted/kl8/<yesterday>/e97_hyper_consensus.json
    Forecasted/kl8/<yesterday>/e97_multi_ticket.json
and the actual draw from Data/kl8_data.csv to compute hit counts.

Only updates the tracker entry for ``yesterday`` (idempotent).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import OrderedDict
from datetime import datetime, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "Data" / "kl8_data.csv"
PRED_BASE = PROJECT_ROOT / "Forecasted" / "kl8"
TRACKER_FILE = PRED_BASE / "_hyper_consensus_tracker.json"
KEEP_DAYS = 60


def load_draw(date_str: str) -> set[int] | None:
    if not DATA_FILE.exists():
        return None
    with DATA_FILE.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("date") == date_str:
                nums: set[int] = set()
                for i in range(1, 21):
                    val = row.get(f"num_{i}", "").strip()
                    if val:
                        nums.add(int(val))
                return nums if len(nums) == 20 else None
    return None


def previous_draw_date(today_str: str) -> str | None:
    """Latest draw date strictly before today (issue-axis, like yesterday_hit_report)."""
    if not DATA_FILE.exists():
        return None
    candidates: list[tuple[int, str]] = []
    with DATA_FILE.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            d = (row.get("date") or "").strip()
            if not d or d >= today_str:
                continue
            try:
                issue = int(row.get("issue", "0") or 0)
            except ValueError:
                issue = 0
            candidates.append((issue, d))
    if not candidates:
        return None
    candidates.sort(key=lambda r: (r[0], r[1]))
    return candidates[-1][1]


def safe_hits(pool: list[int] | set[int], draw: set[int]) -> int:
    return len(set(int(n) for n in pool) & draw)


def safe_rate(hits: int, size: int) -> float:
    return (hits / size) if size > 0 else 0.0


def update_tracker_for(date_str: str) -> dict:
    """Compute hyper-consensus hit metrics for ``date_str``; return the entry."""
    out_dir = PRED_BASE / date_str
    draw = load_draw(date_str)
    if draw is None:
        return {"date": date_str, "status": "no_draw"}

    entry: dict = {"date": date_str, "status": "ok"}

    # === Hyper-consensus pool tracking ===
    hyp_json = out_dir / "e97_hyper_consensus.json"
    if hyp_json.exists():
        hyp = json.loads(hyp_json.read_text(encoding="utf-8"))
        # intersections + unions
        for key, label in [("intersections", "intersect"), ("unions", "union")]:
            for top_label, nums in (hyp.get(key) or {}).items():
                size = len(nums)
                hits = safe_hits(nums, draw)
                entry[f"{label}_{top_label}_size"] = size
                entry[f"{label}_{top_label}_hits"] = hits
                entry[f"{label}_{top_label}_rate"] = round(safe_rate(hits, size), 4)
        # supplemented pools
        supp_pools = hyp.get("supplement_pools") or {}
        for pool_name, nums in supp_pools.items():
            size = len(nums)
            hits = safe_hits(nums, draw)
            entry[f"supp_{pool_name}_size"] = size
            entry[f"supp_{pool_name}_hits"] = hits
            entry[f"supp_{pool_name}_rate"] = round(safe_rate(hits, size), 4)
    else:
        entry["hyper_consensus"] = "missing"

    # === Multi-ticket tracking ===
    mt_json = out_dir / "e97_multi_ticket.json"
    if mt_json.exists():
        mt = json.loads(mt_json.read_text(encoding="utf-8"))
        for pool_key in ("p1_pool", "p2_pool", "p3_pool"):
            pool = mt.get(pool_key) or []
            size = len(pool)
            hits = safe_hits(pool, draw)
            label = pool_key.replace("_pool", "")
            entry[f"mt_{label}_size"] = size
            entry[f"mt_{label}_hits"] = hits
            entry[f"mt_{label}_rate"] = round(safe_rate(hits, size), 4)
        # max-of-3
        hits = [
            safe_hits(mt.get("p1_pool") or [], draw),
            safe_hits(mt.get("p2_pool") or [], draw),
            safe_hits(mt.get("p3_pool") or [], draw),
        ]
        entry["mt_max3_hits"] = max(hits) if hits else 0
        entry["mt_max3_rate"] = round(
            (max(hits) / 20.0) if hits and max(hits) > 0 else 0.0, 4
        )
        # union hits
        union = set()
        for k in ("p1_pool", "p2_pool", "p3_pool"):
            union |= set(int(n) for n in (mt.get(k) or []))
        u_hits = len(union & draw)
        entry["mt_union_size"] = len(union)
        entry["mt_union_hits"] = u_hits
        entry["mt_union_rate"] = round(safe_rate(u_hits, len(union)), 4)
    else:
        entry["multi_ticket"] = "missing"

    return entry


def load_tracker() -> dict:
    if not TRACKER_FILE.exists():
        return {"days": OrderedDict()}
    try:
        raw = json.loads(TRACKER_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {"days": OrderedDict()}
    days = raw.get("days") or {}
    return {"days": OrderedDict(sorted(days.items()))}


def save_tracker(tracker: dict) -> None:
    days_sorted = OrderedDict(sorted(tracker["days"].items()))
    # Prune to last KEEP_DAYS entries (keep the most recent ones)
    if len(days_sorted) > KEEP_DAYS:
        items = list(days_sorted.items())[-KEEP_DAYS:]
        days_sorted = OrderedDict(items)
    payload = {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "days": days_sorted,
    }
    TRACKER_FILE.parent.mkdir(parents=True, exist_ok=True)
    TRACKER_FILE.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def run(today_str: str) -> int:
    yesterday = previous_draw_date(today_str)
    if yesterday is None:
        print(
            f"[hyper_consensus_tracker] no previous draw found before {today_str}; skip"
        )
        return 0
    entry = update_tracker_for(yesterday)
    tracker = load_tracker()
    tracker["days"][yesterday] = entry
    save_tracker(tracker)
    status = entry.get("status", "?")
    summary = []
    if "intersect_top_3_hits" in entry:
        summary.append(
            f"i3={entry.get('intersect_top_3_hits')}/{entry.get('intersect_top_3_size')}"
        )
    if "mt_max3_hits" in entry:
        summary.append(f"max3={entry.get('mt_max3_hits')}/20")
    print(
        f"[hyper_consensus_tracker] {yesterday} ({status}) "
        + (" ".join(summary) if summary else "no metrics")
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="E97 hyper-consensus rolling tracker")
    parser.add_argument("--date", type=str, default=None, help="今日日期 YYYY-MM-DD")
    parser.add_argument("--backfill", type=int, default=0, help="也回填过去 N 天")
    args = parser.parse_args()
    today = args.date or datetime.now().strftime("%Y-%m-%d")
    rc = run(today)
    # Backfill: walk N days back and recompute their entries.
    if args.backfill > 0:
        try:
            today_dt = datetime.strptime(today, "%Y-%m-%d")
        except ValueError:
            print(f"[hyper_consensus_tracker] invalid date for backfill: {today}")
            return rc
        tracker = load_tracker()
        for k in range(1, args.backfill + 1):
            ref = (today_dt - timedelta(days=k)).strftime("%Y-%m-%d")
            yest = previous_draw_date(ref)
            if not yest or yest in tracker["days"]:
                continue
            entry = update_tracker_for(yest)
            tracker["days"][yest] = entry
        save_tracker(tracker)
    return rc


if __name__ == "__main__":
    sys.exit(main())
