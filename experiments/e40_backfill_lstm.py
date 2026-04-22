"""E40 Phase 1: Backfill LSTM predictions for dates with A-H allhit groups but missing lstm_predictions.csv.

Uses the new --cutoff safe mode in Tools/lstm_predictor.py so no future data leaks.
Idempotent: skips dates that already have lstm_predictions.csv.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRED_BASE = PROJECT_ROOT / "Forecasted" / "kl8"
LSTM_SCRIPT = PROJECT_ROOT / "Tools" / "lstm_predictor.py"


def eligible_dates(start: str, end: str) -> list[str]:
    """Return dates in [start, end] (inclusive) where A-H allhit_groups exist in daily_report.json."""
    dates: list[str] = []
    for d in sorted(p.name for p in PRED_BASE.iterdir() if p.is_dir() and p.name.startswith("2")):
        if d < start or d > end:
            continue
        pj = PRED_BASE / d / "daily_report.json"
        if not pj.exists():
            continue
        try:
            r = json.loads(pj.read_text())
        except Exception:
            continue
        ah = r.get("grid_picks", {}).get("allhit_groups", {})
        if all(k in ah and ah[k] for k in "ABCDEFGH"):
            dates.append(d)
    return dates


def run(start: str, end: str, force: bool) -> int:
    targets = eligible_dates(start, end)
    print(f"Eligible dates ({len(targets)}): {targets[0] if targets else '—'} ~ {targets[-1] if targets else '—'}")
    done, skipped, failed = 0, 0, 0
    for d in targets:
        out = PRED_BASE / d / "lstm_predictions.csv"
        if out.exists() and not force:
            skipped += 1
            continue
        print(f"\n[{d}] running LSTM (cutoff < {d}) ...")
        t0 = time.time()
        r = subprocess.run(
            [sys.executable, str(LSTM_SCRIPT), "--date", d, "--cutoff", d],
            cwd=str(PROJECT_ROOT),
        )
        dt = time.time() - t0
        if r.returncode == 0 and out.exists():
            done += 1
            print(f"  ok ({dt:.1f}s)")
        else:
            failed += 1
            print(f"  FAILED (rc={r.returncode}, {dt:.1f}s)")
    print(f"\nSummary: done={done}, skipped={skipped}, failed={failed}, total={len(targets)}")
    return 0 if failed == 0 else 1


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2026-03-25")
    p.add_argument("--end", default="2026-04-14")
    p.add_argument("--force", action="store_true", help="Overwrite existing lstm_predictions.csv")
    args = p.parse_args()
    return run(args.start, args.end, args.force)


if __name__ == "__main__":
    sys.exit(main())
