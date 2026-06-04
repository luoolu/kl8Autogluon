#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E104 runner — evaluate one selector family's configs via the shared harness.

Contract for a family module ``experiments/e104_precision_core/families/<family>.py``::

    from experiments.e104_precision_core.harness import DayContext

    def get_configs():
        \"\"\"Return list[(name: str, selector: Callable[[DayContext], Iterable[int]])].\"\"\"
        ...

Usage::

    python experiments/e104_precision_core/run_one.py --family we
    python experiments/e104_precision_core/run_one.py --family we --split first
    python experiments/e104_precision_core/run_one.py --family we --out /tmp/we.json

Prints a JSON list of per-config summaries to stdout; human verdict lines to
stderr.  Loads draw history + dates ONCE and reuses across configs.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from experiments.e104_precision_core.harness import (  # noqa: E402
    available_pred_dates,
    evaluate,
    load_data,
    verdict_line,
)


def _resolve_dates(split: str) -> list[str]:
    dates = available_pred_dates()
    if split == "first":
        return dates[: len(dates) // 2]
    if split == "second":
        return dates[len(dates) // 2 :]
    return dates


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", required=True, help="module name under families/")
    ap.add_argument("--split", choices=["all", "first", "second"], default="all")
    ap.add_argument("--min-history", type=int, default=200)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    mod = importlib.import_module(
        f"experiments.e104_precision_core.families.{args.family}"
    )
    configs = mod.get_configs()
    df, target_cols = load_data()
    dates = _resolve_dates(args.split)

    results = []
    for name, selector in configs:
        s = evaluate(
            selector,
            name=name,
            dates=dates,
            df=df,
            target_cols=target_cols,
            min_history=args.min_history,
        )
        results.append(s)
        print(verdict_line(s), file=sys.stderr)

    results.sort(key=lambda r: (-r["ci_lo"], -r["precision"]))
    payload = {"family": args.family, "split": args.split, "results": results}
    out = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(out, encoding="utf-8")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
