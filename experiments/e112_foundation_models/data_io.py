#!/usr/bin/env python3
"""E112 shared data IO — load KL8 draws oldest-first (stdlib + numpy only).

Importable from every isolated model venv (no pandas/AutoGluon dependency).
Uses ``issue`` as the time axis (E95): drop duplicate issues, sort ascending.
"""

from __future__ import annotations

import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_CSV = PROJECT_ROOT / "Data" / "kl8_data.csv"


def load_draws(csv_path: Path = DATA_CSV) -> tuple[list[int], list[list[int]]]:
    """Return ``(issues, draws)`` sorted ascending by issue (oldest first).

    ``draws[t]`` is the sorted list of 20 numbers (1..80) for ``issues[t]``.
    Duplicate issues are dropped (keep first occurrence).
    """
    rows: dict[int, list[int]] = {}
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        num_cols = [f"num_{i}" for i in range(1, 21)]
        for row in reader:
            try:
                issue = int(row["issue"])
            except (KeyError, ValueError):
                continue
            if issue in rows:
                continue
            nums = []
            for c in num_cols:
                v = row.get(c, "").strip()
                if v:
                    nums.append(int(v))
            if len(nums) == 20:
                rows[issue] = sorted(nums)
    issues = sorted(rows)
    return issues, [rows[i] for i in issues]
