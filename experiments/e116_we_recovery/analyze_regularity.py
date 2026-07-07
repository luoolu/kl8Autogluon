"""E116 Part 2 report — lottery-regularity confidence filters (no-leakage).

Run: .venv/bin/python -m experiments.e116_we_recovery.analyze_regularity
"""

from __future__ import annotations

import json

from experiments.e116_we_recovery import regularity as R


def main() -> None:
    ds = R.build_reg_dataset()
    rows = R.evaluate_all(ds)
    best = max(rows, key=lambda r: r["hit_rate"])
    report = {
        "n_scorable_days": len(ds.dates),
        "baseline": R.BASELINE,
        "rows": rows,
        "best_filter": best,
        "any_beats_baseline": any(r["beats_baseline"] for r in rows),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
