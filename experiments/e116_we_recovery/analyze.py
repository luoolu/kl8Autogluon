"""E116 report — is it impossible to recover the 10 drawn numbers from WE?

Run: .venv/bin/python -m experiments.e116_we_recovery.analyze
"""

from __future__ import annotations

import json

from experiments.e116_we_recovery import harness as H


def main() -> None:
    ds = H.build_dataset()
    report = {
        "n_scorable_dates": len(ds.dates),
        "today_pending": ds.today_date,
        "per_quantile_coverage": H.per_quantile_coverage(ds),
        "union_coverage": H.union_coverage(ds),
        "consensus_recovery": {
            str(k): H.consensus_pick_recovery(ds, k=k) for k in (10, 15, 20)
        },
        "lock_all_10_null": H.p_all_target_drawn(10),
        "p_ge10_of_size20": H.hypergeom_sf_ge(10, 20),
        "p_20_of_20": H.hypergeom_pmf(20, 20),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
