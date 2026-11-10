"""Three regimes of ``AG_AutoETS_*`` / ``AG_DynamicOptimizedTheta_*`` (see fallback_aliases).

Until 2026-08-09 both names repeated the previous draw, from 2026-08-10 to
2026-11-06 they were copies of SeasonalNaive, and only from 2026-11-07 are they
real fits. Every tracker must start their history on 2026-11-07.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Tools"))

import fallback_aliases  # noqa: E402
import method_hit_tracker as mht  # noqa: E402
import method_trend_picker as mtp  # noqa: E402

NAMES = ("AG_AutoETS_q0.3", "AG_DynamicOptimizedTheta_q0.3", "AG_SeasonalNaive_q0.3")
DAYS = ("2026-06-01", "2026-08-09", "2026-09-15", "2026-11-06", "2026-11-07")


def _snapshots(tmp_path: Path) -> tuple[Path, Path]:
    """Five scored days (one per regime boundary) plus an undrawn target day."""
    csv = tmp_path / "draws.csv"
    cols = ",".join(f"num_{i}" for i in range(1, 21))
    drawn = ",".join(str(n) for n in range(1, 21))
    lines = [f"{2026100 + i},{day},{drawn}" for i, day in enumerate(DAYS)]
    csv.write_text(f"issue,date,{cols}\n" + "\n".join(lines) + "\n")
    forecast = tmp_path / "forecast"
    rows = [
        {"method": name, "size": 20, "numbers": list(range(1, 21))} for name in NAMES
    ]
    for day in (*DAYS, "2026-11-08"):
        (forecast / day).mkdir(parents=True)
        (forecast / day / "ALL_METHODS_PREDICTIONS.json").write_text(
            json.dumps({"predictions": rows})
        )
    return forecast, csv


def test_window_covers_both_early_regimes_and_ends_on_2026_11_06():
    for prefix, start, end in fallback_aliases.FALLBACK_COPY_WINDOWS:
        assert prefix in ("AG_AutoETS_", "AG_DynamicOptimizedTheta_")
        assert (start, end) == ("2026-01-01", "2026-11-06")
    for name in NAMES[:2]:
        assert [fallback_aliases.is_fallback_copy(name, day) for day in DAYS] == [
            True,
            True,
            True,
            True,
            False,
        ]
    assert not any(fallback_aliases.is_fallback_copy(NAMES[2], day) for day in DAYS)


def test_trend_panel_drops_fallback_copy_days(tmp_path):
    """load_panel feeds MULTIDAY_FORECAST / MULTI_50_TRACKER / TODAY_TOP_INTERSECTION."""
    forecast, csv = _snapshots(tmp_path)
    dates, per_day, _ = mtp.load_panel(forecast, csv)
    assert dates == list(DAYS)
    for day in DAYS[:4]:
        assert set(per_day[day]) == {"AG_SeasonalNaive_q0.3"}
    assert set(per_day["2026-11-07"]) == set(NAMES)


def test_hit_tracker_counts_those_names_from_2026_11_07_only(tmp_path, monkeypatch):
    forecast, csv = _snapshots(tmp_path)
    monkeypatch.setattr(mht, "DATA_CSV", csv)
    monkeypatch.setattr(mht, "FORECAST_DIR", forecast)
    monkeypatch.setattr(mht, "MIN_DAYS_FOR_RANKING", 1)  # list the 1-day names too
    mht.compute_stats("2026-11-08")
    report = json.loads((forecast / "2026-11-08" / "method_stats.json").read_text())
    days = {m["method"]: m["n_days"] for m in report["top_methods"]}
    assert days == {
        "AG_AutoETS_q0.3": 1,
        "AG_DynamicOptimizedTheta_q0.3": 1,
        "AG_SeasonalNaive_q0.3": 5,
    }
