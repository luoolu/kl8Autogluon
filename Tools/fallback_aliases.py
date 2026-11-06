"""Known windows in which a method name carried another model's output (E152).

From 2026-08-10 (first run after the NumPy 2.4 upgrade) to 2026-11-06,
statsforecast could not import, so AutoGluon replaced AutoETS and
DynamicOptimizedTheta with SeasonalNaive on every series: their pools are
byte-identical to ``AG_SeasonalNaive_*``. Scoring them under their own names
splices SeasonalNaive's record onto a different model's history, so trackers
must drop these entries.
"""

from __future__ import annotations

FALLBACK_COPY_WINDOWS: tuple[tuple[str, str, str], ...] = (
    ("AG_AutoETS_", "2026-08-10", "2026-11-06"),
    ("AG_DynamicOptimizedTheta_", "2026-08-10", "2026-11-06"),
)


def is_fallback_copy(method: str, day: str) -> bool:
    """True when ``method`` on ``day`` (YYYY-MM-DD) was another model's output."""
    return any(
        method.startswith(prefix) and start <= day <= end
        for prefix, start, end in FALLBACK_COPY_WINDOWS
    )
