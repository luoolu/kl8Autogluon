"""Windows in which a method name carried output that was not its own model's fit.

``AG_AutoETS_*`` and ``AG_DynamicOptimizedTheta_*`` went through three regimes
(checked on every snapshot against the previous draw in ``Data/kl8_data.csv``):

1. 2026-05-20 (first appearance) to 2026-08-09: both names carried one and the
   same pool, and that pool was the previous draw moved by a fixed offset per
   quantile (q0.3: each sorted number minus 1-3; q0.1: minus 3-8; q0.7: plus
   1-3). The two names are identical on 81 of 82 snapshots. That is a "repeat
   the last draw" record, not an ETS or Theta fit. The one exception,
   2026-08-09 (first AutoGluon 1.6.1 run), had two distinct fits.
2. 2026-08-10 (first run after the NumPy 2.4 upgrade) to 2026-11-06 (E152):
   statsforecast could not import, so AutoGluon replaced both models with
   SeasonalNaive on every series: their pools are byte-identical to
   ``AG_SeasonalNaive_*``.
3. From 2026-11-07 (numba 0.64.0): real, distinct fits.

Scoring regimes 1 and 2 under these names splices other records onto the
models' history (the "28.6% over 74 days" of DynamicOptimizedTheta q0.3 was 71
days of regime 1), so trackers must drop every entry up to 2026-11-06. The
window opens on 2026-01-01, before the names first appear, so it also drops the
isolated real-fit day 2026-08-09: these names accumulate history from
2026-11-07 only.
"""

from __future__ import annotations

FALLBACK_COPY_WINDOWS: tuple[tuple[str, str, str], ...] = (
    ("AG_AutoETS_", "2026-01-01", "2026-11-06"),
    ("AG_DynamicOptimizedTheta_", "2026-01-01", "2026-11-06"),
)


def is_fallback_copy(method: str, day: str) -> bool:
    """True when ``method`` on ``day`` (YYYY-MM-DD) was not that model's own fit."""
    return any(
        method.startswith(prefix) and start <= day <= end
        for prefix, start, end in FALLBACK_COPY_WINDOWS
    )
