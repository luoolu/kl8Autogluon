"""Shared helpers for resolving rolling backtest windows."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DEFAULT_BACKTEST_PERIODS = 100


def _coerce_dates(df_or_dates, date_col: str = "date") -> pd.Series:
    if isinstance(df_or_dates, pd.DataFrame):
        if date_col not in df_or_dates.columns:
            raise KeyError(f"Missing required date column: {date_col}")
        dates = pd.to_datetime(df_or_dates[date_col])
    else:
        dates = pd.to_datetime(pd.Series(df_or_dates))

    dates = dates.dropna().sort_values().drop_duplicates().reset_index(drop=True)
    if dates.empty:
        raise ValueError("No valid dates available for backtest window resolution")
    return dates


def resolve_backtest_dates(
    df_or_dates,
    *,
    start_date: str | None = None,
    periods: int = DEFAULT_BACKTEST_PERIODS,
    end_date: str | None = None,
    date_col: str = "date",
) -> list[str]:
    """Resolve a rolling backtest window as YYYY-MM-DD strings."""
    dates = _coerce_dates(df_or_dates, date_col=date_col)

    if end_date is not None:
        end_ts = pd.Timestamp(end_date)
        dates = dates[dates <= end_ts].reset_index(drop=True)
        if dates.empty:
            raise ValueError(f"No dates available on or before {end_date}")

    if start_date is not None:
        start_ts = pd.Timestamp(start_date)
        dates = dates[dates >= start_ts].reset_index(drop=True)
        if dates.empty:
            raise ValueError(f"No dates available on or after {start_date}")
    else:
        periods = max(1, int(periods))
        dates = dates.tail(periods).reset_index(drop=True)

    return [ts.strftime("%Y-%m-%d") for ts in dates]


def resolve_backtest_start_date(
    df_or_dates,
    *,
    start_date: str | None = None,
    periods: int = DEFAULT_BACKTEST_PERIODS,
    end_date: str | None = None,
    date_col: str = "date",
) -> str:
    """Return the first date for the resolved backtest window."""
    dates = resolve_backtest_dates(
        df_or_dates,
        start_date=start_date,
        periods=periods,
        end_date=end_date,
        date_col=date_col,
    )
    return dates[0]


def describe_backtest_window(
    df_or_dates,
    *,
    start_date: str | None = None,
    periods: int = DEFAULT_BACKTEST_PERIODS,
    end_date: str | None = None,
    date_col: str = "date",
) -> dict[str, str | int]:
    """Return a resolved window summary for reporting and JSON output."""
    dates = resolve_backtest_dates(
        df_or_dates,
        start_date=start_date,
        periods=periods,
        end_date=end_date,
        date_col=date_col,
    )
    return {
        "start_date": dates[0],
        "end_date": dates[-1],
        "periods": len(dates),
    }


def load_backtest_dates_from_csv(
    data_path: str | Path,
    *,
    start_date: str | None = None,
    periods: int = DEFAULT_BACKTEST_PERIODS,
    end_date: str | None = None,
    date_col: str = "date",
) -> list[str]:
    """Convenience loader for scripts that start from the raw CSV file."""
    df = pd.read_csv(data_path)
    return resolve_backtest_dates(
        df,
        start_date=start_date,
        periods=periods,
        end_date=end_date,
        date_col=date_col,
    )
