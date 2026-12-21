"""Optional pandas adapter for purged-shadow (pandas is imported lazily)."""

from __future__ import annotations

import math
from datetime import date
from typing import Any, Sequence

from purged_shadow.cohorts import (
    EvidenceReport,
    ShadowObservation,
    evaluate_shadow_observations,
)
from purged_shadow.splitter import PurgedSplit, purged_walk_forward_splits


def _require_pandas() -> Any:
    try:
        import pandas as pd
    except ImportError as exc:
        raise ImportError(
            "pandas is required for purged_shadow.pandas_adapter. "
            "Install it with: pip install 'purged-shadow[pandas]'"
        ) from exc
    return pd


def _validate_columns(df: Any, required: Sequence[str]) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"DataFrame is missing required column(s): {', '.join(missing)}")


def _to_finite_float(raw: Any, *, row_idx: int, column: str) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Row {row_idx}: invalid numeric value {raw!r} in column '{column}'."
        ) from exc
    if not math.isfinite(value):
        raise ValueError(
            f"Row {row_idx}: non-finite value {raw!r} in column '{column}'."
        )
    return value


def evaluate_shadow_dataframe(
    df: Any,
    *,
    date_col: str = "signal_date",
    portfolio_col: str = "portfolio_return",
    benchmark_col: str = "benchmark_return",
    drawdown_col: str = "max_drawdown",
    min_portfolios: int = 30,
    min_cohorts: int = 6,
    gap_sessions: int = 20,
    min_win_rate: float = 0.5,
    max_drawdown: float = -0.12,
    calendar_dates: Sequence[date] | None = None,
) -> EvidenceReport:
    """Evaluate a pandas DataFrame of forward shadow observations."""
    pd = _require_pandas()
    _validate_columns(df, (date_col, portfolio_col, benchmark_col, drawdown_col))

    if df.empty:
        return evaluate_shadow_observations(
            [],
            min_portfolios=min_portfolios,
            min_cohorts=min_cohorts,
            gap_sessions=gap_sessions,
            min_win_rate=min_win_rate,
            max_drawdown=max_drawdown,
            calendar_dates=calendar_dates,
        )

    parsed_dates = pd.to_datetime(df[date_col], errors="raise").dt.date.tolist()
    port_vals = df[portfolio_col].tolist()
    bench_vals = df[benchmark_col].tolist()
    dd_vals = df[drawdown_col].tolist()

    observations = [
        ShadowObservation(
            signal_date=parsed_dates[i],
            portfolio_return=_to_finite_float(port_vals[i], row_idx=i, column=portfolio_col),
            benchmark_return=_to_finite_float(bench_vals[i], row_idx=i, column=benchmark_col),
            max_drawdown=_to_finite_float(dd_vals[i], row_idx=i, column=drawdown_col),
        )
        for i in range(len(parsed_dates))
    ]
    return evaluate_shadow_observations(
        observations,
        min_portfolios=min_portfolios,
        min_cohorts=min_cohorts,
        gap_sessions=gap_sessions,
        min_win_rate=min_win_rate,
        max_drawdown=max_drawdown,
        calendar_dates=calendar_dates,
    )


def purged_walk_forward_masks(
    df: Any,
    *,
    date_col: str | None = "date",
    train_min_sessions: int,
    test_sessions: int,
    purge_sessions: int,
    step_sessions: int | None = None,
    expanding: bool = True,
) -> list[tuple[PurgedSplit, Any, Any]]:
    """Return `(split, train_mask, test_mask)` boolean Series aligned to `df.index`.

    Supports both single-asset DataFrames and multi-asset panel DataFrames with
    multiple rows per session date. Pass `date_col=None` to read dates from `df.index`.
    """
    pd = _require_pandas()
    if date_col is None:
        row_dates = pd.Series(pd.to_datetime(df.index, errors="raise").date, index=df.index)
    else:
        _validate_columns(df, (date_col,))
        row_dates = pd.to_datetime(df[date_col], errors="raise").dt.date

    if df.empty:
        return []

    splits = purged_walk_forward_splits(
        row_dates.tolist(),
        train_min_sessions=train_min_sessions,
        test_sessions=test_sessions,
        purge_sessions=purge_sessions,
        step_sessions=step_sessions,
        expanding=expanding,
    )

    results: list[tuple[PurgedSplit, Any, Any]] = []
    for split in splits:
        train_mask = (row_dates >= split.train_start) & (row_dates <= split.train_end)
        test_mask = (row_dates >= split.test_start) & (row_dates <= split.test_end)
        results.append((split, train_mask, test_mask))
    return results
