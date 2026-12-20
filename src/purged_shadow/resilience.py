"""Session-level asset filtering resilient to delisted or missing symbols."""

from __future__ import annotations

import math
from typing import Mapping


def filter_active_session_assets(
    session_rows: Mapping[str, float | None],
    *,
    min_assets: int,
) -> dict[str, float]:
    """Keep only finite, positive values for one session without dropping the full calendar.

    Unlike a matrix-wide `dropna()`, a single delisted or missing asset only removes that
    symbol for the session. If fewer than `min_assets` valid assets remain, returns `{}`.
    """
    if min_assets <= 0:
        raise ValueError("min_assets must be positive.")

    active: dict[str, float] = {}
    for symbol, raw_value in session_rows.items():
        if raw_value is None:
            continue
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(value) or value <= 0.0:
            continue
        active[str(symbol)] = value

    if len(active) < min_assets:
        return {}
    return active
