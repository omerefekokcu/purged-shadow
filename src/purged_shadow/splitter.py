"""Leakage-safe purged walk-forward splitting over ordered session dates."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Sequence


@dataclass(frozen=True)
class PurgedSplit:
    """Single expanding or rolling walk-forward split with a strict purge gap."""

    fold: int
    train_start: date
    train_end: date
    test_start: date
    test_end: date
    purge_sessions: int


def purged_walk_forward_splits(
    dates: Sequence[date],
    *,
    train_min_sessions: int,
    test_sessions: int,
    purge_sessions: int,
    step_sessions: int | None = None,
    expanding: bool = True,
) -> list[PurgedSplit]:
    """Build ordered walk-forward splits with at least `purge_sessions` between train and test.

    Guarantees that the index gap `(test_start_idx - train_end_idx) > purge_sessions`,
    meaning strictly `purge_sessions` session dates are excluded between the end of the
    training window and the start of the test window to prevent forward-label leakage.
    """
    if train_min_sessions <= 0:
        raise ValueError("train_min_sessions must be positive.")
    if test_sessions <= 0:
        raise ValueError("test_sessions must be positive.")
    if purge_sessions < 0:
        raise ValueError("purge_sessions cannot be negative.")
    step = test_sessions if step_sessions is None else step_sessions
    if step <= 0:
        raise ValueError("step_sessions must be positive.")

    ordered = sorted(dict.fromkeys(dates))
    total = len(ordered)
    min_required = train_min_sessions + purge_sessions + test_sessions
    if total < min_required:
        return []

    splits: list[PurgedSplit] = []
    fold = 1
    test_start_idx = train_min_sessions + purge_sessions

    while test_start_idx + test_sessions <= total:
        train_end_idx = test_start_idx - purge_sessions - 1
        train_start_idx = 0 if expanding else (train_end_idx - train_min_sessions + 1)
        test_end_idx = test_start_idx + test_sessions - 1

        splits.append(
            PurgedSplit(
                fold=fold,
                train_start=ordered[train_start_idx],
                train_end=ordered[train_end_idx],
                test_start=ordered[test_start_idx],
                test_end=ordered[test_end_idx],
                purge_sessions=purge_sessions,
            )
        )
        fold += 1
        test_start_idx += step

    return splits
