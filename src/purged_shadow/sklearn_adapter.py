"""Zero-dependency scikit-learn-compatible purged walk-forward cross-validator."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterator, Sequence


def _normalize_group_key(value: Any) -> Any:
    """Normalize date-like group keys so sorting and equality stay consistent."""
    if hasattr(value, "date") and callable(value.date):
        return value.date()
    if type(value).__name__ == "datetime64":
        return str(value).split("T", 1)[0]
    return value


def _as_index_array(indices: list[int]) -> Any:
    """Return a numpy intp array when numpy is installed, otherwise a Python list."""
    try:
        import numpy as np
    except ImportError:
        return indices
    return np.asarray(indices, dtype=np.intp)


class PurgedWalkForwardCV:
    """Expanding or rolling walk-forward splitter with a strict purge gap.

    Compatible with scikit-learn's CV protocol (`split`, `get_n_splits`, `get_params`)
    without requiring scikit-learn or numpy at runtime.

    - When ``groups`` is ``None``, each row index ``0..len(X)-1`` is treated as one
      ordered session.
    - When ``groups`` is provided (e.g. a date column in a multi-asset panel), rows
      sharing a session key are kept together and ``purge_sessions`` counts unique
      ordered session keys strictly excluded between ``train_end`` and ``test_start``.
    """

    def __init__(
        self,
        *,
        train_min_sessions: int,
        test_sessions: int,
        purge_sessions: int,
        step_sessions: int | None = None,
        expanding: bool = True,
    ) -> None:
        if train_min_sessions <= 0:
            raise ValueError("train_min_sessions must be positive.")
        if test_sessions <= 0:
            raise ValueError("test_sessions must be positive.")
        if purge_sessions < 0:
            raise ValueError("purge_sessions cannot be negative.")
        if step_sessions is not None and step_sessions <= 0:
            raise ValueError("step_sessions must be positive.")

        self.train_min_sessions = train_min_sessions
        self.test_sessions = test_sessions
        self.purge_sessions = purge_sessions
        self.step_sessions = step_sessions
        self.expanding = expanding

    def _effective_step(self) -> int:
        return self.test_sessions if self.step_sessions is None else self.step_sessions

    def _iter_window_bounds(self, total_sessions: int) -> Iterator[tuple[int, int, int, int]]:
        min_required = self.train_min_sessions + self.purge_sessions + self.test_sessions
        if total_sessions < min_required:
            return

        step = self._effective_step()
        test_start_idx = self.train_min_sessions + self.purge_sessions
        while test_start_idx + self.test_sessions <= total_sessions:
            train_end_idx = test_start_idx - self.purge_sessions - 1
            train_start_idx = (
                0 if self.expanding else (train_end_idx - self.train_min_sessions + 1)
            )
            test_end_idx = test_start_idx + self.test_sessions - 1
            yield (train_start_idx, train_end_idx, test_start_idx, test_end_idx)
            test_start_idx += step

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Return splitter hyperparameters (scikit-learn estimator compatibility)."""
        del deep
        return {
            "train_min_sessions": self.train_min_sessions,
            "test_sessions": self.test_sessions,
            "purge_sessions": self.purge_sessions,
            "step_sessions": self.step_sessions,
            "expanding": self.expanding,
        }

    def get_n_splits(
        self,
        X: Any = None,
        y: Any = None,
        groups: Sequence[Any] | None = None,
    ) -> int:
        """Return the number of purged walk-forward folds for ``X`` or ``groups``."""
        del y
        if X is None and groups is None:
            raise ValueError("Provide X or groups to compute the number of splits.")

        if groups is not None:
            group_list = list(groups)
            if X is not None and len(group_list) != len(X):
                raise ValueError("groups and X must have the same length.")
            total_sessions = len({_normalize_group_key(g) for g in group_list})
        else:
            total_sessions = len(X)

        return sum(1 for _ in self._iter_window_bounds(total_sessions))

    def split(
        self,
        X: Any,
        y: Any = None,
        groups: Sequence[Any] | None = None,
    ) -> Iterator[tuple[Any, Any]]:
        """Generate ``(train_indices, test_indices)`` pairs with a strict purge gap."""
        del y
        n_samples = len(X)
        if groups is None:
            for tr_start, tr_end, te_start, te_end in self._iter_window_bounds(n_samples):
                yield (
                    _as_index_array(list(range(tr_start, tr_end + 1))),
                    _as_index_array(list(range(te_start, te_end + 1))),
                )
            return

        group_list = list(groups)
        if len(group_list) != n_samples:
            raise ValueError("groups and X must have the same length.")

        grouped: dict[Any, list[int]] = defaultdict(list)
        for row_idx, raw_key in enumerate(group_list):
            grouped[_normalize_group_key(raw_key)].append(row_idx)

        ordered_keys = sorted(grouped.keys())
        for tr_start, tr_end, te_start, te_end in self._iter_window_bounds(len(ordered_keys)):
            train_idx: list[int] = []
            for key in ordered_keys[tr_start : tr_end + 1]:
                train_idx.extend(grouped[key])
            test_idx: list[int] = []
            for key in ordered_keys[te_start : te_end + 1]:
                test_idx.extend(grouped[key])
            yield (_as_index_array(train_idx), _as_index_array(test_idx))

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}("
            f"train_min_sessions={self.train_min_sessions}, "
            f"test_sessions={self.test_sessions}, "
            f"purge_sessions={self.purge_sessions}, "
            f"step_sessions={self.step_sessions}, "
            f"expanding={self.expanding})"
        )
