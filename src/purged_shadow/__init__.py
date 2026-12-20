"""Public API for purged-shadow (paper-only quantitative evaluation utilities)."""

from purged_shadow.cohorts import (
    EvidenceReport,
    ShadowObservation,
    evaluate_shadow_observations,
    select_independent_dates,
)
from purged_shadow.resilience import filter_active_session_assets
from purged_shadow.splitter import PurgedSplit, purged_walk_forward_splits

__all__ = [
    "EvidenceReport",
    "PurgedSplit",
    "ShadowObservation",
    "evaluate_shadow_observations",
    "filter_active_session_assets",
    "purged_walk_forward_splits",
    "select_independent_dates",
]
