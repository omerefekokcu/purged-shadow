"""Public API for purged-shadow (paper-only quantitative evaluation utilities)."""

__version__ = "0.3.0"

from purged_shadow.cli import load_shadow_observations_csv
from purged_shadow.cohorts import (
    EvidenceReport,
    OverlapAuditReport,
    ShadowObservation,
    audit_shadow_overlap,
    evaluate_shadow_observations,
    format_audit_markdown,
    select_independent_dates,
)
from purged_shadow.pandas_adapter import (
    evaluate_shadow_dataframe,
    purged_walk_forward_masks,
)
from purged_shadow.resilience import filter_active_session_assets
from purged_shadow.sklearn_adapter import PurgedWalkForwardCV
from purged_shadow.splitter import PurgedSplit, purged_walk_forward_splits

__all__ = [
    "__version__",
    "EvidenceReport",
    "OverlapAuditReport",
    "PurgedSplit",
    "PurgedWalkForwardCV",
    "ShadowObservation",
    "audit_shadow_overlap",
    "evaluate_shadow_dataframe",
    "evaluate_shadow_observations",
    "filter_active_session_assets",
    "format_audit_markdown",
    "load_shadow_observations_csv",
    "purged_walk_forward_masks",
    "purged_walk_forward_splits",
    "select_independent_dates",
]
