"""Non-overlapping cohort selection and benchmark-aware paper-only evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from statistics import mean, median
from typing import Sequence


@dataclass(frozen=True)
class ShadowObservation:
    """Completed forward shadow observation for one signal session."""

    signal_date: date
    portfolio_return: float
    benchmark_return: float
    max_drawdown: float

    @property
    def excess_return(self) -> float:
        return self.portfolio_return - self.benchmark_return


@dataclass(frozen=True)
class EvidenceReport:
    """Honest, paper-only evaluation report using independent cohorts."""

    paper_only: bool
    verdict: str
    reason: str
    completed_portfolios: int
    independent_cohorts: int
    mean_excess: float | None
    median_excess: float | None
    win_rate_vs_benchmark: float | None
    mean_max_drawdown: float | None
    readiness_ratio: float


def select_independent_dates(
    signal_dates: Sequence[date],
    *,
    gap_sessions: int = 20,
    calendar_dates: Sequence[date] | None = None,
) -> list[date]:
    """Select greedy non-overlapping dates separated by at least `gap_sessions`.

    When `calendar_dates` is provided, spacing is measured in trading-session steps
    over that calendar. Otherwise, spacing is measured in ordered index positions
    of `signal_dates` (assuming roughly one observation per session) or calendar days.
    """
    if gap_sessions <= 0:
        raise ValueError("gap_sessions must be positive.")
    ordered = sorted(dict.fromkeys(signal_dates))
    if not ordered:
        return []

    if calendar_dates is not None:
        cal = sorted(dict.fromkeys(calendar_dates))
        index_map = {d: i for i, d in enumerate(cal)}
        selected: list[date] = []
        last_idx: int | None = None
        for d in ordered:
            idx = index_map.get(d)
            if idx is None:
                continue
            if last_idx is None or (idx - last_idx) >= gap_sessions:
                selected.append(d)
                last_idx = idx
        return selected

    selected = []
    last_pos: int | None = None
    for pos, d in enumerate(ordered):
        if last_pos is None or (pos - last_pos) >= gap_sessions:
            selected.append(d)
            last_pos = pos
    return selected


def evaluate_shadow_observations(
    observations: Sequence[ShadowObservation],
    *,
    min_portfolios: int = 30,
    min_cohorts: int = 6,
    gap_sessions: int = 20,
    min_win_rate: float = 0.5,
    max_drawdown: float = -0.12,
    calendar_dates: Sequence[date] | None = None,
) -> EvidenceReport:
    """Evaluate completed forward shadow observations without double-counting overlap."""
    if min_portfolios <= 0 or min_cohorts <= 0 or gap_sessions <= 0:
        raise ValueError("Thresholds min_portfolios, min_cohorts, and gap_sessions must be positive.")

    ordered = sorted(observations, key=lambda obs: obs.signal_date)
    by_date = {obs.signal_date: obs for obs in ordered}
    unique_dates = list(by_date.keys())
    completed = len(unique_dates)

    indep_dates = select_independent_dates(
        unique_dates,
        gap_sessions=gap_sessions,
        calendar_dates=calendar_dates,
    )
    cohorts = len(indep_dates)
    port_ratio = min(1.0, completed / min_portfolios)
    cohort_ratio = min(1.0, cohorts / min_cohorts)
    readiness = min(port_ratio, cohort_ratio)

    if cohorts == 0:
        return EvidenceReport(
            paper_only=True,
            verdict="INSUFFICIENT_DATA",
            reason="No completed shadow observations available.",
            completed_portfolios=completed,
            independent_cohorts=0,
            mean_excess=None,
            median_excess=None,
            win_rate_vs_benchmark=None,
            mean_max_drawdown=None,
            readiness_ratio=0.0,
        )

    indep_obs = [by_date[d] for d in indep_dates]
    excesses = [obs.excess_return for obs in indep_obs]
    drawdowns = [obs.max_drawdown for obs in indep_obs]
    m_excess = float(mean(excesses))
    med_excess = float(median(excesses))
    win_rate = sum(1 for val in excesses if val > 0.0) / len(excesses)
    m_dd = float(mean(drawdowns))

    if completed < min_portfolios or cohorts < min_cohorts:
        return EvidenceReport(
            paper_only=True,
            verdict="INSUFFICIENT_DATA",
            reason=(
                f"Requires at least {min_portfolios} completed portfolios and "
                f"{min_cohorts} independent cohorts (gap >= {gap_sessions} sessions)."
            ),
            completed_portfolios=completed,
            independent_cohorts=cohorts,
            mean_excess=m_excess,
            median_excess=med_excess,
            win_rate_vs_benchmark=win_rate,
            mean_max_drawdown=m_dd,
            readiness_ratio=readiness,
        )

    failures: list[str] = []
    if m_excess <= 0.0:
        failures.append("mean_excess <= 0")
    if med_excess <= 0.0:
        failures.append("median_excess <= 0")
    if win_rate < min_win_rate:
        failures.append(f"win_rate {win_rate:.2%} < {min_win_rate:.2%}")
    if m_dd < max_drawdown:
        failures.append(f"mean_max_drawdown {m_dd:.2%} < {max_drawdown:.2%}")

    if failures:
        return EvidenceReport(
            paper_only=True,
            verdict="FAIL",
            reason="Threshold(s) not met: " + ", ".join(failures),
            completed_portfolios=completed,
            independent_cohorts=cohorts,
            mean_excess=m_excess,
            median_excess=med_excess,
            win_rate_vs_benchmark=win_rate,
            mean_max_drawdown=m_dd,
            readiness_ratio=readiness,
        )

    return EvidenceReport(
        paper_only=True,
        verdict="PASS",
        reason="All paper-only independent cohort evidence thresholds met.",
        completed_portfolios=completed,
        independent_cohorts=cohorts,
        mean_excess=m_excess,
        median_excess=med_excess,
        win_rate_vs_benchmark=win_rate,
        mean_max_drawdown=m_dd,
        readiness_ratio=readiness,
    )
