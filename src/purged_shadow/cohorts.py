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


@dataclass(frozen=True)
class OverlapAuditReport:
    """Side-by-side comparison of naive overlapping stats vs. independent cohorts."""

    paper_only: bool
    completed_portfolios: int
    independent_cohorts: int
    sample_inflation_ratio: float | None
    naive_mean_excess: float | None
    naive_median_excess: float | None
    naive_win_rate: float | None
    naive_mean_max_drawdown: float | None
    independent_report: EvidenceReport
    mean_excess_inflation: float | None
    win_rate_inflation: float | None


def audit_shadow_overlap(
    observations: Sequence[ShadowObservation],
    *,
    min_portfolios: int = 30,
    min_cohorts: int = 6,
    gap_sessions: int = 20,
    min_win_rate: float = 0.5,
    max_drawdown: float = -0.12,
    calendar_dates: Sequence[date] | None = None,
) -> OverlapAuditReport:
    """Expose overlapping-sample inflation by comparing naive vs. independent metrics."""
    indep_report = evaluate_shadow_observations(
        observations,
        min_portfolios=min_portfolios,
        min_cohorts=min_cohorts,
        gap_sessions=gap_sessions,
        min_win_rate=min_win_rate,
        max_drawdown=max_drawdown,
        calendar_dates=calendar_dates,
    )

    ordered = sorted(observations, key=lambda obs: obs.signal_date)
    by_date = {obs.signal_date: obs for obs in ordered}
    unique_obs = list(by_date.values())

    if not unique_obs:
        return OverlapAuditReport(
            paper_only=True,
            completed_portfolios=0,
            independent_cohorts=0,
            sample_inflation_ratio=None,
            naive_mean_excess=None,
            naive_median_excess=None,
            naive_win_rate=None,
            naive_mean_max_drawdown=None,
            independent_report=indep_report,
            mean_excess_inflation=None,
            win_rate_inflation=None,
        )

    naive_excesses = [obs.excess_return for obs in unique_obs]
    naive_drawdowns = [obs.max_drawdown for obs in unique_obs]
    naive_mean = float(mean(naive_excesses))
    naive_med = float(median(naive_excesses))
    naive_win = sum(1 for val in naive_excesses if val > 0.0) / len(naive_excesses)
    naive_dd = float(mean(naive_drawdowns))

    cohorts = indep_report.independent_cohorts
    sample_ratio = (len(unique_obs) / cohorts) if cohorts > 0 else None
    mean_inflation = (
        (naive_mean - indep_report.mean_excess)
        if indep_report.mean_excess is not None
        else None
    )
    win_inflation = (
        (naive_win - indep_report.win_rate_vs_benchmark)
        if indep_report.win_rate_vs_benchmark is not None
        else None
    )

    return OverlapAuditReport(
        paper_only=True,
        completed_portfolios=indep_report.completed_portfolios,
        independent_cohorts=cohorts,
        sample_inflation_ratio=sample_ratio,
        naive_mean_excess=naive_mean,
        naive_median_excess=naive_med,
        naive_win_rate=naive_win,
        naive_mean_max_drawdown=naive_dd,
        independent_report=indep_report,
        mean_excess_inflation=mean_inflation,
        win_rate_inflation=win_inflation,
    )


def _fmt_pct_cell(value: float | None, *, signed: bool = False) -> str:
    if value is None:
        return "N/A"
    if signed:
        return f"{value * 100:+.2f}%"
    return f"{value * 100:.2f}%"


def _fmt_pp_delta(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100:+.2f} pp"


def format_audit_markdown(audit: OverlapAuditReport) -> str:
    """Render an ``OverlapAuditReport`` as a GitHub-Flavored Markdown comparison table."""
    indep = audit.independent_report
    ratio_txt = f"{audit.sample_inflation_ratio:.2f}x" if audit.sample_inflation_ratio is not None else "N/A"
    median_delta = (
        (audit.naive_median_excess - indep.median_excess)
        if (audit.naive_median_excess is not None and indep.median_excess is not None)
        else None
    )
    dd_delta = (
        (audit.naive_mean_max_drawdown - indep.mean_max_drawdown)
        if (audit.naive_mean_max_drawdown is not None and indep.mean_max_drawdown is not None)
        else None
    )

    lines = [
        "| Metric | Naive (All Overlapping) | Independent Cohorts | Inflation / Delta |",
        "| --- | ---: | ---: | ---: |",
        f"| Samples | {audit.completed_portfolios} | {audit.independent_cohorts} | {ratio_txt} |",
        (
            f"| Mean excess return | {_fmt_pct_cell(audit.naive_mean_excess, signed=True)} | "
            f"{_fmt_pct_cell(indep.mean_excess, signed=True)} | {_fmt_pp_delta(audit.mean_excess_inflation)} |"
        ),
        (
            f"| Median excess return | {_fmt_pct_cell(audit.naive_median_excess, signed=True)} | "
            f"{_fmt_pct_cell(indep.median_excess, signed=True)} | {_fmt_pp_delta(median_delta)} |"
        ),
        (
            f"| Win rate vs benchmark | {_fmt_pct_cell(audit.naive_win_rate)} | "
            f"{_fmt_pct_cell(indep.win_rate_vs_benchmark)} | {_fmt_pp_delta(audit.win_rate_inflation)} |"
        ),
        (
            f"| Mean max drawdown | {_fmt_pct_cell(audit.naive_mean_max_drawdown)} | "
            f"{_fmt_pct_cell(indep.mean_max_drawdown)} | {_fmt_pp_delta(dd_delta)} |"
        ),
        "",
        f"**Verdict:** `{indep.verdict}` (`paper_only={audit.paper_only}`) — {indep.reason}",
    ]
    return "\n".join(lines)
