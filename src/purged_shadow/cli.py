"""Zero-dependency CSV loader and CLI for purged-shadow."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Sequence

from purged_shadow.cohorts import (
    EvidenceReport,
    OverlapAuditReport,
    ShadowObservation,
    audit_shadow_overlap,
    evaluate_shadow_observations,
    format_audit_markdown,
)


def _parse_iso_date(raw: str | None, *, row_num: int, column: str) -> date:
    if raw is None or not raw.strip():
        raise ValueError(f"Row {row_num}: empty date in column '{column}'.")
    date_part = raw.strip().split("T", 1)[0].split(" ", 1)[0]
    try:
        return date.fromisoformat(date_part)
    except ValueError as exc:
        raise ValueError(
            f"Row {row_num}: invalid ISO date '{raw.strip()}' in column '{column}'."
        ) from exc


def _parse_finite_float(raw: str | None, *, row_num: int, column: str) -> float:
    if raw is None or not raw.strip():
        raise ValueError(f"Row {row_num}: empty numeric value in column '{column}'.")
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ValueError(
            f"Row {row_num}: invalid float '{raw.strip()}' in column '{column}'."
        ) from exc
    if not math.isfinite(value):
        raise ValueError(
            f"Row {row_num}: non-finite value '{raw.strip()}' in column '{column}'."
        )
    return value


def load_shadow_observations_csv(
    path: str | Path,
    *,
    date_col: str = "signal_date",
    portfolio_col: str = "portfolio_return",
    benchmark_col: str = "benchmark_return",
    drawdown_col: str = "max_drawdown",
) -> list[ShadowObservation]:
    """Load forward shadow observations from a UTF-8 CSV file."""
    required = (date_col, portfolio_col, benchmark_col, drawdown_col)
    csv_path = Path(path)

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file '{csv_path}' is missing a header row.")
        headers = {name.strip() for name in reader.fieldnames if name is not None}
        missing = [col for col in required if col not in headers]
        if missing:
            raise ValueError(
                f"CSV file '{csv_path}' is missing required column(s): {', '.join(missing)}"
            )

        observations: list[ShadowObservation] = []
        for row_num, raw_row in enumerate(reader, start=2):
            row = {k.strip(): v for k, v in raw_row.items() if k is not None}
            if all(v is None or not str(v).strip() for v in row.values()):
                continue
            observations.append(
                ShadowObservation(
                    signal_date=_parse_iso_date(row.get(date_col), row_num=row_num, column=date_col),
                    portfolio_return=_parse_finite_float(
                        row.get(portfolio_col), row_num=row_num, column=portfolio_col
                    ),
                    benchmark_return=_parse_finite_float(
                        row.get(benchmark_col), row_num=row_num, column=benchmark_col
                    ),
                    max_drawdown=_parse_finite_float(
                        row.get(drawdown_col), row_num=row_num, column=drawdown_col
                    ),
                )
            )
    return observations


def _fmt_pct(value: float | None, *, signed: bool = False) -> str:
    if value is None:
        return "N/A"
    if signed:
        return f"{value * 100:+.2f}%"
    return f"{value * 100:.2f}%"


def _format_report(report: EvidenceReport) -> str:
    lines = [
        f"Verdict: {report.verdict} (paper_only={report.paper_only})",
        f"Reason: {report.reason}",
        f"Completed portfolios: {report.completed_portfolios}",
        f"Independent cohorts: {report.independent_cohorts}",
        f"Readiness: {_fmt_pct(report.readiness_ratio)}",
        f"Mean excess return: {_fmt_pct(report.mean_excess)}",
        f"Median excess return: {_fmt_pct(report.median_excess)}",
        f"Win rate vs benchmark: {_fmt_pct(report.win_rate_vs_benchmark)}",
        f"Mean max drawdown: {_fmt_pct(report.mean_max_drawdown)}",
    ]
    return "\n".join(lines)


def _format_audit(audit: OverlapAuditReport) -> str:
    indep = audit.independent_report
    ratio = f"{audit.sample_inflation_ratio:.2f}x" if audit.sample_inflation_ratio is not None else "N/A"
    lines = [
        f"Overlap Audit (paper_only={audit.paper_only})",
        f"Verdict: {indep.verdict}",
        f"Reason: {indep.reason}",
        f"Samples: {audit.completed_portfolios} naive vs {audit.independent_cohorts} independent ({ratio})",
        (
            f"Mean excess: {_fmt_pct(audit.naive_mean_excess, signed=True)} naive "
            f"vs {_fmt_pct(indep.mean_excess, signed=True)} independent "
            f"(inflation: {_fmt_pct(audit.mean_excess_inflation, signed=True)})"
        ),
        (
            f"Median excess: {_fmt_pct(audit.naive_median_excess, signed=True)} naive "
            f"vs {_fmt_pct(indep.median_excess, signed=True)} independent"
        ),
        (
            f"Win rate: {_fmt_pct(audit.naive_win_rate)} naive "
            f"vs {_fmt_pct(indep.win_rate_vs_benchmark)} independent "
            f"(inflation: {_fmt_pct(audit.win_rate_inflation, signed=True)})"
        ),
        (
            f"Mean max drawdown: {_fmt_pct(audit.naive_mean_max_drawdown)} naive "
            f"vs {_fmt_pct(indep.mean_max_drawdown)} independent"
        ),
    ]
    return "\n".join(lines)


def _add_eval_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("csv_path", help="Path to the shadow observation CSV file.")
    parser.add_argument("--min-portfolios", type=int, default=30)
    parser.add_argument("--min-cohorts", type=int, default=6)
    parser.add_argument("--gap-sessions", type=int, default=20)
    parser.add_argument("--min-win-rate", type=float, default=0.5)
    parser.add_argument("--max-drawdown", type=float, default=-0.12)
    parser.add_argument("--date-col", default="signal_date")
    parser.add_argument("--portfolio-col", default="portfolio_return")
    parser.add_argument("--benchmark-col", default="benchmark_return")
    parser.add_argument("--drawdown-col", default="max_drawdown")
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print the evaluation report as JSON.",
    )


def _exit_code_for_verdict(verdict: str) -> int:
    if verdict == "PASS":
        return 0
    if verdict == "INSUFFICIENT_DATA":
        return 2
    return 1


def _build_parser() -> argparse.ArgumentParser:
    from purged_shadow import __version__

    parser = argparse.ArgumentParser(
        prog="purged-shadow",
        description="Leakage-safe evaluation utilities for paper-only quantitative research.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"purged-shadow {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)
    check = subparsers.add_parser(
        "check",
        help="Evaluate a shadow observation CSV log using independent cohorts.",
    )
    _add_eval_arguments(check)

    audit = subparsers.add_parser(
        "audit",
        help="Compare naive overlapping metrics against independent cohort metrics.",
    )
    _add_eval_arguments(audit)
    audit.add_argument(
        "--markdown",
        action="store_true",
        dest="as_markdown",
        help="Print the overlap audit as a Markdown table.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint. Exit codes: 0=PASS, 2=INSUFFICIENT_DATA, 1=FAIL or error."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command in ("check", "audit"):
        try:
            observations = load_shadow_observations_csv(
                args.csv_path,
                date_col=args.date_col,
                portfolio_col=args.portfolio_col,
                benchmark_col=args.benchmark_col,
                drawdown_col=args.drawdown_col,
            )
            if args.command == "check":
                report = evaluate_shadow_observations(
                    observations,
                    min_portfolios=args.min_portfolios,
                    min_cohorts=args.min_cohorts,
                    gap_sessions=args.gap_sessions,
                    min_win_rate=args.min_win_rate,
                    max_drawdown=args.max_drawdown,
                )
            else:
                audit = audit_shadow_overlap(
                    observations,
                    min_portfolios=args.min_portfolios,
                    min_cohorts=args.min_cohorts,
                    gap_sessions=args.gap_sessions,
                    min_win_rate=args.min_win_rate,
                    max_drawdown=args.max_drawdown,
                )
        except (OSError, ValueError, csv.Error) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        if args.command == "check":
            if args.as_json:
                print(json.dumps(asdict(report), indent=2))
            else:
                print(_format_report(report))
            return _exit_code_for_verdict(report.verdict)

        if args.as_json:
            print(json.dumps(asdict(audit), indent=2))
        elif args.as_markdown:
            print(format_audit_markdown(audit))
        else:
            print(_format_audit(audit))
        return _exit_code_for_verdict(audit.independent_report.verdict)

    return 1
