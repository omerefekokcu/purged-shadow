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
    ShadowObservation,
    evaluate_shadow_observations,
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


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "N/A"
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
    check.add_argument("csv_path", help="Path to the shadow observation CSV file.")
    check.add_argument("--min-portfolios", type=int, default=30)
    check.add_argument("--min-cohorts", type=int, default=6)
    check.add_argument("--gap-sessions", type=int, default=20)
    check.add_argument("--min-win-rate", type=float, default=0.5)
    check.add_argument("--max-drawdown", type=float, default=-0.12)
    check.add_argument("--date-col", default="signal_date")
    check.add_argument("--portfolio-col", default="portfolio_return")
    check.add_argument("--benchmark-col", default="benchmark_return")
    check.add_argument("--drawdown-col", default="max_drawdown")
    check.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print the evaluation report as JSON.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint. Exit codes: 0=PASS, 2=INSUFFICIENT_DATA, 1=FAIL or error."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "check":
        try:
            observations = load_shadow_observations_csv(
                args.csv_path,
                date_col=args.date_col,
                portfolio_col=args.portfolio_col,
                benchmark_col=args.benchmark_col,
                drawdown_col=args.drawdown_col,
            )
            report = evaluate_shadow_observations(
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

        if args.as_json:
            print(json.dumps(asdict(report), indent=2))
        else:
            print(_format_report(report))

        if report.verdict == "PASS":
            return 0
        if report.verdict == "INSUFFICIENT_DATA":
            return 2
        return 1

    return 1
