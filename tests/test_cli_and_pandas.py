from __future__ import annotations

import importlib.util
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import date, timedelta
from pathlib import Path
from unittest import mock

from purged_shadow import (
    __version__,
    evaluate_shadow_dataframe,
    load_shadow_observations_csv,
    purged_walk_forward_masks,
)
from purged_shadow.cli import main

HAS_PANDAS = importlib.util.find_spec("pandas") is not None


def _write_csv(directory: Path, name: str, rows: list[str], header: str | None = None) -> Path:
    path = directory / name
    lines = []
    if header is not None:
        lines.append(header)
    lines.extend(rows)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _make_sample_rows(
    count: int,
    *,
    portfolio_return: float = 0.035,
    benchmark_return: float = 0.015,
    max_drawdown: float = -0.06,
) -> list[str]:
    start = date(2025, 1, 1)
    return [
        f"{(start + timedelta(days=i)).isoformat()},{portfolio_return:.4f},{benchmark_return:.4f},{max_drawdown:.4f}"
        for i in range(count)
    ]


class CliAndCsvTests(unittest.TestCase):
    def test_version_flag(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            with self.assertRaises(SystemExit) as ctx:
                main(["--version"])
        self.assertEqual(ctx.exception.code, 0)
        self.assertIn(__version__, buf.getvalue())

    def test_load_csv_valid_and_iso_timestamp_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = _write_csv(
                Path(tmp),
                "valid.csv",
                [
                    "2025-01-01T09:30:00, 0.04, 0.01, -0.05",
                    "2025-01-02 16:00:00,0.03,0.02,-0.04",
                    "   ,   ,   ,   ",
                ],
                header="signal_date,portfolio_return,benchmark_return,max_drawdown",
            )
            obs = load_shadow_observations_csv(csv_path)
            self.assertEqual(len(obs), 2)
            self.assertEqual(obs[0].signal_date, date(2025, 1, 1))
            self.assertAlmostEqual(obs[0].excess_return, 0.03, places=6)

    def test_load_csv_missing_column_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = _write_csv(
                Path(tmp),
                "missing.csv",
                ["2025-01-01,0.03,0.01"],
                header="signal_date,portfolio_return,benchmark_return",
            )
            with self.assertRaises(ValueError) as ctx:
                load_shadow_observations_csv(csv_path)
            self.assertIn("max_drawdown", str(ctx.exception))

    def test_load_csv_non_finite_and_invalid_float_raise(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            nan_path = _write_csv(
                Path(tmp),
                "nan.csv",
                ["2025-01-01,nan,0.01,-0.05"],
                header="signal_date,portfolio_return,benchmark_return,max_drawdown",
            )
            with self.assertRaises(ValueError) as ctx:
                load_shadow_observations_csv(nan_path)
            self.assertIn("Row 2", str(ctx.exception))

            bad_path = _write_csv(
                Path(tmp),
                "bad.csv",
                ["2025-01-01,0.02,abc,-0.05"],
                header="signal_date,portfolio_return,benchmark_return,max_drawdown",
            )
            with self.assertRaises(ValueError) as ctx2:
                load_shadow_observations_csv(bad_path)
            self.assertIn("Row 2", str(ctx2.exception))

    def test_cli_pass_and_json_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = _write_csv(
                Path(tmp),
                "pass.csv",
                _make_sample_rows(120, portfolio_return=0.035, benchmark_return=0.015, max_drawdown=-0.06),
                header="signal_date,portfolio_return,benchmark_return,max_drawdown",
            )
            out_txt = io.StringIO()
            with redirect_stdout(out_txt):
                code_txt = main(["check", str(csv_path)])
            self.assertEqual(code_txt, 0)
            self.assertIn("Verdict: PASS (paper_only=True)", out_txt.getvalue())

            out_json = io.StringIO()
            with redirect_stdout(out_json):
                code_json = main(["check", str(csv_path), "--json"])
            self.assertEqual(code_json, 0)
            payload = json.loads(out_json.getvalue())
            self.assertEqual(payload["verdict"], "PASS")
            self.assertTrue(payload["paper_only"])
            self.assertEqual(payload["independent_cohorts"], 6)

    def test_cli_insufficient_data_fail_and_missing_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            short_path = _write_csv(
                Path(tmp),
                "short.csv",
                _make_sample_rows(45),
                header="signal_date,portfolio_return,benchmark_return,max_drawdown",
            )
            out_short = io.StringIO()
            with redirect_stdout(out_short):
                self.assertEqual(main(["check", str(short_path)]), 2)
            self.assertIn("INSUFFICIENT_DATA", out_short.getvalue())

            fail_path = _write_csv(
                Path(tmp),
                "fail.csv",
                _make_sample_rows(120, portfolio_return=0.03, benchmark_return=0.01, max_drawdown=-0.20),
                header="signal_date,portfolio_return,benchmark_return,max_drawdown",
            )
            out_fail = io.StringIO()
            with redirect_stdout(out_fail):
                self.assertEqual(main(["check", str(fail_path)]), 1)
            self.assertIn("FAIL", out_fail.getvalue())

            err_buf = io.StringIO()
            with redirect_stderr(err_buf):
                self.assertEqual(main(["check", str(Path(tmp) / "nope.csv")]), 1)
            self.assertIn("Error:", err_buf.getvalue())


class PandasAdapterTests(unittest.TestCase):
    def test_missing_pandas_raises_helpful_importerror(self) -> None:
        with mock.patch.dict(sys.modules, {"pandas": None}):
            with self.assertRaises(ImportError) as ctx:
                evaluate_shadow_dataframe(object())
            self.assertIn("purged-shadow[pandas]", str(ctx.exception))

            with self.assertRaises(ImportError) as ctx2:
                purged_walk_forward_masks(
                    object(),
                    train_min_sessions=10,
                    test_sessions=5,
                    purge_sessions=2,
                )
            self.assertIn("purged-shadow[pandas]", str(ctx2.exception))

    @unittest.skipUnless(HAS_PANDAS, "pandas not installed")
    def test_evaluate_shadow_dataframe_valid_and_empty(self) -> None:
        import pandas as pd

        start = date(2025, 1, 1)
        df = pd.DataFrame(
            {
                "signal_date": [(start + timedelta(days=i)).isoformat() for i in range(120)],
                "portfolio_return": [0.034] * 120,
                "benchmark_return": [0.014] * 120,
                "max_drawdown": [-0.06] * 120,
            }
        )
        report = evaluate_shadow_dataframe(df, min_portfolios=30, min_cohorts=6)
        self.assertEqual(report.verdict, "PASS")
        self.assertEqual(report.independent_cohorts, 6)
        self.assertAlmostEqual(report.mean_excess, 0.02, places=6)

        empty_df = df.iloc[0:0]
        empty_report = evaluate_shadow_dataframe(empty_df)
        self.assertEqual(empty_report.verdict, "INSUFFICIENT_DATA")
        self.assertEqual(empty_report.completed_portfolios, 0)

    @unittest.skipUnless(HAS_PANDAS, "pandas not installed")
    def test_purged_walk_forward_masks_on_multi_asset_panel(self) -> None:
        import pandas as pd

        start = date(2025, 1, 1)
        dates = [start + timedelta(days=i) for i in range(120)]
        rows = [
            {"date": d.isoformat(), "asset": asset, "ret": 0.01}
            for d in dates
            for asset in ("A", "B")
        ]
        panel = pd.DataFrame(rows)
        index_map = {d: i for i, d in enumerate(dates)}

        results = purged_walk_forward_masks(
            panel,
            date_col="date",
            train_min_sessions=50,
            test_sessions=20,
            purge_sessions=15,
            expanding=True,
        )
        self.assertGreaterEqual(len(results), 2)
        for split, train_mask, test_mask in results:
            self.assertFalse((train_mask & test_mask).any())
            gap = index_map[split.test_start] - index_map[split.train_end] - 1
            self.assertEqual(gap, 15)
            train_dates = set(pd.to_datetime(panel.loc[train_mask, "date"]).dt.date)
            test_dates = set(pd.to_datetime(panel.loc[test_mask, "date"]).dt.date)
            self.assertTrue(train_dates.isdisjoint(test_dates))
            self.assertEqual(len(test_dates), 20)
            self.assertEqual(int(test_mask.sum()), 40)

        idx_df = panel[panel["asset"] == "A"].set_index(pd.to_datetime(panel.loc[panel["asset"] == "A", "date"]))
        idx_results = purged_walk_forward_masks(
            idx_df,
            date_col=None,
            train_min_sessions=50,
            test_sessions=20,
            purge_sessions=15,
        )
        self.assertEqual(len(idx_results), len(results))


if __name__ == "__main__":
    unittest.main()
