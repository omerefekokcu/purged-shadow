from __future__ import annotations

import math
import unittest
from datetime import date, timedelta

from purged_shadow import (
    ShadowObservation,
    evaluate_shadow_observations,
    filter_active_session_assets,
    purged_walk_forward_splits,
    select_independent_dates,
)


def _make_dates(count: int) -> list[date]:
    start = date(2025, 1, 1)
    return [start + timedelta(days=i) for i in range(count)]


class PurgedShadowTests(unittest.TestCase):
    def test_expanding_purged_splits_enforce_gap(self) -> None:
        dates = _make_dates(160)
        splits = purged_walk_forward_splits(
            dates,
            train_min_sessions=60,
            test_sessions=20,
            purge_sessions=25,
            expanding=True,
        )
        self.assertGreaterEqual(len(splits), 3)
        index_map = {d: i for i, d in enumerate(dates)}
        for s in splits:
            self.assertEqual(s.train_start, dates[0])
            gap = index_map[s.test_start] - index_map[s.train_end] - 1
            self.assertEqual(gap, 25)
            test_len = index_map[s.test_end] - index_map[s.test_start] + 1
            self.assertEqual(test_len, 20)

    def test_rolling_purged_splits_keep_fixed_train_window(self) -> None:
        dates = _make_dates(140)
        splits = purged_walk_forward_splits(
            dates,
            train_min_sessions=50,
            test_sessions=20,
            purge_sessions=10,
            expanding=False,
        )
        self.assertGreaterEqual(len(splits), 2)
        index_map = {d: i for i, d in enumerate(dates)}
        for s in splits:
            train_len = index_map[s.train_end] - index_map[s.train_start] + 1
            self.assertEqual(train_len, 50)
            gap = index_map[s.test_start] - index_map[s.train_end] - 1
            self.assertEqual(gap, 10)

    def test_splits_handle_insufficient_dates_and_invalid_args(self) -> None:
        dates = _make_dates(20)
        self.assertEqual(
            purged_walk_forward_splits(dates, train_min_sessions=15, test_sessions=10, purge_sessions=5),
            [],
        )
        with self.assertRaises(ValueError):
            purged_walk_forward_splits(dates, train_min_sessions=0, test_sessions=5, purge_sessions=1)
        with self.assertRaises(ValueError):
            purged_walk_forward_splits(dates, train_min_sessions=5, test_sessions=5, purge_sessions=-1)

    def test_select_independent_dates_removes_overlap(self) -> None:
        dates = _make_dates(65)
        indep = select_independent_dates(dates, gap_sessions=20)
        self.assertEqual(indep, [dates[0], dates[20], dates[40], dates[60]])

    def test_evaluate_shadow_observations_insufficient_data(self) -> None:
        dates = _make_dates(45)
        obs = [
            ShadowObservation(d, portfolio_return=0.04, benchmark_return=0.01, max_drawdown=-0.05)
            for d in dates
        ]
        report = evaluate_shadow_observations(obs, min_portfolios=30, min_cohorts=6, gap_sessions=20)
        self.assertTrue(report.paper_only)
        self.assertEqual(report.verdict, "INSUFFICIENT_DATA")
        self.assertEqual(report.independent_cohorts, 3)
        self.assertAlmostEqual(report.readiness_ratio, 0.5, places=4)

    def test_evaluate_shadow_observations_pass(self) -> None:
        dates = _make_dates(120)
        obs = [
            ShadowObservation(d, portfolio_return=0.035, benchmark_return=0.015, max_drawdown=-0.07)
            for d in dates
        ]
        report = evaluate_shadow_observations(obs, min_portfolios=30, min_cohorts=6, gap_sessions=20)
        self.assertTrue(report.paper_only)
        self.assertEqual(report.verdict, "PASS")
        self.assertEqual(report.independent_cohorts, 6)
        self.assertAlmostEqual(report.mean_excess, 0.02, places=6)
        self.assertAlmostEqual(report.win_rate_vs_benchmark, 1.0, places=6)

    def test_evaluate_shadow_observations_fail_on_drawdown_or_negative_median(self) -> None:
        dates = _make_dates(120)
        obs_dd = [
            ShadowObservation(d, portfolio_return=0.03, benchmark_return=0.01, max_drawdown=-0.20)
            for d in dates
        ]
        report_dd = evaluate_shadow_observations(obs_dd, min_portfolios=30, min_cohorts=6, max_drawdown=-0.12)
        self.assertEqual(report_dd.verdict, "FAIL")
        self.assertIn("mean_max_drawdown", report_dd.reason)

        obs_med = [
            ShadowObservation(
                dates[i],
                portfolio_return=0.10 if i == 0 else 0.005,
                benchmark_return=0.01,
                max_drawdown=-0.05,
            )
            for i in range(120)
        ]
        report_med = evaluate_shadow_observations(obs_med, min_portfolios=30, min_cohorts=6)
        self.assertEqual(report_med.verdict, "FAIL")
        self.assertIn("median_excess", report_med.reason)

    def test_filter_active_session_assets_handles_delisted_and_min_threshold(self) -> None:
        session = {
            "ASSET_A": 100.0,
            "ASSET_B": None,
            "ASSET_C": math.nan,
            "ASSET_D": 0.0,
            "ASSET_E": -5.0,
            "ASSET_F": 42.5,
            "ASSET_G": 77.2,
        }
        filtered = filter_active_session_assets(session, min_assets=3)
        self.assertEqual(filtered, {"ASSET_A": 100.0, "ASSET_F": 42.5, "ASSET_G": 77.2})
        self.assertEqual(filter_active_session_assets(session, min_assets=4), {})


if __name__ == "__main__":
    unittest.main()
