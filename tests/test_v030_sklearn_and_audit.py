from __future__ import annotations

import importlib.util
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import date, timedelta
from pathlib import Path
from unittest import mock

from purged_shadow import (
    PurgedWalkForwardCV,
    audit_shadow_overlap,
    format_audit_markdown,
    load_shadow_observations_csv,
)
from purged_shadow.cli import main

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_SKLEARN = importlib.util.find_spec("sklearn") is not None
EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


class PurgedWalkForwardCVTests(unittest.TestCase):
    def test_expanding_and_rolling_purge_gap(self) -> None:
        X = [[float(i)] for i in range(160)]
        exp_cv = PurgedWalkForwardCV(
            train_min_sessions=60,
            test_sessions=20,
            purge_sessions=25,
            expanding=True,
        )
        self.assertEqual(exp_cv.get_n_splits(X), 3)
        self.assertEqual(exp_cv.get_params()["purge_sessions"], 25)
        self.assertIn("PurgedWalkForwardCV(", repr(exp_cv))

        folds = list(exp_cv.split(X))
        self.assertEqual(len(folds), 3)
        for tr, te in folds:
            self.assertEqual(int(tr[0]), 0)
            gap = int(te[0]) - int(tr[-1]) - 1
            self.assertEqual(gap, 25)
            self.assertEqual(len(te), 20)

        roll_cv = PurgedWalkForwardCV(
            train_min_sessions=50,
            test_sessions=20,
            purge_sessions=10,
            expanding=False,
        )
        for tr, te in roll_cv.split(X):
            self.assertEqual(len(tr), 50)
            self.assertEqual(int(te[0]) - int(tr[-1]) - 1, 10)

    def test_panel_groups_keep_sessions_together(self) -> None:
        start = date(2025, 1, 1)
        dates = [start + timedelta(days=i) for i in range(120)]
        X = []
        groups = []
        for d in dates:
            for asset_idx in range(2):
                X.append([float(asset_idx)])
                groups.append(d)

        cv = PurgedWalkForwardCV(
            train_min_sessions=50,
            test_sessions=20,
            purge_sessions=15,
            expanding=True,
        )
        self.assertEqual(cv.get_n_splits(X, groups=groups), 2)
        index_map = {d: i for i, d in enumerate(dates)}
        for tr, te in cv.split(X, groups=groups):
            tr_dates = {groups[int(idx)] for idx in tr}
            te_dates = {groups[int(idx)] for idx in te}
            self.assertTrue(tr_dates.isdisjoint(te_dates))
            gap = index_map[min(te_dates)] - index_map[max(tr_dates)] - 1
            self.assertEqual(gap, 15)
            self.assertEqual(len(te_dates), 20)
            self.assertEqual(len(te), 40)

    def test_invalid_arguments_and_missing_numpy_fallback(self) -> None:
        with self.assertRaises(ValueError):
            PurgedWalkForwardCV(train_min_sessions=0, test_sessions=5, purge_sessions=1)
        with self.assertRaises(ValueError):
            PurgedWalkForwardCV(train_min_sessions=10, test_sessions=0, purge_sessions=1)
        with self.assertRaises(ValueError):
            PurgedWalkForwardCV(train_min_sessions=10, test_sessions=5, purge_sessions=-1)
        with self.assertRaises(ValueError):
            PurgedWalkForwardCV(
                train_min_sessions=10, test_sessions=5, purge_sessions=1, step_sessions=0
            )

        cv = PurgedWalkForwardCV(train_min_sessions=10, test_sessions=5, purge_sessions=2)
        with self.assertRaises(ValueError):
            cv.get_n_splits()
        with self.assertRaises(ValueError):
            list(cv.split([[1], [2]], groups=[1]))

        with mock.patch.dict(sys.modules, {"numpy": None}):
            folds = list(cv.split([[float(i)] for i in range(25)]))
        self.assertEqual(len(folds), 2)
        self.assertIsInstance(folds[0][0], list)
        self.assertIsInstance(folds[0][1], list)

    @unittest.skipUnless(HAS_NUMPY, "numpy not installed")
    def test_numpy_index_array_output_when_available(self) -> None:
        try:
            import numpy as np
        except ImportError as exc:
            self.skipTest(f"numpy runtime unavailable: {exc}")

        cv = PurgedWalkForwardCV(train_min_sessions=10, test_sessions=5, purge_sessions=2)
        tr, te = next(cv.split([[float(i)] for i in range(25)]))
        self.assertIsInstance(tr, np.ndarray)
        self.assertIsInstance(te, np.ndarray)
        self.assertEqual(tr.dtype, np.intp)
        self.assertEqual(te.dtype, np.intp)

    @unittest.skipUnless(HAS_NUMPY and HAS_SKLEARN, "numpy and scikit-learn not installed")
    def test_sklearn_cross_val_score_integration(self) -> None:
        try:
            import numpy as np
            from sklearn.linear_model import Ridge
            from sklearn.model_selection import cross_val_score
        except ImportError as exc:
            self.skipTest(f"scikit-learn runtime unavailable: {exc}")

        rng = np.random.default_rng(7)
        X_seq = rng.normal(size=(150, 3))
        y_seq = X_seq @ np.array([1.0, -0.5, 0.25]) + rng.normal(scale=0.1, size=150)

        cv = PurgedWalkForwardCV(
            train_min_sessions=50,
            test_sessions=20,
            purge_sessions=10,
            expanding=True,
        )
        scores = cross_val_score(Ridge(), X_seq, y_seq, cv=cv, scoring="r2")
        self.assertEqual(len(scores), cv.get_n_splits(X_seq))
        self.assertTrue(np.all(np.isfinite(scores)))

        # Multi-asset panel with date groups
        start = date(2025, 1, 1)
        dates = [start + timedelta(days=i) for i in range(100)]
        groups = np.repeat(dates, 3)
        X_panel = rng.normal(size=(300, 3))
        y_panel = X_panel @ np.array([0.8, 0.2, -0.3]) + rng.normal(scale=0.1, size=300)
        panel_scores = cross_val_score(
            Ridge(), X_panel, y_panel, groups=groups, cv=cv, scoring="r2"
        )
        self.assertEqual(len(panel_scores), cv.get_n_splits(X_panel, groups=groups))
        self.assertTrue(np.all(np.isfinite(panel_scores)))


class OverlapAuditTests(unittest.TestCase):
    def test_audit_empty_observations(self) -> None:
        audit = audit_shadow_overlap([])
        self.assertTrue(audit.paper_only)
        self.assertEqual(audit.completed_portfolios, 0)
        self.assertEqual(audit.independent_cohorts, 0)
        self.assertIsNone(audit.sample_inflation_ratio)
        self.assertIn("INSUFFICIENT_DATA", format_audit_markdown(audit))

    def test_audit_exposes_overlapping_illusion(self) -> None:
        illusion_csv = EXAMPLES_DIR / "illusion_shadow.csv"
        obs = load_shadow_observations_csv(illusion_csv)
        audit = audit_shadow_overlap(obs, min_portfolios=30, min_cohorts=6, gap_sessions=20)
        self.assertEqual(audit.completed_portfolios, 120)
        self.assertEqual(audit.independent_cohorts, 6)
        self.assertAlmostEqual(audit.sample_inflation_ratio or 0.0, 20.0, places=4)
        self.assertGreater(audit.naive_mean_excess or 0.0, 0.0)
        self.assertGreater(audit.naive_win_rate or 0.0, 0.6)
        self.assertLess(audit.independent_report.mean_excess or 0.0, 0.0)
        self.assertLess(audit.independent_report.win_rate_vs_benchmark or 1.0, 0.5)
        self.assertEqual(audit.independent_report.verdict, "FAIL")
        self.assertGreater(audit.mean_excess_inflation or 0.0, 0.015)

        out_md = io.StringIO()
        with redirect_stdout(out_md):
            code_md = main(["audit", str(illusion_csv), "--markdown"])
        self.assertEqual(code_md, 1)
        md = out_md.getvalue()
        self.assertIn("| Naive (All Overlapping) | Independent Cohorts |", md)
        self.assertIn("`FAIL`", md)

    def test_cli_audit_sample_and_json_and_insufficient(self) -> None:
        sample_csv = EXAMPLES_DIR / "sample_shadow.csv"
        out_txt = io.StringIO()
        with redirect_stdout(out_txt):
            code_txt = main(["audit", str(sample_csv)])
        self.assertEqual(code_txt, 0)
        self.assertIn("Overlap Audit (paper_only=True)", out_txt.getvalue())
        self.assertIn("Verdict: PASS", out_txt.getvalue())

        out_json = io.StringIO()
        with redirect_stdout(out_json):
            code_json = main(["audit", str(sample_csv), "--json"])
        self.assertEqual(code_json, 0)
        payload = json.loads(out_json.getvalue())
        self.assertEqual(payload["independent_report"]["verdict"], "PASS")
        self.assertAlmostEqual(payload["sample_inflation_ratio"], 20.0, places=4)

        with tempfile.TemporaryDirectory() as tmp:
            short_csv = Path(tmp) / "short.csv"
            start = date(2025, 1, 1)
            lines = ["signal_date,portfolio_return,benchmark_return,max_drawdown"]
            for i in range(45):
                lines.append(f"{(start + timedelta(days=i)).isoformat()},0.03,0.01,-0.05")
            short_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
            out_short = io.StringIO()
            with redirect_stdout(out_short):
                self.assertEqual(main(["audit", str(short_csv)]), 2)
            self.assertIn("INSUFFICIENT_DATA", out_short.getvalue())


if __name__ == "__main__":
    unittest.main()
