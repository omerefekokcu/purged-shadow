# purged-shadow

[![PyPI version](https://img.shields.io/pypi/v/purged-shadow.svg)](https://pypi.org/project/purged-shadow/)
[![CI](https://github.com/omerefekokcu/purged-shadow/actions/workflows/ci.yml/badge.svg)](https://github.com/omerefekokcu/purged-shadow/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/pypi/pyversions/purged-shadow.svg)](https://pypi.org/project/purged-shadow/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Stop fooling yourself with leaky splits and overlapping backtests.**

`purged-shadow` is a lightweight, zero-dependency Python toolkit for `paper_only` quantitative research. It enforces strict purge gaps in walk-forward CV, exposes overlapping-window inflation in forward shadow logs, and filters delisted assets without wiping out entire session calendars.

> **Disclaimer:** Strictly for `paper_only` research and statistical evaluation. No broker integration, no live trading code, no proprietary strategies.

## Why `purged-shadow`?

```text
Purged walk-forward split (prevents forward-label leakage):
  [====== TRAIN ======][  PURGE GAP  ][=== TEST ===]
                                      ^ strict `purge_sessions` excluded

Overlapping daily logs vs. independent cohorts (gap = 20 sessions):
  Naive (120 rows):  ■■■■■■■■■■■■■■■■■■■■■■■■■■■■  (inflated N = 120)
  Independent (6):   ■         ■         ■         (honest N = 6)
```

| Feature | `sklearn.TimeSeriesSplit` | `purged-shadow` |
| --- | :---: | :---: |
| Expanding & rolling walk-forward | Yes | Yes |
| Strict `purge_sessions` gap (no label leakage) | No | Yes |
| Multi-asset panel `groups` (date-aligned folds) | No | Yes |
| `cross_val_score(..., cv=...)` compatible | Yes | Yes (`PurgedWalkForwardCV`) |
| Overlapping vs. independent cohort `audit` | No | Yes (CLI + Markdown + JSON) |
| Delisting-resilient session filtering | No | Yes (`filter_active_session_assets`) |
| Core runtime dependencies | `numpy`, `scipy`, `joblib` | **0** |

## Installation

Requires Python 3.10+. Zero external runtime dependencies for the core library, `PurgedWalkForwardCV`, and CLI.

```bash
pip install purged-shadow
```

Optional extras:

```bash
pip install "purged-shadow[pandas]"
pip install "purged-shadow[sklearn]"
```

For local development:

```bash
pip install -e .
```

## Catching the Overlapping-Window Illusion (`purged-shadow audit`)

Daily overlapping 20-session evaluations can look wildly profitable while non-overlapping cohorts lose money. Run `audit` on the bundled synthetic demo:

```bash
purged-shadow audit examples/illusion_shadow.csv --markdown
```

Actual output:

| Metric | Naive (All Overlapping) | Independent Cohorts | Inflation / Delta |
| --- | ---: | ---: | ---: |
| Samples | 120 | 6 | 20.00x |
| Mean excess return | +1.38% | -0.68% | +2.06 pp |
| Median excess return | +1.80% | -1.00% | +2.80 pp |
| Win rate vs benchmark | 71.67% | 33.33% | +38.33 pp |
| Mean max drawdown | -5.85% | -8.93% | +3.08 pp |

**Verdict:** `FAIL` (`paper_only=True`) — Threshold(s) not met: mean_excess <= 0, median_excess <= 0, win_rate 33.33% < 50.00%

Exit codes for CI and automation:
- `0`: `PASS`
- `1`: `FAIL` (or file/validation error)
- `2`: `INSUFFICIENT_DATA`

Standard evaluation and JSON output:

```bash
purged-shadow check examples/sample_shadow.csv
purged-shadow check examples/sample_shadow.csv --json
python -m purged_shadow audit examples/sample_shadow.csv --json
```

(Default CSV columns: `signal_date,portfolio_return,benchmark_return,max_drawdown`; customizable via `--date-col`, `--portfolio-col`, `--benchmark-col`, `--drawdown-col`.)

## Drop-In `scikit-learn` Compatible CV (`PurgedWalkForwardCV`)

Works out of the box with `cross_val_score` and `GridSearchCV` — returns `numpy` index arrays when `numpy` is installed, or plain Python `list[int]` otherwise:

```python
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score
from purged_shadow import PurgedWalkForwardCV

cv = PurgedWalkForwardCV(
    train_min_sessions=50,
    test_sessions=20,
    purge_sessions=10,
    expanding=True,
)

# Sequential dataset
scores = cross_val_score(Ridge(), X, y, cv=cv, scoring="r2")

# Multi-asset panel dataset (keeps all assets on the same date together)
panel_scores = cross_val_score(Ridge(), X_panel, y_panel, groups=dates, cv=cv, scoring="r2")
```

## Core Python Quickstart

```python
from datetime import date, timedelta
from purged_shadow import (
    ShadowObservation,
    audit_shadow_overlap,
    evaluate_shadow_observations,
    filter_active_session_assets,
    purged_walk_forward_splits,
)

start = date(2025, 1, 1)
dates = [start + timedelta(days=i) for i in range(200)]

splits = purged_walk_forward_splits(
    dates,
    train_min_sessions=60,
    test_sessions=20,
    purge_sessions=20,
    expanding=True,
)

active = filter_active_session_assets(
    {"ASSET_A": 102.5, "ASSET_B": None, "ASSET_C": 54.0, "ASSET_D": 89.1},
    min_assets=3,
)

observations = [
    ShadowObservation(
        signal_date=dates[i],
        portfolio_return=0.032,
        benchmark_return=0.018,
        max_drawdown=-0.06,
    )
    for i in range(120)
]

report = evaluate_shadow_observations(observations, min_portfolios=30, min_cohorts=6)
audit = audit_shadow_overlap(observations, min_portfolios=30, min_cohorts=6)
print(report.verdict, report.independent_cohorts, audit.sample_inflation_ratio)
```

## Optional `pandas` Adapter

```python
import pandas as pd
from purged_shadow import evaluate_shadow_dataframe, purged_walk_forward_masks

df = pd.read_csv("examples/sample_shadow.csv")
report = evaluate_shadow_dataframe(df, min_portfolios=30, min_cohorts=6)

for split, train_mask, test_mask in purged_walk_forward_masks(
    df,
    date_col="signal_date",
    train_min_sessions=40,
    test_sessions=20,
    purge_sessions=10,
):
    train_df, test_df = df[train_mask], df[test_mask]
```

## Running Examples & Tests

```bash
PYTHONPATH=src python examples/quickstart.py
PYTHONPATH=src python -m unittest discover -s tests -v
```

## License

MIT License. See [LICENSE](LICENSE) for details.
