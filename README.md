# purged-shadow

[![PyPI version](https://img.shields.io/pypi/v/purged-shadow.svg)](https://pypi.org/project/purged-shadow/)
[![CI](https://github.com/omerefekokcu/purged-shadow/actions/workflows/ci.yml/badge.svg)](https://github.com/omerefekokcu/purged-shadow/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/pypi/pyversions/purged-shadow.svg)](https://pypi.org/project/purged-shadow/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Leakage-safe evaluation utilities for paper-only quantitative research.**

`purged-shadow` is a lightweight, zero-dependency Python toolkit that helps you measure trading research honestly without look-ahead bias, overlapping-sample inflation, or brittle matrix-wide `dropna()` failures.

> **Disclaimer:** This library is strictly for `paper_only` research and statistical evaluation. It contains no broker integration, no live trading code, and no proprietary strategies.

## Why `purged-shadow`?

1. **No forward-label leakage (`purged_walk_forward_splits`):** Enforces a strict session gap (`purge_sessions`) between the end of each training window and the start of the test window in both expanding and rolling walk-forward schemes.
2. **No overlapping cohort inflation (`evaluate_shadow_observations`):** Daily overlapping 20-session evaluations are not independent trials. `select_independent_dates` extracts greedy non-overlapping cohorts before computing mean/median excess return vs. benchmark, win rate, and drawdown gates.
3. **Resilience to delisted symbols (`filter_active_session_assets`):** A single missing or delisted asset should never wipe out an entire session calendar. Filter invalid symbols per session and enforce a minimum active asset threshold instead.

## Installation

Requires Python 3.10+. Zero external runtime dependencies for the core library and CLI.

```bash
pip install purged-shadow
```

Optional `pandas` adapter:

```bash
pip install "purged-shadow[pandas]"
```

For local development:

```bash
pip install -e .
```

## Quickstart

```python
from datetime import date, timedelta
from purged_shadow import (
    ShadowObservation,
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
print(report.verdict, report.independent_cohorts, report.mean_excess)
```

Run the bundled example:

```bash
PYTHONPATH=src python examples/quickstart.py
```

## CLI Usage (Zero-Dependency CSV Check)

Evaluate a shadow observation CSV log directly from the terminal (columns: `signal_date,portfolio_return,benchmark_return,max_drawdown`, customizable via `--date-col`, `--portfolio-col`, `--benchmark-col`, `--drawdown-col`):

```bash
purged-shadow check examples/sample_shadow.csv
purged-shadow check examples/sample_shadow.csv --json
```

Exit codes for automation and CI gates:
- `0`: `PASS`
- `1`: `FAIL` (or file/validation error)
- `2`: `INSUFFICIENT_DATA`

You can also invoke it as a module:

```bash
python -m purged_shadow check examples/sample_shadow.csv --min-portfolios 30 --min-cohorts 6
```

## Optional `pandas` Adapter

When `pandas` is installed (`pip install "purged-shadow[pandas]"`), you can evaluate DataFrames directly and generate aligned boolean masks for single-asset or multi-asset panel DataFrames:

```python
import pandas as pd
from purged_shadow import evaluate_shadow_dataframe, purged_walk_forward_masks

df = pd.read_csv("examples/sample_shadow.csv")
report = evaluate_shadow_dataframe(df, min_portfolios=30, min_cohorts=6)
print(report.verdict, report.independent_cohorts)

panel_masks = purged_walk_forward_masks(
    df,
    date_col="signal_date",
    train_min_sessions=40,
    test_sessions=20,
    purge_sessions=10,
)
for split, train_mask, test_mask in panel_masks:
    train_df, test_df = df[train_mask], df[test_mask]
```

## Running Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## License

MIT License. See [LICENSE](LICENSE) for details.
