"""Synthetic quickstart example for purged-shadow (zero external dependencies)."""

from datetime import date, timedelta

from purged_shadow import (
    ShadowObservation,
    evaluate_shadow_observations,
    filter_active_session_assets,
    purged_walk_forward_splits,
)


def main() -> None:
    start = date(2025, 1, 1)
    dates = [start + timedelta(days=i) for i in range(200)]

    # 1. Leakage-safe purged walk-forward splits
    splits = purged_walk_forward_splits(
        dates,
        train_min_sessions=60,
        test_sessions=20,
        purge_sessions=20,
        expanding=True,
    )
    print(f"Generated {len(splits)} purged folds.")
    first = splits[0]
    print(
        f"  Fold {first.fold}: train {first.train_start}..{first.train_end} "
        f"| purge={first.purge_sessions} | test {first.test_start}..{first.test_end}"
    )

    # 2. Delisting-resilient session filtering
    raw_session = {"ASSET_A": 102.5, "ASSET_B": None, "ASSET_C": 54.0, "ASSET_D": 89.1}
    active = filter_active_session_assets(raw_session, min_assets=3)
    print(f"Active assets kept: {sorted(active.keys())}")

    # 3. Independent cohort evaluation against a synthetic benchmark
    observations = [
        ShadowObservation(
            signal_date=dates[i],
            portfolio_return=0.032 if (i // 20) % 2 == 0 else 0.015,
            benchmark_return=0.018 if (i // 20) % 2 == 0 else 0.010,
            max_drawdown=-0.06,
        )
        for i in range(120)
    ]
    report = evaluate_shadow_observations(observations, min_portfolios=30, min_cohorts=6, gap_sessions=20)
    print(
        f"Verdict: {report.verdict} (paper_only={report.paper_only}) | "
        f"cohorts={report.independent_cohorts} | mean_excess={report.mean_excess:.4f} | "
        f"win_rate={report.win_rate_vs_benchmark:.2%}"
    )


if __name__ == "__main__":
    main()
