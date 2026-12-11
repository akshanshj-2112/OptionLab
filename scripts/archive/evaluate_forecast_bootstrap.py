
from pathlib import Path

import numpy as np
import pandas as pd


INPUT_PATH = Path(
    "data/processed/volatility_forecasts/"
    "walk_forward_one_session_forecasts.csv"
)

RANDOM_SEED = 20261208
BOOTSTRAP_REPLICATES = 10_000
BLOCK_LENGTHS = [5, 10]


def moving_block_bootstrap(
    baseline_errors: np.ndarray,
    rf_errors: np.ndarray,
    block_length: int,
    replicates: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    """
    Bootstrap paired daily errors using consecutive moving blocks.

    Returns confidence intervals for mean error saving and
    relative MAE reduction.
    """
    n = len(baseline_errors)

    if n != len(rf_errors):
        raise ValueError("Error arrays must have equal length")

    if n < block_length:
        raise ValueError(
            "Sample size must be at least the block length"
        )

    if block_length < 1:
        raise ValueError("Block length must be positive")

    # Positive saving means RF has a smaller absolute error.
    error_savings = baseline_errors - rf_errors

    observed_mean_saving = float(
        np.mean(error_savings)
    )

    observed_baseline_mae = float(
        np.mean(baseline_errors)
    )

    observed_rf_mae = float(
        np.mean(rf_errors)
    )

    observed_reduction_pct = (
        (
            observed_baseline_mae
            - observed_rf_mae
        )
        / observed_baseline_mae
        * 100.0
        if observed_baseline_mae > 0
        else 0.0
    )

    possible_starts = np.arange(
        n - block_length + 1
    )

    blocks_needed = int(
        np.ceil(n / block_length)
    )

    bootstrap_mean_savings = np.empty(
        replicates
    )

    bootstrap_reductions = np.empty(
        replicates
    )

    for replicate in range(replicates):
        starts = rng.choice(
            possible_starts,
            size=blocks_needed,
            replace=True,
        )

        indices = np.concatenate(
            [
                np.arange(
                    start,
                    start + block_length,
                )
                for start in starts
            ]
        )[:n]

        sampled_baseline = baseline_errors[
            indices
        ]

        sampled_rf = rf_errors[
            indices
        ]

        sampled_saving = (
            sampled_baseline - sampled_rf
        )

        baseline_mae = float(
            np.mean(sampled_baseline)
        )

        rf_mae = float(
            np.mean(sampled_rf)
        )

        bootstrap_mean_savings[replicate] = (
            np.mean(sampled_saving)
        )

        bootstrap_reductions[replicate] = (
            (
                baseline_mae - rf_mae
            )
            / baseline_mae
            * 100.0
            if baseline_mae > 0
            else 0.0
        )

    saving_ci = np.percentile(
        bootstrap_mean_savings,
        [2.5, 97.5],
    )

    reduction_ci = np.percentile(
        bootstrap_reductions,
        [2.5, 97.5],
    )

    return {
        "n": n,
        "baseline_mae": observed_baseline_mae,
        "rf_mae": observed_rf_mae,
        "observed_mean_saving": observed_mean_saving,
        "observed_reduction_pct": observed_reduction_pct,
        "saving_ci_lower": float(saving_ci[0]),
        "saving_ci_upper": float(saving_ci[1]),
        "reduction_ci_lower": float(reduction_ci[0]),
        "reduction_ci_upper": float(reduction_ci[1]),
        "bootstrap_probability_positive": float(
            np.mean(bootstrap_reductions > 0)
        ),
    }


def print_result(
    underlying: str,
    period: str,
    block_length: int,
    result: dict[str, float],
) -> None:
    """Print a compact bootstrap result."""
    print(
        f"\n{underlying} | {period} | "
        f"block length={block_length}"
    )

    print(f"Observations:          {result['n']}")
    print(f"Baseline MAE:          {result['baseline_mae']:.6f}")
    print(f"RF MAE:                {result['rf_mae']:.6f}")
    print(
        f"Observed MAE reduction:"
        f" {result['observed_reduction_pct']:+.2f}%"
    )

    print(
        "95% CI, MAE reduction: "
        f"[{result['reduction_ci_lower']:+.2f}%, "
        f"{result['reduction_ci_upper']:+.2f}%]"
    )

    print(
        "Mean error saving:    "
        f"{result['observed_mean_saving']:+.6f}"
    )

    print(
        "95% CI, mean saving:  "
        f"[{result['saving_ci_lower']:+.6f}, "
        f"{result['saving_ci_upper']:+.6f}]"
    )

    print(
        "Bootstrap P(reduction > 0): "
        f"{result['bootstrap_probability_positive']:.1%}"
    )


def main() -> None:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Walk-forward forecasts not found: {INPUT_PATH}"
        )

    data = pd.read_csv(
        INPUT_PATH,
        parse_dates=["trade_date"],
    )

    required_columns = {
        "underlying",
        "block",
        "trade_date",
        "baseline_absolute_error",
        "rf_absolute_error",
    }

    missing = required_columns - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    for underlying, group in data.groupby(
        "underlying"
    ):
        group = group.sort_values(
            "trade_date"
        ).reset_index(drop=True)

        periods = {
            "All observations": group,
            "Excluding block 5": group[
                group["block"] != 5
            ].reset_index(drop=True),
            "Block 5 only": group[
                group["block"] == 5
            ].reset_index(drop=True),
        }

        for period_name, subset in periods.items():
            baseline_errors = subset[
                "baseline_absolute_error"
            ].to_numpy(dtype=float)

            rf_errors = subset[
                "rf_absolute_error"
            ].to_numpy(dtype=float)

            for block_length in BLOCK_LENGTHS:
                if len(subset) < block_length:
                    continue

                result = moving_block_bootstrap(
                    baseline_errors=baseline_errors,
                    rf_errors=rf_errors,
                    block_length=block_length,
                    replicates=BOOTSTRAP_REPLICATES,
                    rng=rng,
                )

                print_result(
                    underlying=underlying,
                    period=period_name,
                    block_length=block_length,
                    result=result,
                )


if __name__ == "__main__":
    main()
