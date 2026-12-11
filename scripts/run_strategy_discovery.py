"""Run the defined-risk vertical spread discovery MVP."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import json

import pandas as pd

from optionlab.optimisation.genetic_discovery import (
    DiscoveryConfig,
    chronological_split,
    evaluate_genome,
    genetic_search,
    make_expiry_lookup,
)


DEFAULT_DATA = Path("data/processed/historical_options/nifty_banknifty_2024-11-27_to_2026-11-27.csv")
OUTPUT = Path("data/processed/strategy_discovery")
USE_COLUMNS = [
    "trade_date", "underlying", "expiry_date", "actual_expiry_date",
    "strike", "option_type", "contract_symbol", "close", "volume",
    "lot_size", "is_traded", "has_valid_ohlc", "underlying_price",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--underlying", default="NIFTY")
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--population", type=int, default=20)
    parser.add_argument("--generations", type=int, default=8)
    parser.add_argument("--max-dates", type=int, default=220, help="Use latest N dates for a practical first run; 0 means all dates.")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Directory for the JSON report.")
    args = parser.parse_args()
    if not args.data.exists():
        raise FileNotFoundError(args.data)
    print(f"Loading {args.data} …")
    full_data = pd.read_csv(args.data, usecols=USE_COLUMNS, parse_dates=["trade_date", "expiry_date", "actual_expiry_date"])
    full_data = full_data[full_data.underlying.eq(args.underlying)].copy()
    # Keep future expiry observations available for held-out labels even when
    # entry dates are limited for a quick run. Entry selection never sees them.
    lookup = make_expiry_lookup(full_data)
    data = full_data.copy()
    dates = sorted(data.trade_date.dt.normalize().unique())
    if args.max_dates and len(dates) > args.max_dates:
        dates = dates[-args.max_dates:]
        data = data[data.trade_date.dt.normalize().isin(dates)].copy()
    if len(dates) < 15:
        raise ValueError("Too few dates; need at least 15 for a useful split.")
    train, validation, test = chronological_split(data)
    # The same point-in-time expiry lookup is used, but evaluate_genome clips
    # each segment's labels at that segment's final entry date.
    config = DiscoveryConfig(population_size=args.population, generations=args.generations, seed=args.seed, min_trades=5)
    print(f"{args.underlying}: {len(dates)} dates; train={train.trade_date.nunique()}, validation={validation.trade_date.nunique()}, test={test.trade_date.nunique()}; seed={args.seed}")
    genome, train_result, history = genetic_search(train, lookup, config)
    validation_result = evaluate_genome(
        genome, validation, lookup, config,
        outcome_cutoff=pd.Timestamp(validation.trade_date.max()).normalize(),
    )
    test_result = evaluate_genome(
        genome, test, lookup, config,
        outcome_cutoff=pd.Timestamp(test.trade_date.max()).normalize(),
    )
    result = {
        "method": "genetic_strategy_discovery",
        "underlying": args.underlying,
        "seed": args.seed,
        "split_dates": {
            "train_start": str(train.trade_date.min().date()), "train_end": str(train.trade_date.max().date()),
            "validation_start": str(validation.trade_date.min().date()), "validation_end": str(validation.trade_date.max().date()),
            "test_start": str(test.trade_date.min().date()), "test_end": str(test.trade_date.max().date()),
        },
        "genome": {**asdict(genome), "spread_type": genome.spread_type.value},
        "metrics": {"train": asdict(train_result), "validation": asdict(validation_result), "test": asdict(test_result)},
        "ga_history": history,
        "limitations": [
            "Entry premiums use daily close, not guaranteed executable bid/ask prices.",
            "Expiry underlying uses the existing expiry-day underlying-price proxy, not official settlement.",
            "Brokerage, taxes, slippage, margin constraints and market impact are omitted.",
            "This MVP searches a single vertical spread per entry date; it is not a portfolio allocator.",
        ],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    out = args.output / f"{args.underlying.lower()}_ga_discovery_seed_{args.seed}.json"
    out.write_text(json.dumps(result, indent=2, default=float))
    print("Selected rule:", json.dumps(result["genome"], indent=2))
    for name, metrics in result["metrics"].items():
        print(f"{name:10s}: eligible={metrics['eligible_entries']:3d} selected={metrics['trades']:3d} purged={metrics['purged_trades']:3d} missing_expiry={metrics['missing_expiry_prices']:3d} mean_R={metrics['mean_return_on_risk']: .4f} win={metrics['win_rate']:.1%} downside={metrics['downside_deviation']:.4f} max_DD_R={metrics['max_drawdown']:.4f} P&L/lot=₹{metrics['total_pnl']:,.0f}")
    print(f"Saved report: {out}")


if __name__ == "__main__":
    main()
