
"""Compare a liquidity baseline with candidate-level volatility selection.

Exploratory single-date research experiment.

Both methods use the same screened candidate universe.
Selection uses entry-date data only. Expiry outcomes are evaluated afterward.

Limitations:
- EOD close premiums are not guaranteed executable prices.
- Expiry underlying price is a proxy.
- Transaction costs and slippage are excluded.
- The forecast horizon and spread holding period are not perfectly aligned.
- The volatility score is a heuristic, not expected profit.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from optionlab.pricing.market_analysis import analyze_option_chain_slice
from optionlab.strategies.candidate_generator import (
    generate_vertical_spreads,
)
from optionlab.strategies.historical_evaluation import (
    build_expiry_price_lookup,
    evaluate_candidate_on_historical_expiry,
)
from optionlab.strategies.vertical_spreads import SpreadType
from optionlab.volatility.entry_forecast import (
    forecast_volatility_at_date,
)


DATA_PATH = Path(
    "data/processed/historical_options/"
    "nifty_banknifty_2024-11-27_to_2026-11-27.csv"
)

ENTRY_DATE = "2026-11-20"
EXPIRY_DATE = "2026-11-23"
UNDERLYING = "NIFTY"

RISK_FREE_RATE = 0.065

MAX_SPREAD_WIDTH = 300.0
MAX_LOSS_PER_LOT = 10_000.0
MAX_RESULTS = 10

# Provisional research screens. Test sensitivity later.
MAX_MONEYNESS_DISTANCE = 0.05
MIN_LEG_VOLUME = 1_000
MIN_LEG_PREMIUM = 5.0
MIN_IV = 0.05
MAX_IV = 0.80

DEBIT_SPREADS = {
    SpreadType.BULL_CALL,
    SpreadType.BEAR_PUT,
}

CREDIT_SPREADS = {
    SpreadType.BEAR_CALL,
    SpreadType.BULL_PUT,
}


def load_data() -> pd.DataFrame:
    """Load columns needed for the experiment."""
    columns = [
        "trade_date",
        "underlying",
        "expiry_date",
        "actual_expiry_date",
        "strike",
        "option_type",
        "contract_symbol",
        "close",
        "volume",
        "lot_size",
        "is_traded",
        "has_valid_ohlc",
        "underlying_price",
    ]

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    return pd.read_csv(DATA_PATH, usecols=columns)


def get_entry_spot(entry_chain: pd.DataFrame) -> float:
    """Get the entry-date underlying price from the option chain."""
    prices = entry_chain["underlying_price"].dropna().unique()

    if len(prices) != 1:
        raise ValueError(
            f"Expected one underlying price, found {len(prices)}."
        )

    spot = float(prices[0])

    if spot <= 0:
        raise ValueError("Underlying price must be positive.")

    return spot


def get_atm_implied_volatility(
    analyzed_chain: pd.DataFrame,
    spot: float,
) -> float:
    """Calculate a median near-ATM IV reference."""
    eligible = analyzed_chain[
        analyzed_chain["analysis_status"].eq("analyzed")
        & analyzed_chain["implied_volatility"].between(MIN_IV, MAX_IV)
    ].copy()

    eligible["moneyness_distance"] = (
        eligible["strike"] / spot - 1.0
    ).abs()

    near_atm = eligible[
        eligible["moneyness_distance"].le(0.02)
    ]

    if near_atm.empty:
        raise ValueError("No valid near-ATM IV estimates.")

    return float(near_atm["implied_volatility"].median())


def liquidity_sort(rows: list[dict]) -> list[dict]:
    """Rank candidates using entry-time liquidity and risk."""
    return sorted(
        rows,
        key=lambda row: (
            -row["min_leg_volume"],
            -row["total_leg_volume"],
            row["max_loss_per_lot"],
            row["width"],
        ),
    )


def pair_key(row: dict) -> tuple:
    """Identify a strike pair regardless of spread direction."""
    return (
        row["option_type"],
        min(row["long_strike"], row["short_strike"]),
        max(row["long_strike"], row["short_strike"]),
    )


def deduplicate_strike_pairs(
    rows: list[dict],
) -> list[dict]:
    """Keep at most one direction for each option strike pair."""
    selected = []
    seen = set()

    for row in rows:
        key = pair_key(row)

        if key in seen:
            continue

        seen.add(key)
        selected.append(row)

    return selected


def screen_candidates(
    candidates,
    entry_chain: pd.DataFrame,
    iv_lookup: dict[str, float],
    spot: float,
) -> list[dict]:
    """Apply common moneyness, liquidity, risk, and IV screens."""
    volume_lookup = (
        entry_chain
        .drop_duplicates("contract_symbol")
        .set_index("contract_symbol")["volume"]
        .to_dict()
    )

    premium_lookup = (
        entry_chain
        .drop_duplicates("contract_symbol")
        .set_index("contract_symbol")["close"]
        .to_dict()
    )

    screened = []

    for candidate in candidates:
        spread = candidate.spread

        long_strike = float(spread.long_strike)
        short_strike = float(spread.short_strike)

        # Both strikes must be reasonably close to entry spot.
        long_moneyness = abs(long_strike / spot - 1.0)
        short_moneyness = abs(short_strike / spot - 1.0)

        if (
            long_moneyness > MAX_MONEYNESS_DISTANCE
            or short_moneyness > MAX_MONEYNESS_DISTANCE
        ):
            continue

        long_volume = int(
            volume_lookup.get(candidate.long_contract_symbol, 0)
        )
        short_volume = int(
            volume_lookup.get(candidate.short_contract_symbol, 0)
        )

        if (
            long_volume < MIN_LEG_VOLUME
            or short_volume < MIN_LEG_VOLUME
        ):
            continue

        long_premium = float(
            premium_lookup.get(candidate.long_contract_symbol, 0.0)
        )
        short_premium = float(
            premium_lookup.get(candidate.short_contract_symbol, 0.0)
        )

        if (
            long_premium < MIN_LEG_PREMIUM
            or short_premium < MIN_LEG_PREMIUM
        ):
            continue

        max_loss_per_lot = spread.max_loss * candidate.lot_size

        if max_loss_per_lot <= 0:
            continue

        if max_loss_per_lot > MAX_LOSS_PER_LOT:
            continue

        long_iv = iv_lookup.get(candidate.long_contract_symbol)
        short_iv = iv_lookup.get(candidate.short_contract_symbol)

        if long_iv is None or short_iv is None:
            continue

        if not (
            MIN_IV <= long_iv <= MAX_IV
            and MIN_IV <= short_iv <= MAX_IV
        ):
            continue

        spread_avg_iv = (long_iv + short_iv) / 2.0

        screened.append(
            {
                "candidate": candidate,
                "spread_type": spread.spread_type.value,
                "spread_type_enum": spread.spread_type,
                "option_type": candidate.option_type,
                "long_strike": long_strike,
                "short_strike": short_strike,
                "long_close": spread.long_premium,
                "short_close": spread.short_premium,
                "width": spread.width,
                "long_volume": long_volume,
                "short_volume": short_volume,
                "min_leg_volume": min(long_volume, short_volume),
                "total_leg_volume": long_volume + short_volume,
                "max_loss_per_lot": max_loss_per_lot,
                "lot_size": candidate.lot_size,
                "long_iv": long_iv,
                "short_iv": short_iv,
                "spread_avg_iv": spread_avg_iv,
                "max_moneyness_distance": max(
                    long_moneyness,
                    short_moneyness,
                ),
            }
        )

    return screened


def calculate_volatility_edge(
    row: dict,
    forecast_volatility: float,
) -> float:
    """Score the relative volatility signal for a spread.

    Debit spreads receive positive scores when forecast volatility
    exceeds their average leg IV.

    Credit spreads receive positive scores when average leg IV
    exceeds forecast volatility.

    This score does not estimate direction or expected rupee profit.
    """
    spread_type = row["spread_type_enum"]
    spread_iv = row["spread_avg_iv"]

    if spread_type in DEBIT_SPREADS:
        return forecast_volatility - spread_iv

    if spread_type in CREDIT_SPREADS:
        return spread_iv - forecast_volatility

    return float("-inf")


def evaluate_selected(
    selected: list[dict],
    expiry_lookup: dict,
    selection_method: str,
) -> pd.DataFrame:
    """Evaluate expiry outcomes after selection."""
    results = []

    for rank, row in enumerate(selected, start=1):
        candidate = row["candidate"]

        try:
            historical_result = evaluate_candidate_on_historical_expiry(
                candidate,
                expiry_lookup,
            )
        except KeyError:
            continue

        evaluation = historical_result.evaluation

        results.append(
            {
                "selection_method": selection_method,
                "entry_rank": rank,
                "spread_type": row["spread_type"],
                "option_type": row["option_type"],
                "long_strike": row["long_strike"],
                "short_strike": row["short_strike"],
                "spread_avg_iv": row["spread_avg_iv"],
                "volatility_edge": row.get(
                    "volatility_edge",
                    np.nan,
                ),
                "min_leg_volume": row["min_leg_volume"],
                "max_moneyness_distance": (
                    row["max_moneyness_distance"]
                ),
                "max_loss_per_lot": row["max_loss_per_lot"],
                "expiry_underlying_proxy": (
                    evaluation.expiry_underlying_price
                ),
                "pnl_per_lot": evaluation.pnl_per_lot,
                "lot_size": row["lot_size"],
            }
        )

    return pd.DataFrame(results)


def print_summary(results: pd.DataFrame) -> None:
    """Print aggregate outcome metrics."""
    if results.empty:
        print("No candidates could be evaluated.")
        return

    total_pnl = float(results["pnl_per_lot"].sum())
    total_max_loss = float(results["max_loss_per_lot"].sum())

    aggregate_return = (
        total_pnl / total_max_loss
        if total_max_loss > 0
        else np.nan
    )

    print(f"Evaluated trades: {len(results)}")
    print(f"Total P&L per lot: ₹{total_pnl:,.2f}")
    print(f"Mean P&L per lot:  ₹{results['pnl_per_lot'].mean():,.2f}")
    print(f"Win rate:          {results['pnl_per_lot'].gt(0).mean():.1%}")
    print(f"Total max loss:    ₹{total_max_loss:,.2f}")
    print(f"Aggregate return:  {aggregate_return:.2%}")


def main() -> None:
    print("Loading historical option data...")
    data = load_data()

    print("\nForecasting volatility as of entry date...")
    forecast_result = forecast_volatility_at_date(
        data=data,
        underlying=UNDERLYING,
        forecast_date=ENTRY_DATE,
        forecast_horizon=1,
    )

    forecast_volatility = forecast_result.forecast

    print(f"Underlying: {UNDERLYING}")
    print(f"Entry date: {ENTRY_DATE}")
    print(f"Forecast volatility: {forecast_volatility:.4f}")
    print(
        "Training target end date: "
        f"{forecast_result.training_target_end_date}"
    )

    expiry_lookup = build_expiry_price_lookup(
        data[
            [
                "trade_date",
                "underlying",
                "actual_expiry_date",
                "underlying_price",
            ]
        ]
    )

    entry_chain = data[
        data["trade_date"].astype(str).str[:10].eq(ENTRY_DATE)
        & data["underlying"].eq(UNDERLYING)
        & data["expiry_date"].astype(str).str[:10].eq(EXPIRY_DATE)
    ].copy()

    if entry_chain.empty:
        raise ValueError("No matching entry-date option chain found.")

    spot = get_entry_spot(entry_chain)

    print(f"\nEntry chain rows: {len(entry_chain):,}")
    print(f"Entry spot: {spot:,.2f}")

    print("\nCalculating entry-date implied volatility...")
    analyzed_chain = analyze_option_chain_slice(
        chain=entry_chain,
        trade_date=ENTRY_DATE,
        underlying=UNDERLYING,
        risk_free_rate=RISK_FREE_RATE,
    )

    atm_iv = get_atm_implied_volatility(
        analyzed_chain,
        spot,
    )

    print(f"ATM implied volatility: {atm_iv:.4f}")
    print(f"Forecast / ATM IV:      {forecast_volatility / atm_iv:.3f}")

    valid_iv = analyzed_chain[
        analyzed_chain["analysis_status"].eq("analyzed")
    ].copy()

    iv_lookup = (
        valid_iv
        .drop_duplicates("contract_symbol")
        .set_index("contract_symbol")["implied_volatility"]
        .to_dict()
    )

    candidates = generate_vertical_spreads(
        entry_chain,
        max_width=MAX_SPREAD_WIDTH,
    )

    print(f"\nGenerated candidates: {len(candidates):,}")

    screened = screen_candidates(
        candidates=candidates,
        entry_chain=entry_chain,
        iv_lookup=iv_lookup,
        spot=spot,
    )

    print(f"Candidates passing common screens: {len(screened):,}")

    if not screened:
        print("No candidates passed the common screens.")
        return

    # Common candidate universe for both selection methods.
    # Baseline ranks by liquidity and risk.
    baseline_pool = deduplicate_strike_pairs(
        liquidity_sort(screened)
    )

    baseline_selected = baseline_pool[:MAX_RESULTS]

    # ML ranks candidates by the volatility signal.
    ml_pool = []

    for row in screened:
        edge = calculate_volatility_edge(
            row,
            forecast_volatility,
        )

        if edge <= 0:
            continue

        row["volatility_edge"] = edge
        ml_pool.append(row)

    ml_pool.sort(
        key=lambda row: (
            -row["volatility_edge"],
            -row["min_leg_volume"],
            -row["total_leg_volume"],
            row["max_loss_per_lot"],
        )
    )

    ml_pool = deduplicate_strike_pairs(ml_pool)

    matched_count = min(
        len(baseline_selected),
        len(ml_pool),
        MAX_RESULTS,
    )

    baseline_selected = baseline_selected[:matched_count]
    ml_selected = ml_pool[:matched_count]

    print(f"Baseline unique strike pairs: {len(baseline_pool)}")
    print(f"ML positive-edge candidates:  {len(ml_pool)}")
    print(f"Matched selected count:      {matched_count}")

    if matched_count == 0:
        print("No matched candidates available for comparison.")
        return

    baseline_results = evaluate_selected(
        baseline_selected,
        expiry_lookup,
        "Liquidity baseline",
    )

    ml_results = evaluate_selected(
        ml_selected,
        expiry_lookup,
        "Candidate-level ML",
    )

    combined = pd.concat(
        [baseline_results, ml_results],
        ignore_index=True,
    )

    print("\n=== Liquidity baseline ===")
    print_summary(baseline_results)

    print("\n=== Candidate-level ML selection ===")
    print_summary(ml_results)

    display_columns = [
        "selection_method",
        "entry_rank",
        "spread_type",
        "option_type",
        "long_strike",
        "short_strike",
        "spread_avg_iv",
        "volatility_edge",
        "min_leg_volume",
        "max_moneyness_distance",
        "max_loss_per_lot",
        "pnl_per_lot",
    ]

    print("\nSelected candidate outcomes:")
    print(combined[display_columns].to_string(index=False))

    output_path = Path(
        "data/processed/volatility_forecasts/"
        f"{UNDERLYING.lower()}_ml_strategy_selection_{ENTRY_DATE}.csv"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_path, index=False)

    print(f"\nSaved results to: {output_path}")


if __name__ == "__main__":
    main()
