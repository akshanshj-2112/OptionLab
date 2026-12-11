
"""Run an entry-time-selected single-date historical spread evaluation.

This is a baseline research experiment, not a full backtest.

Candidate selection uses only entry-date data:
- Daily close prices
- Entry-day contract volume
- Defined maximum loss per lot
- Maximum strike width

Expiry outcomes are reported after selection and are not used to rank trades.
Entry premiums use EOD closes; expiry uses an expiry-day underlying-price
proxy. Transaction costs and slippage are excluded.
"""

from pathlib import Path

import pandas as pd

from optionlab.strategies.candidate_generator import (
    generate_vertical_spreads,
)
from optionlab.strategies.historical_evaluation import (
    build_expiry_price_lookup,
    evaluate_candidate_on_historical_expiry,
)


DATA_PATH = Path(
    "data/processed/historical_options/"
    "nifty_banknifty_2024-11-27_to_2026-11-27.csv"
)

ENTRY_DATE = "2026-11-20"
EXPIRY_DATE = "2026-11-23"
UNDERLYING = "NIFTY"

MAX_SPREAD_WIDTH = 300.0
MAX_LOSS_PER_LOT = 10_000.0
MAX_RESULTS = 10


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    required_columns = [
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

    print("Loading required historical columns...")
    data = pd.read_csv(DATA_PATH, usecols=required_columns)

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

    # Restrict candidate generation to the entry-date chain.
    entry_chain = data[
        data["trade_date"].eq(ENTRY_DATE)
        & data["underlying"].eq(UNDERLYING)
        & data["expiry_date"].eq(EXPIRY_DATE)
    ].copy()

    print(f"\nEntry date: {ENTRY_DATE}")
    print(f"Underlying: {UNDERLYING}")
    print(f"Expiry date: {EXPIRY_DATE}")
    print(f"Rows in entry chain: {len(entry_chain):,}")

    if entry_chain.empty:
        raise ValueError(
            "No option-chain rows found for the selected entry date, "
            "underlying, and expiry."
        )

    candidates = generate_vertical_spreads(
        entry_chain,
        max_width=MAX_SPREAD_WIDTH,
    )

    print(f"Generated candidates: {len(candidates):,}")

    if not candidates:
        print("No valid spread candidates were generated.")
        return

    # Contract-level entry-day volume lookup.
    volume_lookup = (
        entry_chain
        .drop_duplicates("contract_symbol")
        .set_index("contract_symbol")["volume"]
        .to_dict()
    )

    screened_candidates = []

    for candidate in candidates:
        spread = candidate.spread

        long_volume = int(
            volume_lookup.get(candidate.long_contract_symbol, 0)
        )
        short_volume = int(
            volume_lookup.get(candidate.short_contract_symbol, 0)
        )

        # Both legs must have traded on the entry date.
        if long_volume <= 0 or short_volume <= 0:
            continue

        max_loss_per_lot = spread.max_loss * candidate.lot_size

        if max_loss_per_lot > MAX_LOSS_PER_LOT:
            continue

        screened_candidates.append(
            {
                "candidate": candidate,
                "spread_type": spread.spread_type.value,
                "option_type": candidate.option_type,
                "long_strike": spread.long_strike,
                "short_strike": spread.short_strike,
                "long_close": spread.long_premium,
                "short_close": spread.short_premium,
                "entry_amount_per_unit": spread.entry_amount,
                "width": spread.width,
                "long_volume": long_volume,
                "short_volume": short_volume,
                "min_leg_volume": min(long_volume, short_volume),
                "total_leg_volume": long_volume + short_volume,
                "max_loss_per_lot": max_loss_per_lot,
                "lot_size": candidate.lot_size,
            }
        )

    print(
        "Candidates passing entry-time screens: "
        f"{len(screened_candidates):,}"
    )

    if not screened_candidates:
        print(
            "No candidates passed the screens. "
            "Review MAX_LOSS_PER_LOT or MAX_SPREAD_WIDTH."
        )
        return

    # Entry-time ranking only:
    # 1. Higher minimum volume across the two legs
    # 2. Higher combined volume
    # 3. Lower maximum loss
    # 4. Narrower spread
    screened_candidates.sort(
        key=lambda row: (
            -row["min_leg_volume"],
            -row["total_leg_volume"],
            row["max_loss_per_lot"],
            row["width"],
        )
    )

    selected = screened_candidates[:MAX_RESULTS]

    print(f"Selected candidates: {len(selected):,}")
    print(
        "\nSelected by entry-time liquidity and risk criteria. "
        "Expiry P&L below is an outcome, not a selection input:"
    )

    results = []

    for rank, row in enumerate(selected, start=1):
        candidate = row["candidate"]

        try:
            historical_result = evaluate_candidate_on_historical_expiry(
                candidate,
                expiry_lookup,
            )
        except KeyError:
            # No matching expiry-day underlying-price proxy.
            continue

        evaluation = historical_result.evaluation

        results.append(
            {
                "entry_rank": rank,
                "spread_type": row["spread_type"],
                "option_type": row["option_type"],
                "long_strike": row["long_strike"],
                "short_strike": row["short_strike"],
                "long_close": row["long_close"],
                "short_close": row["short_close"],
                "min_leg_volume": row["min_leg_volume"],
                "max_loss_per_lot": row["max_loss_per_lot"],
                "expiry_underlying_proxy": (
                    evaluation.expiry_underlying_price
                ),
                "pnl_per_lot": evaluation.pnl_per_lot,
                "max_profit_per_lot": evaluation.max_profit_per_lot,
                "return_on_max_loss": evaluation.return_on_max_loss,
                "lot_size": row["lot_size"],
            }
        )

    if not results:
        print("Selected candidates had no matching expiry-day price.")
        return

    result_frame = pd.DataFrame(results)

    display_columns = [
        "entry_rank",
        "spread_type",
        "option_type",
        "long_strike",
        "short_strike",
        "long_close",
        "short_close",
        "min_leg_volume",
        "max_loss_per_lot",
        "expiry_underlying_proxy",
        "pnl_per_lot",
        "max_profit_per_lot",
        "return_on_max_loss",
        "lot_size",
    ]

    print(f"\nEvaluated selected candidates: {len(result_frame):,}")
    print(
        result_frame[display_columns]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
