"""Run ML-guided, NSE-cost-aware Genetic Strategy Discovery on full walk-forward history."""

from dataclasses import asdict
from pathlib import Path

import pandas as pd

from optionlab.backtesting.costs import NSEOptionCostModel
from optionlab.optimisation.genetic_discovery import (
    DiscoveryConfig,
    chronological_split,
    evaluate_genome,
    genetic_search,
    make_expiry_lookup,
)


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = (
    ROOT
    / "data/processed/historical_options/"
    / "nifty_banknifty_2024-11-27_to_2026-11-27.csv"
)
FORECAST_DIR = ROOT / "data/processed/volatility_forecasts"
OUTPUT_DIR = ROOT / "data/processed/strategy_discovery"

UNDERLYING_MODELS = {
    "NIFTY": "Ensemble (HAR+HGB)",
    "BANKNIFTY": "GJR-GARCH(1,1)-t",
}


def load_market_data() -> pd.DataFrame:
    columns = [
        "trade_date", "underlying", "expiry_date", "actual_expiry_date",
        "strike", "option_type", "contract_symbol", "close", "volume",
        "lot_size", "underlying_price", "is_traded", "has_valid_ohlc",
    ]
    return pd.read_csv(DATA_PATH, usecols=columns)


def build_vol_signal_lookup(underlying: str, model_col: str) -> tuple[dict[tuple[str, str], float], set[str]]:
    path = FORECAST_DIR / f"{underlying.lower()}_walk_forward_5d_forecasts.csv"
    df = pd.read_csv(path, parse_dates=["trade_date"])
    df["day"] = df["trade_date"].dt.strftime("%Y-%m-%d")
    df["ratio"] = df[model_col] / df["ATM IV (Market)"]
    df = df.dropna(subset=["ratio"])

    sym = underlying.upper()
    lookup = {(row["day"], sym): float(row["ratio"]) for _, row in df.iterrows()}
    return lookup, set(df["day"])


def main() -> None:
    print("Loading historical option-chain data...")
    full_data = load_market_data()
    expiry_lookup = make_expiry_lookup(full_data)
    cost_model = NSEOptionCostModel()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_rows = []

    for underlying, model_col in UNDERLYING_MODELS.items():
        vol_lookup, valid_days = build_vol_signal_lookup(underlying, model_col)
        sym_data = full_data[
            full_data["underlying"].astype(str).str.upper().eq(underlying)
            & full_data["trade_date"].astype(str).str[:10].isin(valid_days)
        ].copy()

        train, val, test = chronological_split(sym_data, train_fraction=0.60, validation_fraction=0.20)
        val_cutoff = pd.to_datetime(val["trade_date"]).max().normalize()

        config = DiscoveryConfig(
            population_size=40,
            generations=20,
            elite_count=4,
            min_trades=12,
            enable_vol_regime=True,
            seed=20261211,
        )

        print(f"\n{'=' * 88}")
        print(
            f"{underlying} | Signal: {model_col} | "
            f"Dates: train={train['trade_date'].nunique()}, "
            f"val={val['trade_date'].nunique()}, test={test['trade_date'].nunique()}"
        )
        print(f"{'=' * 88}")

        best_genome, train_res, _ = genetic_search(
            train=train,
            expiry_lookup=expiry_lookup,
            config=config,
            vol_signal_lookup=vol_lookup,
            cost_model=cost_model,
        )

        val_res = evaluate_genome(
            best_genome, val, expiry_lookup, config,
            outcome_cutoff=val_cutoff, vol_signal_lookup=vol_lookup, cost_model=cost_model,
        )
        test_res = evaluate_genome(
            best_genome, test, expiry_lookup, config,
            outcome_cutoff=None, vol_signal_lookup=vol_lookup, cost_model=cost_model,
        )

        print("Discovered Genome:")
        print(
            f"  {best_genome.spread_type.value} | DTE=[{best_genome.min_dte}, {best_genome.max_dte}] | "
            f"Width<=₹{best_genome.max_width:.0f} (target {best_genome.target_width:.0f}) | "
            f"Vol/IV=[{best_genome.min_vol_iv_ratio:.2f}, {best_genome.max_vol_iv_ratio:.2f}] | "
            f"MaxLoss<=₹{best_genome.max_loss_per_lot:,.0f} | Rank={best_genome.ranking}"
        )

        for seg_name, res in (("TRAIN", train_res), ("VAL  ", val_res), ("TEST ", test_res)):
            print(
                f"  {seg_name} | trades={res.trades:3d} (purged={res.purged_trades:2d}) | "
                f"win={res.win_rate:5.1%} | meanRoR={res.mean_return_on_risk:+6.2%} | "
                f"DD={res.max_drawdown:.2f}R | netPnL=₹{res.total_pnl:+10,.0f}"
            )
            summary_rows.append(
                {
                    "underlying": underlying,
                    "signal_model": model_col,
                    "segment": seg_name.strip(),
                    **{k: (v.value if hasattr(v, "value") else v) for k, v in asdict(best_genome).items()},
                    **asdict(res),
                }
            )

    out_path = OUTPUT_DIR / "ml_genetic_discovery_summary.csv"
    pd.DataFrame(summary_rows).to_csv(out_path, index=False)
    print(f"\nSaved ML-GA discovery summary to:\n{out_path}")


if __name__ == "__main__":
    main()