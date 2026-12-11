"""Leakage-free HAR-RV and option-chain IV feature engine (annualized units)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from optionlab.pricing.market_analysis import analyze_option_chain_slice


TRADING_DAYS_PER_YEAR = 252.0

PRICE_FEATURE_COLUMNS = [
    "return_1d",
    "abs_return_1d",
    "rv_5d",
    "rv_10d",
    "rv_20d",
    "rv_60d",
    "downside_rv_20d",
    "ewma_vol_94",
    "rv_ratio_5d_20d",
    "momentum_5d",
    "momentum_20d",
]

OPTION_FEATURE_COLUMNS = [
    "atm_iv",
    "iv_skew",
    "iv_term_slope",
    "log_pcr_volume",
    "iv_rv20_ratio",
    "iv_rv5_ratio",
    "iv_change_5d",
    "iv_rank_60d",
]

ALL_FEATURE_COLUMNS = PRICE_FEATURE_COLUMNS + OPTION_FEATURE_COLUMNS


def compute_price_features(daily_prices: pd.DataFrame) -> pd.DataFrame:
    """Compute past-only HAR-RV, EWMA, and downside semi-vol features.

    Expects columns: ['trade_date', 'underlying_price'] sorted chronologically.
    All volatility outputs are annualized decimals.
    """
    df = daily_prices[["trade_date", "underlying_price"]].copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce").dt.normalize()
    df["underlying_price"] = pd.to_numeric(df["underlying_price"], errors="coerce")
    df = df.dropna(subset=["trade_date", "underlying_price"])
    df = df[df["underlying_price"] > 0].sort_values("trade_date").reset_index(drop=True)

    log_ret = np.log(df["underlying_price"] / df["underlying_price"].shift(1))
    sq_ret = log_ret.pow(2)

    df["return_1d"] = log_ret
    df["abs_return_1d"] = log_ret.abs() * np.sqrt(TRADING_DAYS_PER_YEAR)

    for window in (5, 10, 20, 60):
        df[f"rv_{window}d"] = np.sqrt(
            sq_ret.rolling(window).mean() * TRADING_DAYS_PER_YEAR
        )

    neg_sq_ret = np.minimum(log_ret, 0.0) ** 2
    df["downside_rv_20d"] = np.sqrt(
        neg_sq_ret.rolling(20).mean() * TRADING_DAYS_PER_YEAR
    )

    ewma_var = sq_ret.ewm(alpha=1.0 - 0.94, adjust=False).mean()
    df["ewma_vol_94"] = np.sqrt(ewma_var * TRADING_DAYS_PER_YEAR)

    df["rv_ratio_5d_20d"] = df["rv_5d"] / df["rv_20d"]
    df["momentum_5d"] = df["underlying_price"].pct_change(5)
    df["momentum_20d"] = df["underlying_price"].pct_change(20)

    return df.replace([np.inf, -np.inf], np.nan)


def add_annualized_rv_targets(
    df: pd.DataFrame,
    horizons: tuple[int, ...] = (5, 10, 20),
) -> pd.DataFrame:
    """Add annualized future realized volatility targets from t+1..t+h."""
    out = df.copy()
    log_ret = out["return_1d"]

    for horizon in horizons:
        if horizon < 1:
            raise ValueError("Each horizon must be at least 1.")
        future_sq = pd.Series(0.0, index=out.index, dtype=float)
        for step in range(1, horizon + 1):
            future_sq = future_sq + log_ret.shift(-step).pow(2)
        out[f"target_rv_{horizon}d"] = np.sqrt(
            (future_sq / float(horizon)) * TRADING_DAYS_PER_YEAR
        )

    return out


def _extract_single_expiry_iv_stats(
    expiry_chain: pd.DataFrame,
    trade_date: pd.Timestamp,
    underlying: str,
    spot: float,
    *,
    risk_free_rate: float = 0.065,
    min_iv: float = 0.05,
    max_iv: float = 0.80,
) -> dict[str, float]:
    """Compute ATM IV, OTM put/call IVs, skew, and PCR for one expiry slice."""
    # Pre-filter to +/- 6% moneyness so IV solving stays fast and clean.
    near = expiry_chain[
        ((expiry_chain["strike"] / spot - 1.0).abs() <= 0.06)
        & expiry_chain["close"].ge(2.0)
        & expiry_chain["volume"].gt(0)
    ].copy()

    if near.empty:
        return {
            "atm_iv": np.nan,
            "otm_put_iv": np.nan,
            "otm_call_iv": np.nan,
            "iv_skew": np.nan,
            "log_pcr_volume": np.nan,
        }

    analyzed = analyze_option_chain_slice(
        chain=near,
        trade_date=trade_date.strftime("%Y-%m-%d"),
        underlying=underlying.upper(),
        risk_free_rate=risk_free_rate,
    )
    analyzed = analyzed[
        ["contract_symbol", "analysis_status", "implied_volatility"]
    ].drop_duplicates("contract_symbol")

    merged = near.merge(
        analyzed,
        on="contract_symbol",
        how="left",
        validate="many_to_one",
    )

    valid = merged[
        merged["analysis_status"].eq("analyzed")
        & merged["implied_volatility"].between(min_iv, max_iv)
    ].copy()

    if valid.empty:
        return {
            "atm_iv": np.nan,
            "otm_put_iv": np.nan,
            "otm_call_iv": np.nan,
            "iv_skew": np.nan,
            "log_pcr_volume": np.nan,
        }

    valid["moneyness"] = valid["strike"] / spot - 1.0
    valid["abs_moneyness"] = valid["moneyness"].abs()

    atm_slice = valid[valid["abs_moneyness"] <= 0.015]
    if atm_slice.empty:
        min_dist = valid["abs_moneyness"].min()
        atm_slice = valid[valid["abs_moneyness"] <= min_dist + 0.005]
    atm_iv = float(atm_slice["implied_volatility"].median())

    otm_puts = valid[
        valid["option_type"].eq("PE")
        & valid["moneyness"].between(-0.05, -0.015)
    ]
    otm_calls = valid[
        valid["option_type"].eq("CE")
        & valid["moneyness"].between(0.015, 0.05)
    ]

    otm_put_iv = (
        float(otm_puts["implied_volatility"].median())
        if not otm_puts.empty
        else np.nan
    )
    otm_call_iv = (
        float(otm_calls["implied_volatility"].median())
        if not otm_calls.empty
        else np.nan
    )
    iv_skew = (
        otm_put_iv - otm_call_iv
        if np.isfinite(otm_put_iv) and np.isfinite(otm_call_iv)
        else np.nan
    )

    pe_vol = float(expiry_chain.loc[expiry_chain["option_type"].eq("PE"), "volume"].sum())
    ce_vol = float(expiry_chain.loc[expiry_chain["option_type"].eq("CE"), "volume"].sum())
    log_pcr = float(np.log(pe_vol / ce_vol)) if pe_vol > 0 and ce_vol > 0 else np.nan

    return {
        "atm_iv": atm_iv,
        "otm_put_iv": otm_put_iv,
        "otm_call_iv": otm_call_iv,
        "iv_skew": iv_skew,
        "log_pcr_volume": log_pcr,
    }


def extract_daily_option_features(
    market_data: pd.DataFrame,
    underlying: str,
    *,
    min_front_dte: int = 5,
    risk_free_rate: float = 0.065,
) -> pd.DataFrame:
    """Extract daily ATM IV, skew, term-structure slope, and PCR from option chains."""
    sym = underlying.upper()
    sub = market_data[market_data["underlying"].astype(str).str.upper().eq(sym)].copy()
    if sub.empty:
        raise ValueError(f"No option-chain rows found for {sym}.")

    sub["trade_date"] = pd.to_datetime(sub["trade_date"], errors="coerce").dt.normalize()
    sub["actual_expiry_date"] = pd.to_datetime(
        sub["actual_expiry_date"], errors="coerce"
    ).dt.normalize()
    sub["option_type"] = sub["option_type"].astype(str).str.upper()

    rows: list[dict[str, object]] = []

    for trade_date, day_chain in sub.groupby("trade_date", sort=True):
        spots = pd.to_numeric(day_chain["underlying_price"], errors="coerce").dropna()
        if spots.empty:
            continue
        spot = float(spots.median())
        if not np.isfinite(spot) or spot <= 0:
            continue

        expiries = (
            day_chain["actual_expiry_date"]
            .dropna()
            .drop_duplicates()
            .sort_values()
        )
        dtes = (expiries - trade_date).dt.days
        front_candidates = expiries[dtes >= min_front_dte]
        if front_candidates.empty:
            front_candidates = expiries[dtes >= 2]
        if front_candidates.empty:
            continue

        front_expiry = pd.Timestamp(front_candidates.iloc[0])
        front_chain = day_chain[day_chain["actual_expiry_date"].eq(front_expiry)]

        front_stats = _extract_single_expiry_iv_stats(
            front_chain,
            trade_date,
            sym,
            spot,
            risk_free_rate=risk_free_rate,
        )

        next_atm_iv = np.nan
        if len(front_candidates) >= 2:
            next_expiry = pd.Timestamp(front_candidates.iloc[1])
            next_chain = day_chain[day_chain["actual_expiry_date"].eq(next_expiry)]
            next_stats = _extract_single_expiry_iv_stats(
                next_chain,
                trade_date,
                sym,
                spot,
                risk_free_rate=risk_free_rate,
            )
            next_atm_iv = next_stats["atm_iv"]

        atm_iv = front_stats["atm_iv"]
        term_slope = (
            next_atm_iv - atm_iv
            if np.isfinite(next_atm_iv) and np.isfinite(atm_iv)
            else np.nan
        )

        rows.append(
            {
                "trade_date": trade_date,
                "underlying": sym,
                "underlying_price": spot,
                "front_dte": int((front_expiry - trade_date).days),
                "atm_iv": atm_iv,
                "iv_skew": front_stats["iv_skew"],
                "next_atm_iv": next_atm_iv,
                "iv_term_slope": term_slope,
                "log_pcr_volume": front_stats["log_pcr_volume"],
            }
        )

    return pd.DataFrame(rows).sort_values("trade_date").reset_index(drop=True)


def build_enriched_volatility_dataset(
    market_data: pd.DataFrame,
    underlying: str,
    *,
    horizons: tuple[int, ...] = (5, 10, 20),
    risk_free_rate: float = 0.065,
) -> pd.DataFrame:
    """Build the full annualized HAR-RV + option-chain IV feature dataset."""
    option_daily = extract_daily_option_features(
        market_data,
        underlying=underlying,
        risk_free_rate=risk_free_rate,
    )
    price_features = compute_price_features(
        option_daily[["trade_date", "underlying_price"]]
    )

    merged = price_features.merge(
        option_daily.drop(columns=["underlying_price"]),
        on="trade_date",
        how="inner",
        validate="one_to_one",
    )

    merged["iv_rv20_ratio"] = merged["atm_iv"] / merged["rv_20d"]
    merged["iv_rv5_ratio"] = merged["atm_iv"] / merged["rv_5d"]
    merged["iv_change_5d"] = merged["atm_iv"] - merged["atm_iv"].shift(5)
    merged["iv_rank_60d"] = merged["atm_iv"].rolling(60, min_periods=20).apply(
        lambda vals: float(np.mean(vals <= vals[-1])),
        raw=True,
    )

    merged = add_annualized_rv_targets(merged, horizons=horizons)
    return merged.replace([np.inf, -np.inf], np.nan)