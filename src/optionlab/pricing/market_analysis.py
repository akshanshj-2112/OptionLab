
"""Apply Black-Scholes pricing, Greeks, and IV to a historical option-chain slice."""

from math import nan
from typing import Any

import pandas as pd

from optionlab.pricing.black_scholes import black_scholes_price
from optionlab.pricing.greeks import black_scholes_greeks
from optionlab.pricing.implied_volatility import (
    implied_volatility_bisection,
)


REQUIRED_COLUMNS = (
    "trade_date",
    "underlying",
    "actual_expiry_date",
    "strike",
    "option_type",
    "close",
    "underlying_price",
    "volume",
    "lot_size",
    "is_traded",
    "has_valid_ohlc",
)


OUTPUT_COLUMNS = (
    "time_to_expiry_years",
    "implied_volatility",
    "bs_price",
    "close_minus_bs_price",
    "delta",
    "gamma",
    "theta",
    "vega",
    "rho",
    "analysis_status",
    "analysis_message",
)


def _is_true(value: Any) -> bool:
    """Safely interpret boolean-like values from a DataFrame."""
    if pd.isna(value):
        return False

    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}

    return bool(value)


def _as_float(value: Any) -> float | None:
    """Convert a value to float, returning None for invalid values."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None

    if pd.isna(number):
        return None

    return number


def _eligibility_reason(row: pd.Series) -> str | None:
    """Return a reason if the row should not be analyzed."""
    if not _is_true(row["is_traded"]):
        return "Contract was not traded."

    if not _is_true(row["has_valid_ohlc"]):
        return "Contract does not have valid OHLC data."

    volume = _as_float(row["volume"])
    if volume is None or volume <= 0:
        return "Volume must be positive."

    close = _as_float(row["close"])
    if close is None or close <= 0:
        return "Close price must be positive."

    spot = _as_float(row["underlying_price"])
    if spot is None or spot <= 0:
        return "Underlying price must be positive."

    strike = _as_float(row["strike"])
    if strike is None or strike <= 0:
        return "Strike must be positive."

    lot_size = _as_float(row["lot_size"])
    if lot_size is None or lot_size <= 0:
        return "Lot size must be positive."

    option_type = str(row["option_type"]).upper()
    if option_type not in {"CE", "PE", "CALL", "PUT"}:
        return "Option type must be CE, PE, CALL, or PUT."

    return None


def analyze_option_chain_slice(
    chain: pd.DataFrame,
    trade_date: str,
    underlying: str,
    risk_free_rate: float,
    dividend_yield: float = 0.0,
    iv_tolerance: float = 1e-6,
) -> pd.DataFrame:
    """
    Analyze one underlying on one trading date.

    Preserves all rows in the requested date/underlying slice.
    Ineligible contracts and IV failures receive an analysis status
    and message rather than being silently removed.

    Parameters
    ----------
    chain:
        Historical option-chain DataFrame.
    trade_date:
        Trading date in YYYY-MM-DD format.
    underlying:
        Underlying symbol, e.g. NIFTY or BANKNIFTY.
    risk_free_rate:
        Annual continuously compounded rate as a decimal.
    dividend_yield:
        Annual continuous dividend yield as a decimal.
    iv_tolerance:
        Price tolerance passed to the bisection IV solver.

    Returns
    -------
    pd.DataFrame
        Original selected rows plus pricing, Greeks, IV, and status columns.
    """
    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in chain.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Option-chain data is missing required columns: {missing_columns}"
        )

    requested_date = pd.Timestamp(trade_date).strftime("%Y-%m-%d")
    requested_underlying = underlying.strip().upper()

    date_mask = (
        chain["trade_date"]
        .astype(str)
        .str.slice(0, 10)
        .eq(requested_date)
    )

    underlying_mask = (
        chain["underlying"]
        .astype(str)
        .str.upper()
        .eq(requested_underlying)
    )

    result = chain.loc[date_mask & underlying_mask].copy()
    result = result.reset_index(drop=True)

    if result.empty:
        raise ValueError(
            f"No option-chain rows found for {requested_underlying} "
            f"on {requested_date}."
        )

    for column in OUTPUT_COLUMNS:
        if column in {"analysis_status", "analysis_message"}:
            result[column] = ""
        else:
            result[column] = nan

    for index, row in result.iterrows():
        reason = _eligibility_reason(row)

        if reason is not None:
            result.at[index, "analysis_status"] = "not_eligible"
            result.at[index, "analysis_message"] = reason
            continue

        trade_day = pd.to_datetime(
            row["trade_date"], errors="coerce"
        )
        expiry_day = pd.to_datetime(
            row["actual_expiry_date"], errors="coerce"
        )

        if pd.isna(trade_day) or pd.isna(expiry_day):
            result.at[index, "analysis_status"] = "not_eligible"
            result.at[index, "analysis_message"] = (
                "Trade date or actual expiry date is invalid."
            )
            continue

        trade_day = trade_day.normalize()
        expiry_day = expiry_day.normalize()

        days_to_expiry = (expiry_day - trade_day).days

        if days_to_expiry <= 0:
            result.at[index, "analysis_status"] = "not_eligible"
            result.at[index, "analysis_message"] = (
                "Contract has expired or expires on the trading date."
            )
            continue

        time_to_expiry = days_to_expiry / 365.0
        result.at[index, "time_to_expiry_years"] = time_to_expiry

        spot = float(row["underlying_price"])
        strike = float(row["strike"])
        market_price = float(row["close"])
        option_type = str(row["option_type"]).upper()

        try:
            implied_volatility = implied_volatility_bisection(
                market_price=market_price,
                spot=spot,
                strike=strike,
                time_to_expiry=time_to_expiry,
                risk_free_rate=risk_free_rate,
                option_type=option_type,
                dividend_yield=dividend_yield,
                tolerance=iv_tolerance,
            )

            model_price = black_scholes_price(
                spot=spot,
                strike=strike,
                time_to_expiry=time_to_expiry,
                volatility=implied_volatility,
                risk_free_rate=risk_free_rate,
                option_type=option_type,
                dividend_yield=dividend_yield,
            )

            greeks = black_scholes_greeks(
                spot=spot,
                strike=strike,
                time_to_expiry=time_to_expiry,
                volatility=implied_volatility,
                risk_free_rate=risk_free_rate,
                option_type=option_type,
                dividend_yield=dividend_yield,
            )

        except (ValueError, RuntimeError, OverflowError) as error:
            result.at[index, "analysis_status"] = "iv_failed"
            result.at[index, "analysis_message"] = str(error)
            continue

        result.at[index, "implied_volatility"] = implied_volatility
        result.at[index, "bs_price"] = model_price
        result.at[index, "close_minus_bs_price"] = (
            market_price - model_price
        )

        result.at[index, "delta"] = greeks.delta
        result.at[index, "gamma"] = greeks.gamma
        result.at[index, "theta"] = greeks.theta
        result.at[index, "vega"] = greeks.vega
        result.at[index, "rho"] = greeks.rho

        result.at[index, "analysis_status"] = "analyzed"
        result.at[index, "analysis_message"] = ""

    return result
