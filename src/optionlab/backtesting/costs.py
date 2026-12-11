"""NSE equity/index options transaction cost and slippage model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal


Side = Literal["BUY", "SELL"]


@dataclass(frozen=True)
class NSEOptionCostModel:
    """Transaction cost and slippage parameters for NSE options.

    Defaults reflect post-April 1, 2026 Indian statutory rates (Budget 2026)
    and flat ₹20/order discount brokerage.
    """

    brokerage_per_order: float = 20.0
    stt_sell_rate: float = 0.0015          # 0.15% on sell premium
    stt_exercise_rate: float = 0.0015      # 0.15% on ITM intrinsic value at expiry
    exchange_txn_rate: float = 0.0003553   # 0.03553% NSE options txn fee on premium
    sebi_fee_rate: float = 0.000001        # ₹10 per crore (0.0001%) on premium
    stamp_duty_buy_rate: float = 0.00003   # 0.003% on buy premium
    gst_rate: float = 0.18                 # 18% on brokerage + exchange + SEBI
    slippage_bps: float = 25.0             # 25 bps (0.25%) of premium per leg

    def __post_init__(self) -> None:
        for field_name in (
            "brokerage_per_order",
            "stt_sell_rate",
            "stt_exercise_rate",
            "exchange_txn_rate",
            "sebi_fee_rate",
            "stamp_duty_buy_rate",
            "gst_rate",
            "slippage_bps",
        ):
            if getattr(self, field_name) < 0:
                raise ValueError(f"{field_name} must be non-negative.")

    @classmethod
    def zero(cls) -> NSEOptionCostModel:
        """Return a frictionless cost model for gross-vs-net comparisons."""
        return cls(
            brokerage_per_order=0.0,
            stt_sell_rate=0.0,
            stt_exercise_rate=0.0,
            exchange_txn_rate=0.0,
            sebi_fee_rate=0.0,
            stamp_duty_buy_rate=0.0,
            gst_rate=0.0,
            slippage_bps=0.0,
        )


@dataclass(frozen=True)
class CostBreakdown:
    """Itemized execution costs in INR."""

    brokerage: float = 0.0
    stt: float = 0.0
    exchange_txn_fee: float = 0.0
    sebi_fee: float = 0.0
    stamp_duty: float = 0.0
    gst: float = 0.0
    slippage: float = 0.0

    @property
    def statutory_and_brokerage(self) -> float:
        return (
            self.brokerage
            + self.stt
            + self.exchange_txn_fee
            + self.sebi_fee
            + self.stamp_duty
            + self.gst
        )

    @property
    def total_cost(self) -> float:
        return self.statutory_and_brokerage + self.slippage

    def __add__(self, other: CostBreakdown) -> CostBreakdown:
        if not isinstance(other, CostBreakdown):
            return NotImplemented
        return CostBreakdown(
            brokerage=self.brokerage + other.brokerage,
            stt=self.stt + other.stt,
            exchange_txn_fee=self.exchange_txn_fee + other.exchange_txn_fee,
            sebi_fee=self.sebi_fee + other.sebi_fee,
            stamp_duty=self.stamp_duty + other.stamp_duty,
            gst=self.gst + other.gst,
            slippage=self.slippage + other.slippage,
        )


def calculate_option_order_cost(
    premium: float,
    quantity: int,
    side: Side,
    cost_model: NSEOptionCostModel = NSEOptionCostModel(),
    *,
    orders: int = 1,
) -> CostBreakdown:
    """Calculate itemized costs for executing one option leg on NSE."""
    if premium < 0:
        raise ValueError("premium must be non-negative.")
    if quantity <= 0:
        raise ValueError("quantity must be positive.")
    if orders < 1:
        raise ValueError("orders must be at least 1.")

    normalized_side = side.upper()
    if normalized_side not in ("BUY", "SELL"):
        raise ValueError(f"side must be 'BUY' or 'SELL', got {side!r}.")

    turnover = float(premium) * int(quantity)
    brokerage = cost_model.brokerage_per_order * orders
    exchange_txn_fee = turnover * cost_model.exchange_txn_rate
    sebi_fee = turnover * cost_model.sebi_fee_rate

    if normalized_side == "BUY":
        stt = 0.0
        stamp_duty = turnover * cost_model.stamp_duty_buy_rate
    else:
        stt = turnover * cost_model.stt_sell_rate
        stamp_duty = 0.0

    gst = cost_model.gst_rate * (brokerage + exchange_txn_fee + sebi_fee)
    slippage = turnover * (cost_model.slippage_bps / 10_000.0)

    return CostBreakdown(
        brokerage=brokerage,
        stt=stt,
        exchange_txn_fee=exchange_txn_fee,
        sebi_fee=sebi_fee,
        stamp_duty=stamp_duty,
        gst=gst,
        slippage=slippage,
    )


def calculate_expiry_exercise_cost(
    intrinsic_value_per_unit: float,
    quantity: int,
    side: Side,
    cost_model: NSEOptionCostModel = NSEOptionCostModel(),
) -> CostBreakdown:
    """Calculate expiry-settlement cost for an option held to expiration.

    On NSE, long options expiring ITM incur exercise STT on intrinsic value.
    Short options and OTM/ATM expiries incur zero exercise STT.
    """
    if intrinsic_value_per_unit < 0:
        raise ValueError("intrinsic_value_per_unit must be non-negative.")
    if quantity <= 0:
        raise ValueError("quantity must be positive.")

    normalized_side = side.upper()
    if normalized_side not in ("BUY", "SELL"):
        raise ValueError(f"side must be 'BUY' or 'SELL', got {side!r}.")

    if normalized_side == "BUY" and intrinsic_value_per_unit > 0:
        intrinsic_total = float(intrinsic_value_per_unit) * int(quantity)
        return CostBreakdown(stt=intrinsic_total * cost_model.stt_exercise_rate)

    return CostBreakdown()


def sum_costs(costs: Iterable[CostBreakdown]) -> CostBreakdown:
    """Aggregate multiple CostBreakdown objects."""
    total = CostBreakdown()
    for item in costs:
        total = total + item
    return total