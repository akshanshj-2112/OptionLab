import pytest

from optionlab.backtesting.costs import (
    CostBreakdown,
    NSEOptionCostModel,
    calculate_expiry_exercise_cost,
    calculate_option_order_cost,
    sum_costs,
)


def test_zero_cost_model_returns_zero_costs() -> None:
    model = NSEOptionCostModel.zero()
    cost = calculate_option_order_cost(premium=150.0, quantity=75, side="SELL", cost_model=model)
    assert cost.total_cost == 0.0
    assert cost.statutory_and_brokerage == 0.0


def test_buy_order_charges_stamp_duty_and_no_stt() -> None:
    model = NSEOptionCostModel(slippage_bps=0.0)
    cost = calculate_option_order_cost(premium=120.0, quantity=75, side="BUY", cost_model=model)

    turnover = 120.0 * 75  # ₹9,000
    expected_exchange = turnover * 0.0003553
    expected_sebi = turnover * 0.000001
    expected_stamp = turnover * 0.00003
    expected_gst = 0.18 * (20.0 + expected_exchange + expected_sebi)

    assert cost.brokerage == pytest.approx(20.0)
    assert cost.stt == 0.0
    assert cost.exchange_txn_fee == pytest.approx(expected_exchange)
    assert cost.sebi_fee == pytest.approx(expected_sebi)
    assert cost.stamp_duty == pytest.approx(expected_stamp)
    assert cost.gst == pytest.approx(expected_gst)
    assert cost.slippage == 0.0


def test_sell_order_charges_stt_and_no_stamp_duty() -> None:
    model = NSEOptionCostModel(slippage_bps=25.0)
    cost = calculate_option_order_cost(premium=200.0, quantity=75, side="SELL", cost_model=model)

    turnover = 200.0 * 75  # ₹15,000
    assert cost.stt == pytest.approx(turnover * 0.0015)  # ₹22.50
    assert cost.stamp_duty == 0.0
    assert cost.slippage == pytest.approx(turnover * 0.0025)  # ₹37.50


def test_expiry_exercise_stt_applies_only_to_long_itm() -> None:
    model = NSEOptionCostModel()

    long_itm = calculate_expiry_exercise_cost(50.0, quantity=75, side="BUY", cost_model=model)
    long_otm = calculate_expiry_exercise_cost(0.0, quantity=75, side="BUY", cost_model=model)
    short_itm = calculate_expiry_exercise_cost(50.0, quantity=75, side="SELL", cost_model=model)

    assert long_itm.stt == pytest.approx(50.0 * 75 * 0.0015)
    assert long_itm.total_cost == pytest.approx(50.0 * 75 * 0.0015)
    assert long_otm.total_cost == 0.0
    assert short_itm.total_cost == 0.0


def test_sum_costs_aggregates_multi_leg_straddle() -> None:
    model = NSEOptionCostModel()
    call_entry = calculate_option_order_cost(110.0, 75, "BUY", model)
    put_entry = calculate_option_order_cost(111.30, 75, "BUY", model)
    exercise = calculate_expiry_exercise_cost(460.55, 75, "BUY", model)

    total = sum_costs([call_entry, put_entry, exercise])

    assert total.brokerage == pytest.approx(40.0)
    assert total.stt == pytest.approx(460.55 * 75 * 0.0015)
    assert total.total_cost == pytest.approx(
        call_entry.total_cost + put_entry.total_cost + exercise.total_cost
    )


def test_invalid_inputs_raise_value_error() -> None:
    with pytest.raises(ValueError):
        NSEOptionCostModel(brokerage_per_order=-1.0)
    with pytest.raises(ValueError):
        calculate_option_order_cost(premium=-5.0, quantity=75, side="BUY")
    with pytest.raises(ValueError):
        calculate_option_order_cost(premium=10.0, quantity=0, side="BUY")
    with pytest.raises(ValueError):
        calculate_option_order_cost(premium=10.0, quantity=75, side="HOLD")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        calculate_expiry_exercise_cost(-1.0, quantity=75, side="BUY")