import pandas as pd
import pytest
from dataclasses import replace
from types import SimpleNamespace

from optionlab.optimisation.genetic_discovery import (
    DiscoveryConfig,
    StrategyGenome,
    chronological_split,
    evaluate_genome,
    genetic_search,
    select_candidate,
)
from optionlab.strategies.vertical_spreads import SpreadType


def chain(date="2026-01-05", expiry="2026-01-12"):
    rows = []
    for typ, premiums in [("CE", [120, 80, 45]), ("PE", [45, 80, 120])]:
        for strike, premium in zip([100, 150, 200], premiums):
            rows.append({"trade_date": date, "underlying": "NIFTY", "expiry_date": expiry,
                "actual_expiry_date": expiry,
                "strike": strike, "option_type": typ, "contract_symbol": f"{typ}{strike}",
                "close": premium, "volume": 500, "lot_size": 1, "is_traded": True,
                "has_valid_ohlc": True, "underlying_price": 150.0})
    return pd.DataFrame(rows)


def genome():
    return StrategyGenome(SpreadType.BULL_CALL, 1, 14, 0.0, 0.5, 50, 100, 0, 1000, "liquidity")


def test_selector_uses_entry_chain_and_returns_defined_risk_spread():
    selected = select_candidate(genome(), chain())
    assert len(selected) == 1
    assert selected[0].spread.spread_type == SpreadType.BULL_CALL
    assert selected[0].spread.max_loss * selected[0].lot_size <= 1000


def test_selector_rejects_multiple_trade_dates():
    data = pd.concat([chain(), chain("2026-01-06")])
    with pytest.raises(ValueError, match="exactly one trade date"):
        select_candidate(genome(), data)


def test_selector_rejects_candidate_from_another_entry_date():
    foreign = select_candidate(genome(), chain("2026-01-06"))[0]
    assert select_candidate(genome(), chain(), candidate_universe=[foreign]) == []


def test_selector_rejects_cached_candidate_with_a_foreign_leg():
    candidate = select_candidate(genome(), chain())[0]
    forged = replace(candidate, long_contract_symbol=candidate.short_contract_symbol)
    assert select_candidate(genome(), chain(), candidate_universe=[forged]) == []


def test_selector_rejects_nominal_actual_expiry_mismatch():
    data = chain()
    data["actual_expiry_date"] = "2026-01-13"
    assert select_candidate(genome(), data) == []


def test_selector_requires_one_underlying_per_entry_chain():
    data = chain()
    other = data.copy()
    other["underlying"] = "BANKNIFTY"
    with pytest.raises(ValueError, match="exactly one underlying"):
        select_candidate(genome(), pd.concat([data, other], ignore_index=True))


def test_target_width_ranks_candidates_without_becoming_a_minimum_width():
    data = chain()
    data["strike"] = data["strike"].map({100: 100, 150: 140, 200: 180})
    rule = StrategyGenome(SpreadType.BULL_CALL, 1, 14, 0.0, 0.5, 100, 100, 0, 1000)
    selected = select_candidate(rule, data)
    assert len(selected) == 1
    assert selected[0].spread.width == 80


def test_chronological_split_has_ordered_disjoint_dates():
    data = pd.concat([chain(f"2026-01-{day:02d}") for day in range(1, 11)], ignore_index=True)
    data = data.sample(frac=1, random_state=41).reset_index(drop=True)
    train, validation, test = chronological_split(data)
    assert train.trade_date.max() < validation.trade_date.min()
    assert validation.trade_date.max() < test.trade_date.min()
    assert set(train.trade_date).isdisjoint(validation.trade_date)
    assert set(validation.trade_date).isdisjoint(test.trade_date)
    assert set(pd.concat([train, validation, test]).trade_date) == set(data.trade_date)


def test_segment_evaluation_excludes_expiries_after_cutoff():
    data = chain("2026-01-05", "2026-01-12")
    config = DiscoveryConfig(population_size=4, generations=1, min_trades=1)
    result = evaluate_genome(
        genome(), data, {("NIFTY", "2026-01-12"): 200.0}, config,
        outcome_cutoff=pd.Timestamp("2026-01-05"),
    )
    assert result.trades == 0
    assert result.eligible_entries == 1
    assert result.purged_trades == 1
    assert result.missing_expiry_prices == 0


def test_evaluation_orders_drawdown_by_expiry_date(monkeypatch):
    from optionlab.optimisation import genetic_discovery as discovery

    data = pd.concat([
        chain("2026-01-01", "2026-01-10"),
        chain("2026-01-02", "2026-01-05"),
        chain("2026-01-03", "2026-01-07"),
    ], ignore_index=True)
    ratios = {"2026-01-01": 1.0, "2026-01-02": -0.5, "2026-01-03": -0.5}

    def fake_outcome(candidate, _lookup):
        value = ratios[pd.Timestamp(candidate.trade_date).strftime("%Y-%m-%d")]
        return SimpleNamespace(evaluation=SimpleNamespace(
            return_on_max_loss=value, pnl_per_lot=value * 100,
        ))

    monkeypatch.setattr(discovery, "evaluate_candidate_on_historical_expiry", fake_outcome)
    lookup = {("NIFTY", date): 150.0 for date in ["2026-01-05", "2026-01-07", "2026-01-10"]}
    config = DiscoveryConfig(population_size=4, generations=1, min_trades=1, tail_weight=0.5)
    result = evaluate_genome(genome(), data, lookup, config)
    assert result.trades == 3
    assert result.mean_return_on_risk == pytest.approx(0.0)
    assert result.downside_deviation == pytest.approx((1 / 6) ** 0.5)
    assert result.max_drawdown == pytest.approx(1.0)
    assert result.total_pnl == pytest.approx(0.0)
    assert result.eligible_entries == 3
    assert result.win_rate == pytest.approx(1 / 3)
    assert result.fitness == pytest.approx(-0.5 * (1 / 6) ** 0.5 - 0.25 - 0.25)


def test_genetic_search_is_reproducible():
    rows = pd.concat([chain(f"2026-01-{day:02d}", f"2026-01-{day+1:02d}") for day in range(1, 11)], ignore_index=True)
    lookup = {("NIFTY", f"2026-01-{day+1:02d}"): 200.0 for day in range(1, 11)}
    config = DiscoveryConfig(population_size=6, generations=2, seed=23, min_trades=1)
    first = genetic_search(rows, lookup, config)
    second = genetic_search(rows, lookup, config)
    assert first[0] == second[0]
    assert first[1] == second[1]
    assert first[2] == second[2]
