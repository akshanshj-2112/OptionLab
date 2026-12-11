"""Genetic search over repeatable, defined-risk vertical-spread rules.

Selection uses entry-date chain data (and optional past-only volatility
regime signals). Expiry outcomes are read only by the evaluator, after a
candidate has been selected.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Iterable

import numpy as np
import pandas as pd

from optionlab.backtesting.costs import (
    NSEOptionCostModel,
    calculate_expiry_exercise_cost,
    calculate_option_order_cost,
    sum_costs,
)
from optionlab.strategies.candidate_generator import (
    SpreadCandidate,
    generate_vertical_spreads,
)
from optionlab.strategies.historical_evaluation import (
    build_expiry_price_lookup,
    evaluate_candidate_on_historical_expiry,
)
from optionlab.strategies.vertical_spreads import SpreadType


SPREAD_TYPES = tuple(SpreadType)

VOL_REGIME_BANDS: tuple[tuple[float, float], ...] = (
    (0.0, 10.0),   # Always active (no vol gate)
    (0.0, 0.85),   # Rich IV (strong VRP / short-vol regime)
    (0.0, 0.95),   # Moderately rich IV
    (0.80, 1.15),  # Normal / balanced IV regime
    (0.95, 10.0),  # Fair-to-cheap IV
    (1.05, 10.0),  # Cheap IV (long-vol regime)
)


@dataclass(frozen=True)
class StrategyGenome:
    """Rule genes controlling which chain, volatility regime, and spread to select."""

    spread_type: SpreadType
    min_dte: int
    max_dte: int
    target_abs_moneyness: float
    max_moneyness_distance: float
    target_width: float
    max_width: float
    min_leg_volume: int
    max_loss_per_lot: float
    ranking: str = "liquidity"
    min_vol_iv_ratio: float = 0.0
    max_vol_iv_ratio: float = 10.0

    def __post_init__(self) -> None:
        if self.min_dte < 0 or self.max_dte < self.min_dte:
            raise ValueError("Invalid DTE bounds.")
        if not 0 <= self.target_abs_moneyness <= self.max_moneyness_distance:
            raise ValueError("Moneyness target must be within its allowed band.")
        if self.target_width <= 0 or self.max_width < self.target_width:
            raise ValueError("Invalid spread width bounds.")
        if self.min_leg_volume < 0 or self.max_loss_per_lot <= 0:
            raise ValueError("Liquidity and risk limits must be positive.")
        if self.ranking not in {"liquidity", "risk_adjusted"}:
            raise ValueError("Unsupported ranking rule.")
        if self.min_vol_iv_ratio < 0 or self.max_vol_iv_ratio < self.min_vol_iv_ratio:
            raise ValueError("Invalid volatility-to-IV ratio bounds.")


@dataclass(frozen=True)
class DiscoveryConfig:
    population_size: int = 36
    generations: int = 18
    elite_count: int = 3
    tournament_size: int = 3
    mutation_rate: float = 0.25
    seed: int = 20261208
    min_trades: int = 8
    tail_weight: float = 0.5
    enable_vol_regime: bool = False

    def __post_init__(self) -> None:
        if self.population_size < 4 or self.generations < 1:
            raise ValueError("Population must be >=4 and generations >=1.")
        if not 1 <= self.elite_count < self.population_size:
            raise ValueError("elite_count must be between 1 and population size.")
        if self.tournament_size < 1 or not 0 <= self.mutation_rate <= 1:
            raise ValueError("Invalid tournament size or mutation rate.")
        if self.min_trades < 1 or not 0 <= self.tail_weight <= 1:
            raise ValueError("Invalid fitness settings.")


def _gene_space(rng: random.Random, *, enable_vol_regime: bool = False) -> StrategyGenome:
    min_dte = rng.choice([1, 2, 3, 5, 7, 10])
    max_dte = min_dte + rng.choice([2, 4, 7, 10, 14, 21])
    max_money = rng.choice([0.02, 0.03, 0.05, 0.075, 0.10])
    target_money = rng.uniform(0.0, max_money)
    target_width = rng.choice([50.0, 100.0, 150.0, 200.0, 300.0, 500.0])
    max_width = target_width * rng.choice([1.0, 1.5, 2.0])
    if enable_vol_regime:
        min_vr, max_vr = rng.choice(VOL_REGIME_BANDS)
    else:
        min_vr, max_vr = 0.0, 10.0

    return StrategyGenome(
        spread_type=rng.choice(SPREAD_TYPES),
        min_dte=min_dte,
        max_dte=max_dte,
        target_abs_moneyness=target_money,
        max_moneyness_distance=max_money,
        target_width=target_width,
        max_width=max_width,
        min_leg_volume=rng.choice([100, 250, 500, 1000]),
        max_loss_per_lot=rng.choice([2_500, 5_000, 10_000, 20_000]),
        ranking=rng.choice(["liquidity", "risk_adjusted"]),
        min_vol_iv_ratio=min_vr,
        max_vol_iv_ratio=max_vr,
    )


def _prepare_entry_context(
    entry_chain: pd.DataFrame,
    candidate_universe: list[SpreadCandidate] | None = None,
) -> dict:
    """Validate candidates once and cache numeric features for fast GA scoring."""
    if entry_chain.empty:
        return {}

    required = {
        "trade_date", "underlying", "expiry_date", "actual_expiry_date",
        "contract_symbol", "option_type", "lot_size", "strike", "close",
        "volume", "underlying_price",
    }
    missing = required - set(entry_chain.columns)
    if missing:
        raise ValueError(f"Missing required entry-chain columns: {sorted(missing)}")

    dates = pd.to_datetime(entry_chain.trade_date).dt.normalize().unique()
    if len(dates) != 1:
        raise ValueError("entry_chain must contain exactly one trade date.")
    underlyings = (
        entry_chain["underlying"].dropna().astype(str).str.strip().unique()
    )
    if len(underlyings) != 1:
        raise ValueError("entry_chain must contain exactly one underlying.")

    chain = entry_chain.copy()
    chain["trade_date"] = pd.to_datetime(chain.trade_date).dt.normalize()
    chain["expiry_date"] = pd.to_datetime(chain.expiry_date).dt.normalize()
    chain["actual_expiry_date"] = pd.to_datetime(
        chain.actual_expiry_date
    ).dt.normalize()
    chain = chain[chain.expiry_date.eq(chain.actual_expiry_date)].copy()
    if chain.empty:
        return {}
    if chain["contract_symbol"].duplicated().any():
        raise ValueError("Entry chain has duplicate contract symbols.")

    spot_values = (
        pd.to_numeric(chain.underlying_price, errors="coerce")
        .dropna()
        .unique()
    )
    if len(spot_values) != 1 or spot_values[0] <= 0:
        raise ValueError("Entry chain must have exactly one positive spot price.")
    spot = float(spot_values[0])
    entry_date = pd.Timestamp(dates[0])
    entry_day = entry_date.strftime("%Y-%m-%d")
    underlying = underlyings[0]

    candidates = candidate_universe
    if candidates is None:
        candidates = generate_vertical_spreads(chain, max_width=1000.0)

    contracts = chain.set_index("contract_symbol").to_dict("index")
    valid_symbols = set(contracts)
    actual_expiry_by_symbol = {
        symbol: pd.Timestamp(row["actual_expiry_date"]).strftime("%Y-%m-%d")
        for symbol, row in contracts.items()
    }
    actual_expiries = set(chain.actual_expiry_date.dt.strftime("%Y-%m-%d"))

    valid_candidates: list[SpreadCandidate] = []
    dtes: list[int] = []
    moneyness: list[float] = []
    min_volumes: list[int] = []
    total_volumes: list[int] = []
    risks: list[float] = []
    widths: list[float] = []
    type_indices: dict[SpreadType, list[int]] = {kind: [] for kind in SPREAD_TYPES}

    for candidate in candidates:
        candidate_day = str(candidate.trade_date)[:10]
        expiry_day = str(candidate.expiry_date)[:10]
        long_symbol = candidate.long_contract_symbol
        short_symbol = candidate.short_contract_symbol
        if (
            candidate.underlying != underlying
            or candidate_day != entry_day
            or long_symbol not in valid_symbols
            or short_symbol not in valid_symbols
            or expiry_day not in actual_expiries
        ):
            continue

        long_row = contracts[long_symbol]
        short_row = contracts[short_symbol]
        if (
            actual_expiry_by_symbol[long_symbol] != expiry_day
            or actual_expiry_by_symbol[short_symbol] != expiry_day
            or long_row["option_type"] != candidate.option_type
            or short_row["option_type"] != candidate.option_type
            or int(long_row["lot_size"]) != candidate.lot_size
            or int(short_row["lot_size"]) != candidate.lot_size
            or float(long_row["strike"]) != candidate.spread.long_strike
            or float(short_row["strike"]) != candidate.spread.short_strike
            or float(long_row["close"]) != candidate.spread.long_premium
            or float(short_row["close"]) != candidate.spread.short_premium
        ):
            continue

        spread = candidate.spread
        expiry = pd.Timestamp(candidate.expiry_date).normalize()
        dte = (expiry - entry_date).days
        money = max(
            abs(spread.long_strike / spot - 1.0),
            abs(spread.short_strike / spot - 1.0),
        )
        long_volume = int(long_row.get("volume", 0) or 0)
        short_volume = int(short_row.get("volume", 0) or 0)
        risk = float(spread.max_loss * candidate.lot_size)
        if spread.max_loss < 0.10 * spread.width:
            continue

        index = len(valid_candidates)
        valid_candidates.append(candidate)
        dtes.append(dte)
        moneyness.append(money)
        min_volumes.append(min(long_volume, short_volume))
        total_volumes.append(long_volume + short_volume)
        risks.append(risk)
        widths.append(float(spread.width))
        type_indices[candidate.spread.spread_type].append(index)

    return {
        "candidates": valid_candidates,
        "dte": np.asarray(dtes, dtype=np.int16),
        "moneyness": np.asarray(moneyness, dtype=np.float64),
        "min_volume": np.asarray(min_volumes, dtype=np.int64),
        "total_volume": np.asarray(total_volumes, dtype=np.int64),
        "risk": np.asarray(risks, dtype=np.float64),
        "width": np.asarray(widths, dtype=np.float64),
        "type_indices": {
            kind: np.asarray(indices, dtype=np.int32)
            for kind, indices in type_indices.items()
        },
    }


def select_candidate(
    genome: StrategyGenome,
    entry_chain: pd.DataFrame,
    *,
    max_candidates: int = 1,
    candidate_universe: list[SpreadCandidate] | None = None,
    prepared_context: dict | None = None,
    vol_iv_ratio: float | None = None,
) -> list[SpreadCandidate]:
    """Select qualifying spread(s) using entry-date data and optional vol regime."""
    if max_candidates < 1:
        raise ValueError("max_candidates must be positive.")
    if vol_iv_ratio is not None:
        if not (genome.min_vol_iv_ratio <= vol_iv_ratio <= genome.max_vol_iv_ratio):
            return []
    if entry_chain.empty and prepared_context is None:
        return []

    context = prepared_context
    if context is None:
        context = _prepare_entry_context(entry_chain, candidate_universe)
    if not context or not context["candidates"]:
        return []

    candidates = context["candidates"]
    indices = context["type_indices"].get(genome.spread_type)
    if indices is None or not len(indices):
        return []

    dte = context["dte"][indices]
    money = context["moneyness"][indices]
    min_volume = context["min_volume"][indices]
    total_volume = context["total_volume"][indices]
    risk = context["risk"][indices]
    widths = context["width"][indices]

    mask = (
        (dte >= genome.min_dte)
        & (dte <= genome.max_dte)
        & (widths <= genome.max_width)
        & (money <= genome.max_moneyness_distance)
        & (min_volume >= genome.min_leg_volume)
        & (risk <= genome.max_loss_per_lot)
    )
    eligible_positions = np.flatnonzero(mask)
    if not len(eligible_positions):
        return []

    eligible_indices = indices[eligible_positions]
    eligible_widths = widths[eligible_positions]
    eligible_money = money[eligible_positions]
    eligible_min_volume = min_volume[eligible_positions]
    eligible_total_volume = total_volume[eligible_positions]
    eligible_risk = risk[eligible_positions]

    width_distance = np.abs(eligible_widths - genome.target_width)
    money_distance = np.abs(eligible_money - genome.target_abs_moneyness)
    if genome.ranking == "risk_adjusted":
        risk_per_volume = eligible_risk / np.maximum(eligible_min_volume, 1)
        order = np.lexsort((
            -eligible_total_volume,
            -eligible_min_volume,
            money_distance,
            width_distance,
            risk_per_volume,
        ))
    else:
        order = np.lexsort((
            eligible_risk,
            -eligible_total_volume,
            money_distance,
            width_distance,
            -eligible_min_volume,
        ))

    selected = eligible_indices[order[:max_candidates]]
    return [candidates[int(index)] for index in selected]


@dataclass(frozen=True)
class FitnessResult:
    fitness: float
    trades: int
    eligible_entries: int
    purged_trades: int
    missing_expiry_prices: int
    mean_return_on_risk: float
    win_rate: float
    downside_deviation: float
    max_drawdown: float
    total_pnl: float


def _max_drawdown(returns: Iterable[float]) -> float:
    curve = np.cumsum(np.asarray(list(returns), dtype=float))
    if not len(curve):
        return 0.0
    peaks = np.maximum.accumulate(np.maximum(curve, 0.0))
    return float(np.max(peaks - curve))


def _calculate_spread_cost(
    candidate: SpreadCandidate,
    expiry_spot: float,
    cost_model: NSEOptionCostModel,
) -> float:
    """Calculate total NSE brokerage, statutory fees, and slippage for a vertical spread."""
    spread = candidate.spread
    qty = int(candidate.lot_size)
    if candidate.option_type.upper() == "CE":
        long_intrinsic = max(expiry_spot - float(spread.long_strike), 0.0)
    else:
        long_intrinsic = max(float(spread.long_strike) - expiry_spot, 0.0)

    costs = sum_costs(
        [
            calculate_option_order_cost(float(spread.long_premium), qty, "BUY", cost_model),
            calculate_option_order_cost(float(spread.short_premium), qty, "SELL", cost_model),
            calculate_expiry_exercise_cost(long_intrinsic, qty, "BUY", cost_model),
        ]
    )
    return float(costs.total_cost)


def evaluate_genome(
    genome: StrategyGenome,
    data: pd.DataFrame,
    expiry_lookup: dict[tuple[str, str], float],
    config: DiscoveryConfig,
    *,
    outcome_cutoff: pd.Timestamp | None = None,
    candidate_cache: dict[tuple[str, str], list[SpreadCandidate]] | None = None,
    prepared_context_cache: dict[tuple[str, str], dict] | None = None,
    vol_signal_lookup: dict[tuple[str, str], float] | None = None,
    cost_model: NSEOptionCostModel | None = None,
) -> FitnessResult:
    """Backtest the frozen selection rule sequentially over the given segment."""
    outcomes: list[tuple[pd.Timestamp, float, float]] = []
    eligible_entries = 0
    purged_trades = 0
    missing_expiry_prices = 0

    for keys, chain in data.groupby(["trade_date", "underlying"], sort=True):
        day_str = str(keys[0])[:10]
        underlying_str = str(keys[1])
        key = (str(keys[0]), underlying_str)

        vol_ratio: float | None = None
        if vol_signal_lookup is not None:
            vol_ratio = vol_signal_lookup.get((day_str, underlying_str.upper()))
            if vol_ratio is None:
                continue

        universe = candidate_cache.get(key) if candidate_cache is not None else None
        prepared = (
            prepared_context_cache.get(key)
            if prepared_context_cache is not None
            else None
        )
        selected = select_candidate(
            genome,
            chain,
            candidate_universe=universe,
            prepared_context=prepared,
            vol_iv_ratio=vol_ratio,
        )
        if not selected:
            continue
        candidate = selected[0]
        eligible_entries += 1
        if (
            outcome_cutoff is not None
            and pd.Timestamp(candidate.expiry_date).normalize()
            > pd.Timestamp(outcome_cutoff).normalize()
        ):
            purged_trades += 1
            continue
        if (
            candidate.underlying,
            pd.Timestamp(candidate.expiry_date).strftime("%Y-%m-%d"),
        ) not in expiry_lookup:
            missing_expiry_prices += 1
            continue

        outcome = evaluate_candidate_on_historical_expiry(
            candidate, expiry_lookup
        ).evaluation
        net_pnl = float(outcome.pnl_per_lot)
        if cost_model is not None:
            trade_cost = _calculate_spread_cost(
                candidate,
                float(outcome.expiry_underlying_price),
                cost_model,
            )
            net_pnl -= trade_cost
            max_loss_lot = float(candidate.spread.max_loss * candidate.lot_size)
            ret_on_risk = net_pnl / max_loss_lot if max_loss_lot > 0 else 0.0
        else:
            ret_on_risk = float(outcome.return_on_max_loss)

        outcomes.append((pd.Timestamp(candidate.expiry_date), ret_on_risk, net_pnl))

    outcomes.sort(key=lambda row: row[0])
    ratios = [row[1] for row in outcomes]
    pnls = [row[2] for row in outcomes]
    arr = np.asarray(ratios, dtype=float)
    downside = float(np.sqrt(np.mean(np.minimum(arr, 0.0) ** 2))) if len(arr) else 0.0
    dd = _max_drawdown(arr)
    tail = float(np.quantile(arr, 0.10)) if len(arr) else 0.0
    mean = float(arr.mean()) if len(arr) else 0.0
    win_rate = float(np.mean(np.asarray(pnls) > 0)) if pnls else 0.0
    if len(ratios) < config.min_trades:
        return FitnessResult(
            -1e6 + len(ratios), len(ratios), eligible_entries, purged_trades,
            missing_expiry_prices, mean, win_rate, downside, dd, float(sum(pnls)),
        )
    fitness = mean - 0.5 * downside - 0.25 * dd + config.tail_weight * tail
    return FitnessResult(
        fitness, len(arr), eligible_entries, purged_trades,
        missing_expiry_prices, mean, win_rate, downside, dd, float(sum(pnls)),
    )


def _tournament(
    pop: list[StrategyGenome],
    scores: dict[StrategyGenome, float],
    rng: random.Random,
    k: int,
) -> StrategyGenome:
    entrants = rng.sample(pop, min(k, len(pop)))
    return max(entrants, key=lambda g: scores[g])


def _crossover(a: StrategyGenome, b: StrategyGenome, rng: random.Random) -> StrategyGenome:
    vals = {}
    for name in StrategyGenome.__dataclass_fields__:
        vals[name] = getattr(rng.choice([a, b]), name)
    vals["min_dte"] = min(vals["min_dte"], vals["max_dte"])
    vals["target_abs_moneyness"] = min(
        vals["target_abs_moneyness"], vals["max_moneyness_distance"]
    )
    vals["target_width"] = min(vals["target_width"], vals["max_width"])
    vals["min_vol_iv_ratio"] = min(vals["min_vol_iv_ratio"], vals["max_vol_iv_ratio"])
    if vals["max_vol_iv_ratio"] - vals["min_vol_iv_ratio"] < 0.20:
        vals["max_vol_iv_ratio"] = vals["min_vol_iv_ratio"] + 0.20
    return StrategyGenome(**vals)


def _mutate(
    g: StrategyGenome,
    rng: random.Random,
    rate: float,
    *,
    enable_vol_regime: bool = False,
) -> StrategyGenome:
    values = {name: getattr(g, name) for name in StrategyGenome.__dataclass_fields__}
    for name in values:
        if not enable_vol_regime and name in ("min_vol_iv_ratio", "max_vol_iv_ratio"):
            continue
        if rng.random() >= rate:
            continue
        replacement = _gene_space(rng, enable_vol_regime=enable_vol_regime)
        values[name] = getattr(replacement, name)
    values["max_dte"] = max(values["min_dte"], values["max_dte"])
    values["target_abs_moneyness"] = min(
        values["target_abs_moneyness"], values["max_moneyness_distance"]
    )
    values["max_width"] = max(values["target_width"], values["max_width"])
    values["max_vol_iv_ratio"] = max(values["min_vol_iv_ratio"], values["max_vol_iv_ratio"])
    if enable_vol_regime and values["max_vol_iv_ratio"] - values["min_vol_iv_ratio"] < 0.20:
        values["max_vol_iv_ratio"] = values["min_vol_iv_ratio"] + 0.20
    return StrategyGenome(**values)


def genetic_search(
    train: pd.DataFrame,
    expiry_lookup: dict[tuple[str, str], float],
    config: DiscoveryConfig = DiscoveryConfig(),
    *,
    vol_signal_lookup: dict[tuple[str, str], float] | None = None,
    cost_model: NSEOptionCostModel | None = None,
) -> tuple[StrategyGenome, FitnessResult, list[dict[str, float]]]:
    """Run seeded GA with cached entry-date features and optional ML vol gating + NSE costs."""
    rng = random.Random(config.seed)
    candidate_cache: dict[tuple[str, str], list[SpreadCandidate]] = {}
    prepared_context_cache: dict[tuple[str, str], dict] = {}

    for keys, chain in train.groupby(["trade_date", "underlying"], sort=True):
        key = (str(keys[0]), str(keys[1]))
        valid_chain = chain[
            pd.to_datetime(chain.expiry_date).dt.normalize().eq(
                pd.to_datetime(chain.actual_expiry_date).dt.normalize()
            )
        ]
        universe = generate_vertical_spreads(valid_chain, max_width=1000.0)
        candidate_cache[key] = universe
        prepared_context_cache[key] = _prepare_entry_context(chain, universe)

    population = [
        _gene_space(rng, enable_vol_regime=config.enable_vol_regime)
        for _ in range(config.population_size)
    ]
    history: list[dict[str, float]] = []
    train_cutoff = pd.to_datetime(train.trade_date).max().normalize()

    for generation in range(config.generations):
        results = {
            genome: evaluate_genome(
                genome,
                train,
                expiry_lookup,
                config,
                outcome_cutoff=train_cutoff,
                candidate_cache=candidate_cache,
                prepared_context_cache=prepared_context_cache,
                vol_signal_lookup=vol_signal_lookup,
                cost_model=cost_model,
            )
            for genome in set(population)
        }
        scores = {genome: results[genome].fitness for genome in population}
        ranked = sorted(population, key=lambda genome: scores[genome], reverse=True)
        history.append({
            "generation": float(generation),
            "best_fitness": scores[ranked[0]],
            "mean_fitness": float(np.mean([result.fitness for result in results.values()])),
        })

        next_population = ranked[:config.elite_count]
        while len(next_population) < config.population_size:
            parent1 = _tournament(population, scores, rng, config.tournament_size)
            parent2 = _tournament(population, scores, rng, config.tournament_size)
            child = _mutate(
                _crossover(parent1, parent2, rng),
                rng,
                config.mutation_rate,
                enable_vol_regime=config.enable_vol_regime,
            )
            next_population.append(child)
        population = next_population

    final_results = {
        genome: evaluate_genome(
            genome,
            train,
            expiry_lookup,
            config,
            outcome_cutoff=train_cutoff,
            candidate_cache=candidate_cache,
            prepared_context_cache=prepared_context_cache,
            vol_signal_lookup=vol_signal_lookup,
            cost_model=cost_model,
        )
        for genome in set(population)
    }
    final = max(population, key=lambda genome: final_results[genome].fitness)
    return final, final_results[final], history


def chronological_split(
    data: pd.DataFrame,
    train_fraction: float = 0.6,
    validation_fraction: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split unique dates chronologically; no random shuffling."""
    if train_fraction <= 0 or validation_fraction <= 0 or train_fraction + validation_fraction >= 1:
        raise ValueError("Fractions must be positive and leave a test segment.")
    dates = np.array(sorted(pd.to_datetime(data.trade_date).dt.normalize().unique()))
    if len(dates) < 3:
        raise ValueError("Need at least three distinct trade dates.")
    train_end = max(1, int(len(dates) * train_fraction))
    val_end = max(train_end + 1, int(len(dates) * (train_fraction + validation_fraction)))
    val_end = min(val_end, len(dates) - 1)
    d = pd.to_datetime(data.trade_date).dt.normalize()
    return (
        data.loc[d.isin(dates[:train_end])].copy(),
        data.loc[d.isin(dates[train_end:val_end])].copy(),
        data.loc[d.isin(dates[val_end:])].copy(),
    )


def make_expiry_lookup(data: pd.DataFrame) -> dict[tuple[str, str], float]:
    return build_expiry_price_lookup(
        data[["trade_date", "underlying", "actual_expiry_date", "underlying_price"]]
    )