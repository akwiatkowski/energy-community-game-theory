"""Tests for trading strategies and evolutionary dynamics (Phase 3)."""

from __future__ import annotations

import random

import pytest

from energy_community_game_theory.battery import SimpleBattery
from energy_community_game_theory.config import SimConfig
from energy_community_game_theory.market import Side
from energy_community_game_theory.strategies import (
    EPSILON,
    StrategyContext,
    StrategyType,
    band_midpoint,
    compute_ema,
    decide,
    imitate,
    max_rational_bid,
    min_rational_ask,
)


# ── Helpers ──────────────────────────────────────────────────────────────


def _cfg(**overrides) -> SimConfig:
    """SimConfig with optional overrides."""
    return SimConfig(**overrides)


def _battery(
    capacity: float = 0.0, efficiency: float = 1.0, soc_kwh: float | None = None
) -> SimpleBattery:
    """Create a battery.  Default: zero-capacity (no-op).

    Uses efficiency=1.0 for deterministic test values.
    """
    bat = SimpleBattery(capacity_kwh=capacity, efficiency=efficiency)
    if soc_kwh is not None:
        bat.soc_kwh = soc_kwh
    return bat


def _ctx(
    agent_id: int = 1,
    net_demand_kwh: float = 0.0,
    spot_price_pln: float = 0.40,
    battery: SimpleBattery | None = None,
    clearing_history: list[float] | None = None,
    hour_of_day: int = 12,
    **config_kw,
) -> StrategyContext:
    """Build a StrategyContext with sensible defaults."""
    if battery is None:
        battery = _battery()
    return StrategyContext(
        agent_id=agent_id,
        net_demand_kwh=net_demand_kwh,
        spot_price_pln=spot_price_pln,
        config=_cfg(**config_kw),
        battery=battery,
        clearing_history=clearing_history or [],
        hour_of_day=hour_of_day,
    )


# ── Price band helpers ───────────────────────────────────────────────────


class TestPriceBandHelpers:
    def test_min_rational_ask_positive_spot(self):
        assert min_rational_ask(0.40) == pytest.approx(0.40)

    def test_min_rational_ask_negative_spot_clamped(self):
        """Negative spot price is clamped to 0 (seller won't pay to export)."""
        assert min_rational_ask(-0.10) == pytest.approx(0.0)

    def test_max_rational_bid_default(self):
        # ceiling = 0.75 - 0.22 × (1 - 0) = 0.53
        assert max_rational_bid(_cfg()) == pytest.approx(0.53)

    def test_max_rational_bid_with_discount(self):
        # ceiling = 0.75 - 0.22 × (1 - 0.5) = 0.75 - 0.11 = 0.64
        cfg = _cfg(community_distribution_discount=0.5)
        assert max_rational_bid(cfg) == pytest.approx(0.64)

    def test_band_midpoint(self):
        # floor=0.40, ceiling=0.53, midpoint=0.465
        assert band_midpoint(0.40, _cfg()) == pytest.approx(0.465)


# ── Greedy strategy ─────────────────────────────────────────────────────


class TestGreedyStrategy:
    def test_deficit_buys_at_midpoint(self):
        orders = decide(StrategyType.GREEDY, _ctx(net_demand_kwh=3.0))
        assert len(orders) == 1
        assert orders[0].side is Side.BUY
        assert orders[0].quantity_kwh == pytest.approx(3.0)
        assert orders[0].price_pln == pytest.approx(0.465)

    def test_surplus_sells_at_midpoint(self):
        orders = decide(StrategyType.GREEDY, _ctx(net_demand_kwh=-4.0))
        assert len(orders) == 1
        assert orders[0].side is Side.SELL
        assert orders[0].quantity_kwh == pytest.approx(4.0)
        assert orders[0].price_pln == pytest.approx(0.465)

    def test_balanced_no_order(self):
        orders = decide(StrategyType.GREEDY, _ctx(net_demand_kwh=0.0))
        assert orders == []


# ── Cooperative strategy ─────────────────────────────────────────────────


class TestCooperativeStrategy:
    def test_deficit_buys_at_ceiling(self):
        orders = decide(StrategyType.COOPERATIVE, _ctx(net_demand_kwh=5.0))
        assert len(orders) == 1
        assert orders[0].side is Side.BUY
        assert orders[0].quantity_kwh == pytest.approx(5.0)
        # ceiling = 0.53
        assert orders[0].price_pln == pytest.approx(0.53)

    def test_surplus_sells_at_floor(self):
        orders = decide(StrategyType.COOPERATIVE, _ctx(net_demand_kwh=-2.0))
        assert len(orders) == 1
        assert orders[0].side is Side.SELL
        assert orders[0].quantity_kwh == pytest.approx(2.0)
        # floor = max(0.40, 0) = 0.40
        assert orders[0].price_pln == pytest.approx(0.40)

    def test_battery_reduces_residual(self):
        """Battery with stored energy reduces the buy quantity."""
        # Battery: 10 kWh capacity, efficiency=1.0, charged to 5 kWh
        bat = _battery(capacity=10.0, soc_kwh=5.0)
        # min_soc = 0.10 × 10 = 1.0 kWh, so 4.0 kWh available
        ctx = _ctx(net_demand_kwh=6.0, battery=bat)
        orders = decide(StrategyType.COOPERATIVE, ctx)
        assert len(orders) == 1
        assert orders[0].side is Side.BUY
        # Deficit=6, battery delivers 4.0 → residual=2.0
        assert orders[0].quantity_kwh == pytest.approx(2.0)

    def test_negative_spot_floor_clamped(self):
        """Negative spot price → floor is 0, not negative."""
        orders = decide(
            StrategyType.COOPERATIVE,
            _ctx(net_demand_kwh=-3.0, spot_price_pln=-0.50),
        )
        assert orders[0].price_pln == pytest.approx(0.0)


# ── Adaptive strategy ───────────────────────────────────────────────────


class TestAdaptiveStrategy:
    def test_no_history_uses_midpoint(self):
        orders = decide(
            StrategyType.ADAPTIVE,
            _ctx(net_demand_kwh=2.0, clearing_history=[]),
        )
        assert orders[0].price_pln == pytest.approx(0.465)

    def test_with_history_uses_ema(self):
        # EMA of [0.50, 0.50, 0.50] = 0.50 (constant)
        # floor=0.40, ceiling=0.53, 0.50 is within band → no clamping
        orders = decide(
            StrategyType.ADAPTIVE,
            _ctx(net_demand_kwh=2.0, clearing_history=[0.50, 0.50, 0.50]),
        )
        assert orders[0].price_pln == pytest.approx(0.50)

    def test_ema_clamped_to_band(self):
        # History far above ceiling (0.53) → clamped to ceiling
        orders = decide(
            StrategyType.ADAPTIVE,
            _ctx(net_demand_kwh=2.0, clearing_history=[0.80, 0.80]),
        )
        assert orders[0].price_pln == pytest.approx(0.53)


# ── Arbitrageur strategy ────────────────────────────────────────────────


class TestArbitrageurStrategy:
    def test_cheap_hour_charges_battery(self):
        """When spot < threshold, arbitrageur charges battery aggressively."""
        # spot=0.30, retail=0.75, threshold=(0.30+0.75)/2=0.525
        # 0.30 < 0.525 → cheap hour → charge
        bat = _battery(capacity=10.0)  # starts at min_soc=1.0, max_charge=5.0
        ctx = _ctx(net_demand_kwh=0.0, spot_price_pln=0.30, battery=bat)
        orders = decide(StrategyType.ARBITRAGEUR, ctx)
        # Battery charged: absorbed = 5.0 kWh (max power × 1h, efficiency=1.0)
        # residual = 0.0 + 5.0 = 5.0 → BUY order
        assert len(orders) == 1
        assert orders[0].side is Side.BUY
        assert orders[0].quantity_kwh == pytest.approx(5.0)
        assert bat.soc_kwh > 1.0  # battery actually charged

    def test_expensive_hour_discharges_battery(self):
        """When spot ≥ threshold, arbitrageur discharges battery."""
        # spot=0.80, retail=0.75, threshold=(0.80+0.75)/2=0.775
        # 0.80 >= 0.775 → expensive hour → discharge
        bat = _battery(capacity=10.0, soc_kwh=5.0)  # pre-charged
        ctx = _ctx(net_demand_kwh=0.0, spot_price_pln=0.80, battery=bat)
        orders = decide(StrategyType.ARBITRAGEUR, ctx)
        # Available stored: 5.0 - 1.0 = 4.0 kWh, max_discharge=5.0
        # Delivered: 4.0 kWh (efficiency=1.0)
        # residual = 0.0 - 4.0 = -4.0 → SELL order
        assert len(orders) == 1
        assert orders[0].side is Side.SELL
        assert orders[0].quantity_kwh == pytest.approx(4.0)
        assert bat.soc_kwh < 5.0  # battery discharged

    def test_pricing_matches_cooperative(self):
        """Arbitrageur uses cooperative pricing: ceiling for buys, floor for sells."""
        bat = _battery(capacity=10.0)
        ctx = _ctx(net_demand_kwh=3.0, spot_price_pln=0.30, battery=bat)
        orders = decide(StrategyType.ARBITRAGEUR, ctx)
        # Cheap hour → charges battery (absorbed=5), residual = 3+5 = 8 → BUY
        assert orders[0].side is Side.BUY
        # ceiling = 0.53 (default config, no discount)
        assert orders[0].price_pln == pytest.approx(0.53)

    def test_no_battery_fallback(self):
        """Zero-capacity battery → no charge/discharge, but still produces orders."""
        ctx = _ctx(net_demand_kwh=-2.0, spot_price_pln=0.30)  # zero-cap battery
        orders = decide(StrategyType.ARBITRAGEUR, ctx)
        # No battery effect, residual = -2.0 → SELL
        # But cheap hour: charge(0) = 0, residual = -2.0 + 0 = -2.0 → SELL
        assert len(orders) == 1
        assert orders[0].side is Side.SELL
        assert orders[0].quantity_kwh == pytest.approx(2.0)


# ── Autarkic strategy ───────────────────────────────────────────────────


class TestAutarkicStrategy:
    def test_deficit_buys_at_zero(self):
        orders = decide(StrategyType.AUTARKIC, _ctx(net_demand_kwh=4.0))
        assert len(orders) == 1
        assert orders[0].side is Side.BUY
        assert orders[0].price_pln == pytest.approx(0.0)

    def test_surplus_sells_at_retail(self):
        orders = decide(StrategyType.AUTARKIC, _ctx(net_demand_kwh=-3.0))
        assert len(orders) == 1
        assert orders[0].side is Side.SELL
        # retail = 0.75
        assert orders[0].price_pln == pytest.approx(0.75)

    def test_battery_absorbs_first(self):
        """Battery absorbs surplus before placing sell order."""
        # 10 kWh battery starts empty (soc=1.0), efficiency=1.0
        bat = _battery(capacity=10.0)
        ctx = _ctx(net_demand_kwh=-3.0, battery=bat)
        orders = decide(StrategyType.AUTARKIC, ctx)
        # Battery absorbs 3 kWh of surplus (max_charge=5 > 3)
        # headroom = 9.5 - 1.0 = 8.5 > 3, so all absorbed
        # Residual = -(3 - 3) = 0 → no order
        assert orders == []


# ── Battery interaction ──────────────────────────────────────────────────


class TestBatteryInteraction:
    def test_battery_fully_covers_deficit(self):
        """Battery has enough energy → no market order needed."""
        bat = _battery(capacity=10.0, soc_kwh=5.0)
        # available = 5.0 - 1.0 = 4.0 kWh (efficiency=1.0)
        ctx = _ctx(net_demand_kwh=2.0, battery=bat)
        orders = decide(StrategyType.COOPERATIVE, ctx)
        assert orders == []

    def test_battery_partially_covers_deficit(self):
        """Battery covers part of deficit, remainder goes to market."""
        bat = _battery(capacity=10.0, soc_kwh=2.0)
        # available = 2.0 - 1.0 = 1.0 kWh (efficiency=1.0)
        ctx = _ctx(net_demand_kwh=3.0, battery=bat)
        orders = decide(StrategyType.COOPERATIVE, ctx)
        assert len(orders) == 1
        assert orders[0].side is Side.BUY
        assert orders[0].quantity_kwh == pytest.approx(2.0)

    def test_zero_capacity_battery(self):
        """Zero-capacity battery is a no-op; full demand goes to market."""
        ctx = _ctx(net_demand_kwh=5.0)  # default: zero-cap battery
        orders = decide(StrategyType.COOPERATIVE, ctx)
        assert len(orders) == 1
        assert orders[0].quantity_kwh == pytest.approx(5.0)


# ── EMA ──────────────────────────────────────────────────────────────────


class TestEMA:
    def test_basic_ema(self):
        # history = [0.50, 0.55, 0.45], α = 0.3
        # ema₀ = 0.50
        # ema₁ = 0.3×0.55 + 0.7×0.50 = 0.165 + 0.350 = 0.515
        # ema₂ = 0.3×0.45 + 0.7×0.515 = 0.135 + 0.3605 = 0.4955
        result = compute_ema([0.50, 0.55, 0.45])
        assert result == pytest.approx(0.4955)

    def test_single_value(self):
        assert compute_ema([0.42]) == pytest.approx(0.42)

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="empty"):
            compute_ema([])


# ── Imitation dynamics ───────────────────────────────────────────────────


class TestImitation:
    def test_better_payoff_adopted(self):
        """With high selection strength, agent copies much-better peer."""
        strategies = {0: StrategyType.GREEDY, 1: StrategyType.COOPERATIVE}
        payoffs = {0: 10.0, 1: 1000.0}
        # Use high β and seed where agent 0 picks agent 1 as peer
        rng = random.Random(42)
        result = imitate(strategies, payoffs, mutation_rate=0.0,
                         selection_strength=100.0, rng=rng)
        # Agent 0 should very likely adopt agent 1's strategy
        assert result[0] is StrategyType.COOPERATIVE

    def test_worse_payoff_kept(self):
        """With high selection strength, agent does not copy worse peer."""
        strategies = {0: StrategyType.GREEDY, 1: StrategyType.COOPERATIVE}
        payoffs = {0: 1000.0, 1: 10.0}
        rng = random.Random(42)
        result = imitate(strategies, payoffs, mutation_rate=0.0,
                         selection_strength=100.0, rng=rng)
        # Agent 0 should keep its own strategy (peer is worse)
        assert result[0] is StrategyType.GREEDY

    def test_mutation_fires(self):
        """With mutation_rate=1.0, every agent mutates."""
        strategies = {i: StrategyType.GREEDY for i in range(10)}
        payoffs = {i: 0.0 for i in range(10)}
        rng = random.Random(123)
        result = imitate(strategies, payoffs, mutation_rate=1.0, rng=rng)
        # With 10 agents all mutating randomly over 5 strategies,
        # it's astronomically unlikely all stay GREEDY
        types = set(result.values())
        assert len(types) > 1

    def test_deterministic_seed(self):
        """Same inputs + same seed → same output."""
        strategies = {i: StrategyType.GREEDY for i in range(5)}
        payoffs = {i: float(i) for i in range(5)}
        r1 = imitate(strategies, payoffs, rng=random.Random(999))
        r2 = imitate(strategies, payoffs, rng=random.Random(999))
        assert r1 == r2

    def test_single_agent_unchanged(self):
        """Single agent has no peer to imitate → stays the same."""
        strategies = {0: StrategyType.ADAPTIVE}
        payoffs = {0: 50.0}
        result = imitate(strategies, payoffs)
        assert result == {0: StrategyType.ADAPTIVE}


# ── Dispatch ─────────────────────────────────────────────────────────────


class TestDecideDispatch:
    def test_all_strategies_valid(self):
        """Every StrategyType dispatches without error."""
        for st in StrategyType:
            orders = decide(st, _ctx(net_demand_kwh=1.0))
            assert isinstance(orders, list)

    def test_unknown_raises(self):
        with pytest.raises(ValueError, match="Unknown strategy"):
            decide("NOT_A_STRATEGY", _ctx())  # type: ignore[arg-type]
