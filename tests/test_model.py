"""Tests for the Mesa ABM model (Phase 4)."""

from __future__ import annotations

import numpy as np
import pytest

from energy_community_game_theory.battery import SimpleBattery
from energy_community_game_theory.config import SimConfig
from energy_community_game_theory.data_loader import HouseholdProfile
from energy_community_game_theory.market import (
    AgentSettlement,
    Order,
    Side,
    clear_market,
)
from energy_community_game_theory.model import CommunityModel, HouseholdAgent
from energy_community_game_theory.strategies import StrategyType


# ── Helpers ──────────────────────────────────────────────────────────────


def _make_profile(
    n_hours: int,
    load: float = 1.0,
    pv: float = 0.5,
    battery_kwh: float = 5.0,
) -> HouseholdProfile:
    """Create a constant-value household profile for testing."""
    return HouseholdProfile(
        load_kwh=np.full(n_hours, load),
        pv_kwh=np.full(n_hours, pv),
        has_heat_pump=False,
        pv_capacity_kw=6.0,
        battery_capacity_kwh=battery_kwh,
    )


def _make_config() -> SimConfig:
    """Standard test config."""
    return SimConfig()


# ── TestSpotPriceSettlement ──────────────────────────────────────────────


class TestSpotPriceSettlement:
    """Grid export revenue uses spot price in market clearing."""

    def test_grid_export_earns_spot_revenue(self):
        """A seller with unmatched volume should earn spot_price × quantity."""
        config = _make_config()
        spot = 0.40  # PLN/kWh
        # Single seller, no buyers → all goes to grid
        orders = [Order(agent_id=1, side=Side.SELL, quantity_kwh=2.0, price_pln=0.30)]
        result = clear_market(orders, config, spot_price_pln=spot)

        s = result.settlements[1]
        assert s.grid_sold_kwh == pytest.approx(2.0)
        # Revenue = -cost → cost should be negative
        assert s.total_cost_pln == pytest.approx(-2.0 * spot)

    def test_backward_compat_default_zero(self):
        """Without spot_price_pln, grid export earns nothing (backward compat)."""
        config = _make_config()
        orders = [Order(agent_id=1, side=Side.SELL, quantity_kwh=2.0, price_pln=0.30)]
        result = clear_market(orders, config)  # no spot_price_pln

        s = result.settlements[1]
        assert s.grid_sold_kwh == pytest.approx(2.0)
        assert s.total_cost_pln == pytest.approx(0.0)


# ── TestHouseholdAgent ───────────────────────────────────────────────────


class TestHouseholdAgent:
    """HouseholdAgent creation, order production, settlement, payoff."""

    def test_creation(self):
        """Agent initializes with correct attributes."""
        n = 48
        profiles = [_make_profile(n)]
        spot = np.full(n, 0.40)
        model = CommunityModel(profiles, spot, seed=42)
        agent = list(model.agents_by_type[HouseholdAgent])[0]

        assert agent.strategy == StrategyType.COOPERATIVE
        assert agent.period_payoff == 0.0
        assert agent.total_cost == 0.0
        assert isinstance(agent.battery, SimpleBattery)

    def test_produce_orders(self):
        """Agent produces an order based on net demand and strategy."""
        n = 48
        # load > pv → deficit → should produce a BUY order
        profiles = [_make_profile(n, load=2.0, pv=0.5, battery_kwh=0.0)]
        spot = np.full(n, 0.40)
        model = CommunityModel(profiles, spot, seed=42)
        agent = list(model.agents_by_type[HouseholdAgent])[0]

        orders = agent.produce_orders()
        assert len(orders) == 1
        assert orders[0].side == Side.BUY
        assert orders[0].quantity_kwh == pytest.approx(1.5)

    def test_produce_orders_surplus(self):
        """Agent with surplus produces a SELL order."""
        n = 48
        profiles = [_make_profile(n, load=0.5, pv=2.0, battery_kwh=0.0)]
        spot = np.full(n, 0.40)
        model = CommunityModel(profiles, spot, seed=42)
        agent = list(model.agents_by_type[HouseholdAgent])[0]

        orders = agent.produce_orders()
        assert len(orders) == 1
        assert orders[0].side == Side.SELL
        assert orders[0].quantity_kwh == pytest.approx(1.5)

    def test_record_settlement_updates_costs(self):
        """Settlement recording updates total_cost and period_payoff."""
        n = 48
        profiles = [_make_profile(n)]
        spot = np.full(n, 0.40)
        model = CommunityModel(profiles, spot, seed=42)
        agent = list(model.agents_by_type[HouseholdAgent])[0]

        settlement = AgentSettlement(total_cost_pln=1.50)
        agent.record_settlement(settlement)

        assert agent.total_cost == pytest.approx(1.50)
        assert agent.period_payoff == pytest.approx(-1.50)

    def test_record_settlement_none_is_noop(self):
        """None settlement (battery covered everything) is a no-op."""
        n = 48
        profiles = [_make_profile(n)]
        spot = np.full(n, 0.40)
        model = CommunityModel(profiles, spot, seed=42)
        agent = list(model.agents_by_type[HouseholdAgent])[0]

        agent.record_settlement(None)
        assert agent.total_cost == 0.0
        assert agent.period_payoff == 0.0

    def test_reset_period(self):
        """reset_period zeroes period_payoff but keeps total_cost."""
        n = 48
        profiles = [_make_profile(n)]
        spot = np.full(n, 0.40)
        model = CommunityModel(profiles, spot, seed=42)
        agent = list(model.agents_by_type[HouseholdAgent])[0]

        agent.record_settlement(AgentSettlement(total_cost_pln=3.0))
        agent.reset_period()

        assert agent.period_payoff == 0.0
        assert agent.total_cost == pytest.approx(3.0)


# ── TestCommunityModelInit ───────────────────────────────────────────────


class TestCommunityModelInit:
    """Model initialization and validation."""

    def test_agent_count(self):
        """Model creates the correct number of agents."""
        n = 48
        profiles = [_make_profile(n) for _ in range(5)]
        spot = np.full(n, 0.40)
        model = CommunityModel(profiles, spot, seed=42)

        assert len(list(model.agents_by_type[HouseholdAgent])) == 5

    def test_config_propagation(self):
        """Custom config is used by the model."""
        n = 48
        config = SimConfig(grid_retail_price=0.80)
        profiles = [_make_profile(n)]
        spot = np.full(n, 0.40)
        model = CommunityModel(profiles, spot, config=config, seed=42)

        assert model.config.grid_retail_price == 0.80

    def test_validates_profile_spot_length(self):
        """Mismatched profile/spot lengths raise ValueError."""
        profiles = [_make_profile(48)]
        spot = np.full(100, 0.40)  # mismatch
        with pytest.raises(ValueError, match="load_kwh length"):
            CommunityModel(profiles, spot)

    def test_validates_strategy_count(self):
        """Mismatched strategy count raises ValueError."""
        n = 48
        profiles = [_make_profile(n) for _ in range(3)]
        spot = np.full(n, 0.40)
        with pytest.raises(ValueError, match="initial_strategies length"):
            CommunityModel(profiles, spot, initial_strategies=[StrategyType.GREEDY])

    def test_initial_strategies_assigned(self):
        """Explicit initial strategies are assigned to agents."""
        n = 48
        profiles = [_make_profile(n) for _ in range(3)]
        spot = np.full(n, 0.40)
        strats = [StrategyType.GREEDY, StrategyType.AUTARKIC, StrategyType.ADAPTIVE]
        model = CommunityModel(profiles, spot, initial_strategies=strats, seed=42)

        agents = list(model.agents_by_type[HouseholdAgent])
        agent_strats = {a.strategy for a in agents}
        assert agent_strats == {StrategyType.GREEDY, StrategyType.AUTARKIC, StrategyType.ADAPTIVE}


# ── TestSingleStep ───────────────────────────────────────────────────────


class TestSingleStep:
    """Verify one model step: orders → clearing → settlement."""

    def test_orders_produced_and_market_clears(self):
        """A single step collects orders and clears the market."""
        n = 48
        # Two agents: one buyer, one seller → should trade
        profiles = [
            _make_profile(n, load=2.0, pv=0.0, battery_kwh=0.0),  # buyer
            _make_profile(n, load=0.0, pv=2.0, battery_kwh=0.0),  # seller
        ]
        strats = [StrategyType.COOPERATIVE, StrategyType.COOPERATIVE]
        spot = np.full(n, 0.40)
        model = CommunityModel(profiles, spot, initial_strategies=strats, seed=42)

        model.step()

        assert model._last_result is not None
        assert model._last_result.total_community_volume_kwh > 0

    def test_settlements_distributed(self):
        """After a step, agents have non-zero total_cost."""
        n = 48
        profiles = [
            _make_profile(n, load=2.0, pv=0.0, battery_kwh=0.0),
            _make_profile(n, load=0.0, pv=2.0, battery_kwh=0.0),
        ]
        strats = [StrategyType.COOPERATIVE, StrategyType.COOPERATIVE]
        spot = np.full(n, 0.40)
        model = CommunityModel(profiles, spot, initial_strategies=strats, seed=42)

        model.step()

        agents = list(model.agents_by_type[HouseholdAgent])
        costs = [a.total_cost for a in agents]
        # At least one agent should have non-zero cost
        assert any(c != 0 for c in costs)

    def test_clearing_history_updated(self):
        """Clearing price is appended to history when trades occur."""
        n = 48
        profiles = [
            _make_profile(n, load=2.0, pv=0.0, battery_kwh=0.0),
            _make_profile(n, load=0.0, pv=2.0, battery_kwh=0.0),
        ]
        strats = [StrategyType.COOPERATIVE, StrategyType.COOPERATIVE]
        spot = np.full(n, 0.40)
        model = CommunityModel(profiles, spot, initial_strategies=strats, seed=42)

        model.step()

        assert len(model.clearing_history) == 1
        assert model.clearing_history[0] > 0

    def test_hour_advances(self):
        """current_hour increments after each step."""
        n = 48
        profiles = [_make_profile(n)]
        spot = np.full(n, 0.40)
        model = CommunityModel(profiles, spot, seed=42)

        model.step()
        assert model.current_hour == 1

        model.step()
        assert model.current_hour == 2


# ── TestMonthBoundary ────────────────────────────────────────────────────


class TestMonthBoundary:
    """Month boundary detection and imitation triggering."""

    def test_month_boundary_detection(self):
        """_month_of_hour returns correct month."""
        n = 48
        profiles = [_make_profile(n)]
        spot = np.full(n, 0.40)
        model = CommunityModel(profiles, spot, seed=42)

        # Hour 0 of Jan 1
        assert model._month_of_hour(0) == 1
        # Last hour of January: 31 days × 24 hours - 1 = 743
        assert model._month_of_hour(743) == 1
        # First hour of February: 744
        assert model._month_of_hour(744) == 2

    def test_imitation_triggers_at_boundary(self):
        """Strategies can change at month boundaries."""
        # Run for ~750 hours (past Jan→Feb boundary at hour 743)
        n = 750
        profiles = [_make_profile(n, load=2.0, pv=0.5, battery_kwh=0.0) for _ in range(5)]
        spot = np.full(n, 0.40)
        # Mix of strategies
        strats = [
            StrategyType.GREEDY, StrategyType.COOPERATIVE,
            StrategyType.ADAPTIVE, StrategyType.ARBITRAGEUR,
            StrategyType.AUTARKIC,
        ]
        model = CommunityModel(
            profiles, spot,
            initial_strategies=strats,
            mutation_rate=0.5,  # high mutation to ensure changes
            seed=42,
        )

        # Record strategies before
        agents = list(model.agents_by_type[HouseholdAgent])
        before = [a.strategy for a in agents]

        # Run past boundary
        for _ in range(n):
            model.step()

        after = [a.strategy for a in agents]
        # With 50% mutation rate and 5 agents, strategies should differ
        assert before != after

    def test_payoffs_reset_after_imitation(self):
        """period_payoff is zeroed after imitation."""
        # 744 hours = exactly January (boundary at hour 743)
        n = 744
        profiles = [_make_profile(n, load=2.0, pv=0.5, battery_kwh=0.0) for _ in range(3)]
        spot = np.full(n, 0.40)
        model = CommunityModel(profiles, spot, mutation_rate=0.0, seed=42)

        for _ in range(n):
            model.step()

        agents = list(model.agents_by_type[HouseholdAgent])
        for agent in agents:
            # After imitation, payoff should be reset to 0
            assert agent.period_payoff == pytest.approx(0.0)


# ── TestFullSimulation ───────────────────────────────────────────────────


class TestFullSimulation:
    """Run a short simulation to completion."""

    def _run_sim(self, n_hours: int = 168, n_agents: int = 3) -> CommunityModel:
        """Run a 1-week simulation with synthetic data."""
        profiles = [
            _make_profile(n_hours, load=1.5, pv=0.8, battery_kwh=5.0)
            for _ in range(n_agents)
        ]
        spot = np.full(n_hours, 0.40)
        model = CommunityModel(profiles, spot, seed=42)
        for _ in range(n_hours):
            model.step()
        return model

    def test_runs_to_completion(self):
        """Model completes all hours without error."""
        model = self._run_sim()
        assert model.current_hour == 168
        assert model.running is False

    def test_model_stops(self):
        """Extra steps after completion are no-ops."""
        model = self._run_sim()
        model.step()  # should not raise
        assert model.current_hour == 168

    def test_data_collected(self):
        """DataCollector has entries for each step."""
        model = self._run_sim()
        model_data = model.datacollector.get_model_vars_dataframe()
        assert len(model_data) == 168

    def test_total_costs_nonzero(self):
        """Agents accumulate non-zero total cost over the simulation."""
        model = self._run_sim()
        agents = list(model.agents_by_type[HouseholdAgent])
        total_costs = [a.total_cost for a in agents]
        assert all(c != 0 for c in total_costs)


# ── TestDataCollector ────────────────────────────────────────────────────


class TestDataCollector:
    """DataCollector reports correct values."""

    def test_model_reporters(self):
        """Model-level reporters populate correctly."""
        n = 48
        profiles = [
            _make_profile(n, load=2.0, pv=0.0, battery_kwh=0.0),
            _make_profile(n, load=0.0, pv=2.0, battery_kwh=0.0),
        ]
        strats = [StrategyType.COOPERATIVE, StrategyType.COOPERATIVE]
        spot = np.full(n, 0.40)
        model = CommunityModel(profiles, spot, initial_strategies=strats, seed=42)

        model.step()
        df = model.datacollector.get_model_vars_dataframe()

        assert "community_volume_kwh" in df.columns
        assert "clearing_price_pln" in df.columns
        assert "n_trades" in df.columns
        assert df["community_volume_kwh"].iloc[0] > 0

    def test_agent_reporters(self):
        """Agent-level reporters populate correctly."""
        n = 48
        profiles = [_make_profile(n) for _ in range(3)]
        spot = np.full(n, 0.40)
        model = CommunityModel(profiles, spot, seed=42)

        model.step()
        df = model.datacollector.get_agent_vars_dataframe()

        assert "strategy" in df.columns
        assert "total_cost_pln" in df.columns
        assert "battery_soc_frac" in df.columns

    def test_cost_decomposition_reporters(self):
        """Agent-level cost decomposition reporters populate correctly."""
        n = 48
        profiles = [
            _make_profile(n, load=2.0, pv=0.0, battery_kwh=0.0),
            _make_profile(n, load=0.0, pv=2.0, battery_kwh=0.0),
        ]
        strats = [StrategyType.COOPERATIVE, StrategyType.COOPERATIVE]
        spot = np.full(n, 0.40)
        model = CommunityModel(profiles, spot, initial_strategies=strats, seed=42)

        model.step()
        df = model.datacollector.get_agent_vars_dataframe()

        for col in ["community_bought_cost", "grid_bought_cost",
                     "community_sold_revenue", "grid_sold_revenue"]:
            assert col in df.columns

    def test_strategy_tracking_over_time(self):
        """Agent strategy values are recorded each step."""
        n = 48
        profiles = [_make_profile(n) for _ in range(3)]
        strats = [StrategyType.GREEDY, StrategyType.COOPERATIVE, StrategyType.ADAPTIVE]
        spot = np.full(n, 0.40)
        model = CommunityModel(profiles, spot, initial_strategies=strats, seed=42)

        for _ in range(5):
            model.step()

        df = model.datacollector.get_agent_vars_dataframe()
        # 5 steps × 3 agents = 15 rows
        assert len(df) == 15
        # All strategies should be valid StrategyType values
        valid = {s.value for s in StrategyType}
        assert set(df["strategy"].unique()).issubset(valid)


# ── TestCostDecomposition ───────────────────────────────────────────────


class TestCostDecomposition:
    """Cost decomposition accumulators on HouseholdAgent."""

    def test_fields_exist(self):
        """Cost decomposition fields are initialized to zero."""
        n = 48
        profiles = [_make_profile(n)]
        spot = np.full(n, 0.40)
        model = CommunityModel(profiles, spot, seed=42)
        agent = list(model.agents_by_type[HouseholdAgent])[0]

        assert agent.community_bought_cost == 0.0
        assert agent.grid_bought_cost == 0.0
        assert agent.community_sold_revenue == 0.0
        assert agent.grid_sold_revenue == 0.0

    def test_decomposition_sums_to_total(self):
        """Sum of cost components equals total_cost after simulation."""
        n = 168  # 1 week
        profiles = [
            _make_profile(n, load=2.0, pv=0.0, battery_kwh=0.0),  # buyer
            _make_profile(n, load=0.0, pv=2.0, battery_kwh=0.0),  # seller
        ]
        strats = [StrategyType.COOPERATIVE, StrategyType.COOPERATIVE]
        spot = np.full(n, 0.40)
        model = CommunityModel(profiles, spot, initial_strategies=strats, seed=42)

        for _ in range(n):
            model.step()

        for agent in model.agents_by_type[HouseholdAgent]:
            # total_cost = bought_costs - sold_revenues
            reconstructed = (
                agent.community_bought_cost
                + agent.grid_bought_cost
                - agent.community_sold_revenue
                - agent.grid_sold_revenue
            )
            assert reconstructed == pytest.approx(agent.total_cost, abs=1e-9)

    def test_buyer_accumulates_bought_costs(self):
        """A net buyer should have positive bought costs."""
        n = 48
        profiles = [
            _make_profile(n, load=2.0, pv=0.0, battery_kwh=0.0),  # buyer
            _make_profile(n, load=0.0, pv=2.0, battery_kwh=0.0),  # seller
        ]
        strats = [StrategyType.COOPERATIVE, StrategyType.COOPERATIVE]
        spot = np.full(n, 0.40)
        model = CommunityModel(profiles, spot, initial_strategies=strats, seed=42)

        for _ in range(n):
            model.step()

        buyer = list(model.agents_by_type[HouseholdAgent])[0]
        assert buyer.community_bought_cost > 0 or buyer.grid_bought_cost > 0

    def test_seller_accumulates_revenue(self):
        """A net seller should have positive sold revenue."""
        n = 48
        profiles = [
            _make_profile(n, load=2.0, pv=0.0, battery_kwh=0.0),  # buyer
            _make_profile(n, load=0.0, pv=2.0, battery_kwh=0.0),  # seller
        ]
        strats = [StrategyType.COOPERATIVE, StrategyType.COOPERATIVE]
        spot = np.full(n, 0.40)
        model = CommunityModel(profiles, spot, initial_strategies=strats, seed=42)

        for _ in range(n):
            model.step()

        seller = list(model.agents_by_type[HouseholdAgent])[1]
        assert seller.community_sold_revenue > 0 or seller.grid_sold_revenue > 0

    def test_grid_only_has_no_community_costs(self):
        """Autarkic agents (grid-only effective) have zero community costs."""
        n = 48
        profiles = [
            _make_profile(n, load=2.0, pv=0.0, battery_kwh=0.0),
            _make_profile(n, load=0.0, pv=2.0, battery_kwh=0.0),
        ]
        strats = [StrategyType.AUTARKIC, StrategyType.AUTARKIC]
        spot = np.full(n, 0.40)
        model = CommunityModel(profiles, spot, initial_strategies=strats, seed=42)

        for _ in range(n):
            model.step()

        for agent in model.agents_by_type[HouseholdAgent]:
            assert agent.community_bought_cost == pytest.approx(0.0)
            assert agent.community_sold_revenue == pytest.approx(0.0)
