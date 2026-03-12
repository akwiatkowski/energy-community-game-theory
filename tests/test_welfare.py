"""Tests for welfare decomposition and Shapley value analysis (Phase 6)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from energy_community_game_theory.analysis import compute_grid_only_baseline
from energy_community_game_theory.config import SimConfig
from energy_community_game_theory.data_loader import HouseholdProfile
from energy_community_game_theory.model import CommunityModel, HouseholdAgent
from energy_community_game_theory.runner import SimulationResult
from energy_community_game_theory.strategies import StrategyType
from energy_community_game_theory.welfare import (
    cost_decomposition,
    compute_strategy_shapley,
    monte_carlo_shapley,
    savings_by_equipment,
    savings_by_strategy,
    strategy_coalition_value,
)


# ── Helpers ──────────────────────────────────────────────────────────────


def _make_profile(
    n_hours: int,
    load: float = 1.0,
    pv: float = 0.5,
    battery_kwh: float = 5.0,
    pv_capacity_kw: float = 6.0,
) -> HouseholdProfile:
    """Create a constant-value household profile for testing."""
    return HouseholdProfile(
        load_kwh=np.full(n_hours, load),
        pv_kwh=np.full(n_hours, pv),
        has_heat_pump=False,
        pv_capacity_kw=pv_capacity_kw,
        battery_capacity_kwh=battery_kwh,
    )


def _run_sim(
    n_hours: int = 168,
    n_agents: int = 4,
    seed: int = 42,
    strategies: list[StrategyType] | None = None,
    mutation_rate: float = 0.01,
) -> SimulationResult:
    """Run a short simulation with synthetic data, return SimulationResult."""
    profiles = [
        _make_profile(n_hours, load=1.5 + 0.3 * i, pv=0.5 + 0.2 * i,
                       battery_kwh=5.0 * (i % 2))
        for i in range(n_agents)
    ]
    spot = np.full(n_hours, 0.40)
    config = SimConfig()

    if strategies is None:
        strategies = [StrategyType.COOPERATIVE] * n_agents

    model = CommunityModel(
        profiles, spot, config=config,
        initial_strategies=strategies, seed=seed,
        mutation_rate=mutation_rate,
    )
    for _ in range(n_hours):
        model.step()

    return SimulationResult(
        model=model,
        model_df=model.datacollector.get_model_vars_dataframe(),
        agent_df=model.datacollector.get_agent_vars_dataframe(),
        profiles=profiles,
        spot_prices=spot,
        common_index=pd.date_range("2023-01-01", periods=n_hours, freq="h"),
        config=config,
        elapsed_seconds=0.0,
    )


# ── TestCostDecomposition ────────────────────────────────────────────────


class TestCostDecomposition:
    """cost_decomposition() returns correct per-agent breakdown."""

    def test_returns_dataframe(self):
        result = _run_sim()
        df = cost_decomposition(result)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 4

    def test_expected_columns(self):
        result = _run_sim()
        df = cost_decomposition(result)
        expected = {
            "community_bought_cost", "grid_bought_cost",
            "community_sold_revenue", "grid_sold_revenue", "total_cost",
        }
        assert expected == set(df.columns)

    def test_decomposition_identity(self):
        """bought - sold = total_cost for every agent."""
        result = _run_sim()
        df = cost_decomposition(result)
        reconstructed = (
            df["community_bought_cost"] + df["grid_bought_cost"]
            - df["community_sold_revenue"] - df["grid_sold_revenue"]
        )
        pd.testing.assert_series_equal(
            reconstructed, df["total_cost"], atol=1e-9, check_names=False,
        )


# ── TestSavingsByStrategy ────────────────────────────────────────────────


class TestSavingsByStrategy:
    """savings_by_strategy() groups savings by final strategy."""

    def test_returns_correct_columns(self):
        result = _run_sim()
        baseline = compute_grid_only_baseline(
            result.profiles, result.spot_prices, result.config,
        )
        df = savings_by_strategy(result, baseline)
        assert set(df.columns) == {
            "strategy", "n_agents", "mean_savings", "std_savings",
        }

    def test_agent_count_matches(self):
        result = _run_sim(n_agents=6)
        baseline = compute_grid_only_baseline(
            result.profiles, result.spot_prices, result.config,
        )
        df = savings_by_strategy(result, baseline)
        assert df["n_agents"].sum() == 6

    def test_mixed_strategies(self):
        """savings_by_strategy groups by distinct final strategies."""
        n_hours = 48
        strats = [
            StrategyType.GREEDY, StrategyType.COOPERATIVE,
            StrategyType.COOPERATIVE, StrategyType.ADAPTIVE,
        ]
        profiles = [
            _make_profile(n_hours, load=1.5 + 0.3 * i, pv=0.5 + 0.2 * i,
                           battery_kwh=0.0)
            for i in range(4)
        ]
        spot = np.full(n_hours, 0.40)
        config = SimConfig()
        model = CommunityModel(
            profiles, spot, config=config,
            initial_strategies=strats, seed=42,
            mutation_rate=0.0, selection_strength=0.0,
        )
        # Run only 24 steps — not reaching the last hour, so no imitation
        for _ in range(24):
            model.step()

        result = SimulationResult(
            model=model,
            model_df=model.datacollector.get_model_vars_dataframe(),
            agent_df=model.datacollector.get_agent_vars_dataframe(),
            profiles=profiles,
            spot_prices=spot,
            common_index=pd.date_range("2023-01-01", periods=n_hours, freq="h"),
            config=config,
            elapsed_seconds=0.0,
        )
        baseline = compute_grid_only_baseline(profiles, spot, config)
        df = savings_by_strategy(result, baseline)
        # 3 distinct strategies: GREEDY, COOPERATIVE, ADAPTIVE
        assert len(df) == 3


# ── TestSavingsByEquipment ───────────────────────────────────────────────


class TestSavingsByEquipment:
    """savings_by_equipment() returns per-agent savings with equipment info."""

    def test_returns_correct_columns(self):
        result = _run_sim()
        baseline = compute_grid_only_baseline(
            result.profiles, result.spot_prices, result.config,
        )
        df = savings_by_equipment(result, baseline)
        expected = {
            "agent_id", "pv_capacity_kw", "battery_capacity_kwh",
            "strategy", "savings", "savings_pct",
        }
        assert expected == set(df.columns)

    def test_one_row_per_agent(self):
        result = _run_sim(n_agents=5)
        baseline = compute_grid_only_baseline(
            result.profiles, result.spot_prices, result.config,
        )
        df = savings_by_equipment(result, baseline)
        assert len(df) == 5

    def test_savings_pct_calculation(self):
        result = _run_sim()
        baseline = compute_grid_only_baseline(
            result.profiles, result.spot_prices, result.config,
        )
        df = savings_by_equipment(result, baseline)
        # savings_pct = savings / baseline * 100
        for _, row in df.iterrows():
            idx = df.index.get_loc(_)
            if baseline[idx] != 0:
                expected_pct = row["savings"] / baseline[idx] * 100.0
                assert row["savings_pct"] == pytest.approx(expected_pct, abs=1e-6)


# ── TestStrategyCoalitionValue ───────────────────────────────────────────


class TestStrategyCoalitionValue:
    """strategy_coalition_value() computes coalition total cost."""

    def _profiles_and_spot(self, n_hours=48, n_agents=4):
        profiles = [
            _make_profile(n_hours, load=1.5, pv=0.5, battery_kwh=0.0)
            for _ in range(n_agents)
        ]
        spot = np.full(n_hours, 0.40)
        return profiles, spot

    def test_empty_coalition_returns_value(self):
        """Empty coalition → all AUTARKIC, still produces a numeric value."""
        profiles, spot = self._profiles_and_spot()
        val = strategy_coalition_value(
            set(), profiles, spot, SimConfig(), n_hours=48, seed=42,
        )
        assert isinstance(val, float)

    def test_full_coalition_value(self):
        """Full coalition with all strategies returns a value."""
        profiles, spot = self._profiles_and_spot()
        val = strategy_coalition_value(
            set(StrategyType), profiles, spot, SimConfig(),
            n_hours=48, seed=42,
        )
        assert isinstance(val, float)

    def test_value_is_negative_cost(self):
        """Coalition value should be negative of total cost (cost is positive)."""
        profiles, spot = self._profiles_and_spot()
        val = strategy_coalition_value(
            {StrategyType.COOPERATIVE}, profiles, spot, SimConfig(),
            n_hours=48, seed=42,
        )
        # For agents with net demand (load=1.5 > pv=0.5), total cost is positive
        # so coalition value (negative cost) should be negative
        assert val < 0


# ── TestStrategyShapley ──────────────────────────────────────────────────


class TestStrategyShapley:
    """compute_strategy_shapley() computes exact Shapley values."""

    def _profiles_and_spot(self, n_hours=48, n_agents=6):
        profiles = [
            _make_profile(n_hours, load=1.0 + 0.3 * i, pv=0.5 + 0.1 * i,
                           battery_kwh=3.0 * (i % 2))
            for i in range(n_agents)
        ]
        spot = np.full(n_hours, 0.40)
        return profiles, spot

    def test_returns_all_strategies(self):
        profiles, spot = self._profiles_and_spot()
        shapley = compute_strategy_shapley(
            profiles, spot, SimConfig(), n_hours=48, seed=42,
        )
        assert set(shapley.keys()) == {s.value for s in StrategyType}

    def test_efficiency_property(self):
        """Shapley values sum to v(N) - v(∅) (efficiency axiom).

        The Shapley efficiency property states:
            Σ_i φ_i = v(N) - v(∅)
        where v(N) = value of grand coalition, v(∅) = value of empty coalition.
        """
        profiles, spot = self._profiles_and_spot()
        config = SimConfig()
        n_hours = 48

        shapley = compute_strategy_shapley(
            profiles, spot, config, n_hours=n_hours, seed=42,
        )

        v_grand = strategy_coalition_value(
            set(StrategyType), profiles, spot, config,
            n_hours=n_hours, seed=42,
        )
        v_empty = strategy_coalition_value(
            set(), profiles, spot, config,
            n_hours=n_hours, seed=42,
        )

        shapley_sum = sum(shapley.values())
        expected = v_grand - v_empty

        assert shapley_sum == pytest.approx(expected, rel=1e-6)

    def test_values_are_finite(self):
        profiles, spot = self._profiles_and_spot()
        shapley = compute_strategy_shapley(
            profiles, spot, SimConfig(), n_hours=48, seed=42,
        )
        for v in shapley.values():
            assert np.isfinite(v)


# ── TestMonteCarloShapley ────────────────────────────────────────────────


class TestMonteCarloShapley:
    """monte_carlo_shapley() approximates household Shapley values."""

    def test_returns_array_of_correct_shape(self):
        n = 4
        n_hours = 24
        profiles = [
            _make_profile(n_hours, load=1.0 + 0.2 * i, pv=0.5,
                           battery_kwh=0.0)
            for i in range(n)
        ]
        spot = np.full(n_hours, 0.40)
        values = monte_carlo_shapley(
            profiles, spot, SimConfig(),
            n_permutations=3, n_hours=n_hours, seed=42,
        )
        assert values.shape == (n,)

    def test_values_are_finite(self):
        n = 3
        n_hours = 24
        profiles = [
            _make_profile(n_hours, load=1.5, pv=0.5, battery_kwh=0.0)
            for _ in range(n)
        ]
        spot = np.full(n_hours, 0.40)
        values = monte_carlo_shapley(
            profiles, spot, SimConfig(),
            n_permutations=3, n_hours=n_hours, seed=42,
        )
        assert np.all(np.isfinite(values))

    def test_efficiency_approximate(self):
        """Sum of MC Shapley ≈ v(N) - v(∅) (with tolerance for MC noise)."""
        n = 3
        n_hours = 24
        profiles = [
            _make_profile(n_hours, load=1.5, pv=0.5, battery_kwh=0.0)
            for _ in range(n)
        ]
        spot = np.full(n_hours, 0.40)
        config = SimConfig()

        values = monte_carlo_shapley(
            profiles, spot, config,
            n_permutations=10, n_hours=n_hours, seed=42,
        )

        # v(N): all agents active
        model_full = CommunityModel(
            profiles=profiles, spot_prices=spot, config=config,
            initial_strategies=[StrategyType.COOPERATIVE] * n,
            mutation_rate=0.0, seed=42,
        )
        for _ in range(n_hours):
            model_full.step()
        v_grand = -sum(
            a.total_cost for a in model_full.agents_by_type[HouseholdAgent]
        )

        # v(∅) = 0 by construction (no agents → no cost)
        shapley_sum = values.sum()

        # Allow generous tolerance due to MC noise with few permutations
        assert shapley_sum == pytest.approx(v_grand, rel=0.3)
