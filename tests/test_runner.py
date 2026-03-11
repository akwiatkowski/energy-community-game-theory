"""Tests for the runner module (end-to-end simulation convenience layer)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from energy_community_game_theory.config import SimConfig
from energy_community_game_theory.data_loader import (
    HouseholdProfile,
    compute_common_index,
)
from energy_community_game_theory.runner import SimulationResult, run_simulation


# ── compute_common_index ──────────────────────────────────────────────────


class TestComputeCommonIndex:
    """Tests for the exposed index intersection helper."""

    def test_intersection_of_two_series(self):
        idx_a = pd.date_range("2024-01-01", periods=100, freq="h", tz="UTC")
        idx_b = pd.date_range("2024-01-01 12:00", periods=100, freq="h", tz="UTC")
        s_a = pd.Series(1.0, index=idx_a)
        s_b = pd.Series(2.0, index=idx_b)

        result = compute_common_index(s_a, s_b)

        # Overlap is hours 12..99 of idx_a = 88 hours
        assert len(result) == 88
        assert result[0] == idx_b[0]
        assert result[-1] == idx_a[-1]

    def test_intersection_with_heat_pump(self):
        idx_a = pd.date_range("2024-01-01", periods=100, freq="h", tz="UTC")
        idx_b = pd.date_range("2024-01-01", periods=80, freq="h", tz="UTC")
        idx_c = pd.date_range("2024-01-01 10:00", periods=100, freq="h", tz="UTC")
        s_a = pd.Series(1.0, index=idx_a)
        s_b = pd.Series(2.0, index=idx_b)
        s_c = pd.Series(3.0, index=idx_c)

        result = compute_common_index(s_a, s_b, s_c)

        # idx_a ∩ idx_b = hours 0..79 (80 h)
        # ∩ idx_c (starts at hour 10) = hours 10..79 = 70 hours
        assert len(result) == 70

    def test_no_heat_pump_returns_two_way_intersection(self):
        idx = pd.date_range("2024-06-01", periods=48, freq="h", tz="UTC")
        s_a = pd.Series(1.0, index=idx)
        s_b = pd.Series(2.0, index=idx)

        result = compute_common_index(s_a, s_b, heat_pump_load=None)
        assert len(result) == 48


# ── SimulationResult (basic) ─────────────────────────────────────────────


class TestSimulationResultSmoke:
    """Smoke test: run_simulation with synthetic data via a small config.

    We can't easily mock file I/O for run_simulation, so this tests
    with real data files if available, otherwise skips.
    """

    @pytest.fixture
    def default_config(self) -> SimConfig:
        return SimConfig(n_households=5)

    def test_run_simulation_short(self, default_config: SimConfig):
        """Run a short simulation (168 hours = 1 week) with real data."""
        if not default_config.grid_power_path.exists():
            pytest.skip("Sensor data files not available")

        result = run_simulation(
            config=default_config,
            seed=42,
            n_hours=168,
            progress=False,
        )

        assert isinstance(result, SimulationResult)
        assert result.elapsed_seconds > 0
        assert len(result.model_df) == 168
        assert len(result.spot_prices) == 168
        assert len(result.common_index) == 168
        assert len(result.profiles) == 5

        # Agent dataframe should have 168 steps × 5 agents
        assert len(result.agent_df) == 168 * 5

        # Community volume should be non-negative
        assert (result.model_df["community_volume_kwh"] >= 0).all()

    def test_run_simulation_strategies_assigned(self, default_config: SimConfig):
        """Initial strategies are correctly assigned."""
        if not default_config.grid_power_path.exists():
            pytest.skip("Sensor data files not available")

        from energy_community_game_theory.strategies import StrategyType

        strategies = [
            StrategyType.GREEDY,
            StrategyType.COOPERATIVE,
            StrategyType.ADAPTIVE,
            StrategyType.ARBITRAGEUR,
            StrategyType.AUTARKIC,
        ]

        result = run_simulation(
            config=default_config,
            initial_strategies=strategies,
            seed=42,
            n_hours=24,
            progress=False,
        )

        # Check first hour's agent strategies match what we requested.
        # Mesa DataCollector uses 1-based step numbering.
        first_step = result.agent_df.xs(1, level="Step")
        recorded = set(first_step["strategy"].values)
        expected = {s.value for s in strategies}
        assert recorded == expected
