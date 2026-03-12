"""Tests for the experiments module (batch runner & sweep infrastructure)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from energy_community_game_theory.config import SimConfig
from energy_community_game_theory.experiments import (
    RunSummary,
    SweepConfig,
    SweepResult,
    _extract_strategy_history,
    _mixed_strategies,
    battery_sweep,
    discount_sweep,
    pv_heterogeneity_sweep,
    run_batch,
    run_sweep,
    summarize_result,
)
from energy_community_game_theory.runner import SimulationResult, run_simulation
from energy_community_game_theory.strategies import StrategyType


# ── Helpers ──────────────────────────────────────────────────────────────


def _has_data() -> bool:
    """Check if sensor data files are available."""
    return SimConfig().grid_power_path.exists()


skip_no_data = pytest.mark.skipif(not _has_data(), reason="Sensor data not available")


# ── _mixed_strategies ────────────────────────────────────────────────────


class TestMixedStrategies:
    def test_20_households_equal_split(self):
        result = _mixed_strategies(20)
        assert len(result) == 20
        counts = {}
        for s in result:
            counts[s] = counts.get(s, 0) + 1
        # 20 / 5 = 4 per type
        for st in StrategyType:
            assert counts[st] == 4

    def test_round_robin_for_non_multiple(self):
        result = _mixed_strategies(7)
        assert len(result) == 7
        # First 5 cover all types, then wraps around
        types_seen = set(result)
        assert types_seen == set(StrategyType)


# ── summarize_result ─────────────────────────────────────────────────────


class TestSummarizeResult:
    @skip_no_data
    def test_summary_fields_populated(self):
        """Run a short sim and verify summary has correct structure."""
        config = SimConfig(n_households=5)
        strats = list(StrategyType)
        result = run_simulation(
            config=config, initial_strategies=strats, seed=42,
            n_hours=48, progress=False,
        )
        summary = summarize_result(result, seed=42, initial_strategies=strats)

        assert isinstance(summary, RunSummary)
        assert summary.seed == 42
        assert summary.total_hours == 48
        assert len(summary.total_costs_per_agent) == 5
        assert summary.mean_cost == pytest.approx(np.mean(summary.total_costs_per_agent))
        assert summary.total_community_volume_kwh >= 0
        assert summary.hours_with_trades >= 0
        assert summary.hours_with_trades <= 48
        assert isinstance(summary.strategy_history, pd.DataFrame)
        assert summary.elapsed_seconds > 0

    @skip_no_data
    def test_final_strategy_counts_sum_to_n(self):
        config = SimConfig(n_households=5)
        result = run_simulation(
            config=config, seed=0, n_hours=48, progress=False,
        )
        summary = summarize_result(result, seed=0)
        total = sum(summary.final_strategy_counts.values())
        assert total == 5

    @skip_no_data
    def test_strategy_history_columns(self):
        config = SimConfig(n_households=5)
        result = run_simulation(
            config=config, seed=0, n_hours=72, progress=False,
        )
        summary = summarize_result(result, seed=0)
        for st in StrategyType:
            assert st.value in summary.strategy_history.columns


# ── run_batch ────────────────────────────────────────────────────────────


class TestRunBatch:
    @skip_no_data
    def test_empty_batch(self):
        assert run_batch([]) == []

    @skip_no_data
    def test_single_run(self):
        config = SimConfig(n_households=5)
        strats = _mixed_strategies(5)
        configs = [(config, strats, 0, 48)]
        results = run_batch(configs, progress=False)
        assert len(results) == 1
        assert isinstance(results[0], RunSummary)

    @skip_no_data
    def test_multiple_runs_different_seeds(self):
        config = SimConfig(n_households=5)
        strats = _mixed_strategies(5)
        configs = [(config, strats, seed, 48) for seed in range(3)]
        results = run_batch(configs, max_workers=2, progress=False)
        assert len(results) == 3
        # Different seeds should produce different results (usually)
        costs = [r.mean_cost for r in results]
        # At minimum, all should be finite
        assert all(np.isfinite(c) for c in costs)


# ── SweepConfig constructors ────────────────────────────────────────────


class TestSweepConstructors:
    def test_discount_sweep_defaults(self):
        sc = discount_sweep()
        assert sc.parameter_name == "community_distribution_discount"
        assert sc.parameter_values == [0.0, 0.25, 0.5, 0.75, 1.0]
        assert sc.n_reps == 30

    def test_discount_sweep_custom(self):
        sc = discount_sweep(discounts=[0.0, 0.5], n_reps=5)
        assert sc.parameter_values == [0.0, 0.5]
        assert sc.n_reps == 5

    def test_battery_sweep_defaults(self):
        sc = battery_sweep()
        assert sc.parameter_name == "household_battery_range"
        assert len(sc.parameter_values) == 4

    def test_pv_heterogeneity_sweep_defaults(self):
        sc = pv_heterogeneity_sweep()
        assert sc.parameter_name == "household_pv_range"
        assert len(sc.parameter_values) == 3


# ── run_sweep ────────────────────────────────────────────────────────────


class TestRunSweep:
    @skip_no_data
    def test_small_sweep(self):
        """Minimal sweep: 2 values × 2 reps = 4 runs."""
        sc = discount_sweep(
            discounts=[0.0, 0.5], n_reps=2,
            base_config=SimConfig(n_households=5),
            n_hours=48,
        )
        result = run_sweep(sc, max_workers=2, progress=False)

        assert isinstance(result, SweepResult)
        assert len(result.summaries) == 4  # 2 values × 2 reps
        assert len(result.parameter_values_per_run) == 4
        # First 2 runs should have discount=0.0, next 2 should have discount=0.5
        assert result.parameter_values_per_run[:2] == [0.0, 0.0]
        assert result.parameter_values_per_run[2:] == [0.5, 0.5]
