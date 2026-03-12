"""Tests for the analysis module."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from energy_community_game_theory.analysis import (
    ConvergenceResult,
    NashResult,
    compute_grid_only_baseline,
    compute_payoff_matrix,
    compute_sweep_metrics,
    detect_convergence,
    detect_nash_equilibrium,
    invasion_experiment_configs,
    strategy_distribution_summary,
)
from energy_community_game_theory.config import SimConfig
from energy_community_game_theory.data_loader import HouseholdProfile
from energy_community_game_theory.experiments import RunSummary
from energy_community_game_theory.strategies import StrategyType


# ── Helpers ──────────────────────────────────────────────────────────────


def _make_strategy_history(
    n_steps: int = 20,
    stable: bool = True,
) -> pd.DataFrame:
    """Create a synthetic strategy history DataFrame.

    If stable=True, the distribution stays constant after step 5.
    If stable=False, it fluctuates throughout.
    """
    strategies = [s.value for s in StrategyType]
    records = []

    for step in range(n_steps):
        if stable and step >= 5:
            # Stable: 8 Arbitrageur, 7 Autarkic, 3 Cooperative, 1 Greedy, 1 Adaptive
            row = {
                "GREEDY": 1, "COOPERATIVE": 3, "ADAPTIVE": 1,
                "ARBITRAGEUR": 8, "AUTARKIC": 7,
            }
        else:
            # Fluctuating: random-ish distribution
            rng = np.random.default_rng(step)
            counts = rng.multinomial(20, [0.2, 0.2, 0.2, 0.2, 0.2])
            row = dict(zip(strategies, counts))
        row["step"] = step
        records.append(row)

    return pd.DataFrame(records).set_index("step")


def _make_run_summary(
    seed: int = 0,
    initial_strategies: list[StrategyType] | None = None,
    final_counts: dict[str, int] | None = None,
    costs: list[float] | None = None,
    n_hours: int = 100,
) -> RunSummary:
    """Create a synthetic RunSummary for testing."""
    if initial_strategies is None:
        initial_strategies = [StrategyType.COOPERATIVE] * 20
    if final_counts is None:
        final_counts = {"ARBITRAGEUR": 12, "AUTARKIC": 7, "COOPERATIVE": 1}
    if costs is None:
        costs = [100.0 + i * 5.0 for i in range(20)]

    return RunSummary(
        seed=seed,
        config=SimConfig(),
        initial_strategies=initial_strategies,
        final_strategy_counts=final_counts,
        total_costs_per_agent=costs,
        mean_cost=float(np.mean(costs)),
        total_community_volume_kwh=500.0,
        hours_with_trades=80,
        total_hours=n_hours,
        strategy_history=_make_strategy_history(),
        elapsed_seconds=0.5,
    )


# ── detect_convergence ───────────────────────────────────────────────────


class TestDetectConvergence:
    def test_stable_history_converges(self):
        """A distribution that stabilises should be detected as converged."""
        hist = _make_strategy_history(n_steps=20, stable=True)
        result = detect_convergence(hist, window=3, threshold=0.05)

        assert isinstance(result, ConvergenceResult)
        assert result.converged is True
        assert result.converged_at_step is not None
        # Should converge around step 5-8 (after initial fluctuation stops)
        assert result.converged_at_step <= 10

    def test_unstable_history_does_not_converge(self):
        """A fluctuating distribution should not be detected as converged."""
        hist = _make_strategy_history(n_steps=20, stable=False)
        result = detect_convergence(hist, window=3, threshold=0.01)

        assert isinstance(result, ConvergenceResult)
        assert result.converged is False
        assert result.converged_at_step is None

    def test_single_step_is_converged(self):
        """A single-step history is trivially converged."""
        hist = pd.DataFrame(
            {"GREEDY": [4], "COOPERATIVE": [4], "ADAPTIVE": [4],
             "ARBITRAGEUR": [4], "AUTARKIC": [4]},
            index=pd.Index([0], name="step"),
        )
        result = detect_convergence(hist)
        assert result.converged is True

    def test_final_distribution_sums_to_one(self):
        hist = _make_strategy_history(n_steps=10, stable=True)
        result = detect_convergence(hist)
        total = sum(result.final_distribution.values())
        assert total == pytest.approx(1.0)

    def test_strict_threshold_detects_exact_stability(self):
        """With threshold=0.0, only perfectly constant histories converge."""
        hist = _make_strategy_history(n_steps=20, stable=True)
        result = detect_convergence(hist, window=3, threshold=0.0)
        # After step 5, the distribution is exactly constant, so it should converge
        assert result.converged is True


# ── compute_payoff_matrix ────────────────────────────────────────────────


class TestComputePayoffMatrix:
    def test_5x5_matrix_shape(self):
        """Payoff matrix should be 5×5 with correct labels."""
        # Create invasion summaries: for each (i,j), one run with 1 invader
        summaries = []
        strategies = list(StrategyType)
        for inv in strategies:
            for res in strategies:
                init = [res] * 20
                init[0] = inv
                costs = [100.0] * 20
                # Invader has different cost depending on pair
                costs[0] = 50.0 + strategies.index(inv) * 10 + strategies.index(res) * 5
                s = _make_run_summary(
                    initial_strategies=init,
                    final_counts={res.value: 19, inv.value: 1},
                    costs=costs,
                )
                summaries.append(s)

        matrix = compute_payoff_matrix(summaries)

        assert matrix.shape == (5, 5)
        assert list(matrix.index) == [s.value for s in strategies]
        assert list(matrix.columns) == [s.value for s in strategies]
        # All cells should be populated
        assert not matrix.isna().any().any()

    def test_diagonal_is_homogeneous(self):
        """Diagonal entries should reflect invader=resident (homogeneous runs)."""
        summaries = []
        strategies = list(StrategyType)
        for s in strategies:
            init = [s] * 20
            costs = [100.0] * 20
            sm = _make_run_summary(
                initial_strategies=init,
                final_counts={s.value: 20},
                costs=costs,
            )
            summaries.append(sm)

        matrix = compute_payoff_matrix(summaries)
        for s in strategies:
            # Diagonal should be the mean cost of the single invader
            assert not pd.isna(matrix.loc[s.value, s.value])

    def test_empty_summaries(self):
        matrix = compute_payoff_matrix([])
        assert matrix.shape == (5, 5)
        assert matrix.isna().all().all()


# ── detect_nash_equilibrium ──────────────────────────────────────────────


class TestDetectNashEquilibrium:
    def test_dominant_strategy(self):
        """A strategy that's cheapest everywhere should be dominant + Nash."""
        strategies = [s.value for s in StrategyType]
        # ARBITRAGEUR is cheapest in every column
        data = np.array([
            [90, 95, 92, 88, 91],   # GREEDY
            [85, 80, 82, 83, 84],   # COOPERATIVE
            [88, 87, 86, 85, 89],   # ADAPTIVE
            [70, 72, 71, 69, 73],   # ARBITRAGEUR (cheapest everywhere)
            [95, 93, 94, 92, 96],   # AUTARKIC
        ], dtype=float)
        matrix = pd.DataFrame(data, index=strategies, columns=strategies)

        result = detect_nash_equilibrium(matrix)

        assert isinstance(result, NashResult)
        assert result.dominant_strategy == "ARBITRAGEUR"
        assert result.is_nash["ARBITRAGEUR"] is True

    def test_no_nash(self):
        """Rock-paper-scissors-like matrix has no Nash in pure strategies."""
        strategies = [s.value for s in StrategyType]
        # Each strategy beats one but loses to another
        data = np.array([
            [50, 30, 70, 60, 40],
            [70, 50, 30, 40, 60],
            [30, 70, 50, 80, 20],
            [40, 60, 20, 50, 70],
            [60, 40, 80, 30, 50],
        ], dtype=float)
        matrix = pd.DataFrame(data, index=strategies, columns=strategies)

        result = detect_nash_equilibrium(matrix)

        # Check that not all are Nash (cyclic dominance)
        nash_count = sum(v for v in result.is_nash.values())
        assert nash_count < len(strategies)  # not everyone can be Nash

    def test_best_response_populated(self):
        strategies = [s.value for s in StrategyType]
        data = np.ones((5, 5)) * 100
        data[0, :] = 50  # GREEDY is always cheapest
        matrix = pd.DataFrame(data, index=strategies, columns=strategies)

        result = detect_nash_equilibrium(matrix)
        # Best response to every resident should be GREEDY
        for col in strategies:
            assert result.best_response[col] == "GREEDY"


# ── compute_grid_only_baseline ───────────────────────────────────────────


class TestComputeGridOnlyBaseline:
    def test_deficit_household(self):
        """Household with pure deficit pays retail for everything."""
        config = SimConfig(grid_retail_price=0.75)
        profiles = [
            HouseholdProfile(
                load_kwh=np.array([1.0, 1.0, 1.0]),
                pv_kwh=np.array([0.0, 0.0, 0.0]),
                has_heat_pump=False,
                pv_capacity_kw=0.0,
                battery_capacity_kwh=0.0,
            )
        ]
        spot = np.array([0.4, 0.4, 0.4])

        costs = compute_grid_only_baseline(profiles, spot, config)
        # 3 hours × 1.0 kWh × 0.75 PLN/kWh = 2.25 PLN
        assert costs[0] == pytest.approx(2.25)

    def test_surplus_household(self):
        """Household with pure surplus earns spot revenue."""
        config = SimConfig(grid_retail_price=0.75)
        profiles = [
            HouseholdProfile(
                load_kwh=np.array([0.0, 0.0]),
                pv_kwh=np.array([2.0, 2.0]),
                has_heat_pump=False,
                pv_capacity_kw=6.0,
                battery_capacity_kwh=0.0,
            )
        ]
        spot = np.array([0.4, 0.5])

        costs = compute_grid_only_baseline(profiles, spot, config)
        # Hour 0: net = -2.0 kWh × 0.4 = -0.8 (revenue)
        # Hour 1: net = -2.0 kWh × 0.5 = -1.0 (revenue)
        # Total = -1.8 PLN
        assert costs[0] == pytest.approx(-1.8)

    def test_mixed_household(self):
        """Household with both deficit and surplus hours."""
        config = SimConfig(grid_retail_price=0.75)
        profiles = [
            HouseholdProfile(
                load_kwh=np.array([2.0, 0.5]),
                pv_kwh=np.array([0.0, 3.0]),
                has_heat_pump=False,
                pv_capacity_kw=6.0,
                battery_capacity_kwh=0.0,
            )
        ]
        spot = np.array([0.3, 0.5])

        costs = compute_grid_only_baseline(profiles, spot, config)
        # Hour 0: deficit 2.0 × 0.75 = 1.50
        # Hour 1: surplus -2.5 × 0.5 = -1.25
        # Total = 0.25
        assert costs[0] == pytest.approx(0.25)

    def test_multiple_households(self):
        config = SimConfig(grid_retail_price=0.75)
        profiles = [
            HouseholdProfile(
                load_kwh=np.array([1.0]),
                pv_kwh=np.array([0.0]),
                has_heat_pump=False, pv_capacity_kw=0.0, battery_capacity_kwh=0.0,
            ),
            HouseholdProfile(
                load_kwh=np.array([0.0]),
                pv_kwh=np.array([1.0]),
                has_heat_pump=False, pv_capacity_kw=6.0, battery_capacity_kwh=0.0,
            ),
        ]
        spot = np.array([0.4])

        costs = compute_grid_only_baseline(profiles, spot, config)
        assert len(costs) == 2
        assert costs[0] == pytest.approx(0.75)  # buy at retail
        assert costs[1] == pytest.approx(-0.4)  # sell at spot


# ── invasion_experiment_configs ──────────────────────────────────────────


class TestInvasionExperimentConfigs:
    def test_correct_count(self):
        """5 strategies × 5 residents × n_reps = 25 × n_reps."""
        configs = invasion_experiment_configs(SimConfig(), n_reps=3, n_hours=48)
        assert len(configs) == 5 * 5 * 3  # 75

    def test_config_structure(self):
        configs = invasion_experiment_configs(SimConfig(), n_reps=1, n_hours=48)
        for cfg, init_strats, seed, nh in configs:
            assert isinstance(cfg, SimConfig)
            assert isinstance(init_strats, list)
            assert all(isinstance(s, StrategyType) for s in init_strats)
            assert len(init_strats) == 20

    def test_invasion_setup(self):
        """Each config should have 1 invader + 19 residents."""
        configs = invasion_experiment_configs(SimConfig(), n_reps=1, n_hours=48)
        for cfg, init_strats, seed, nh in configs:
            counts = {}
            for s in init_strats:
                counts[s.value] = counts.get(s.value, 0) + 1
            # Either homogeneous (1 type = 20) or invasion (2 types: 1 + 19)
            assert len(counts) <= 2
            if len(counts) == 2:
                vals = sorted(counts.values())
                assert vals == [1, 19]


# ── strategy_distribution_summary ────────────────────────────────────────


class TestStrategyDistributionSummary:
    def test_basic_summary(self):
        summaries = [
            _make_run_summary(seed=0, final_counts={"ARBITRAGEUR": 12, "AUTARKIC": 8}),
            _make_run_summary(seed=1, final_counts={"COOPERATIVE": 20}),
        ]
        df = strategy_distribution_summary(summaries)
        assert len(df) == 2
        assert "seed" in df.columns
        for st in StrategyType:
            assert st.value in df.columns
        # First run
        assert df.iloc[0]["ARBITRAGEUR"] == 12
        assert df.iloc[0]["AUTARKIC"] == 8
        # Second run
        assert df.iloc[1]["COOPERATIVE"] == 20


# ── compute_sweep_metrics ────────────────────────────────────────────────


class TestComputeSweepMetrics:
    def test_grouping(self):
        """Metrics should be grouped by parameter value."""
        summaries = [
            _make_run_summary(seed=0),
            _make_run_summary(seed=1),
            _make_run_summary(seed=2),
            _make_run_summary(seed=3),
        ]
        param_values = [0.0, 0.0, 0.5, 0.5]

        df = compute_sweep_metrics(summaries, param_values)
        assert len(df) == 2
        assert "parameter_value" in df.columns
        assert "mean_cost" in df.columns
        assert "std_cost" in df.columns
        assert "n_runs" in df.columns
        assert set(df["parameter_value"]) == {0.0, 0.5}
        assert all(df["n_runs"] == 2)
