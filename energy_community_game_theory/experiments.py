"""Batch runner and parameter sweep infrastructure for experiment campaigns.

Provides lightweight `RunSummary` extraction from full simulation results,
parallel batch execution via ProcessPoolExecutor, and convenience sweep
constructors for common experimental designs.
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from energy_community_game_theory.config import SimConfig
from energy_community_game_theory.runner import SimulationResult, run_simulation
from energy_community_game_theory.strategies import StrategyType


# ── RunSummary ───────────────────────────────────────────────────────────


@dataclass
class RunSummary:
    """Lightweight summary of a single simulation run.

    Extracts only the data needed for cross-run analysis, avoiding
    memory bloat from storing full DataFrames for hundreds of runs.
    """

    seed: int | None
    config: SimConfig
    initial_strategies: list[StrategyType]
    final_strategy_counts: dict[str, int]
    total_costs_per_agent: list[float]
    mean_cost: float
    total_community_volume_kwh: float
    hours_with_trades: int
    total_hours: int
    strategy_history: pd.DataFrame  # step × strategy counts (sampled daily)
    elapsed_seconds: float


def summarize_result(
    result: SimulationResult,
    seed: int | None = None,
    initial_strategies: list[StrategyType] | None = None,
) -> RunSummary:
    """Extract a lightweight RunSummary from a full SimulationResult.

    Parameters
    ----------
    result : SimulationResult
        Full simulation output.
    seed : int or None
        Seed used for this run (not stored in SimulationResult).
    initial_strategies : list[StrategyType] or None
        Initial strategies used (not stored in SimulationResult).
    """
    agent_df = result.agent_df
    model_df = result.model_df

    # Final strategy distribution: last step's agent strategies
    last_step = agent_df.index.get_level_values("Step").max()
    final_strategies = agent_df.xs(last_step, level="Step")["strategy"]
    final_counts = final_strategies.value_counts().to_dict()

    # Per-agent total costs at final step
    final_costs = agent_df.xs(last_step, level="Step")["total_cost_pln"]
    costs_list = final_costs.tolist()

    # Community trading volume
    total_volume = float(model_df["community_volume_kwh"].sum())
    hours_with_trades = int((model_df["community_volume_kwh"] > 0).sum())

    # Strategy history: sample every 24 steps (daily) for compactness
    strategy_history = _extract_strategy_history(agent_df, sample_every=24)

    return RunSummary(
        seed=seed,
        config=result.config,
        initial_strategies=initial_strategies or [],
        final_strategy_counts=final_counts,
        total_costs_per_agent=costs_list,
        mean_cost=float(np.mean(costs_list)),
        total_community_volume_kwh=total_volume,
        hours_with_trades=hours_with_trades,
        total_hours=len(model_df),
        strategy_history=strategy_history,
        elapsed_seconds=result.elapsed_seconds,
    )


def _extract_strategy_history(
    agent_df: pd.DataFrame, sample_every: int = 24
) -> pd.DataFrame:
    """Extract strategy distribution over time, sampled at regular intervals.

    Returns a DataFrame with columns = strategy names, index = step number,
    values = count of agents with that strategy at each sampled step.
    """
    steps = agent_df.index.get_level_values("Step").unique()
    sampled_steps = steps[::sample_every]
    if len(sampled_steps) == 0:
        sampled_steps = steps

    records = []
    for step in sampled_steps:
        step_data = agent_df.xs(step, level="Step")["strategy"]
        counts = step_data.value_counts()
        row = {"step": step}
        for st in StrategyType:
            row[st.value] = counts.get(st.value, 0)
        records.append(row)

    df = pd.DataFrame(records).set_index("step")
    return df


# ── Parallel batch runner ────────────────────────────────────────────────


def _run_one(args: tuple) -> RunSummary:
    """Top-level picklable function for ProcessPoolExecutor workers.

    Each worker loads its own data (~0.1s overhead) by calling run_simulation().
    Returns a lightweight RunSummary.
    """
    config, initial_strategies, seed, n_hours = args
    result = run_simulation(
        config=config,
        initial_strategies=initial_strategies,
        seed=seed,
        n_hours=n_hours,
        progress=False,
    )
    return summarize_result(result, seed=seed, initial_strategies=initial_strategies)


def run_batch(
    configs: list[tuple[SimConfig, list[StrategyType] | None, int | None, int | None]],
    max_workers: int | None = None,
    progress: bool = True,
) -> list[RunSummary]:
    """Run multiple simulations in parallel.

    Parameters
    ----------
    configs : list of (config, initial_strategies, seed, n_hours) tuples
        Each tuple specifies one simulation run.
    max_workers : int or None
        Max parallel workers (defaults to CPU count).
    progress : bool
        Show tqdm progress bar.

    Returns
    -------
    list[RunSummary]
        One summary per input config, in submission order.
    """
    if not configs:
        return []

    # For a single run, skip pool overhead
    if len(configs) == 1:
        return [_run_one(configs[0])]

    summaries: list[RunSummary | None] = [None] * len(configs)

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        # Submit all jobs, tracking their index
        future_to_idx = {
            executor.submit(_run_one, cfg): i for i, cfg in enumerate(configs)
        }

        with tqdm(total=len(configs), desc="Batch runs", disable=not progress) as pbar:
            for future in as_completed(future_to_idx):
                idx = future_to_idx[future]
                summaries[idx] = future.result()
                pbar.update(1)

    return summaries  # type: ignore[return-value]


# ── Sweep infrastructure ─────────────────────────────────────────────────


@dataclass
class SweepConfig:
    """Specification for a parameter sweep experiment.

    Each combination of (parameter_value, repetition) produces one run.
    """

    name: str
    parameter_name: str
    parameter_values: list[Any]
    n_reps: int = 30
    base_config: SimConfig = field(default_factory=SimConfig)
    n_hours: int | None = None
    config_modifier: Any = None  # Callable[[SimConfig, Any], SimConfig]


@dataclass
class SweepResult:
    """Results of a parameter sweep experiment."""

    sweep_config: SweepConfig
    summaries: list[RunSummary]
    parameter_values_per_run: list[Any]


def run_sweep(
    sweep: SweepConfig,
    max_workers: int | None = None,
    progress: bool = True,
) -> SweepResult:
    """Execute a parameter sweep: for each value, run n_reps simulations.

    Parameters
    ----------
    sweep : SweepConfig
        Sweep specification.
    max_workers : int or None
        Max parallel workers.
    progress : bool
        Show progress bar.

    Returns
    -------
    SweepResult
    """
    configs = []
    param_values = []

    for val in sweep.parameter_values:
        for rep in range(sweep.n_reps):
            # Create a modified config for this parameter value
            if sweep.config_modifier is not None:
                cfg = sweep.config_modifier(sweep.base_config, val)
            else:
                cfg = _default_modify(sweep.base_config, sweep.parameter_name, val)

            seed = rep  # deterministic seeds 0..n_reps-1
            # Mixed initial strategies: 4 per type for 20 households
            init_strats = _mixed_strategies(cfg.n_households)
            configs.append((cfg, init_strats, seed, sweep.n_hours))
            param_values.append(val)

    summaries = run_batch(configs, max_workers=max_workers, progress=progress)

    return SweepResult(
        sweep_config=sweep,
        summaries=summaries,
        parameter_values_per_run=param_values,
    )


def _default_modify(base: SimConfig, param_name: str, value: Any) -> SimConfig:
    """Create a new SimConfig with one parameter changed."""
    from dataclasses import asdict

    d = asdict(base)
    if param_name not in d:
        raise ValueError(f"Unknown SimConfig parameter: {param_name}")
    d[param_name] = value
    return SimConfig(**d)


def _mixed_strategies(n_households: int) -> list[StrategyType]:
    """Create a mixed initial strategy list: equal allocation across 5 types.

    For n=20: 4 per type. For others: round-robin assignment.
    """
    strategies = list(StrategyType)
    return [strategies[i % len(strategies)] for i in range(n_households)]


# ── Convenience sweep constructors ───────────────────────────────────────


def discount_sweep(
    discounts: list[float] | None = None,
    n_reps: int = 30,
    base_config: SimConfig | None = None,
    n_hours: int | None = None,
) -> SweepConfig:
    """Sweep over community distribution charge discount levels."""
    if discounts is None:
        discounts = [0.0, 0.25, 0.5, 0.75, 1.0]
    return SweepConfig(
        name="Distribution charge discount",
        parameter_name="community_distribution_discount",
        parameter_values=discounts,
        n_reps=n_reps,
        base_config=base_config or SimConfig(),
        n_hours=n_hours,
    )


def battery_sweep(
    ranges: list[tuple[float, float]] | None = None,
    n_reps: int = 30,
    base_config: SimConfig | None = None,
    n_hours: int | None = None,
) -> SweepConfig:
    """Sweep over household battery capacity ranges."""
    if ranges is None:
        ranges = [(0, 0), (0, 5), (0, 10), (0, 15)]
    return SweepConfig(
        name="Battery penetration",
        parameter_name="household_battery_range",
        parameter_values=ranges,
        n_reps=n_reps,
        base_config=base_config or SimConfig(),
        n_hours=n_hours,
    )


def pv_heterogeneity_sweep(
    ranges: list[tuple[float, float]] | None = None,
    n_reps: int = 30,
    base_config: SimConfig | None = None,
    n_hours: int | None = None,
) -> SweepConfig:
    """Sweep over PV capacity heterogeneity ranges."""
    if ranges is None:
        ranges = [(5, 7), (3, 9), (1, 12)]
    return SweepConfig(
        name="PV heterogeneity",
        parameter_name="household_pv_range",
        parameter_values=ranges,
        n_reps=n_reps,
        base_config=base_config or SimConfig(),
        n_hours=n_hours,
    )
