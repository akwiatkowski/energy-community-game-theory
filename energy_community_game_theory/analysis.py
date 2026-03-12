"""Core analysis functions for evolutionary dynamics and policy experiments.

Provides convergence detection, payoff matrix construction, Nash equilibrium
identification, grid-only baseline computation, and summary statistics.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from energy_community_game_theory.config import SimConfig
from energy_community_game_theory.data_loader import HouseholdProfile
from energy_community_game_theory.experiments import RunSummary, _mixed_strategies
from energy_community_game_theory.strategies import StrategyType


# ── Convergence detection ────────────────────────────────────────────────


@dataclass
class ConvergenceResult:
    """Result of convergence analysis on a strategy history time series."""

    converged: bool
    converged_at_step: int | None  # first step of the stable window
    final_distribution: dict[str, float]  # fractions at last step
    max_change_in_window: float  # L-inf norm of changes in the final window


def detect_convergence(
    strategy_history: pd.DataFrame,
    window: int = 3,
    threshold: float = 0.05,
) -> ConvergenceResult:
    """Check if strategy distribution stabilised over recent periods.

    Computes the L-inf norm (max absolute change) of the normalised
    strategy distribution between consecutive sampled steps. If this
    norm stays below ``threshold`` for ``window`` consecutive intervals,
    the distribution is deemed converged.

    Parameters
    ----------
    strategy_history : pd.DataFrame
        Columns = strategy names, index = step, values = agent counts.
        Typically from RunSummary.strategy_history.
    window : int
        Number of consecutive stable intervals required.
    threshold : float
        Maximum allowed L-inf change per interval (as fraction of total agents).

    Returns
    -------
    ConvergenceResult
    """
    if len(strategy_history) < 2:
        total = strategy_history.iloc[0].sum() if len(strategy_history) == 1 else 0
        dist = (
            (strategy_history.iloc[0] / total).to_dict()
            if total > 0
            else {}
        )
        return ConvergenceResult(
            converged=True,
            converged_at_step=strategy_history.index[0] if len(strategy_history) else None,
            final_distribution=dist,
            max_change_in_window=0.0,
        )

    # Normalise to fractions
    totals = strategy_history.sum(axis=1)
    fractions = strategy_history.div(totals, axis=0)

    # Compute per-interval L-inf changes
    diffs = fractions.diff().iloc[1:]  # first row is NaN
    linf_changes = diffs.abs().max(axis=1).values  # one value per interval

    # Scan for first window of consecutive intervals below threshold
    consecutive = 0
    converged_at = None
    for i, change in enumerate(linf_changes):
        if change <= threshold:
            consecutive += 1
            if consecutive >= window:
                # Converged: the window started at step i - window + 1
                converged_at = strategy_history.index[i - window + 2]
                break
        else:
            consecutive = 0

    # Final distribution
    final_fracs = fractions.iloc[-1].to_dict()

    # Max change in last `window` intervals (or all if fewer)
    tail_changes = linf_changes[-window:] if len(linf_changes) >= window else linf_changes
    max_change = float(tail_changes.max()) if len(tail_changes) > 0 else 0.0

    return ConvergenceResult(
        converged=converged_at is not None,
        converged_at_step=int(converged_at) if converged_at is not None else None,
        final_distribution=final_fracs,
        max_change_in_window=max_change,
    )


# ── Payoff matrix ────────────────────────────────────────────────────────


def compute_payoff_matrix(
    summaries: list[RunSummary],
    strategies: list[StrategyType] | None = None,
) -> pd.DataFrame:
    """Build a payoff matrix from invasion experiment results.

    M[i, j] = mean total cost of invader strategy i in a population of
    resident strategy j (averaged across replications).

    Parameters
    ----------
    summaries : list[RunSummary]
        Each summary should come from an invasion run where one agent uses
        the invader strategy and n-1 agents use the resident strategy.
        The invader is identified as the agent with the minority strategy.
    strategies : list[StrategyType] or None
        Strategy ordering for rows/columns. Defaults to all StrategyType values.

    Returns
    -------
    pd.DataFrame
        5×5 matrix with strategy names as both row and column labels.
        Rows = invader, columns = resident.
    """
    if strategies is None:
        strategies = list(StrategyType)

    names = [s.value for s in strategies]
    matrix = pd.DataFrame(np.nan, index=names, columns=names)

    # Group summaries by (invader, resident) pair
    groups: dict[tuple[str, str], list[float]] = {}
    for s in summaries:
        invader, resident, invader_cost = _identify_invasion_run(s)
        if invader is None or resident is None:
            continue
        key = (invader, resident)
        groups.setdefault(key, []).append(invader_cost)

    for (inv, res), costs in groups.items():
        if inv in names and res in names:
            matrix.loc[inv, res] = float(np.mean(costs))

    return matrix


def _identify_invasion_run(
    summary: RunSummary,
) -> tuple[str | None, str | None, float]:
    """Identify invader/resident strategies and the invader's cost.

    The invader is the strategy with the fewest agents at the start
    (typically 1 out of n). For homogeneous runs (diagonal), invader = resident.

    Returns (invader_name, resident_name, invader_mean_cost).
    """
    init = summary.initial_strategies
    if not init:
        return None, None, 0.0

    # Count initial strategies
    counts: dict[str, int] = {}
    for s in init:
        counts[s.value] = counts.get(s.value, 0) + 1

    if len(counts) == 1:
        # Homogeneous: invader = resident
        name = list(counts.keys())[0]
        return name, name, summary.mean_cost
    elif len(counts) == 2:
        # Standard invasion: minority is invader
        sorted_by_count = sorted(counts.items(), key=lambda x: x[1])
        invader_name = sorted_by_count[0][0]
        resident_name = sorted_by_count[1][0]

        # Find invader's cost (first agent with invader strategy)
        invader_costs = []
        for i, s in enumerate(init):
            if s.value == invader_name:
                invader_costs.append(summary.total_costs_per_agent[i])
        invader_mean_cost = float(np.mean(invader_costs)) if invader_costs else 0.0

        return invader_name, resident_name, invader_mean_cost

    # More than 2 strategies — not a standard invasion run
    return None, None, 0.0


# ── Nash equilibrium detection ───────────────────────────────────────────


@dataclass
class NashResult:
    """Result of Nash equilibrium analysis on a payoff matrix."""

    is_nash: dict[str, bool]  # strategy name → whether it's a Nash equilibrium
    dominant_strategy: str | None  # strategy with lowest cost everywhere (if any)
    best_response: dict[str, str]  # resident → best invader response


def detect_nash_equilibrium(payoff_matrix: pd.DataFrame) -> NashResult:
    """Check which strategies are Nash equilibria.

    A strategy j is a Nash equilibrium if no invader strategy i achieves
    a lower cost than j playing against itself (i.e., j is the best
    response to a population of j).

    For a cost matrix M where M[i,j] = cost of invader i vs resident j:
    j is Nash iff M[j,j] = min_i M[i,j] (lowest cost in column j).

    Parameters
    ----------
    payoff_matrix : pd.DataFrame
        5×5 cost matrix (rows=invader, columns=resident).

    Returns
    -------
    NashResult
    """
    strategies = list(payoff_matrix.columns)
    is_nash: dict[str, bool] = {}
    best_response: dict[str, str] = {}

    for col in strategies:
        column = payoff_matrix[col].dropna()
        if column.empty:
            is_nash[col] = False
            best_response[col] = col
            continue

        min_cost = column.min()
        best_invader = column.idxmin()
        best_response[col] = best_invader

        # Nash if diagonal entry (resident playing against itself) is the minimum
        if col in column.index:
            is_nash[col] = bool(np.isclose(column[col], min_cost))
        else:
            is_nash[col] = False

    # Dominant strategy: lowest cost in every column
    dominant = None
    for strat in strategies:
        if all(
            payoff_matrix.loc[strat, col] == payoff_matrix[col].min()
            for col in strategies
            if not pd.isna(payoff_matrix.loc[strat, col])
        ):
            dominant = strat
            break

    return NashResult(
        is_nash=is_nash,
        dominant_strategy=dominant,
        best_response=best_response,
    )


# ── Grid-only baseline ──────────────────────────────────────────────────


def compute_grid_only_baseline(
    profiles: list[HouseholdProfile],
    spot_prices: np.ndarray,
    config: SimConfig,
) -> np.ndarray:
    """Compute total annual cost for each household under grid-only operation.

    Grid-only means: no battery, no community trading.
    - Deficit hours: buy from grid at retail price.
    - Surplus hours: sell to grid at spot price.

    Parameters
    ----------
    profiles : list[HouseholdProfile]
        Household energy profiles.
    spot_prices : np.ndarray
        Hourly spot prices (PLN/kWh).
    config : SimConfig
        For grid_retail_price.

    Returns
    -------
    np.ndarray
        Total cost per household (PLN), shape (n_households,).
    """
    n = len(profiles)
    costs = np.zeros(n)

    for i, p in enumerate(profiles):
        # Net demand per hour: load - PV (positive = deficit)
        net = p.load_kwh - p.pv_kwh
        # Deficit hours: buy at retail
        deficit_mask = net > 0
        costs[i] += np.sum(net[deficit_mask] * config.grid_retail_price)
        # Surplus hours: sell at spot (revenue = negative cost)
        surplus_mask = net < 0
        costs[i] += np.sum(net[surplus_mask] * spot_prices[surplus_mask])

    return costs


# ── Invasion experiment configurations ───────────────────────────────────


def invasion_experiment_configs(
    base_config: SimConfig,
    n_households: int = 20,
    n_reps: int = 30,
    n_hours: int | None = None,
) -> list[tuple[SimConfig, list[StrategyType], int | None, int | None]]:
    """Generate configs for a full 5×5 invasion analysis.

    For each (invader, resident) pair, creates n_reps runs where 1 agent
    uses the invader strategy and n-1 agents use the resident strategy.

    Parameters
    ----------
    base_config : SimConfig
        Base configuration for all runs.
    n_households : int
        Community size.
    n_reps : int
        Replications per (invader, resident) pair.
    n_hours : int or None
        Simulation length (None = full data).

    Returns
    -------
    list of (config, initial_strategies, seed, n_hours) tuples
        Ready for run_batch().
    """
    configs = []
    cfg = SimConfig(
        **{
            k: v for k, v in base_config.__dict__.items()
            if k != "n_households"
        },
        n_households=n_households,
    )

    # Actually, SimConfig doesn't use n_households for generation in the model,
    # but we should set it for consistency with profile generation
    from dataclasses import asdict
    d = asdict(base_config)
    d["n_households"] = n_households
    cfg = SimConfig(**d)

    strategies = list(StrategyType)

    for invader in strategies:
        for resident in strategies:
            for rep in range(n_reps):
                # 1 invader + (n-1) residents
                init = [resident] * n_households
                init[0] = invader
                configs.append((cfg, init, rep, n_hours))

    return configs


# ── Sweep metrics ────────────────────────────────────────────────────────


def compute_sweep_metrics(
    summaries: list[RunSummary],
    parameter_values: list,
) -> pd.DataFrame:
    """Aggregate per-run summaries into a metrics table grouped by parameter value.

    Returns
    -------
    pd.DataFrame
        Columns: parameter_value, mean_cost, std_cost, mean_volume,
        hours_with_trades, dominant_strategy, n_runs.
    """
    records = []
    for summary, pval in zip(summaries, parameter_values):
        # Dominant strategy = most common in final counts
        dominant = max(
            summary.final_strategy_counts,
            key=lambda k: summary.final_strategy_counts[k],
        ) if summary.final_strategy_counts else "NONE"

        records.append({
            "parameter_value": pval,
            "mean_cost": summary.mean_cost,
            "total_community_volume_kwh": summary.total_community_volume_kwh,
            "hours_with_trades": summary.hours_with_trades,
            "dominant_strategy": dominant,
        })

    df = pd.DataFrame(records)

    # Group by parameter value
    grouped = df.groupby("parameter_value").agg(
        mean_cost=("mean_cost", "mean"),
        std_cost=("mean_cost", "std"),
        mean_volume=("total_community_volume_kwh", "mean"),
        mean_hours_with_trades=("hours_with_trades", "mean"),
        n_runs=("mean_cost", "count"),
    ).reset_index()

    # Add dominant strategy (mode per group)
    dominant_by_group = (
        df.groupby("parameter_value")["dominant_strategy"]
        .agg(lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else "NONE")
    )
    grouped = grouped.merge(
        dominant_by_group.rename("dominant_strategy"),
        on="parameter_value",
    )

    return grouped


def strategy_distribution_summary(
    summaries: list[RunSummary],
) -> pd.DataFrame:
    """Summarise final strategy distributions across multiple runs.

    Returns
    -------
    pd.DataFrame
        Columns = strategy names, rows = runs, values = counts.
        Plus a 'seed' column.
    """
    records = []
    for s in summaries:
        row = {"seed": s.seed}
        for st in StrategyType:
            row[st.value] = s.final_strategy_counts.get(st.value, 0)
        records.append(row)

    return pd.DataFrame(records)
