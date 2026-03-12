"""Welfare decomposition and Shapley value analysis for the energy community.

Provides:
1. **Cost decomposition** — break each household's total cost into
   community-bought, grid-bought, community-sold, and grid-sold components.
2. **Savings analysis** — compute per-agent savings vs. grid-only baseline,
   grouped by strategy or equipment.
3. **Strategy Shapley values** (exact) — which strategy type contributes
   most to community welfare? Uses the exact Shapley formula over 2^5 = 32
   coalitions of strategy types.
4. **Household Shapley values** (Monte Carlo) — which household is most
   valuable to the community?  Approximated via random-ordering sampling.

References
----------
* Shapley, L. S. (1953). "A Value for n-Person Games", in Contributions to
  the Theory of Games II, pp. 307–317.
* Castro, J. et al. (2009). "Polynomial calculation of the Shapley value
  based on sampling", Computers & Operations Research 36(5), 1726–1730
  — Monte Carlo Shapley sampling.
"""

from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from energy_community_game_theory.analysis import compute_grid_only_baseline
from energy_community_game_theory.config import SimConfig
from energy_community_game_theory.model import CommunityModel, HouseholdAgent
from energy_community_game_theory.strategies import StrategyType

if TYPE_CHECKING:
    from energy_community_game_theory.runner import SimulationResult


# ── Cost decomposition ──────────────────────────────────────────────────


def cost_decomposition(result: SimulationResult) -> pd.DataFrame:
    """Per-agent cost decomposition from a completed simulation.

    Returns a DataFrame with one row per agent and columns:
    community_bought_cost, grid_bought_cost, community_sold_revenue,
    grid_sold_revenue, total_cost.
    """
    agents = list(result.model.agents_by_type[HouseholdAgent])
    records = []
    for a in agents:
        records.append({
            "agent_id": a.unique_id,
            "community_bought_cost": a.community_bought_cost,
            "grid_bought_cost": a.grid_bought_cost,
            "community_sold_revenue": a.community_sold_revenue,
            "grid_sold_revenue": a.grid_sold_revenue,
            "total_cost": a.total_cost,
        })
    return pd.DataFrame(records).set_index("agent_id")


def savings_by_strategy(
    result: SimulationResult,
    baseline_costs: np.ndarray,
) -> pd.DataFrame:
    """Savings vs. grid-only baseline, grouped by final strategy.

    Parameters
    ----------
    result : SimulationResult
        Completed simulation.
    baseline_costs : np.ndarray
        Grid-only cost per household from ``compute_grid_only_baseline()``.

    Returns
    -------
    pd.DataFrame
        Columns: strategy, n_agents, mean_savings, std_savings.
    """
    agents = list(result.model.agents_by_type[HouseholdAgent])
    records = []
    for i, a in enumerate(agents):
        records.append({
            "strategy": a.strategy.value,
            "savings": baseline_costs[i] - a.total_cost,
        })
    df = pd.DataFrame(records)
    return (
        df.groupby("strategy")
        .agg(n_agents=("savings", "count"),
             mean_savings=("savings", "mean"),
             std_savings=("savings", "std"))
        .fillna(0.0)
        .reset_index()
    )


def savings_by_equipment(
    result: SimulationResult,
    baseline_costs: np.ndarray,
) -> pd.DataFrame:
    """Per-agent savings with equipment metadata.

    Returns
    -------
    pd.DataFrame
        Columns: agent_id, pv_capacity_kw, battery_capacity_kwh, strategy,
        savings, savings_pct.
    """
    agents = list(result.model.agents_by_type[HouseholdAgent])
    records = []
    for i, a in enumerate(agents):
        baseline = baseline_costs[i]
        savings = baseline - a.total_cost
        records.append({
            "agent_id": a.unique_id,
            "pv_capacity_kw": a.profile.pv_capacity_kw,
            "battery_capacity_kwh": a.profile.battery_capacity_kwh,
            "strategy": a.strategy.value,
            "savings": savings,
            "savings_pct": (savings / baseline * 100.0) if baseline != 0 else 0.0,
        })
    return pd.DataFrame(records)


# ── Strategy Shapley values (exact, 2^5 = 32 coalitions) ───────────────


def strategy_coalition_value(
    strategies_in_coalition: set[StrategyType],
    profiles: list,
    spot_prices: np.ndarray,
    config: SimConfig,
    n_hours: int = 720,
    seed: int = 0,
) -> float:
    """Total community cost when only strategies in the coalition participate.

    Non-coalition agents use AUTARKIC, which bids/asks outside the rational
    band — effectively forcing grid-only operation for those agents.
    This means AUTARKIC agents still incur their own grid costs, but do NOT
    contribute to community trading.

    The coalition value is the *negative* total cost (so higher = better,
    matching Shapley convention where v(S) = value created by coalition S).

    Parameters
    ----------
    strategies_in_coalition : set[StrategyType]
        Which strategies participate. AUTARKIC agents are always "present"
        (they still pay grid costs) but are excluded from community value.
    profiles : list[HouseholdProfile]
        All household profiles.
    spot_prices : np.ndarray
        Hourly spot prices.
    config : SimConfig
        Simulation config.
    n_hours : int
        Hours to simulate (default 720 ≈ 1 month).
    seed : int
        Random seed.
    """
    from energy_community_game_theory.data_loader import HouseholdProfile

    n = len(profiles)
    hours = min(n_hours, len(spot_prices))
    spot = spot_prices[:hours]

    # Assign strategies: use original mixed assignment, but override
    # non-coalition agents to AUTARKIC
    rng = np.random.default_rng(seed)
    all_strats = list(StrategyType)
    init_strats = [rng.choice(all_strats) for _ in range(n)]

    for i in range(n):
        if init_strats[i] not in strategies_in_coalition:
            init_strats[i] = StrategyType.AUTARKIC

    trunc_profiles = [
        HouseholdProfile(
            load_kwh=p.load_kwh[:hours],
            pv_kwh=p.pv_kwh[:hours],
            has_heat_pump=p.has_heat_pump,
            pv_capacity_kw=p.pv_capacity_kw,
            battery_capacity_kwh=p.battery_capacity_kwh,
        )
        for p in profiles
    ]

    model = CommunityModel(
        profiles=trunc_profiles,
        spot_prices=spot,
        config=config,
        initial_strategies=init_strats,
        mutation_rate=0.0,  # no evolution during Shapley evaluation
        selection_strength=config.selection_strength,
        seed=seed,
    )
    for _ in range(hours):
        model.step()

    # Value = negative total cost (lower cost = higher value)
    agents = list(model.agents_by_type[HouseholdAgent])
    total_cost = sum(a.total_cost for a in agents)
    return -total_cost


def compute_strategy_shapley(
    profiles: list,
    spot_prices: np.ndarray,
    config: SimConfig,
    n_hours: int = 720,
    seed: int = 42,
) -> dict[str, float]:
    """Exact Shapley values for the 5 strategy types.

    Uses the Shapley formula:
        φ_i = Σ_{S ⊆ N\\{i}} |S|!(|N|-|S|-1)! / |N|! × [v(S∪{i}) - v(S)]

    where N = {GREEDY, COOPERATIVE, ADAPTIVE, ARBITRAGEUR, AUTARKIC}.

    With 5 strategies there are 2^5 = 32 coalitions — feasible to enumerate
    exactly.

    Returns
    -------
    dict[str, float]
        Strategy name → Shapley value (marginal contribution to negative cost).
        Positive = this strategy reduces community cost.
    """
    strategies = list(StrategyType)
    n = len(strategies)

    # Pre-compute all 2^5 coalition values
    coalition_values: dict[frozenset[StrategyType], float] = {}
    for r in range(n + 1):
        for combo in itertools.combinations(strategies, r):
            key = frozenset(combo)
            coalition_values[key] = strategy_coalition_value(
                set(combo), profiles, spot_prices, config,
                n_hours=n_hours, seed=seed,
            )

    # Compute Shapley values
    shapley: dict[str, float] = {}
    factorial = math.factorial

    for strat in strategies:
        phi = 0.0
        others = [s for s in strategies if s != strat]
        # Iterate over all subsets of N\{strat}
        for r in range(len(others) + 1):
            for combo in itertools.combinations(others, r):
                s_set = frozenset(combo)
                s_with_i = s_set | {strat}
                # Weight: |S|! × (|N|-|S|-1)! / |N|!
                s_size = len(s_set)
                weight = (
                    factorial(s_size) * factorial(n - s_size - 1)
                    / factorial(n)
                )
                marginal = coalition_values[s_with_i] - coalition_values[s_set]
                phi += weight * marginal
        shapley[strat.value] = phi

    return shapley


# ── Household Shapley values (Monte Carlo) ──────────────────────────────


def monte_carlo_shapley(
    profiles: list,
    spot_prices: np.ndarray,
    config: SimConfig,
    n_permutations: int = 100,
    n_hours: int = 720,
    seed: int = 42,
) -> np.ndarray:
    """Monte Carlo approximation of per-household Shapley values.

    Samples random orderings of households and computes marginal
    contributions (Castro et al. 2009).

    For each permutation σ:
        φ_i += v(S_σ^i ∪ {i}) - v(S_σ^i)
    where S_σ^i = set of agents preceding i in permutation σ.

    Averaged over all permutations.

    Parameters
    ----------
    profiles : list[HouseholdProfile]
        Household profiles.
    spot_prices : np.ndarray
        Hourly spot prices.
    config : SimConfig
        Simulation config.
    n_permutations : int
        Number of random orderings to sample.
    n_hours : int
        Hours per simulation.
    seed : int
        Random seed.

    Returns
    -------
    np.ndarray
        Shapley value per household, shape (n_households,).
    """
    from energy_community_game_theory.data_loader import HouseholdProfile

    n = len(profiles)
    hours = min(n_hours, len(spot_prices))
    spot = spot_prices[:hours]
    rng = np.random.default_rng(seed)

    trunc_profiles = [
        HouseholdProfile(
            load_kwh=p.load_kwh[:hours],
            pv_kwh=p.pv_kwh[:hours],
            has_heat_pump=p.has_heat_pump,
            pv_capacity_kw=p.pv_capacity_kw,
            battery_capacity_kwh=p.battery_capacity_kwh,
        )
        for p in profiles
    ]

    shapley_accum = np.zeros(n)

    for perm_idx in range(n_permutations):
        order = rng.permutation(n)
        prev_value = 0.0  # v(∅) = 0 (no agents → no cost)

        for k in range(n):
            # Coalition = first k+1 agents in this permutation
            coalition = set(order[: k + 1].tolist())

            # Build model with only coalition agents active (others AUTARKIC-like:
            # give them zero load/PV so they don't participate)
            coalition_profiles = []
            init_strats = []
            for i in range(n):
                if i in coalition:
                    coalition_profiles.append(trunc_profiles[i])
                    init_strats.append(StrategyType.COOPERATIVE)
                else:
                    # Inactive: zero energy profile, AUTARKIC
                    coalition_profiles.append(HouseholdProfile(
                        load_kwh=np.zeros(hours),
                        pv_kwh=np.zeros(hours),
                        has_heat_pump=False,
                        pv_capacity_kw=0.0,
                        battery_capacity_kwh=0.0,
                    ))
                    init_strats.append(StrategyType.AUTARKIC)

            model = CommunityModel(
                profiles=coalition_profiles,
                spot_prices=spot,
                config=config,
                initial_strategies=init_strats,
                mutation_rate=0.0,
                seed=seed + perm_idx,
            )
            for _ in range(hours):
                model.step()

            agents = list(model.agents_by_type[HouseholdAgent])
            # Value = negative total cost of coalition members only
            coalition_cost = sum(
                agents[i].total_cost for i in coalition
            )
            current_value = -coalition_cost

            # Marginal contribution of the agent added at position k
            agent_idx = int(order[k])
            shapley_accum[agent_idx] += current_value - prev_value
            prev_value = current_value

    return shapley_accum / n_permutations
