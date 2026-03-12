"""End-to-end simulation runner — load data, build model, run, return results."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from tqdm import trange

from energy_community_game_theory.config import SimConfig
from energy_community_game_theory.data_loader import (
    HouseholdProfile,
    compute_common_index,
    generate_household_profiles,
    load_grid_power,
    load_heat_pump,
    load_pv_generation,
    load_spot_prices,
)
from energy_community_game_theory.model import CommunityModel
from energy_community_game_theory.strategies import StrategyType


@dataclass
class SimulationResult:
    """Container for everything produced by a single simulation run."""

    model: CommunityModel
    model_df: pd.DataFrame  # from datacollector.get_model_vars_dataframe()
    agent_df: pd.DataFrame  # from datacollector.get_agent_vars_dataframe()
    profiles: list[HouseholdProfile]
    spot_prices: np.ndarray
    common_index: pd.DatetimeIndex
    config: SimConfig
    elapsed_seconds: float


def load_aligned_data(
    config: SimConfig,
    rng: np.random.Generator | None = None,
) -> tuple[list[HouseholdProfile], np.ndarray, pd.DatetimeIndex]:
    """Load sensor data, generate household profiles, and align spot prices.

    Returns
    -------
    profiles : list[HouseholdProfile]
        One per household, arrays aligned to the common index.
    spot_prices : np.ndarray
        Hourly spot prices (PLN/kWh) over the common period.
    common_index : pd.DatetimeIndex
        The shared hourly time axis.
    """
    base_load = load_grid_power(config.grid_power_path)
    base_pv = load_pv_generation(config.pv_power_path)
    spot_series = load_spot_prices(config.spot_price_path)

    hp_load = None
    if config.heat_pump_path.exists():
        hp_load = load_heat_pump(config.heat_pump_path)

    common_index = compute_common_index(base_load, base_pv, hp_load)

    # Align spot prices to the common period
    spot_aligned = spot_series.reindex(common_index)
    # Forward-fill small gaps (e.g. missing single hours), then back-fill edges
    spot_aligned = spot_aligned.ffill().bfill()
    if spot_aligned.isna().any():
        n_missing = int(spot_aligned.isna().sum())
        raise ValueError(
            f"Spot prices have {n_missing} hours with no data in the common period"
        )
    spot_prices = spot_aligned.to_numpy(dtype=float)

    profiles = generate_household_profiles(
        base_load, base_pv, hp_load, config, rng=rng,
    )

    return profiles, spot_prices, common_index


def run_simulation(
    config: SimConfig | None = None,
    initial_strategies: list[StrategyType] | None = None,
    seed: int | None = None,
    n_hours: int | None = None,
    progress: bool = True,
) -> SimulationResult:
    """Load data, build the model, run the simulation, return results.

    Parameters
    ----------
    config : SimConfig or None
        Simulation configuration.  Defaults to SimConfig().
    initial_strategies : list[StrategyType] or None
        Starting strategy per household.  Defaults to COOPERATIVE for all.
    seed : int or None
        Random seed for reproducibility (used for both profile generation
        and model internals).
    n_hours : int or None
        Number of hours to simulate.  None = full available data.
        Useful for quick test runs (e.g. 720 = ~1 month).
    progress : bool
        Show a tqdm progress bar (default True).

    Returns
    -------
    SimulationResult
    """
    config = config or SimConfig()
    rng = np.random.default_rng(seed)

    profiles, spot_prices, common_index = load_aligned_data(config, rng=rng)

    # Optionally truncate to n_hours
    if n_hours is not None and n_hours < len(spot_prices):
        spot_prices = spot_prices[:n_hours]
        common_index = common_index[:n_hours]
        profiles = [
            HouseholdProfile(
                load_kwh=p.load_kwh[:n_hours],
                pv_kwh=p.pv_kwh[:n_hours],
                has_heat_pump=p.has_heat_pump,
                pv_capacity_kw=p.pv_capacity_kw,
                battery_capacity_kwh=p.battery_capacity_kwh,
            )
            for p in profiles
        ]

    total_steps = len(spot_prices)

    model = CommunityModel(
        profiles=profiles,
        spot_prices=spot_prices,
        config=config,
        initial_strategies=initial_strategies,
        mutation_rate=config.mutation_rate,
        selection_strength=config.selection_strength,
        seed=seed,
    )

    t0 = time.perf_counter()

    iterator = trange(total_steps, desc="Simulating", disable=not progress)
    for _ in iterator:
        model.step()

    elapsed = time.perf_counter() - t0

    return SimulationResult(
        model=model,
        model_df=model.datacollector.get_model_vars_dataframe(),
        agent_df=model.datacollector.get_agent_vars_dataframe(),
        profiles=profiles,
        spot_prices=spot_prices,
        common_index=common_index,
        config=config,
        elapsed_seconds=elapsed,
    )
