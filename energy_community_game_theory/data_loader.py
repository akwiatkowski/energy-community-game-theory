"""Data loading pipeline — reads sensor CSVs and produces clean hourly DataFrames."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from energy_community_game_theory.config import SimConfig


# ── Data classes ─────────────────────────────────────────────────────────


@dataclass
class HouseholdProfile:
    """One household's annual energy profile plus equipment sizing.

    All energy arrays are hourly kWh values aligned to a common DatetimeIndex.
    """

    load_kwh: np.ndarray  # hourly net consumption (kWh), always ≥ 0
    pv_kwh: np.ndarray  # hourly PV generation (kWh), always ≥ 0
    has_heat_pump: bool
    pv_capacity_kw: float  # kWp of this household's PV system
    battery_capacity_kwh: float  # kWh; 0 = no battery


# ── Sensor CSV loaders ───────────────────────────────────────────────────


def load_grid_power(path: Path) -> pd.Series:
    """Load grid power sensor data and resample to hourly mean Watts.

    The sensor CSV has columns: entity_id, state, last_changed
    - state is instantaneous power in Watts
    - Negative values mean export to grid (PV surplus)

    Returns a Series indexed by UTC hour with mean power in W.
    """
    df = pd.read_csv(path)
    df["last_changed"] = pd.to_datetime(df["last_changed"], utc=True)
    df["state"] = pd.to_numeric(df["state"], errors="coerce")
    df = df.dropna(subset=["state"])
    df = df.set_index("last_changed").sort_index()
    return df["state"].resample("h").mean().dropna()


def load_pv_generation(path: Path) -> pd.Series:
    """Load PV generation sensor data and resample to hourly mean Watts.

    Same CSV format as grid_power.  Values are always ≥ 0 (generation).
    Night-time gaps are filled with 0.

    Returns a Series indexed by UTC hour with mean power in W.
    """
    df = pd.read_csv(path)
    df["last_changed"] = pd.to_datetime(df["last_changed"], utc=True)
    df["state"] = pd.to_numeric(df["state"], errors="coerce")
    df = df.dropna(subset=["state"])
    df = df.set_index("last_changed").sort_index()
    hourly = df["state"].resample("h").mean()
    # Night hours with no data points → 0 W generation
    return hourly.fillna(0.0)


def load_spot_prices(path: Path) -> pd.Series:
    """Load historic TGE day-ahead spot prices.

    CSV format: sensor_id, value, updated_ts
    - updated_ts is Unix epoch in seconds (integer for older data,
      can be sub-hourly for recent data)
    - value is the spot price in PLN/kWh

    Note: The plan originally assumed EUR/kWh, but inspection shows early
    2018 values ~0.10-0.12 and 2025-2026 values ~0.35-0.45.  These match
    expected TGE day-ahead ranges in PLN/kWh (100-120 PLN/MWh in 2018,
    350-450 PLN/MWh in 2025).  If the values were EUR they would convert
    to ~0.43-0.52 PLN in 2018 and ~1.50-1.93 PLN in 2025, which is
    unrealistically high — so the data is already in PLN/kWh.

    Returns a Series indexed by UTC hour with price in PLN/kWh.
    """
    df = pd.read_csv(path)
    df["updated_ts"] = pd.to_datetime(df["updated_ts"], unit="s", utc=True)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["value"])
    df = df.set_index("updated_ts").sort_index()
    # Recent data may be sub-hourly — aggregate to hourly mean
    return df["value"].resample("h").mean().dropna()


def load_heat_pump(path: Path) -> pd.Series:
    """Load heat pump total consumption and resample to hourly mean Watts.

    Same CSV format as grid_power.  Sporadic with gaps — hours with
    no data are filled with 0 (pump idle).

    Returns a Series indexed by UTC hour with mean power in W.
    """
    df = pd.read_csv(path)
    df["last_changed"] = pd.to_datetime(df["last_changed"], utc=True)
    df["state"] = pd.to_numeric(df["state"], errors="coerce")
    df = df.dropna(subset=["state"])
    df = df.set_index("last_changed").sort_index()
    hourly = df["state"].resample("h").mean()
    return hourly.fillna(0.0)


def load_weather(weather_dir: Path) -> pd.DataFrame:
    """Concatenate monthly Poznan weather CSVs into one DataFrame.

    Each file has columns: timestamp, temperature_2m, cloud_cover,
    direct_radiation, diffuse_radiation, sunshine_duration,
    wind_speed_10m, precipitation, relative_humidity_2m.

    Timestamps are ISO 8601 with +00:00 timezone offset.

    Returns a DataFrame indexed by UTC hour.
    """
    files = sorted(weather_dir.glob("poznan-*.csv"))
    if not files:
        raise FileNotFoundError(f"No poznan-*.csv files found in {weather_dir}")

    frames = [pd.read_csv(f, parse_dates=["timestamp"], index_col="timestamp") for f in files]
    combined = pd.concat(frames).sort_index()
    # Drop any duplicate hours (overlap between monthly files)
    combined = combined[~combined.index.duplicated(keep="first")]
    return combined


# ── Index alignment ──────────────────────────────────────────────────────


def compute_common_index(
    base_load: pd.Series,
    base_pv: pd.Series,
    heat_pump_load: pd.Series | None = None,
) -> pd.DatetimeIndex:
    """Return the hourly DatetimeIndex where all input series overlap.

    This is the same intersection logic used internally by
    ``generate_household_profiles``, exposed so that callers (e.g. the
    runner module) can align spot prices to the exact same period.
    """
    common_index = base_load.index.intersection(base_pv.index)
    if heat_pump_load is not None:
        common_index = common_index.intersection(heat_pump_load.index)
    return common_index


# ── Profile generation ───────────────────────────────────────────────────


def generate_household_profiles(
    base_load: pd.Series,
    base_pv: pd.Series,
    heat_pump_load: pd.Series | None,
    config: SimConfig,
    rng: np.random.Generator | None = None,
) -> list[HouseholdProfile]:
    """Generate varied household profiles from a single base measurement.

    Creates N households by applying random transformations to the base
    load and PV profiles:

    1. **Amplitude scaling**: Each household's load is multiplied by a
       factor drawn uniformly from config.amplitude_scale_range,
       representing different household sizes and consumption habits.

    2. **Time shifting**: The load profile is shifted by a random number
       of hours (rounded to integer) drawn uniformly from
       config.time_shift_hours_range, simulating different daily routines.

    3. **Additive noise**: Gaussian noise with std = config.noise_std
       × mean(load) is added, representing day-to-day variability.

    4. **Heat pump addition**: A fraction of households
       (config.heat_pump_fraction) gets the heat pump load added to
       their base consumption.

    5. **PV scaling**: Each household's PV is scaled proportionally to
       their randomly assigned PV capacity vs the base system's capacity.

    Parameters
    ----------
    base_load : pd.Series
        Hourly grid power in W (positive = consumption).
        Negative values are clipped to 0 (export is handled separately via PV).
    base_pv : pd.Series
        Hourly PV generation in W.
    heat_pump_load : pd.Series or None
        Hourly heat pump consumption in W.  Can be None if unavailable.
    config : SimConfig
        Simulation configuration with all parameter ranges.
    rng : np.random.Generator or None
        Random number generator for reproducibility.

    Returns
    -------
    list[HouseholdProfile]
        One profile per household, each with hourly kWh arrays.
    """
    if rng is None:
        rng = np.random.default_rng()

    # Align all series to the same hourly index (intersection)
    common_index = base_load.index.intersection(base_pv.index)
    if heat_pump_load is not None:
        common_index = common_index.intersection(heat_pump_load.index)

    base_load_arr = base_load.reindex(common_index).to_numpy(dtype=float)
    base_pv_arr = base_pv.reindex(common_index).to_numpy(dtype=float)
    hp_arr = (
        heat_pump_load.reindex(common_index).fillna(0).to_numpy(dtype=float)
        if heat_pump_load is not None
        else np.zeros_like(base_load_arr)
    )

    # Use only consumption (clip negative = export moments)
    base_load_arr = np.clip(base_load_arr, 0, None)

    # Convert W → kWh (1 hour intervals, so W ≈ Wh numerically, ÷ 1000)
    base_load_kwh = base_load_arr / 1000.0
    base_pv_kwh = base_pv_arr / 1000.0
    hp_kwh = hp_arr / 1000.0

    n = config.n_households
    n_hours = len(common_index)
    mean_load = np.mean(base_load_kwh)

    profiles: list[HouseholdProfile] = []

    for _ in range(n):
        # Random parameters for this household
        amp_scale = rng.uniform(*config.amplitude_scale_range)
        shift_hours = int(round(rng.uniform(*config.time_shift_hours_range)))
        has_hp = rng.random() < config.heat_pump_fraction
        pv_kw = rng.uniform(*config.household_pv_range)
        batt_kwh = rng.uniform(*config.household_battery_range)

        # Scale and shift load
        load = base_load_kwh * amp_scale
        if shift_hours != 0:
            load = np.roll(load, shift_hours)

        # Add noise
        noise = rng.normal(0, config.noise_std * mean_load, size=n_hours)
        load = load + noise
        load = np.clip(load, 0, None)  # no negative consumption

        # Optionally add heat pump
        if has_hp:
            load = load + hp_kwh * rng.uniform(0.8, 1.2)  # slight variation

        # Scale PV proportionally to this household's capacity
        pv_scale = pv_kw / config.base_pv_capacity_kw
        pv = base_pv_kwh * pv_scale

        profiles.append(
            HouseholdProfile(
                load_kwh=load,
                pv_kwh=pv,
                has_heat_pump=has_hp,
                pv_capacity_kw=pv_kw,
                battery_capacity_kwh=batt_kwh,
            )
        )

    return profiles
