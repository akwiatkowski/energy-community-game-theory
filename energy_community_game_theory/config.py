"""Simulation configuration — all tunable parameters in one place."""

from dataclasses import dataclass, field
from pathlib import Path


# Base path for the energy simulator data collected from Home Assistant sensors
_DATA_ROOT = Path("/Users/olek/projects/llm/energy_simulator/input")

# Base path for Renewables.ninja capacity-factor CSVs (2015-2023)
_NINJA_ROOT = Path("/Users/olek/projects/llm/julia_grid_research/data/weather")


@dataclass
class SimConfig:
    """Central configuration for the energy community simulation.

    All prices are in PLN/kWh unless noted otherwise.
    All power values are in kW, energy in kWh.
    """

    # ── Electricity pricing (Enea G11 tariff, Poznan, 2025) ──────────
    # Total retail cost paid by consumers, including energy, distribution,
    # and all regulatory surcharges.
    # Source: URE tariff approval for Enea, G11 flat rate
    grid_retail_price: float = 0.75  # PLN/kWh

    # Variable distribution charge component (included in retail above,
    # broken out for community-trading discount experiments).
    # Source: Enea distribution tariff, group G
    distribution_charge: float = 0.22  # PLN/kWh

    # ── PV system ────────────────────────────────────────────────────
    # Peak capacity of the real PV system whose data we have.
    # Determined empirically: max observed output ≈ 5674 W → ~6 kWp system.
    base_pv_capacity_kw: float = 6.0  # kWp

    # Range of PV capacities assigned to households [min, max] kWp.
    household_pv_range: tuple[float, float] = (2.0, 10.0)

    # ── Battery ──────────────────────────────────────────────────────
    # Range of battery capacities assigned to households [min, max] kWh.
    # 0 means no battery for that household.
    household_battery_range: tuple[float, float] = (0.0, 15.0)

    # ── Household profile generation ─────────────────────────────────
    n_households: int = 20

    # Amplitude scaling range for load profile variation.
    # Each household's load is multiplied by a factor drawn uniformly
    # from this range, representing different household sizes / habits.
    amplitude_scale_range: tuple[float, float] = (0.7, 1.3)

    # Maximum random time-shift applied to load profiles (hours).
    # Simulates households with different daily routines.
    time_shift_hours_range: tuple[float, float] = (-2.0, 2.0)

    # Standard deviation of additive Gaussian noise (fraction of mean load).
    noise_std: float = 0.10

    # Fraction of households that have a heat pump.
    heat_pump_fraction: float = 0.3

    # ── Data file paths ──────────────────────────────────────────────
    grid_power_path: Path = field(default_factory=lambda: _DATA_ROOT / "grid_power.csv")
    pv_power_path: Path = field(default_factory=lambda: _DATA_ROOT / "pv_power.csv")
    spot_price_path: Path = field(
        default_factory=lambda: _DATA_ROOT / "recent" / "historic_spot_prices.csv"
    )
    heat_pump_path: Path = field(
        default_factory=lambda: _DATA_ROOT / "pump_total_consumption.csv"
    )
    weather_dir: Path = field(default_factory=lambda: _DATA_ROOT / "weather")
    ninja_weather_dir: Path = field(default_factory=lambda: _NINJA_ROOT)

    # ── Community market ─────────────────────────────────────────────
    # Fraction (0.0–1.0) of the variable distribution charge waived for
    # energy traded within the community.  Represents energy cluster
    # policy support under Ustawa o OZE, Art. 2 pkt 15a.
    # 0.0 = no discount (full distribution charge on community trades),
    # 1.0 = full waiver (community trades exempt from distribution charge).
    community_distribution_discount: float = 0.0

    # ── Evolutionary dynamics ─────────────────────────────────────────
    # Probability of random strategy switch during Fermi imitation.
    # Higher values increase exploration noise.
    mutation_rate: float = 0.01

    # β parameter of the Fermi imitation function (Szabó & Tőke 1998).
    # Controls how deterministic imitation is:
    #   β → 0:  coin flip (random drift)
    #   β → ∞:  always copy if peer is better (deterministic)
    selection_strength: float = 10.0

    # ── Simulation time ──────────────────────────────────────────────
    # Year to simulate (used when selecting capacity-factor data).
    simulation_year: int = 2023
