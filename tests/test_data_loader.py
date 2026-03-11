"""Tests for data_loader — verify loading, resampling, and profile generation."""

import numpy as np
import pandas as pd
import pytest

from energy_community_game_theory.config import SimConfig
from energy_community_game_theory.data_loader import (
    HouseholdProfile,
    generate_household_profiles,
    load_grid_power,
    load_heat_pump,
    load_pv_generation,
    load_spot_prices,
    load_weather,
)


# ── Fixtures ─────────────────────────────────────────────────────────────

@pytest.fixture
def config() -> SimConfig:
    return SimConfig()


# ── Individual loader tests ──────────────────────────────────────────────


class TestLoadGridPower:
    def test_loads_and_returns_series(self, config: SimConfig):
        s = load_grid_power(config.grid_power_path)
        assert isinstance(s, pd.Series)
        assert len(s) > 0

    def test_hourly_index(self, config: SimConfig):
        s = load_grid_power(config.grid_power_path)
        # After resampling, all timestamps should be on the hour.
        # Gaps are allowed (sensor outages), but each step must be
        # a whole number of hours.
        diffs = s.index.to_series().diff().dropna()
        one_hour = pd.Timedelta(hours=1)
        assert (diffs % one_hour == pd.Timedelta(0)).all()
        # Most diffs should be exactly 1 hour (>95%)
        assert (diffs == one_hour).mean() > 0.95

    def test_has_negative_values(self, config: SimConfig):
        """Grid power should have negative values (= export)."""
        s = load_grid_power(config.grid_power_path)
        assert (s < 0).any(), "Expected some negative values (export)"

    def test_dtype_is_float(self, config: SimConfig):
        s = load_grid_power(config.grid_power_path)
        assert s.dtype == np.float64


class TestLoadPVGeneration:
    def test_loads_and_returns_series(self, config: SimConfig):
        s = load_pv_generation(config.pv_power_path)
        assert isinstance(s, pd.Series)
        assert len(s) > 0

    def test_no_negative_values(self, config: SimConfig):
        """PV generation should be ≥ 0."""
        s = load_pv_generation(config.pv_power_path)
        assert (s >= 0).all()

    def test_hourly_index(self, config: SimConfig):
        s = load_pv_generation(config.pv_power_path)
        diffs = s.index.to_series().diff().dropna()
        assert (diffs == pd.Timedelta(hours=1)).all()

    def test_max_reasonable_range(self, config: SimConfig):
        """PV power shouldn't exceed ~7 kW for a 6 kWp system."""
        s = load_pv_generation(config.pv_power_path)
        assert s.max() < 10_000  # < 10 kW in watts


class TestLoadSpotPrices:
    def test_loads_and_returns_series(self, config: SimConfig):
        s = load_spot_prices(config.spot_price_path)
        assert isinstance(s, pd.Series)
        assert len(s) > 0

    def test_hourly_index(self, config: SimConfig):
        s = load_spot_prices(config.spot_price_path)
        diffs = s.index.to_series().diff().dropna()
        assert (diffs == pd.Timedelta(hours=1)).all()

    def test_values_in_reasonable_range(self, config: SimConfig):
        """Spot prices should be in PLN/kWh, typically 0.01-2.0.

        Extreme negatives (down to ~-0.6 PLN/kWh) can occur during
        renewable surpluses; extreme positives during scarcity events.
        """
        s = load_spot_prices(config.spot_price_path)
        assert s.min() > -2.0
        assert s.max() < 10.0
        # Median should be in a typical range
        assert 0.05 < s.median() < 1.0

    def test_covers_multiple_years(self, config: SimConfig):
        s = load_spot_prices(config.spot_price_path)
        years_covered = s.index[-1].year - s.index[0].year
        assert years_covered >= 5  # 2018-2026


class TestLoadHeatPump:
    def test_loads_and_returns_series(self, config: SimConfig):
        s = load_heat_pump(config.heat_pump_path)
        assert isinstance(s, pd.Series)
        assert len(s) > 0

    def test_no_negative_values(self, config: SimConfig):
        s = load_heat_pump(config.heat_pump_path)
        assert (s >= 0).all()


class TestLoadWeather:
    def test_loads_and_returns_dataframe(self, config: SimConfig):
        df = load_weather(config.weather_dir)
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 0

    def test_expected_columns(self, config: SimConfig):
        df = load_weather(config.weather_dir)
        expected = {"temperature_2m", "cloud_cover", "direct_radiation"}
        assert expected.issubset(set(df.columns))

    def test_covers_multiple_months(self, config: SimConfig):
        df = load_weather(config.weather_dir)
        months_covered = (df.index[-1] - df.index[0]).days / 30
        assert months_covered > 6


# ── Profile generation tests ────────────────────────────────────────────


class TestGenerateHouseholdProfiles:
    """Tests using synthetic data to avoid file I/O dependency."""

    @pytest.fixture
    def synthetic_data(self) -> tuple[pd.Series, pd.Series, pd.Series]:
        """Create 720 hours (30 days) of synthetic data."""
        hours = 720
        idx = pd.date_range("2024-01-01", periods=hours, freq="h", tz="UTC")
        rng = np.random.default_rng(42)

        # Synthetic load: ~500 W base + daily pattern
        hour_of_day = np.array([t.hour for t in idx])
        load = 500 + 300 * np.sin(2 * np.pi * (hour_of_day - 6) / 24)
        load = pd.Series(load, index=idx, name="grid_power")

        # Synthetic PV: peaks at noon, zero at night
        pv = np.clip(1000 * np.sin(np.pi * (hour_of_day - 6) / 12), 0, None)
        pv = pd.Series(pv, index=idx, name="pv_power")

        # Synthetic heat pump: ~200 W constant
        hp = pd.Series(200 * np.ones(hours), index=idx, name="heat_pump")

        return load, pv, hp

    def test_produces_correct_count(self, synthetic_data, config: SimConfig):
        load, pv, hp = synthetic_data
        config.n_households = 10
        profiles = generate_household_profiles(load, pv, hp, config, rng=np.random.default_rng(0))
        assert len(profiles) == 10

    def test_profile_arrays_correct_length(self, synthetic_data, config: SimConfig):
        load, pv, hp = synthetic_data
        config.n_households = 5
        profiles = generate_household_profiles(load, pv, hp, config, rng=np.random.default_rng(0))
        for p in profiles:
            assert len(p.load_kwh) == len(load)
            assert len(p.pv_kwh) == len(pv)

    def test_pv_scaling_proportional(self, synthetic_data, config: SimConfig):
        load, pv, hp = synthetic_data
        config.n_households = 50
        profiles = generate_household_profiles(load, pv, hp, config, rng=np.random.default_rng(0))

        # PV output should scale linearly with assigned capacity
        base_pv_kwh = pv.to_numpy() / 1000.0
        for p in profiles:
            expected_scale = p.pv_capacity_kw / config.base_pv_capacity_kw
            np.testing.assert_allclose(p.pv_kwh, base_pv_kwh * expected_scale, rtol=1e-10)

    def test_load_non_negative(self, synthetic_data, config: SimConfig):
        load, pv, hp = synthetic_data
        config.n_households = 20
        profiles = generate_household_profiles(load, pv, hp, config, rng=np.random.default_rng(0))
        for p in profiles:
            assert (p.load_kwh >= 0).all()

    def test_heat_pump_assignment_fraction(self, synthetic_data, config: SimConfig):
        load, pv, hp = synthetic_data
        config.n_households = 200
        config.heat_pump_fraction = 0.3
        profiles = generate_household_profiles(load, pv, hp, config, rng=np.random.default_rng(0))
        hp_count = sum(1 for p in profiles if p.has_heat_pump)
        # With 200 households and 30% rate, expect ~60 ± ~15
        assert 30 < hp_count < 90

    def test_pv_capacity_within_range(self, synthetic_data, config: SimConfig):
        load, pv, hp = synthetic_data
        config.n_households = 50
        profiles = generate_household_profiles(load, pv, hp, config, rng=np.random.default_rng(0))
        for p in profiles:
            assert config.household_pv_range[0] <= p.pv_capacity_kw <= config.household_pv_range[1]

    def test_battery_capacity_within_range(self, synthetic_data, config: SimConfig):
        load, pv, hp = synthetic_data
        config.n_households = 50
        profiles = generate_household_profiles(load, pv, hp, config, rng=np.random.default_rng(0))
        for p in profiles:
            assert (
                config.household_battery_range[0]
                <= p.battery_capacity_kwh
                <= config.household_battery_range[1]
            )

    def test_reproducible_with_same_seed(self, synthetic_data, config: SimConfig):
        load, pv, hp = synthetic_data
        config.n_households = 5
        p1 = generate_household_profiles(load, pv, hp, config, rng=np.random.default_rng(42))
        p2 = generate_household_profiles(load, pv, hp, config, rng=np.random.default_rng(42))
        for a, b in zip(p1, p2):
            np.testing.assert_array_equal(a.load_kwh, b.load_kwh)
            np.testing.assert_array_equal(a.pv_kwh, b.pv_kwh)

    def test_none_heat_pump_works(self, synthetic_data, config: SimConfig):
        """Profile generation works when heat pump data is not available."""
        load, pv, _ = synthetic_data
        config.n_households = 5
        profiles = generate_household_profiles(load, pv, None, config, rng=np.random.default_rng(0))
        assert len(profiles) == 5
