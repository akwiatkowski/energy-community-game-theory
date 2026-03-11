"""Tests for the SimpleBattery model."""

import math

import pytest

from energy_community_game_theory.battery import SimpleBattery


class TestSimpleBatteryBasics:
    """Core charge/discharge behaviour."""

    def test_initial_soc_at_minimum(self):
        b = SimpleBattery(capacity_kwh=10.0)
        assert b.soc_kwh == pytest.approx(10.0 * 0.10)  # min_soc_frac default

    def test_default_power_limits(self):
        b = SimpleBattery(capacity_kwh=10.0)
        assert b.max_charge_kw == 5.0  # capacity / 2
        assert b.max_discharge_kw == 5.0

    def test_charge_increases_soc(self):
        b = SimpleBattery(capacity_kwh=10.0)
        initial_soc = b.soc_kwh
        b.charge(2.0, hours=1.0)
        assert b.soc_kwh > initial_soc

    def test_discharge_decreases_soc(self):
        b = SimpleBattery(capacity_kwh=10.0)
        # First charge to have something to discharge
        b.charge(5.0, hours=1.0)
        soc_after_charge = b.soc_kwh
        b.discharge(2.0, hours=1.0)
        assert b.soc_kwh < soc_after_charge


class TestChargeLimits:
    """Charging respects power and SoC constraints."""

    def test_charge_clamped_to_max_power(self):
        b = SimpleBattery(capacity_kwh=10.0, max_charge_kw=3.0)
        # Request 5 kW but max is 3 kW → should only draw 3 kWh (1 hour)
        drawn = b.charge(5.0, hours=1.0)
        one_way_eff = math.sqrt(0.90)
        assert drawn == pytest.approx(3.0, rel=1e-3)

    def test_charge_clamped_to_max_soc(self):
        b = SimpleBattery(capacity_kwh=10.0, max_charge_kw=10.0)
        # Charge a lot — should stop at max_soc (9.5 kWh)
        # Start at 1.0 kWh (min_soc), headroom = 8.5 kWh stored
        total_drawn = 0.0
        for _ in range(20):
            drawn = b.charge(10.0, hours=1.0)
            total_drawn += drawn
            if drawn == 0:
                break
        assert b.soc_kwh == pytest.approx(10.0 * 0.95, abs=1e-9)

    def test_charge_zero_power_returns_zero(self):
        b = SimpleBattery(capacity_kwh=10.0)
        assert b.charge(0.0) == 0.0

    def test_charge_negative_power_returns_zero(self):
        b = SimpleBattery(capacity_kwh=10.0)
        assert b.charge(-1.0) == 0.0


class TestDischargeLimits:
    """Discharging respects power and SoC constraints."""

    def test_discharge_clamped_to_max_power(self):
        b = SimpleBattery(capacity_kwh=10.0, max_discharge_kw=2.0)
        # Fill the battery first
        for _ in range(10):
            b.charge(10.0, hours=1.0)
        # Request 5 kW discharge, max is 2 kW
        # The power limit is on the output (inverter AC) side,
        # so delivered = min(requested, max) × hours = 2.0 kWh
        delivered = b.discharge(5.0, hours=1.0)
        assert delivered == pytest.approx(2.0, rel=1e-3)

    def test_discharge_clamped_to_min_soc(self):
        b = SimpleBattery(capacity_kwh=10.0)
        # Battery starts at min SoC — nothing to discharge
        delivered = b.discharge(5.0, hours=1.0)
        assert delivered == pytest.approx(0.0, abs=1e-9)

    def test_discharge_stops_at_min_soc(self):
        b = SimpleBattery(capacity_kwh=10.0, max_discharge_kw=10.0)
        # Charge to full
        for _ in range(10):
            b.charge(10.0, hours=1.0)
        # Discharge everything
        total = 0.0
        for _ in range(20):
            delivered = b.discharge(10.0, hours=1.0)
            total += delivered
            if delivered == 0:
                break
        assert b.soc_kwh == pytest.approx(10.0 * 0.10, abs=1e-9)

    def test_discharge_zero_power_returns_zero(self):
        b = SimpleBattery(capacity_kwh=10.0)
        assert b.discharge(0.0) == 0.0


class TestRoundTripEfficiency:
    """Verify that charge-then-discharge loses the expected fraction."""

    def test_round_trip_matches_configured_efficiency(self):
        # Use a large battery so we don't hit SoC limits
        b = SimpleBattery(capacity_kwh=100.0, efficiency=0.90)
        energy_in = b.charge(5.0, hours=1.0)  # 5 kWh drawn from source
        energy_out = b.discharge(5.0, hours=1.0)  # deliver back

        # Round-trip: energy_out / energy_in ≈ 0.90
        assert energy_out / energy_in == pytest.approx(0.90, rel=1e-3)

    def test_round_trip_custom_efficiency(self):
        b = SimpleBattery(capacity_kwh=100.0, efficiency=0.85)
        energy_in = b.charge(4.0, hours=1.0)
        energy_out = b.discharge(4.0, hours=1.0)
        assert energy_out / energy_in == pytest.approx(0.85, rel=1e-3)


class TestZeroCapacityBattery:
    """A battery with 0 capacity should be a no-op."""

    def test_charge_returns_zero(self):
        b = SimpleBattery(capacity_kwh=0.0)
        assert b.charge(5.0) == 0.0

    def test_discharge_returns_zero(self):
        b = SimpleBattery(capacity_kwh=0.0)
        assert b.discharge(5.0) == 0.0

    def test_available_charge_capacity_zero(self):
        b = SimpleBattery(capacity_kwh=0.0)
        assert b.available_charge_capacity() == 0.0

    def test_available_energy_zero(self):
        b = SimpleBattery(capacity_kwh=0.0)
        assert b.available_energy() == 0.0

    def test_soc_fraction_zero(self):
        b = SimpleBattery(capacity_kwh=0.0)
        assert b.soc_fraction == 0.0


class TestAvailableCapacity:
    """available_charge_capacity and available_energy."""

    def test_available_charge_at_min_soc(self):
        b = SimpleBattery(capacity_kwh=10.0)
        # At min SoC (1.0 kWh), headroom = 9.5 - 1.0 = 8.5 kWh
        assert b.available_charge_capacity() == pytest.approx(8.5)

    def test_available_energy_at_min_soc(self):
        b = SimpleBattery(capacity_kwh=10.0)
        # At min SoC, no energy available
        assert b.available_energy() == pytest.approx(0.0)

    def test_available_energy_after_charge(self):
        b = SimpleBattery(capacity_kwh=10.0)
        b.charge(3.0, hours=1.0)
        # Some energy now available (less than charged due to losses)
        assert b.available_energy() > 0.0
