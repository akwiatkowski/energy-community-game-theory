"""Simple bucket battery model — no degradation, symmetric power limits."""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class SimpleBattery:
    """Lithium-ion home battery with a simple energy-bucket model.

    Round-trip efficiency is split symmetrically between charge and discharge:
        η_charge = η_discharge = √(η_roundtrip)

    For the default η_roundtrip = 0.90:
        η_charge = η_discharge ≈ 0.9487

    So charging 1 kWh from the grid stores 0.9487 kWh, and discharging
    0.9487 kWh of stored energy delivers 0.9487 × 0.9487 ≈ 0.90 kWh
    to the load.  The 10 % loss is split equally between the two processes,
    representing inverter and electrochemical losses on each side.

    Parameters
    ----------
    capacity_kwh : float
        Nameplate energy capacity in kWh.  Set to 0 for households
        without a battery.
    max_charge_kw : float | None
        Maximum charging power in kW.  Defaults to capacity / 2
        (i.e. a 2-hour full charge at max rate).
    max_discharge_kw : float | None
        Maximum discharging power in kW.  Same default as charge.
    efficiency : float
        Round-trip efficiency (0–1).  Default 0.90 is typical for
        residential lithium-ion systems.
        Source: Mongird et al. (2020), "2020 Grid Energy Storage Technology
        Cost and Performance Assessment", PNNL-28866 Rev.1, Table 4.1.
    min_soc_frac : float
        Minimum state-of-charge as fraction of capacity.
        Prevents deep discharge that accelerates degradation.
    max_soc_frac : float
        Maximum state-of-charge as fraction of capacity.
        Prevents overcharge stress.
    """

    capacity_kwh: float = 0.0
    max_charge_kw: float | None = None
    max_discharge_kw: float | None = None
    efficiency: float = 0.90
    min_soc_frac: float = 0.10
    max_soc_frac: float = 0.95
    soc_kwh: float = field(init=False)

    def __post_init__(self) -> None:
        if self.max_charge_kw is None:
            # Default: 2-hour charge rate (C/2)
            self.max_charge_kw = self.capacity_kwh / 2
        if self.max_discharge_kw is None:
            self.max_discharge_kw = self.capacity_kwh / 2
        # Start at minimum SoC (conservative / "empty" assumption)
        self.soc_kwh = self.min_soc_frac * self.capacity_kwh

        # Pre-compute one-way efficiency: √(round-trip)
        self._one_way_eff = math.sqrt(self.efficiency)

    # ── public API ───────────────────────────────────────────────────

    def charge(self, power_kw: float, hours: float = 1.0) -> float:
        """Attempt to charge the battery.

        Parameters
        ----------
        power_kw : float
            Requested charging power (≥ 0) in kW.
        hours : float
            Duration of the charging period.

        Returns
        -------
        float
            Actual energy drawn from the source (kWh).
            The amount stored internally is less due to charging losses.
        """
        if self.capacity_kwh <= 0 or power_kw <= 0:
            return 0.0

        # Clamp to max charging power
        actual_power = min(power_kw, self.max_charge_kw)
        energy_from_source = actual_power * hours

        # Energy that actually enters storage after one-way loss
        energy_stored = energy_from_source * self._one_way_eff

        # Clamp to available headroom
        headroom = self.max_soc_frac * self.capacity_kwh - self.soc_kwh
        if energy_stored > headroom:
            energy_stored = max(headroom, 0.0)
            # Back-calculate how much we actually drew from the source
            energy_from_source = energy_stored / self._one_way_eff

        self.soc_kwh += energy_stored
        return energy_from_source

    def discharge(self, power_kw: float, hours: float = 1.0) -> float:
        """Attempt to discharge the battery.

        Parameters
        ----------
        power_kw : float
            Requested discharging power (≥ 0) in kW.
        hours : float
            Duration of the discharging period.

        Returns
        -------
        float
            Actual energy delivered to the load (kWh).
            More energy is removed from storage due to discharging losses.
        """
        if self.capacity_kwh <= 0 or power_kw <= 0:
            return 0.0

        # Clamp to max discharging power
        actual_power = min(power_kw, self.max_discharge_kw)
        requested_output = actual_power * hours

        # Energy removed from storage to deliver the requested output
        # energy_from_storage = output / η_discharge
        energy_from_storage = requested_output / self._one_way_eff

        # Clamp to available energy above min SoC
        available = self.soc_kwh - self.min_soc_frac * self.capacity_kwh
        if energy_from_storage > available:
            energy_from_storage = max(available, 0.0)
            requested_output = energy_from_storage * self._one_way_eff

        self.soc_kwh -= energy_from_storage
        return requested_output

    def available_charge_capacity(self) -> float:
        """Energy (kWh) that can still be stored before hitting max SoC."""
        return max(self.max_soc_frac * self.capacity_kwh - self.soc_kwh, 0.0)

    def available_energy(self) -> float:
        """Energy (kWh) that can be discharged before hitting min SoC.

        This is the energy *delivered to the load* (after discharge losses).
        """
        stored_available = max(self.soc_kwh - self.min_soc_frac * self.capacity_kwh, 0.0)
        return stored_available * self._one_way_eff

    @property
    def soc_fraction(self) -> float:
        """Current state of charge as fraction of nameplate capacity."""
        if self.capacity_kwh <= 0:
            return 0.0
        return self.soc_kwh / self.capacity_kwh
