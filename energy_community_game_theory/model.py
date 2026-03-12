"""Mesa ABM: community energy trading with evolutionary strategy dynamics.

Wires together data loading, battery, market clearing, trading strategies,
and imitation dynamics into a full-year hourly simulation.

One model step = one hour.  At month boundaries, agents update strategies
via Fermi imitation dynamics.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
from mesa import Agent, DataCollector, Model

from energy_community_game_theory.battery import SimpleBattery
from energy_community_game_theory.config import SimConfig
from energy_community_game_theory.data_loader import HouseholdProfile
from energy_community_game_theory.market import (
    AgentSettlement,
    MarketResult,
    clear_market,
)
from energy_community_game_theory.strategies import (
    StrategyContext,
    StrategyType,
    decide,
    imitate,
)


class HouseholdAgent(Agent):
    """A household participating in the community energy market.

    Reads shared state (spot price, hour, clearing history) from
    ``self.model`` following Mesa convention.
    """

    def __init__(
        self,
        model: CommunityModel,
        profile: HouseholdProfile,
        strategy: StrategyType,
    ) -> None:
        super().__init__(model)
        self.profile = profile
        self.strategy = strategy
        self.battery = SimpleBattery(capacity_kwh=profile.battery_capacity_kwh)
        self.period_payoff: float = 0.0  # accumulated over imitation period
        self.total_cost: float = 0.0  # cumulative total cost

        # Cost decomposition accumulators (PLN, cumulative)
        self.community_bought_cost: float = 0.0
        self.grid_bought_cost: float = 0.0
        self.community_sold_revenue: float = 0.0
        self.grid_sold_revenue: float = 0.0

    def produce_orders(self) -> list:
        """Generate market orders for the current hour."""
        h = self.model.current_hour
        net_demand = self.profile.load_kwh[h] - self.profile.pv_kwh[h]

        ctx = StrategyContext(
            agent_id=self.unique_id,
            net_demand_kwh=net_demand,
            spot_price_pln=self.model.current_spot,
            config=self.model.config,
            battery=self.battery,
            clearing_history=self.model.clearing_history,
            hour_of_day=h % 24,
        )
        return decide(self.strategy, ctx)

    def record_settlement(self, settlement: AgentSettlement | None) -> None:
        """Update payoff and cumulative cost from hourly settlement.

        Payoff = negative cost (lower cost → higher payoff).
        Also accumulates per-source cost decomposition fields.
        """
        if settlement is None:
            return
        self.total_cost += settlement.total_cost_pln
        # Lower cost → higher payoff
        self.period_payoff -= settlement.total_cost_pln

        # Cost decomposition: re-derive per-source costs from settlement fields.
        # Community buy cost = qty × (clearing_price + discounted distribution charge)
        dist_charge = self.model.config.distribution_charge * (
            1.0 - self.model.config.community_distribution_discount
        )
        self.community_bought_cost += settlement.community_bought_kwh * (
            settlement.community_price_pln + dist_charge
        )
        # Grid buy cost = qty × retail price
        self.grid_bought_cost += (
            settlement.grid_bought_kwh * self.model.config.grid_retail_price
        )
        # Community sell revenue = qty × clearing_price (positive = money in)
        self.community_sold_revenue += (
            settlement.community_sold_kwh * settlement.community_price_pln
        )
        # Grid sell revenue = qty × spot_price (positive = money in)
        self.grid_sold_revenue += (
            settlement.grid_sold_kwh * self.model.current_spot
        )

    def reset_period(self) -> None:
        """Zero period payoff for the next imitation period."""
        self.period_payoff = 0.0


class CommunityModel(Model):
    """Mesa model running a full-year hourly community energy simulation.

    Parameters
    ----------
    profiles : list[HouseholdProfile]
        One profile per household.  All profiles must have arrays of the
        same length as ``spot_prices``.
    spot_prices : np.ndarray
        Hourly wholesale spot prices in PLN/kWh.
    config : SimConfig | None
        Simulation configuration.  Defaults to SimConfig().
    initial_strategies : list[StrategyType] | None
        Starting strategy per household.  Defaults to COOPERATIVE for all.
    mutation_rate : float
        Probability of random strategy switch during imitation.
    selection_strength : float
        β parameter of the Fermi imitation function.
    seed : int | None
        Random seed for reproducibility.
    """

    def __init__(
        self,
        profiles: list[HouseholdProfile],
        spot_prices: np.ndarray,
        config: SimConfig | None = None,
        initial_strategies: list[StrategyType] | None = None,
        mutation_rate: float = 0.01,
        selection_strength: float = 10.0,
        seed: int | None = None,
    ) -> None:
        super().__init__(rng=seed)

        self.config = config or SimConfig()
        self.n_hours = len(spot_prices)
        self.spot_prices = spot_prices
        self.mutation_rate = mutation_rate
        self.selection_strength = selection_strength

        # Validate profile lengths match spot prices
        for i, p in enumerate(profiles):
            if len(p.load_kwh) != self.n_hours:
                raise ValueError(
                    f"Profile {i} load_kwh length {len(p.load_kwh)} "
                    f"!= spot_prices length {self.n_hours}"
                )
            if len(p.pv_kwh) != self.n_hours:
                raise ValueError(
                    f"Profile {i} pv_kwh length {len(p.pv_kwh)} "
                    f"!= spot_prices length {self.n_hours}"
                )

        # Default strategies
        if initial_strategies is None:
            initial_strategies = [StrategyType.COOPERATIVE] * len(profiles)
        if len(initial_strategies) != len(profiles):
            raise ValueError(
                f"initial_strategies length {len(initial_strategies)} "
                f"!= profiles length {len(profiles)}"
            )

        # Shared state
        self.current_hour: int = 0
        self.current_spot: float = spot_prices[0]
        self.clearing_history: list[float] = []
        self._last_result: MarketResult | None = None

        # Create agents
        for profile, strategy in zip(profiles, initial_strategies):
            HouseholdAgent(self, profile, strategy)

        # Data collection
        self.datacollector = DataCollector(
            model_reporters={
                "community_volume_kwh": lambda m: (
                    m._last_result.total_community_volume_kwh
                    if m._last_result else 0.0
                ),
                "clearing_price_pln": lambda m: (
                    m._last_result.clearing_price_pln
                    if m._last_result else None
                ),
                "n_trades": lambda m: (
                    len(m._last_result.trades)
                    if m._last_result else 0
                ),
            },
            agent_reporters={
                "strategy": lambda a: a.strategy.value,
                "total_cost_pln": "total_cost",
                "battery_soc_frac": lambda a: a.battery.soc_fraction,
                "community_bought_cost": "community_bought_cost",
                "grid_bought_cost": "grid_bought_cost",
                "community_sold_revenue": "community_sold_revenue",
                "grid_sold_revenue": "grid_sold_revenue",
            },
        )

    def step(self) -> None:
        """Execute one hourly step: market clearing + optional imitation."""
        if self.current_hour >= self.n_hours:
            self.running = False
            return

        # 1. Update spot price
        self.current_spot = self.spot_prices[self.current_hour]

        # 2. Collect orders from all agents
        all_orders = []
        agents = self.agents_by_type[HouseholdAgent]
        for agent in agents:
            all_orders.extend(agent.produce_orders())

        # 3. Clear market
        result = clear_market(
            all_orders, self.config,
            spot_price_pln=self.current_spot,
        )
        self._last_result = result

        # 4. Distribute settlements
        for agent in agents:
            settlement = result.settlements.get(agent.unique_id)
            agent.record_settlement(settlement)

        # 5. Update clearing history
        if result.clearing_price_pln is not None:
            self.clearing_history.append(result.clearing_price_pln)

        # 6. Check month boundary → imitation
        if self._is_month_boundary():
            self._evolve_strategies()

        # 7. Collect data
        self.datacollector.collect(self)

        # 8. Advance hour
        self.current_hour += 1
        if self.current_hour >= self.n_hours:
            self.running = False

    def _month_of_hour(self, h: int) -> int:
        """Return the calendar month (1-12) for simulation hour h."""
        dt = datetime(self.config.simulation_year, 1, 1) + timedelta(hours=h)
        return dt.month

    def _is_month_boundary(self) -> bool:
        """True if this hour is the last hour of a calendar month."""
        h = self.current_hour
        if h >= self.n_hours - 1:
            # Last hour of simulation — always trigger final imitation
            return True
        return self._month_of_hour(h) != self._month_of_hour(h + 1)

    def _evolve_strategies(self) -> None:
        """Run Fermi imitation dynamics and reassign strategies."""
        agents = list(self.agents_by_type[HouseholdAgent])

        strategies = {a.unique_id: a.strategy for a in agents}
        payoffs = {a.unique_id: a.period_payoff for a in agents}

        new_strategies = imitate(
            strategies, payoffs,
            mutation_rate=self.mutation_rate,
            selection_strength=self.selection_strength,
            rng=self.random,
        )

        for agent in agents:
            agent.strategy = new_strategies[agent.unique_id]
            agent.reset_period()
