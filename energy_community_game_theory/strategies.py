"""Trading strategies and evolutionary dynamics for the energy community.

Five discrete strategies determine how agents produce market orders each hour.
After each monthly period, agents update strategies via imitation dynamics.

Strategy pricing operates within a *rational trading band*:
    floor   = max(spot_price, 0)                         — seller's minimum
    ceiling = retail - dist_charge × (1 - discount)      — buyer's maximum

Community trades within this band are better than the grid for both parties.

References
----------
* Szabó, G. & Tőke, C. (1998). "Evolutionary prisoner's dilemma game on a
  square lattice", Phys. Rev. E 58(1), 69–73 — Fermi imitation rule.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from enum import Enum

from energy_community_game_theory.battery import SimpleBattery
from energy_community_game_theory.config import SimConfig
from energy_community_game_theory.market import Order, Side

# Quantities below this threshold (kWh) are treated as zero,
# matching the market module's convention.
EPSILON: float = 1e-9


# ── Enums & data structures ─────────────────────────────────────────────


class StrategyType(Enum):
    GREEDY = "GREEDY"
    COOPERATIVE = "COOPERATIVE"
    ADAPTIVE = "ADAPTIVE"
    ARBITRAGEUR = "ARBITRAGEUR"
    AUTARKIC = "AUTARKIC"


@dataclass
class StrategyContext:
    """Input bundle for all strategy functions.

    Parameters
    ----------
    agent_id : int
        Unique agent identifier.
    net_demand_kwh : float
        load − PV for the hour.  Positive = deficit, negative = surplus.
        This is *before* battery — the strategy decides battery use.
    spot_price_pln : float
        Current hour's wholesale spot price (PLN/kWh).
    config : SimConfig
        Simulation parameters (retail price, dist charge, discount).
    battery : SimpleBattery
        Mutable — the strategy may call charge/discharge as a side effect.
    clearing_history : list[float]
        Recent clearing prices (only hours where trades occurred),
        most recent last.
    hour_of_day : int
        Hour of day, 0–23.
    """

    agent_id: int
    net_demand_kwh: float
    spot_price_pln: float
    config: SimConfig
    battery: SimpleBattery
    clearing_history: list[float]
    hour_of_day: int


# ── Price band helpers ───────────────────────────────────────────────────


def min_rational_ask(spot_price: float) -> float:
    """Seller's minimum rational ask price.

    The floor of the trading band: the seller can always export to the
    grid at the spot price, so any community offer must beat that.
    Clamped to 0 because the seller can choose not to export.
    """
    return max(spot_price, 0.0)


def max_rational_bid(config: SimConfig) -> float:
    """Buyer's maximum rational bid price.

    The ceiling of the trading band: the buyer's alternative is buying
    from the grid at retail price.  Community trades may receive a
    distribution charge discount, so the ceiling is:
        ceiling = retail − dist_charge × (1 − discount)

    With defaults (retail=0.75, dist=0.22, discount=0):
        ceiling = 0.75 − 0.22 = 0.53 PLN/kWh
    """
    dist_adj = config.distribution_charge * (
        1.0 - config.community_distribution_discount
    )
    return config.grid_retail_price - dist_adj


def band_midpoint(spot_price: float, config: SimConfig) -> float:
    """Midpoint of the rational trading band: (floor + ceiling) / 2."""
    floor = min_rational_ask(spot_price)
    ceiling = max_rational_bid(config)
    return (floor + ceiling) / 2.0


# ── EMA helper ───────────────────────────────────────────────────────────


def compute_ema(history: list[float], alpha: float = 0.3) -> float:
    """Exponential moving average over clearing price history.

    Parameters
    ----------
    history : list[float]
        Price history, oldest first.  Must be non-empty.
    alpha : float
        Smoothing factor.  α = 0.3 gives half-life ≈ 1.94 periods:
            half_life = ln(2) / ln(1/(1−α)) ≈ ln(2)/ln(1/0.7) ≈ 1.94

    Returns
    -------
    float
        The EMA value.
    """
    if not history:
        raise ValueError("Cannot compute EMA of empty history")
    ema = history[0]
    for price in history[1:]:
        ema = alpha * price + (1.0 - alpha) * ema
    return ema


# ── Battery helpers ──────────────────────────────────────────────────────


def _self_consume(ctx: StrategyContext) -> float:
    """Apply battery for self-consumption, return residual net demand.

    Self-consumption logic (used by Cooperative, Greedy, Adaptive, Autarkic):
    1. If surplus (net_demand < 0): charge battery with available surplus
    2. If deficit (net_demand > 0): discharge battery to cover demand

    Returns
    -------
    float
        Residual net demand after battery.
        Positive = still need to buy, negative = still have surplus to sell.
    """
    if ctx.net_demand_kwh < 0:
        # Surplus: charge battery, return remaining surplus
        surplus = -ctx.net_demand_kwh
        absorbed = ctx.battery.charge(surplus)  # energy drawn from source (kWh)
        return -(surplus - absorbed)  # negative = remaining surplus
    elif ctx.net_demand_kwh > 0:
        # Deficit: discharge battery, return remaining deficit
        delivered = ctx.battery.discharge(ctx.net_demand_kwh)
        return ctx.net_demand_kwh - delivered  # positive = remaining deficit
    return 0.0


# ── Individual strategies ────────────────────────────────────────────────


def _greedy(ctx: StrategyContext) -> list[Order]:
    """Greedy: self-consume first, then bid/ask at band midpoint.

    Shades price toward own benefit — only trades at a favourable price.
    Both buy and sell at midpoint, capturing half the band surplus.
    """
    residual = _self_consume(ctx)
    mid = band_midpoint(ctx.spot_price_pln, ctx.config)

    if residual > EPSILON:
        return [Order(ctx.agent_id, Side.BUY, residual, mid)]
    elif residual < -EPSILON:
        return [Order(ctx.agent_id, Side.SELL, -residual, mid)]
    return []


def _cooperative(ctx: StrategyContext) -> list[Order]:
    """Cooperative: self-consume first, then bid at ceiling / ask at floor.

    Truth-telling strategy: maximises match probability by offering the
    most generous price.  Accepts whatever the market clearing gives.
    """
    residual = _self_consume(ctx)
    floor = min_rational_ask(ctx.spot_price_pln)
    ceiling = max_rational_bid(ctx.config)

    if residual > EPSILON:
        return [Order(ctx.agent_id, Side.BUY, residual, ceiling)]
    elif residual < -EPSILON:
        return [Order(ctx.agent_id, Side.SELL, -residual, floor)]
    return []


def _adaptive(ctx: StrategyContext) -> list[Order]:
    """Adaptive: self-consume first, then bid/ask at EMA of clearing history.

    Learns the prevailing market price from recent clearing history.
    Falls back to band midpoint when no history exists.
    Price is clamped to [floor, ceiling] to stay within the rational band.
    """
    residual = _self_consume(ctx)
    floor = min_rational_ask(ctx.spot_price_pln)
    ceiling = max_rational_bid(ctx.config)

    if ctx.clearing_history:
        price = compute_ema(ctx.clearing_history)
        # Clamp to rational band
        price = max(floor, min(ceiling, price))
    else:
        price = band_midpoint(ctx.spot_price_pln, ctx.config)

    if residual > EPSILON:
        return [Order(ctx.agent_id, Side.BUY, residual, price)]
    elif residual < -EPSILON:
        return [Order(ctx.agent_id, Side.SELL, -residual, price)]
    return []


def _arbitrageur(ctx: StrategyContext) -> list[Order]:
    """Arbitrageur: aggressive battery charge/discharge, cooperative pricing.

    Unlike other strategies, the Arbitrageur does NOT do self-consumption
    first.  Instead it uses price signals to speculate with the battery:

    - "Cheap hour" (spot < threshold): charge battery at max power,
      increasing demand.  Buys residual from community at ceiling price.
    - "Expensive hour" (spot ≥ threshold): discharge battery at max power,
      creating surplus.  Sells residual to community at floor price.

    Threshold = (spot + retail) / 2.  In typical Polish market conditions
    (spot ≈ 0.40, retail = 0.75), threshold ≈ 0.575.  This means the
    arbitrageur charges during most hours and discharges only when spot
    prices spike above retail — profiting from rare peak events.

    Single battery call per hour ensures the physical power limit is
    respected (no double-charging).
    """
    floor = min_rational_ask(ctx.spot_price_pln)
    ceiling = max_rational_bid(ctx.config)
    # Threshold: midpoint of spot and retail
    # When spot < threshold (i.e. spot < retail), it's a "cheap hour"
    threshold = (ctx.spot_price_pln + ctx.config.grid_retail_price) / 2.0

    if ctx.spot_price_pln < threshold:
        # Cheap hour: charge battery aggressively
        max_power = ctx.battery.max_charge_kw or 0.0
        absorbed = ctx.battery.charge(max_power)
        # Battery draws energy → increases effective demand
        residual = ctx.net_demand_kwh + absorbed
    else:
        # Expensive hour: discharge battery aggressively
        max_power = ctx.battery.max_discharge_kw or 0.0
        delivered = ctx.battery.discharge(max_power)
        # Battery delivers energy → decreases effective demand
        residual = ctx.net_demand_kwh - delivered

    # Cooperative pricing on residual
    if residual > EPSILON:
        return [Order(ctx.agent_id, Side.BUY, residual, ceiling)]
    elif residual < -EPSILON:
        return [Order(ctx.agent_id, Side.SELL, -residual, floor)]
    return []


def _autarkic(ctx: StrategyContext) -> list[Order]:
    """Autarkic: self-consume maximally, price outside the rational band.

    Minimises community interaction.  Bids at 0 (no rational seller will
    match) and asks at retail (no rational buyer will match).  Effectively
    forces grid fallback for any residual.
    """
    residual = _self_consume(ctx)

    if residual > EPSILON:
        # Bid at 0: below any rational seller's floor
        return [Order(ctx.agent_id, Side.BUY, residual, 0.0)]
    elif residual < -EPSILON:
        # Ask at retail: above any rational buyer's ceiling
        return [Order(ctx.agent_id, Side.SELL, -residual,
                       ctx.config.grid_retail_price)]
    return []


# ── Dispatch ─────────────────────────────────────────────────────────────


_STRATEGY_DISPATCH = {
    StrategyType.GREEDY: _greedy,
    StrategyType.COOPERATIVE: _cooperative,
    StrategyType.ADAPTIVE: _adaptive,
    StrategyType.ARBITRAGEUR: _arbitrageur,
    StrategyType.AUTARKIC: _autarkic,
}


def decide(strategy: StrategyType, ctx: StrategyContext) -> list[Order]:
    """Produce market orders for one agent in one hour.

    Dispatches to the appropriate strategy function.
    Mutates ``ctx.battery`` as a side effect (charge/discharge).

    Parameters
    ----------
    strategy : StrategyType
        Which strategy to use.
    ctx : StrategyContext
        All information the strategy needs.

    Returns
    -------
    list[Order]
        Zero or one orders to submit to the market.

    Raises
    ------
    ValueError
        If *strategy* is not a recognised StrategyType.
    """
    handler = _STRATEGY_DISPATCH.get(strategy)
    if handler is None:
        raise ValueError(f"Unknown strategy: {strategy}")
    return handler(ctx)


# ── Imitation dynamics ───────────────────────────────────────────────────


def imitate(
    agent_strategies: dict[int, StrategyType],
    agent_payoffs: dict[int, float],
    mutation_rate: float = 0.01,
    selection_strength: float = 10.0,
    rng: random.Random | None = None,
) -> dict[int, StrategyType]:
    """Pairwise imitation with Fermi function + mutation.

    Each agent picks a random peer and compares payoffs using the Fermi
    function (Szabó & Tőke 1998, Phys. Rev. E 58(1)):

        P(agent i adopts agent j's strategy) = 1 / (1 + exp(−β × (π_j − π_i)))

    where:
        π_i, π_j = payoffs (total surplus or profit) of agents i and j
        β = selection_strength — controls how deterministic imitation is:
            β → 0:  coin flip (random drift)
            β → ∞:  always copy if peer is better (deterministic)

    With probability ``mutation_rate``, an agent switches to a uniformly
    random strategy instead of imitating (exploration noise).

    Parameters
    ----------
    agent_strategies : dict[int, StrategyType]
        Current strategy assignments.
    agent_payoffs : dict[int, float]
        Payoffs accumulated over the last period.
    mutation_rate : float
        Probability of random strategy switch (exploration).
    selection_strength : float
        β parameter of the Fermi function.
    rng : random.Random | None
        Random number generator for reproducibility.

    Returns
    -------
    dict[int, StrategyType]
        Updated strategy assignments (new dict, does not mutate input).
    """
    if rng is None:
        rng = random.Random()

    agent_ids = list(agent_strategies.keys())
    if len(agent_ids) <= 1:
        # Single agent: no peer to imitate, return unchanged
        return dict(agent_strategies)

    all_strategies = list(StrategyType)
    new_strategies: dict[int, StrategyType] = {}

    for agent_id in agent_ids:
        # Mutation: switch to uniformly random strategy
        if rng.random() < mutation_rate:
            new_strategies[agent_id] = rng.choice(all_strategies)
            continue

        # Pick a random peer (must be different from self)
        peer_id = agent_id
        while peer_id == agent_id:
            peer_id = rng.choice(agent_ids)

        pi_i = agent_payoffs[agent_id]
        pi_j = agent_payoffs[peer_id]

        # Fermi function: P(adopt) = 1 / (1 + exp(−β × (π_j − π_i)))
        exponent = -selection_strength * (pi_j - pi_i)
        # Clamp exponent to avoid overflow in exp()
        exponent = max(-500.0, min(500.0, exponent))
        prob_adopt = 1.0 / (1.0 + math.exp(exponent))

        if rng.random() < prob_adopt:
            new_strategies[agent_id] = agent_strategies[peer_id]
        else:
            new_strategies[agent_id] = agent_strategies[agent_id]

    return new_strategies
