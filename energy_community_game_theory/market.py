"""Double-auction market for intra-community energy trading.

Implements a uniform-price call auction (same mechanism as TGE / Nord Pool
day-ahead):  all matched trades clear at a single price derived from the
marginal buy–sell pair.  Unmatched quantities fall back to the external grid.

References
----------
* Krishna, V. (2010). *Auction Theory*, 2nd ed., Academic Press — §13
  (uniform-price auctions).
* Polish Energy Regulatory Office (URE) — Enea G11 tariff schedule.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import NamedTuple

from energy_community_game_theory.config import SimConfig

# Quantities below this threshold (kWh) are treated as zero.
# Prevents infinite matching loops from floating-point residuals.
EPSILON: float = 1e-9


# ── Enums & value objects ────────────────────────────────────────────────

class Side(Enum):
    BUY = "BUY"
    SELL = "SELL"


@dataclass(frozen=True)
class Order:
    """A single bid or offer submitted by a household agent.

    Parameters
    ----------
    agent_id : int
        Unique identifier of the submitting agent.
    side : Side
        BUY or SELL.
    quantity_kwh : float
        Amount of energy offered/requested.  Must be > 0.
    price_pln : float
        Limit price in PLN/kWh.  Must be >= 0.
    """

    agent_id: int
    side: Side
    quantity_kwh: float
    price_pln: float

    def __post_init__(self) -> None:
        if self.quantity_kwh <= 0:
            raise ValueError(
                f"Order quantity must be positive, got {self.quantity_kwh}"
            )
        if self.price_pln < 0:
            raise ValueError(
                f"Order price must be non-negative, got {self.price_pln}"
            )


class Trade(NamedTuple):
    """A single matched trade between two agents."""

    buyer_id: int
    seller_id: int
    quantity_kwh: float
    price_pln: float  # uniform clearing price


@dataclass
class AgentSettlement:
    """Per-agent hourly settlement summary.

    ``total_cost_pln`` is net: positive means the agent spent money,
    negative means the agent earned money.
    """

    community_bought_kwh: float = 0.0
    community_sold_kwh: float = 0.0
    community_price_pln: float = 0.0  # the clearing price used
    grid_bought_kwh: float = 0.0
    grid_sold_kwh: float = 0.0
    total_cost_pln: float = 0.0


@dataclass
class MarketResult:
    """Outcome of a single hourly market clearing."""

    trades: list[Trade]
    clearing_price_pln: float | None  # None when no trades occur
    total_community_volume_kwh: float
    settlements: dict[int, AgentSettlement]


# ── Clearing algorithm ───────────────────────────────────────────────────

def clear_market(orders: list[Order], config: SimConfig) -> MarketResult:
    """Run a uniform-price call auction and settle against the grid.

    Algorithm
    ---------
    1. Separate orders into buy and sell lists.
    2. Sort sells ascending by price (cheapest first), buys descending
       (highest first).  Tiebreak: larger quantity first (deterministic,
       incentivises participation).
    3. Two-pointer matching: walk buys and sells while
       ``buy_price >= sell_price``, allowing partial fills on the
       marginal order.
    4. Clearing price = midpoint of the marginal matched pair:
       ``(marginal_buy_price + marginal_sell_price) / 2``.
    5. Unmatched buy quantity → purchased from the grid at retail price.
       Unmatched sell quantity → sold to the grid at spot price.
    6. Compute per-agent costs including the community distribution-charge
       discount.

    Parameters
    ----------
    orders : list[Order]
        All bids and offers for this hour.
    config : SimConfig
        Simulation configuration (prices, discount).

    Returns
    -------
    MarketResult
    """
    buys = [o for o in orders if o.side is Side.BUY]
    sells = [o for o in orders if o.side is Side.SELL]

    # Sort: buys descending by price, sells ascending by price.
    # Tiebreak: larger quantity first (stable sort preserves insertion order
    # for truly equal records, but explicit secondary key is clearer).
    buys.sort(key=lambda o: (-o.price_pln, -o.quantity_kwh))
    sells.sort(key=lambda o: (o.price_pln, -o.quantity_kwh))

    # Remaining quantities (mutable copies for partial-fill tracking)
    buy_remaining = [o.quantity_kwh for o in buys]
    sell_remaining = [o.quantity_kwh for o in sells]

    trades: list[Trade] = []
    marginal_buy_price: float | None = None
    marginal_sell_price: float | None = None

    bi = 0  # buy index
    si = 0  # sell index

    while bi < len(buys) and si < len(sells):
        buy = buys[bi]
        sell = sells[si]

        # No trade if buy price < sell price
        if buy.price_pln < sell.price_pln:
            break

        # Skip self-trades (defensive — shouldn't happen with rational agents)
        if buy.agent_id == sell.agent_id:
            si += 1
            continue

        # Matched quantity = min of remaining on each side
        qty = min(buy_remaining[bi], sell_remaining[si])
        if qty < EPSILON:
            # Exhausted — advance the pointer
            if buy_remaining[bi] < EPSILON:
                bi += 1
            else:
                si += 1
            continue

        # Record the trade (price filled in later with uniform clearing price)
        trades.append(Trade(
            buyer_id=buy.agent_id,
            seller_id=sell.agent_id,
            quantity_kwh=qty,
            price_pln=0.0,  # placeholder — set below
        ))

        # Track marginal prices (last matched pair)
        marginal_buy_price = buy.price_pln
        marginal_sell_price = sell.price_pln

        buy_remaining[bi] -= qty
        sell_remaining[si] -= qty

        if buy_remaining[bi] < EPSILON:
            bi += 1
        if sell_remaining[si] < EPSILON:
            si += 1

    # ── Clearing price ───────────────────────────────────────────────
    # Midpoint of the marginal matched buy–sell pair.
    # Standard uniform-price auction rule (Krishna 2010, §13).
    if trades:
        assert marginal_buy_price is not None
        assert marginal_sell_price is not None
        clearing_price = (marginal_buy_price + marginal_sell_price) / 2.0
        # Back-fill the uniform clearing price on all trades
        trades = [
            Trade(t.buyer_id, t.seller_id, t.quantity_kwh, clearing_price)
            for t in trades
        ]
    else:
        clearing_price = None

    total_volume = sum(t.quantity_kwh for t in trades)

    # ── Settlement ───────────────────────────────────────────────────
    settlements = _settle(
        orders, buys, sells, buy_remaining, sell_remaining,
        bi, si, trades, clearing_price, total_volume, config,
    )

    return MarketResult(
        trades=trades,
        clearing_price_pln=clearing_price,
        total_community_volume_kwh=total_volume,
        settlements=settlements,
    )


def _settle(
    orders: list[Order],
    buys: list[Order],
    sells: list[Order],
    buy_remaining: list[float],
    sell_remaining: list[float],
    bi_stop: int,
    si_stop: int,
    trades: list[Trade],
    clearing_price: float | None,
    total_volume: float,
    config: SimConfig,
) -> dict[int, AgentSettlement]:
    """Compute per-agent settlement including grid fallback."""
    # Collect all agent IDs that participated
    agent_ids = {o.agent_id for o in orders}
    settlements: dict[int, AgentSettlement] = {
        aid: AgentSettlement() for aid in agent_ids
    }

    # Community-trade distribution-charge discount.
    # Buyers pay: qty × (clearing_price + distribution_charge × (1 - discount))
    # Sellers receive: qty × clearing_price
    # The distribution charge component represents the network cost; the
    # discount reduces it for community trades per Ustawa o OZE, Art. 2 pkt 15a.
    dist_charge_community = config.distribution_charge * (
        1.0 - config.community_distribution_discount
    )

    # ── Community trades ─────────────────────────────────────────────
    for trade in trades:
        s = settlements[trade.buyer_id]
        s.community_bought_kwh += trade.quantity_kwh
        s.community_price_pln = trade.price_pln
        # Buyer cost = energy price + remaining distribution charge
        s.total_cost_pln += trade.quantity_kwh * (
            trade.price_pln + dist_charge_community
        )

        s = settlements[trade.seller_id]
        s.community_sold_kwh += trade.quantity_kwh
        s.community_price_pln = trade.price_pln
        # Seller revenue (negative cost)
        s.total_cost_pln -= trade.quantity_kwh * trade.price_pln

    # ── Grid fallback for unmatched buys ─────────────────────────────
    # Partially-filled buys (at bi_stop) + fully-unmatched buys (after bi_stop)
    for i in range(len(buys)):
        rem = buy_remaining[i]
        if rem < EPSILON:
            continue
        aid = buys[i].agent_id
        settlements[aid].grid_bought_kwh += rem
        settlements[aid].total_cost_pln += rem * config.grid_retail_price

    # ── Grid fallback for unmatched sells ────────────────────────────
    # Sellers export to grid at spot price.  We don't have per-hour spot
    # price here — that's passed at a higher level in later phases.
    # For now, sellers receive 0 for grid exports (conservative assumption;
    # Phase 4 will pass spot price through config or as an argument).
    for i in range(len(sells)):
        rem = sell_remaining[i]
        if rem < EPSILON:
            continue
        aid = sells[i].agent_id
        settlements[aid].grid_sold_kwh += rem
        # Grid export revenue: currently 0 (spot price injected in Phase 4)

    return settlements


# ── Convenience: grid-only baseline cost ─────────────────────────────────

def compute_grid_only_cost(
    net_demand_kwh: float, config: SimConfig, spot_price_pln: float = 0.0,
) -> float:
    """Cost if the agent trades only with the external grid (no community).

    Parameters
    ----------
    net_demand_kwh : float
        Positive = needs to buy from grid, negative = surplus to sell.
    config : SimConfig
        Simulation configuration (grid_retail_price).
    spot_price_pln : float
        Current wholesale spot price in PLN/kWh for surplus export.
        Default 0 (conservative; real value injected per hour in Phase 4).

    Returns
    -------
    float
        Net cost in PLN (positive = expense, negative = revenue).
    """
    if net_demand_kwh > 0:
        return net_demand_kwh * config.grid_retail_price
    else:
        # Surplus sold to grid at spot price
        return net_demand_kwh * spot_price_pln  # negative qty × positive price → negative cost
