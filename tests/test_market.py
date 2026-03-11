"""Tests for the double-auction market module."""

import pytest

from energy_community_game_theory.config import SimConfig
from energy_community_game_theory.market import (
    EPSILON,
    AgentSettlement,
    MarketResult,
    Order,
    Side,
    Trade,
    clear_market,
    compute_grid_only_cost,
)


# ── Helpers ──────────────────────────────────────────────────────────────

def _cfg(**overrides) -> SimConfig:
    """Build a SimConfig with optional overrides."""
    return SimConfig(**overrides)


# ── Order validation ────────────────────────────────────────────────────

class TestOrderValidation:
    """Order rejects bad inputs and is immutable."""

    def test_valid_buy_order(self):
        o = Order(agent_id=1, side=Side.BUY, quantity_kwh=2.0, price_pln=0.50)
        assert o.agent_id == 1
        assert o.side is Side.BUY
        assert o.quantity_kwh == 2.0
        assert o.price_pln == 0.50

    def test_valid_sell_order(self):
        o = Order(agent_id=2, side=Side.SELL, quantity_kwh=3.0, price_pln=0.0)
        assert o.price_pln == 0.0  # zero price is legal (willing to give away)

    def test_reject_zero_quantity(self):
        with pytest.raises(ValueError, match="positive"):
            Order(agent_id=1, side=Side.BUY, quantity_kwh=0.0, price_pln=0.5)

    def test_reject_negative_quantity(self):
        with pytest.raises(ValueError, match="positive"):
            Order(agent_id=1, side=Side.SELL, quantity_kwh=-1.0, price_pln=0.5)

    def test_reject_negative_price(self):
        with pytest.raises(ValueError, match="non-negative"):
            Order(agent_id=1, side=Side.BUY, quantity_kwh=1.0, price_pln=-0.1)

    def test_frozen(self):
        o = Order(agent_id=1, side=Side.BUY, quantity_kwh=1.0, price_pln=0.5)
        with pytest.raises(AttributeError):
            o.price_pln = 0.6  # type: ignore[misc]


# ── Simple two-agent trade ──────────────────────────────────────────────

class TestSimpleTwoAgentTrade:
    """Buyer at 0.60, seller at 0.40 → clearing at 0.50."""

    @pytest.fixture()
    def result(self) -> MarketResult:
        orders = [
            Order(agent_id=1, side=Side.BUY, quantity_kwh=5.0, price_pln=0.60),
            Order(agent_id=2, side=Side.SELL, quantity_kwh=5.0, price_pln=0.40),
        ]
        return clear_market(orders, _cfg())

    def test_one_trade(self, result: MarketResult):
        assert len(result.trades) == 1

    def test_clearing_price_is_midpoint(self, result: MarketResult):
        assert result.clearing_price_pln == pytest.approx(0.50)

    def test_full_volume_traded(self, result: MarketResult):
        assert result.total_community_volume_kwh == pytest.approx(5.0)

    def test_buyer_settlement(self, result: MarketResult):
        s = result.settlements[1]
        assert s.community_bought_kwh == pytest.approx(5.0)
        assert s.grid_bought_kwh == pytest.approx(0.0)

    def test_seller_settlement(self, result: MarketResult):
        s = result.settlements[2]
        assert s.community_sold_kwh == pytest.approx(5.0)
        assert s.grid_sold_kwh == pytest.approx(0.0)

    def test_buyer_cost_includes_distribution(self, result: MarketResult):
        cfg = _cfg()
        s = result.settlements[1]
        # cost = qty × (clearing_price + distribution_charge × (1 - 0))
        expected = 5.0 * (0.50 + cfg.distribution_charge)
        assert s.total_cost_pln == pytest.approx(expected)

    def test_seller_revenue(self, result: MarketResult):
        s = result.settlements[2]
        # revenue = qty × clearing_price (negative cost)
        assert s.total_cost_pln == pytest.approx(-5.0 * 0.50)


# ── Multi-agent clearing ───────────────────────────────────────────────

class TestMultiAgentClearing:
    """Three buyers, three sellers — price priority determines matches."""

    @pytest.fixture()
    def result(self) -> MarketResult:
        orders = [
            # Buyers (bid price)
            Order(agent_id=1, side=Side.BUY, quantity_kwh=3.0, price_pln=0.70),
            Order(agent_id=2, side=Side.BUY, quantity_kwh=3.0, price_pln=0.55),
            Order(agent_id=3, side=Side.BUY, quantity_kwh=3.0, price_pln=0.30),
            # Sellers (ask price)
            Order(agent_id=4, side=Side.SELL, quantity_kwh=3.0, price_pln=0.35),
            Order(agent_id=5, side=Side.SELL, quantity_kwh=3.0, price_pln=0.50),
            Order(agent_id=6, side=Side.SELL, quantity_kwh=3.0, price_pln=0.65),
        ]
        return clear_market(orders, _cfg())

    def test_expensive_seller_excluded(self, result: MarketResult):
        """Seller 6 (ask 0.65) should not trade — no buyer bids high enough
        after agents 1 and 2 are matched."""
        seller_ids = {t.seller_id for t in result.trades}
        assert 6 not in seller_ids

    def test_low_bidder_excluded(self, result: MarketResult):
        """Buyer 3 (bid 0.30) is below all seller asks."""
        buyer_ids = {t.buyer_id for t in result.trades}
        assert 3 not in buyer_ids

    def test_volume_is_six(self, result: MarketResult):
        """Agents 1+2 buy 3 each from sellers 4+5 → 6 kWh total."""
        assert result.total_community_volume_kwh == pytest.approx(6.0)

    def test_clearing_price_from_marginal_pair(self, result: MarketResult):
        # Marginal pair: buyer 2 (0.55) and seller 5 (0.50)
        assert result.clearing_price_pln == pytest.approx(0.525)

    def test_unmatched_buyer_goes_to_grid(self, result: MarketResult):
        s = result.settlements[3]
        assert s.grid_bought_kwh == pytest.approx(3.0)
        assert s.community_bought_kwh == pytest.approx(0.0)


# ── Partial fills ───────────────────────────────────────────────────────

class TestPartialFills:
    """Asymmetric quantities lead to partial fills."""

    def test_seller_partially_filled(self):
        """Buyer wants 2 kWh, seller offers 5 kWh → 2 traded, 3 to grid."""
        orders = [
            Order(agent_id=1, side=Side.BUY, quantity_kwh=2.0, price_pln=0.60),
            Order(agent_id=2, side=Side.SELL, quantity_kwh=5.0, price_pln=0.40),
        ]
        r = clear_market(orders, _cfg())
        assert r.total_community_volume_kwh == pytest.approx(2.0)
        assert r.settlements[2].community_sold_kwh == pytest.approx(2.0)
        assert r.settlements[2].grid_sold_kwh == pytest.approx(3.0)

    def test_buyer_partially_filled(self):
        """Buyer wants 5 kWh, seller offers 2 kWh → 2 traded, 3 from grid."""
        orders = [
            Order(agent_id=1, side=Side.BUY, quantity_kwh=5.0, price_pln=0.60),
            Order(agent_id=2, side=Side.SELL, quantity_kwh=2.0, price_pln=0.40),
        ]
        r = clear_market(orders, _cfg())
        assert r.total_community_volume_kwh == pytest.approx(2.0)
        assert r.settlements[1].community_bought_kwh == pytest.approx(2.0)
        assert r.settlements[1].grid_bought_kwh == pytest.approx(3.0)

    def test_multiple_sellers_fill_one_buyer(self):
        """One buyer (8 kWh) matched against two sellers (3 + 5)."""
        orders = [
            Order(agent_id=1, side=Side.BUY, quantity_kwh=8.0, price_pln=0.60),
            Order(agent_id=2, side=Side.SELL, quantity_kwh=3.0, price_pln=0.30),
            Order(agent_id=3, side=Side.SELL, quantity_kwh=5.0, price_pln=0.40),
        ]
        r = clear_market(orders, _cfg())
        assert r.total_community_volume_kwh == pytest.approx(8.0)
        assert r.settlements[1].community_bought_kwh == pytest.approx(8.0)
        assert r.settlements[1].grid_bought_kwh == pytest.approx(0.0)

    def test_multiple_buyers_fill_one_seller(self):
        """One seller (10 kWh) matched against two buyers (4 + 6)."""
        orders = [
            Order(agent_id=1, side=Side.BUY, quantity_kwh=4.0, price_pln=0.70),
            Order(agent_id=2, side=Side.BUY, quantity_kwh=6.0, price_pln=0.60),
            Order(agent_id=3, side=Side.SELL, quantity_kwh=10.0, price_pln=0.40),
        ]
        r = clear_market(orders, _cfg())
        assert r.total_community_volume_kwh == pytest.approx(10.0)
        assert r.settlements[3].community_sold_kwh == pytest.approx(10.0)

    def test_partial_fill_remainder_goes_to_grid(self):
        """Buyer wants 7, two sellers offer 3 each → 6 traded, 1 from grid."""
        orders = [
            Order(agent_id=1, side=Side.BUY, quantity_kwh=7.0, price_pln=0.60),
            Order(agent_id=2, side=Side.SELL, quantity_kwh=3.0, price_pln=0.30),
            Order(agent_id=3, side=Side.SELL, quantity_kwh=3.0, price_pln=0.40),
        ]
        r = clear_market(orders, _cfg())
        assert r.total_community_volume_kwh == pytest.approx(6.0)
        assert r.settlements[1].grid_bought_kwh == pytest.approx(1.0)


# ── No match / grid fallback ───────────────────────────────────────────

class TestNoMatchGridFallback:
    """When orders don't overlap, everything goes to grid."""

    def test_no_overlap(self):
        """Buy at 0.30, sell at 0.50 → no trade."""
        orders = [
            Order(agent_id=1, side=Side.BUY, quantity_kwh=5.0, price_pln=0.30),
            Order(agent_id=2, side=Side.SELL, quantity_kwh=5.0, price_pln=0.50),
        ]
        r = clear_market(orders, _cfg())
        assert len(r.trades) == 0
        assert r.clearing_price_pln is None
        assert r.settlements[1].grid_bought_kwh == pytest.approx(5.0)
        assert r.settlements[2].grid_sold_kwh == pytest.approx(5.0)

    def test_only_sellers(self):
        orders = [
            Order(agent_id=1, side=Side.SELL, quantity_kwh=3.0, price_pln=0.40),
        ]
        r = clear_market(orders, _cfg())
        assert len(r.trades) == 0
        assert r.settlements[1].grid_sold_kwh == pytest.approx(3.0)

    def test_only_buyers(self):
        orders = [
            Order(agent_id=1, side=Side.BUY, quantity_kwh=3.0, price_pln=0.60),
        ]
        r = clear_market(orders, _cfg())
        assert len(r.trades) == 0
        assert r.settlements[1].grid_bought_kwh == pytest.approx(3.0)

    def test_empty_order_book(self):
        r = clear_market([], _cfg())
        assert len(r.trades) == 0
        assert r.clearing_price_pln is None
        assert r.total_community_volume_kwh == 0.0
        assert r.settlements == {}


# ── Distribution discount ──────────────────────────────────────────────

class TestDistributionDiscount:
    """Community distribution charge discount affects buyer cost."""

    def test_partial_discount(self):
        """50% discount halves the distribution charge on community trades."""
        cfg = _cfg(community_distribution_discount=0.5)
        orders = [
            Order(agent_id=1, side=Side.BUY, quantity_kwh=4.0, price_pln=0.60),
            Order(agent_id=2, side=Side.SELL, quantity_kwh=4.0, price_pln=0.40),
        ]
        r = clear_market(orders, cfg)
        clearing = 0.50
        # cost = qty × (clearing + dist_charge × (1 - 0.5))
        expected = 4.0 * (clearing + cfg.distribution_charge * 0.5)
        assert r.settlements[1].total_cost_pln == pytest.approx(expected)

    def test_full_discount(self):
        """100% discount → no distribution charge on community trades."""
        cfg = _cfg(community_distribution_discount=1.0)
        orders = [
            Order(agent_id=1, side=Side.BUY, quantity_kwh=4.0, price_pln=0.60),
            Order(agent_id=2, side=Side.SELL, quantity_kwh=4.0, price_pln=0.40),
        ]
        r = clear_market(orders, cfg)
        clearing = 0.50
        # cost = qty × clearing (no distribution charge)
        expected = 4.0 * clearing
        assert r.settlements[1].total_cost_pln == pytest.approx(expected)


# ── Grid-only baseline cost ────────────────────────────────────────────

class TestGridOnlyCost:
    """compute_grid_only_cost for baseline comparison."""

    def test_positive_demand_pays_retail(self):
        cfg = _cfg(grid_retail_price=0.75)
        cost = compute_grid_only_cost(3.0, cfg)
        assert cost == pytest.approx(3.0 * 0.75)

    def test_negative_demand_earns_at_spot(self):
        cfg = _cfg()
        cost = compute_grid_only_cost(-2.0, cfg, spot_price_pln=0.30)
        # -2.0 × 0.30 = -0.60 (revenue)
        assert cost == pytest.approx(-0.60)

    def test_zero_demand_zero_cost(self):
        cfg = _cfg()
        cost = compute_grid_only_cost(0.0, cfg, spot_price_pln=0.30)
        assert cost == pytest.approx(0.0)


# ── Edge cases ──────────────────────────────────────────────────────────

class TestEdgeCases:
    """Corner cases for robustness."""

    def test_same_price_buy_and_sell(self):
        """Clearing price = the common price when buy == sell."""
        orders = [
            Order(agent_id=1, side=Side.BUY, quantity_kwh=3.0, price_pln=0.50),
            Order(agent_id=2, side=Side.SELL, quantity_kwh=3.0, price_pln=0.50),
        ]
        r = clear_market(orders, _cfg())
        assert r.clearing_price_pln == pytest.approx(0.50)
        assert r.total_community_volume_kwh == pytest.approx(3.0)

    def test_tiny_quantities(self):
        """Very small quantities still trade correctly."""
        orders = [
            Order(agent_id=1, side=Side.BUY, quantity_kwh=0.001, price_pln=0.60),
            Order(agent_id=2, side=Side.SELL, quantity_kwh=0.001, price_pln=0.40),
        ]
        r = clear_market(orders, _cfg())
        assert r.total_community_volume_kwh == pytest.approx(0.001)

    def test_large_order_book(self):
        """20 buyers + 20 sellers should clear without issues."""
        orders = []
        for i in range(20):
            orders.append(Order(
                agent_id=i, side=Side.BUY,
                quantity_kwh=1.0, price_pln=0.70 - i * 0.01,
            ))
            orders.append(Order(
                agent_id=100 + i, side=Side.SELL,
                quantity_kwh=1.0, price_pln=0.30 + i * 0.01,
            ))
        r = clear_market(orders, _cfg())
        assert r.total_community_volume_kwh > 0
        assert len(r.trades) > 0

    def test_self_trade_prevented(self):
        """An agent with both a buy and sell order should not trade with itself."""
        orders = [
            Order(agent_id=1, side=Side.BUY, quantity_kwh=3.0, price_pln=0.60),
            Order(agent_id=1, side=Side.SELL, quantity_kwh=3.0, price_pln=0.40),
        ]
        r = clear_market(orders, _cfg())
        for t in r.trades:
            assert t.buyer_id != t.seller_id


# ── Energy conservation ────────────────────────────────────────────────

class TestEnergyConservation:
    """Total community bought == total community sold == total volume."""

    @pytest.mark.parametrize("buy_qty,sell_qty", [
        (5.0, 5.0),    # exact match
        (3.0, 7.0),    # more supply
        (8.0, 4.0),    # more demand
        (1.0, 1.0),    # minimal
        (10.0, 10.0),  # large equal
    ])
    def test_conservation(self, buy_qty: float, sell_qty: float):
        orders = [
            Order(agent_id=1, side=Side.BUY, quantity_kwh=buy_qty, price_pln=0.60),
            Order(agent_id=2, side=Side.SELL, quantity_kwh=sell_qty, price_pln=0.40),
        ]
        r = clear_market(orders, _cfg())

        total_bought = sum(
            s.community_bought_kwh for s in r.settlements.values()
        )
        total_sold = sum(
            s.community_sold_kwh for s in r.settlements.values()
        )

        assert total_bought == pytest.approx(r.total_community_volume_kwh)
        assert total_sold == pytest.approx(r.total_community_volume_kwh)
        assert total_bought == pytest.approx(total_sold)
