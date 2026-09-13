"""账户与持仓测试。

核心是那条净值恒等式 `equity == cash + Σ market_value`。旧代码没有这个约束，
所以 `Diversification` 里"把市值重置成一个价格"的错误才能一路跑到出图——
一个 5 位数的价格和 6 位数的市值混在一起，从曲线上完全看不出来。

另外测 T+1 冻结。旧代码假设换股当天就能卖掉昨天的持仓，对境内股票型 ETF
来说这是做不到的。
"""

from __future__ import annotations

import pandas as pd
import pytest

from quant.portfolio import Portfolio, Position


class TestNetWorthIdentity:
    def test_fresh_account_is_all_cash(self):
        p = Portfolio(initial_cash=100_000)
        assert p.equity == pytest.approx(100_000)
        assert p.cash == pytest.approx(100_000)
        assert p.market_value == 0.0
        p.check_invariant()

    def test_identity_survives_a_mark_to_market(self):
        p = Portfolio(initial_cash=100_000)
        p.apply_buy("510300", 1000, 10.0, fees=5.0)
        p.mark({"510300": 12.0})
        assert p.market_value == pytest.approx(12_000)
        assert p.equity == pytest.approx(100_000 - 10_005 + 12_000)
        p.check_invariant()

    def test_buying_does_not_create_or_destroy_value_except_fees(self):
        """买入瞬间净值只应减少费用，不应因换手本身而变化。"""
        p = Portfolio(initial_cash=100_000)
        p.apply_buy("510300", 1000, 10.0, fees=5.0)
        p.mark({"510300": 10.0})
        assert p.equity == pytest.approx(100_000 - 5.0)

    def test_invariant_catches_a_lost_fee(self):
        """模拟"某处改了现金却没记流水"——这正是旧代码那类错误的形状。"""
        p = Portfolio(initial_cash=100_000)
        p.apply_buy("510300", 1000, 10.0, fees=5.0)
        p.cash -= 999.0                    # 现金被谁动了，流水没有对应记录
        with pytest.raises(AssertionError, match="现金与流水不符"):
            p.check_invariant()

    def test_reserve_is_capped_at_available_cash(self):
        """预留**只针对现金**，上限就是账上现金。

        满仓换股时买单的一部分靠同批卖单的回款支付，那笔钱此刻还没到账，
        不是现金。不加限制地累加会记出 `reserved > cash`，看着像 bug，
        实际是把未来的钱当成了现在的钱。`reserve()` 因此做截断——
        注意这同时意味着 `reserved <= cash` 是构造保证的，
        所以它**不该**再作为不变量出现（恒真的检查等于没有检查）。
        """
        p = Portfolio(initial_cash=100_000)
        p.reserve(200_000)
        assert p.reserved_cash == 100_000
        assert p.available_cash == 0.0
        p.check_invariant()

    def test_reservations_queue_up_instead_of_double_counting(self):
        """同一批里的多笔买单排队占用同一笔钱，不会各自都记满额。"""
        p = Portfolio(initial_cash=100_000)
        p.reserve(60_000)
        p.reserve(60_000)
        assert p.reserved_cash == 100_000, "第二笔只该占到剩下的 40,000"
        assert p.available_cash == 0.0

    def test_invariant_catches_negative_cash(self):
        """账户被打穿——`apply_buy` 会拦，这里是不该被绕过时的第二道。"""
        p = Portfolio(initial_cash=100_000)
        p.cash = -1.0
        p.net_cash_flow = -100_001.0        # 让流水对得上，单独暴露现金为负
        with pytest.raises(AssertionError, match="现金为负"):
            p.check_invariant()

    def test_invariant_catches_negative_reservation(self):
        p = Portfolio(initial_cash=100_000)
        p.reserved_cash = -5.0
        with pytest.raises(AssertionError, match="预留金为负"):
            p.check_invariant()

    def test_invariant_catches_negative_shares(self):
        p = Portfolio(initial_cash=100_000)
        p.positions["510300"] = Position(code="510300", shares=-100, last_price=10.0)
        with pytest.raises(AssertionError, match="股数为负"):
            p.check_invariant()

    def test_invariant_catches_frozen_exceeding_holdings(self):
        p = Portfolio(initial_cash=100_000)
        p.positions["510300"] = Position(code="510300", shares=100,
                                         frozen_shares=500, last_price=10.0)
        with pytest.raises(AssertionError, match="冻结股数超过持仓"):
            p.check_invariant()

    def test_invariant_passes_after_normal_activity(self):
        p = Portfolio(initial_cash=100_000)
        p.apply_buy("510300", 1000, 10.0, fees=5.0, freeze=True)
        p.settle()
        p.mark({"510300": 11.0})
        p.apply_sell("510300", 500, 11.0, fees=6.0)
        p.check_invariant()


class TestCostBasis:
    """成本基础是**含费**的，否则已实现盈亏会系统性偏高。"""

    def test_single_buy_includes_fees(self):
        p = Portfolio(initial_cash=100_000)
        p.apply_buy("510300", 100, 10.0, fees=5.0)
        # (0 + 100×10 + 5) / 100 = 10.05
        assert p.position("510300").cost_basis == pytest.approx(10.05)

    def test_second_buy_averages_the_basis(self):
        p = Portfolio(initial_cash=100_000)
        p.apply_buy("510300", 100, 10.0, fees=5.0)
        p.apply_buy("510300", 100, 12.0, fees=5.0)
        # (100×10.05 + 100×12 + 5) / 200 = 11.05
        pos = p.position("510300")
        assert pos.shares == 200
        assert pos.cost_basis == pytest.approx(11.05)

    def test_selling_does_not_change_remaining_basis(self):
        p = Portfolio(initial_cash=100_000)
        p.apply_buy("510300", 200, 10.0, fees=0.0)
        p.apply_sell("510300", 100, 15.0, fees=0.0)
        assert p.position("510300").cost_basis == pytest.approx(10.0)
        assert p.position("510300").shares == 100

    def test_realized_pnl_is_hand_computable(self):
        p = Portfolio(initial_cash=100_000)
        p.apply_buy("510300", 100, 10.0, fees=5.0)         # 成本基础 10.05
        realized = p.apply_sell("510300", 100, 13.0, fees=6.0)
        # 100 × (13.00 − 10.05) − 6 = 289
        assert realized == pytest.approx(289.0)
        assert p.realized_pnl == pytest.approx(289.0)

    def test_losing_trade_gives_negative_realized_pnl(self):
        p = Portfolio(initial_cash=100_000)
        p.apply_buy("510300", 100, 10.0, fees=0.0)
        assert p.apply_sell("510300", 100, 9.0, fees=0.0) == pytest.approx(-100.0)

    def test_cash_tracks_the_round_trip_exactly(self):
        p = Portfolio(initial_cash=100_000)
        p.apply_buy("510300", 100, 10.0, fees=5.0)
        p.apply_sell("510300", 100, 13.0, fees=6.0)
        # 100,000 − 1,005 + 1,294 = 100,289
        assert p.cash == pytest.approx(100_289.0)
        assert p.total_fees == pytest.approx(11.0)


class TestPositionLifecycle:
    def test_clearing_removes_the_position_and_resets_basis(self):
        p = Portfolio(initial_cash=100_000)
        p.apply_buy("510300", 100, 10.0, fees=5.0)
        p.apply_sell("510300", 100, 11.0, fees=5.0)
        assert "510300" not in p.positions
        assert p.position("510300").cost_basis == 0.0
        p.check_invariant()

    def test_reopening_after_a_clean_exit_starts_from_zero(self):
        """清仓后重开的成本基础不能被历史成本污染。"""
        p = Portfolio(initial_cash=100_000)
        p.apply_buy("510300", 100, 10.0, fees=0.0)
        p.apply_sell("510300", 100, 20.0, fees=0.0)
        p.apply_buy("510300", 100, 5.0, fees=0.0)
        assert p.position("510300").cost_basis == pytest.approx(5.0)

    def test_querying_a_missing_position_returns_an_empty_one(self):
        p = Portfolio(initial_cash=100_000)
        pos = p.position("不存在")
        assert pos.shares == 0 and pos.is_empty
        assert "不存在" not in p.positions, "查询不应产生副作用"


class TestTPlus1:
    def test_shares_bought_today_are_frozen(self):
        p = Portfolio(initial_cash=100_000)
        p.apply_buy("510300", 1000, 10.0, freeze=True)
        assert p.position("510300").shares == 1000
        assert p.position("510300").available_shares == 0

    def test_settlement_unfreezes_at_end_of_day(self):
        p = Portfolio(initial_cash=100_000)
        p.apply_buy("510300", 1000, 10.0, freeze=True)
        p.settle()
        assert p.position("510300").available_shares == 1000

    def test_partial_freeze_only_locks_the_new_shares(self):
        """加仓时，昨天买的那部分必须仍然可卖——旧代码会把整仓一起锁住。"""
        p = Portfolio(initial_cash=100_000)
        p.apply_buy("510300", 1000, 10.0, freeze=True)
        p.settle()
        p.apply_buy("510300", 500, 11.0, freeze=True)
        assert p.position("510300").shares == 1500
        assert p.position("510300").available_shares == 1000

    def test_t0_instrument_passes_freeze_false(self):
        p = Portfolio(initial_cash=100_000)
        p.apply_buy("513100", 1000, 1.0, freeze=False)
        assert p.position("513100").available_shares == 1000

    def test_freeze_never_exceeds_holdings(self):
        pos = Position(code="510300", shares=100)
        pos.freeze(500)
        assert pos.frozen_shares == 100
        assert pos.available_shares == 0


class TestCashReservation:
    """挂单要占住现金，否则同一笔钱会被多个买单重复使用。"""

    def test_reserving_reduces_available_cash_only(self):
        p = Portfolio(initial_cash=100_000)
        p.reserve(30_000)
        assert p.available_cash == pytest.approx(70_000)
        assert p.cash == pytest.approx(100_000), "预留的钱还在账上，净值不该变"
        assert p.equity == pytest.approx(100_000)

    def test_release_restores_availability(self):
        p = Portfolio(initial_cash=100_000)
        p.reserve(30_000)
        p.release(30_000)
        assert p.available_cash == pytest.approx(100_000)

    def test_release_never_goes_negative(self):
        p = Portfolio(initial_cash=100_000)
        p.reserve(10_000)
        p.release(999_999)
        assert p.reserved_cash == 0.0

    def test_reservation_does_not_block_an_actual_fill(self):
        """预留是软约束：钱还在，成交不该因此失败。"""
        p = Portfolio(initial_cash=100_000)
        p.reserve(50_000)
        p.apply_buy("510300", 1000, 10.0, fees=5.0)
        assert p.cash == pytest.approx(89_995.0)


class TestCashSafety:
    def test_overspending_raises_instead_of_going_negative(self):
        p = Portfolio(initial_cash=10_000)
        with pytest.raises(ValueError, match="但账户只有"):
            p.apply_buy("510300", 2000, 10.0)

    def test_spending_exactly_all_cash_is_allowed(self):
        p = Portfolio(initial_cash=10_000)
        p.apply_buy("510300", 1000, 10.0, fees=0.0)
        assert p.cash == pytest.approx(0.0)

    def test_initial_cash_must_be_positive(self):
        with pytest.raises(ValueError, match="初始资金必须为正"):
            Portfolio(initial_cash=0)


class TestView:
    def test_view_exposes_weights_that_sum_to_invested_fraction(self):
        p = Portfolio(initial_cash=100_000)
        p.apply_buy("510300", 3000, 10.0)      # 30,000，无费用
        p.apply_buy("513100", 2000, 10.0)      # 20,000
        p.mark({"510300": 10.0, "513100": 10.0})
        view = p.view()
        assert view.equity == pytest.approx(100_000)
        assert view.weight("510300") == pytest.approx(0.30)
        assert view.weight("513100") == pytest.approx(0.20)
        assert sum(view.weights.values()) == pytest.approx(0.50)

    def test_empty_positions_are_hidden_from_the_view(self):
        p = Portfolio(initial_cash=100_000)
        p.positions["510300"] = Position(code="510300", shares=0, last_price=10.0)
        assert p.view().held_codes == ()

    def test_view_is_a_snapshot_not_a_window_into_the_account(self):
        """`PortfolioView` 是 frozen 的，策略改不动账户。"""
        p = Portfolio(initial_cash=100_000)
        p.apply_buy("510300", 100, 10.0)
        view = p.view()
        with pytest.raises(Exception):
            view.cash = 1e9

    def test_view_reports_available_shares(self):
        p = Portfolio(initial_cash=100_000)
        p.apply_buy("510300", 1000, 10.0, freeze=True)
        view = p.view()
        assert view.shares("510300") == 1000
        assert view.available_shares("510300") == 0
        assert view.is_held("510300") is True
        assert view.weight("不存在") == 0.0


class TestMarkToMarket:
    def test_mark_ignores_missing_and_nonpositive_prices(self):
        """停牌当天没有价格，持仓应保持上一个有效价，而不是被清零。"""
        p = Portfolio(initial_cash=100_000)
        p.apply_buy("510300", 1000, 10.0)
        p.mark({"510300": 0.0})
        assert p.position("510300").last_price == pytest.approx(10.0)
        p.mark({})
        assert p.position("510300").last_price == pytest.approx(10.0)

    def test_mark_updates_all_held_codes(self):
        p = Portfolio(initial_cash=100_000)
        p.apply_buy("510300", 1000, 10.0)
        p.apply_buy("513100", 1000, 1.0)
        p.mark({"510300": 11.0, "513100": 1.5})
        assert p.market_value == pytest.approx(11_000 + 1_500)


class TestPositionMetrics:
    def test_unrealized_pnl_and_return(self):
        pos = Position(code="510300", shares=100, cost_basis=10.0, last_price=12.0)
        assert pos.market_value == pytest.approx(1200.0)
        assert pos.cost_value == pytest.approx(1000.0)
        assert pos.unrealized_pnl == pytest.approx(200.0)
        assert pos.return_pct == pytest.approx(20.0)

    def test_reduce_is_capped_at_holdings(self):
        """卖出请求超过持仓时按持仓封顶，绝不产生负股数。"""
        pos = Position(code="510300", shares=100, cost_basis=10.0)
        pos.reduce(500, 12.0)
        assert pos.shares == 0

    def test_empty_position_has_no_return_rather_than_a_division_error(self):
        pos = Position(code="510300")
        assert pos.return_pct == 0.0
        assert pos.is_empty is True
