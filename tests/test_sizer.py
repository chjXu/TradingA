"""仓位换算测试。

旧代码把这段算术手写在策略里，结果是 `diversification.py` 的
`code_money[i]` 串了位、`percent_code` 遮蔽自身。这类坐标算术不该由
策略作者承担，所以它被单独抽出来并且用手算数字钉死。

测试里的费率一律设为零，好让"股数该是多少"能被一眼验证；
成本对流量的影响由 `test_costs.py` 和 `test_broker.py` 负责。
"""

from __future__ import annotations

import pytest

from quant.backtest.order import Order, Side
from quant.backtest.sizer import resolve_orders, shares_for_weight
from quant.portfolio import CostModel, Portfolio

#: 零费用、但保留 100 股整手约束——用来隔离"取整"这一个变量。
NO_FEE = CostModel(
    commission_rate=0.0,
    commission_min=0.0,
    stamp_duty_rate=0.0,
    stamp_duty_rate_before_cut=0.0,
    transfer_fee_rate=0.0,
    slippage_bps=0.0,
)

PRICES = {"510300": 10.0, "159915": 20.0, "600519": 5000.0}


def plan(portfolio, orders, prices=None, cost=NO_FEE):
    return resolve_orders(orders, portfolio=portfolio, prices=prices or PRICES, cost=cost)


class TestTargetWeightToShares:
    def test_full_weight_uses_all_the_equity(self):
        p = Portfolio(initial_cash=100_000)
        [order] = plan(p, [Order.target_weight("510300", 1.0)])
        assert order.side is Side.BUY
        assert order.shares == 10_000          # 100,000 / 10.0

    def test_half_weight(self):
        p = Portfolio(initial_cash=100_000)
        [order] = plan(p, [Order.target_weight("510300", 0.5)])
        assert order.shares == 5_000

    def test_buys_round_down_to_whole_lots(self):
        p = Portfolio(initial_cash=100_000)
        # 50,000 / 33 = 1515.15 → 1500
        [order] = plan(p, [Order.target_weight("510300", 0.5)], {"510300": 33.0})
        assert order.shares == 1_500

    def test_exact_lot_boundary_is_kept(self):
        p = Portfolio(initial_cash=100_000)
        # 100,000 / 10 = 10,000，正好整手，不应被再削一手
        [order] = plan(p, [Order.target_weight("510300", 1.0)])
        assert order.shares == 10_000

    def test_one_share_short_rounds_down_a_lot(self):
        p = Portfolio(initial_cash=100_000)
        # 999.9 股 → 900
        [order] = plan(p, [Order.target_weight("510300", 0.09999)])
        assert order.shares == 900


class TestTopUps:
    """加仓时交易的是**差额**，不是目标仓位本身。

    回归守卫：把"目标持仓 5,000 股"当成"买入 5,000 股"，会让已有 1,000 股的
    账户一路加到 6,000 股。资金约束拦不住它——钱是够的，只是买多了。
    """

    def test_adding_to_a_position_buys_only_the_difference(self):
        p = Portfolio(initial_cash=100_000)
        p.apply_buy("510300", 1_000, 10.0)     # 市值 10,000，现金 90,000
        [order] = plan(p, [Order.target_weight("510300", 0.5)])
        assert order.side is Side.BUY
        assert order.shares == 4_000           # 目标 5,000 − 已有 1,000

    def test_resulting_position_matches_the_target(self):
        p = Portfolio(initial_cash=100_000)
        p.apply_buy("510300", 1_000, 10.0)
        [order] = plan(p, [Order.target_weight("510300", 0.5)])
        assert p.position("510300").shares + order.shares == 5_000

    def test_target_scales_with_the_current_equity(self):
        """净值涨了，同样的权重对应更多股数——但差额仍要算对。"""
        p = Portfolio(initial_cash=100_000)
        p.apply_buy("510300", 1_000, 10.0)
        p.mark({"510300": 20.0})               # 市值 20,000，净值 110,000
        [order] = plan(p, [Order.target_weight("510300", 0.5)], {"510300": 20.0})
        # 目标 110,000 × 0.5 = 55,000 / 20 = 2,750 → 2,700 股；已有 1,000 → 买 1,700
        assert order.shares == 1_700


class TestReductions:
    def test_reducing_a_position_sells_the_difference(self):
        p = Portfolio(initial_cash=100_000)
        p.apply_buy("510300", 5_000, 10.0)     # 市值 50,000，现金 50,000
        [order] = plan(p, [Order.target_weight("510300", 0.2)])
        assert order.side is Side.SELL
        assert order.shares == 3_000           # 5,000 → 2,000

    def test_clearing_an_odd_lot_sells_everything(self):
        """持有 150 股时清仓必须一次卖光，不能只卖 100 股留个尾巴。"""
        p = Portfolio(initial_cash=100_000)
        p.apply_buy("510300", 150, 10.0)
        [order] = plan(p, [Order.clear("510300")])
        assert order.side is Side.SELL
        assert order.shares == 150

    def test_partial_reduction_of_an_odd_lot_keeps_the_lot_rule(self):
        """非清仓的部分减仓仍须整手，剩 50 股是真实摩擦，不是 bug。"""
        p = Portfolio(initial_cash=100_000)
        p.apply_buy("510300", 150, 10.0)
        [order] = plan(p, [Order.target_weight("510300", 0.001)])
        assert order.side is Side.SELL
        assert order.shares == 100

    def test_sell_is_capped_at_available_shares(self):
        """T+1 冻结的股份不能被计划卖掉。"""
        p = Portfolio(initial_cash=100_000)
        p.apply_buy("510300", 1_000, 10.0, freeze=True)
        [order] = plan(p, [Order.clear("510300")])
        assert order.shares == 0


class TestNoOps:
    def test_already_at_target_produces_no_order(self):
        p = Portfolio(initial_cash=100_000)
        p.apply_buy("510300", 5_000, 10.0)
        assert plan(p, [Order.target_weight("510300", 0.5)]) == []

    def test_clearing_an_empty_position_produces_no_order(self):
        p = Portfolio(initial_cash=100_000)
        assert plan(p, [Order.clear("510300")]) == []

    def test_too_small_to_buy_one_lot_still_reaches_the_broker(self):
        """算下来不足一手不是"没事发生"，而是"想买但买不起"——必须留痕。"""
        p = Portfolio(initial_cash=100_000)
        # 5000 元一股，目标权重 1% → 1000 元 → 0.2 股 → 0
        [order] = plan(p, [Order.target_weight("600519", 0.01)])
        assert order.side is Side.BUY
        assert order.shares == 0


class TestCashConstraint:
    def test_oversubscribed_weights_are_scaled_down(self):
        """目标权重之和超过 1 时按比例缩，而不是让最后一笔把账户打穿。"""
        p = Portfolio(initial_cash=100_000)
        orders = [Order.target_weight("510300", 1.0), Order.target_weight("159915", 1.0)]
        resolved = plan(p, orders)
        assert sum(o.shares for o in resolved) * 10.0 <= 100_000
        by_code = {o.code: o.shares for o in resolved}
        # 各要 10,000 元，预算 100,000 → 各缩一半
        assert by_code["510300"] == 5_000
        assert by_code["159915"] == 2_500      # 20 元一股，50,000/20

    def test_sells_fund_the_buys(self):
        """满仓换股：全靠卖出回款买入，不该被判成资金不足。"""
        p = Portfolio(initial_cash=100_000)
        p.apply_buy("510300", 10_000, 10.0)    # 满仓，现金 0
        orders = [Order.clear("510300"), Order.target_weight("159915", 1.0)]
        resolved = plan(p, orders)
        by_code = {o.code: o for o in resolved}
        assert by_code["510300"].side is Side.SELL
        assert by_code["510300"].shares == 10_000
        assert by_code["159915"].side is Side.BUY
        assert by_code["159915"].shares == 5_000   # 100,000 / 20

    def test_reserved_cash_is_not_spendable(self):
        p = Portfolio(initial_cash=100_000)
        p.reserve(60_000)
        resolved = plan(p, [Order.target_weight("510300", 1.0)])
        assert sum(o.shares for o in resolved) * 10.0 <= 40_000

    def test_cash_constraint_can_be_disabled_for_analysis(self):
        """关掉资金约束后，两个 100% 权重各自按净值下单，合计 200% 仓位。"""
        p = Portfolio(initial_cash=100_000)
        orders = [Order.target_weight("510300", 1.0), Order.target_weight("159915", 1.0)]
        resolved = resolve_orders(orders, portfolio=p, prices=PRICES,
                                  cost=NO_FEE, enforce_cash=False)
        assert sum(o.shares * PRICES[o.code] for o in resolved) == pytest.approx(200_000)


class TestOrdering:
    def test_sells_come_before_buys(self):
        """卖出必须先于买入，否则换股会被误判成资金不足。"""
        p = Portfolio(initial_cash=100_000)
        p.apply_buy("510300", 5_000, 10.0)
        orders = [Order.target_weight("159915", 0.3), Order.clear("510300")]
        resolved = plan(p, orders)
        sides = [o.side for o in resolved]
        assert sides == [Side.SELL, Side.BUY]

    def test_sells_are_ordered_by_code_for_reproducibility(self):
        p = Portfolio(initial_cash=100_000)
        p.apply_buy("159915", 1_000, 20.0)
        p.apply_buy("510300", 1_000, 10.0)
        resolved = plan(p, [Order.clear("510300"), Order.clear("159915")])
        assert [o.code for o in resolved] == ["159915", "510300"]

    def test_buys_are_ordered_largest_first(self):
        """资金不够时牺牲小单而不是大单，让配置尽量贴近目标。"""
        p = Portfolio(initial_cash=100_000)
        orders = [Order.target_weight("510300", 0.2), Order.target_weight("159915", 0.2)]
        resolved = plan(p, orders)
        # 510300: 20,000；159915: 20,000 —— 金额相同则按代码，保证可复现
        assert [o.code for o in resolved] == ["159915", "510300"]


class TestExplicitShareOrders:
    def test_explicit_buy_passes_through(self):
        p = Portfolio(initial_cash=100_000)
        [order] = plan(p, [Order.buy("510300", 1_234)])
        assert order.shares == 1_234

    def test_explicit_sell_is_capped_at_holdings(self):
        p = Portfolio(initial_cash=100_000)
        p.apply_buy("510300", 500, 10.0)
        [order] = plan(p, [Order.sell("510300", 9_999)])
        assert order.shares == 500

    def test_explicit_sell_of_a_missing_position_is_dropped_to_zero(self):
        p = Portfolio(initial_cash=100_000)
        [order] = plan(p, [Order.sell("510300", 100)])
        assert order.shares == 0


class TestSharesForWeightDirectly:
    def test_buy_rounds_down(self):
        assert shares_for_weight(1.0, 100_000, 33.0, NO_FEE, Side.BUY) == 3_000

    def test_sell_honours_the_cap(self):
        assert shares_for_weight(0.5, 100_000, 10.0, NO_FEE, Side.SELL, cap_shares=100) == 100

    def test_zero_price_yields_zero_shares(self):
        assert shares_for_weight(1.0, 100_000, 0.0, NO_FEE, Side.BUY) == 0

    def test_negative_weight_is_clamped(self):
        assert shares_for_weight(-0.5, 100_000, 10.0, NO_FEE, Side.BUY) == 0


class TestWithRealCosts:
    """换上真实费率后，买入会为佣金和过户费留出余量。"""

    def test_buying_is_bounded_by_available_cash(self):
        p = Portfolio(initial_cash=100_000)
        real = CostModel()
        resolved = resolve_orders([Order.target_weight("510300", 1.0)],
                                  portfolio=p, prices=PRICES, cost=real)
        value = sum(o.shares * PRICES[o.code] for o in resolved)
        assert value <= 100_000

    def test_joint_weights_leave_room_for_fees(self):
        p = Portfolio(initial_cash=100_000)
        real = CostModel()
        orders = [Order.target_weight("510300", 0.5), Order.target_weight("159915", 0.5)]
        resolved = resolve_orders(orders, portfolio=p, prices=PRICES, cost=real)
        gross = sum(o.shares * PRICES[o.code] for o in resolved)
        # 留出的余量应当覆盖佣金（最低 5 元 × 2 笔）加过户费
        assert gross <= 100_000 - 10.0
