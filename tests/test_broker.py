"""撮合与交易约束测试。

这是整个框架里最能改变回测结果的一层。旧代码五个约束一个都没有，
于是每一笔"本不该成交"的交易都变成了收益。这里逐个钉死。

标的都用真实代码，因为 `Instrument` 的判定直接决定用哪条规则：
510300 是境内股票型 ETF（T+1、10% 涨跌幅），513100 是跨境 ETF（T+0、无涨跌幅）。
"""

from __future__ import annotations

import pandas as pd
import pytest

from quant.backtest.broker import Broker, TradingRules
from quant.backtest.order import Order, Side
from quant.portfolio import CostModel, Portfolio

DAY1 = pd.Timestamp("2024-01-02")
DAY2 = pd.Timestamp("2024-01-03")

#: 境内股票型 ETF：T+1，10% 涨跌幅。
T1_ETF = "510300"
#: 跨境 ETF：T+0，无涨跌幅限制。
T0_ETF = "513100"
#: 主板股票：T+1，10% 涨跌幅，缴印花税。
STOCK = "600000"


def bar(open_=10.0, high=None, low=None, close=None, volume=10_000.0) -> dict:
    """构造一根有正常波动的 K 线（high != low，否则会被当成一字板）。"""
    return {
        "open": open_,
        "high": open_ * 1.01 if high is None else high,
        "low": open_ * 0.99 if low is None else low,
        "close": open_ if close is None else close,
        "volume": volume,
    }


def locked(price: float, volume=10_000.0) -> dict:
    """一字板：全天一个价位。"""
    return {"open": price, "high": price, "low": price, "close": price, "volume": volume}


@pytest.fixture
def portfolio() -> Portfolio:
    return Portfolio(initial_cash=100_000)


@pytest.fixture
def broker(portfolio) -> Broker:
    return Broker(portfolio, cost=CostModel())


def run(broker, orders, date=DAY1, bars=None, prices=None, prev_closes=None):
    """走完一个完整的"挂单 → 撮合"周期。"""
    broker.submit(orders, date, prices or {})
    return broker.execute_pending(date, bars or {}, prev_closes=prev_closes)


class TestLifecycle:
    def test_nothing_happens_without_orders(self, broker):
        report = broker.execute_pending(DAY1, {})
        assert len(report.fills) == 0
        assert len(report.rejections) == 0

    def test_a_simple_buy_fills(self, broker, portfolio):
        report = run(broker, [Order.buy(T1_ETF, 1_000)],
                     bars={T1_ETF: bar(10.0)})
        assert len(report.fills) == 1
        assert portfolio.position(T1_ETF).shares == 1_000

    def test_pending_is_drained_after_execution(self, broker):
        run(broker, [Order.buy(T1_ETF, 1_000)], bars={T1_ETF: bar(10.0)})
        assert broker.pending_orders == ()
        assert len(broker.execute_pending(DAY2, {T1_ETF: bar(10.0)}).fills) == 0

    def test_pending_can_be_cancelled(self, broker, portfolio):
        broker.submit([Order.buy(T1_ETF, 1_000)], DAY1, {T1_ETF: 10.0})
        assert portfolio.reserved_cash > 0
        broker.cancel_all()
        assert broker.pending_orders == ()
        assert portfolio.reserved_cash == 0.0

    def test_reservation_does_not_block_the_fill(self, broker, portfolio):
        """回归守卫：预留金如果不在撮合前释放，每一笔买单都会被拒。"""
        report = run(broker, [Order.target_weight(T1_ETF, 0.9)],
                     bars={T1_ETF: bar(10.0)}, prices={T1_ETF: 10.0})
        assert len(report.fills) == 1
        assert portfolio.position(T1_ETF).shares > 5_000


class TestTPlus1:
    def test_shares_bought_today_cannot_be_sold_today(self, broker, portfolio):
        run(broker, [Order.buy(T1_ETF, 1_000)], bars={T1_ETF: bar(10.0)})
        report = run(broker, [Order.sell(T1_ETF, 1_000)], date=DAY1,
                     bars={T1_ETF: bar(10.0)})
        assert len(report.fills) == 0
        assert "T+1 冻结" in report.rejection_for(T1_ETF)
        assert portfolio.position(T1_ETF).shares == 1_000

    def test_settlement_makes_them_sellable(self, broker, portfolio):
        run(broker, [Order.buy(T1_ETF, 1_000)], bars={T1_ETF: bar(10.0)})
        portfolio.settle()                      # 引擎在日终调用
        report = run(broker, [Order.sell(T1_ETF, 1_000)], date=DAY2,
                     bars={T1_ETF: bar(10.0)})
        assert len(report.fills) == 1
        assert portfolio.position(T1_ETF).shares == 0

    def test_cross_border_etf_is_t0_and_sells_same_day(self, broker, portfolio):
        run(broker, [Order.buy(T0_ETF, 1_000)], bars={T0_ETF: bar(1.0)})
        assert portfolio.position(T0_ETF).available_shares == 1_000
        report = run(broker, [Order.sell(T0_ETF, 1_000)], bars={T0_ETF: bar(1.0)})
        assert len(report.fills) == 1

    def test_partial_freeze_leaves_yesterday_available(self, broker, portfolio):
        run(broker, [Order.buy(T1_ETF, 1_000)], bars={T1_ETF: bar(10.0)})
        portfolio.settle()
        run(broker, [Order.buy(T1_ETF, 500)], bars={T1_ETF: bar(10.0)})
        report = run(broker, [Order.sell(T1_ETF, 1_000)], date=DAY2,
                     bars={T1_ETF: bar(10.0)})
        assert len(report.fills) == 1
        assert report.fills[0].shares == 1_000

    def test_rules_can_disable_t_plus_1_for_sensitivity_analysis(self, portfolio):
        broker = Broker(portfolio, rules=TradingRules(t_plus_1=False))
        run(broker, [Order.buy(T1_ETF, 1_000)], bars={T1_ETF: bar(10.0)})
        assert portfolio.position(T1_ETF).available_shares == 1_000


class TestLimitBoards:
    def test_one_word_limit_up_blocks_a_buy(self, broker):
        """涨停一字板买不进——挂单排不上队。"""
        report = run(broker, [Order.buy(T1_ETF, 1_000)],
                     bars={T1_ETF: locked(11.0)}, prev_closes={T1_ETF: 10.0})
        assert "一字涨停" in report.rejection_for(T1_ETF)

    def test_one_word_limit_down_blocks_a_sell(self, broker, portfolio):
        """跌停一字板卖不出——这是最容易被回测高估的一天。"""
        run(broker, [Order.buy(T1_ETF, 1_000)], bars={T1_ETF: bar(10.0)})
        portfolio.settle()
        report = run(broker, [Order.sell(T1_ETF, 1_000)], date=DAY2,
                     bars={T1_ETF: locked(9.0)}, prev_closes={T1_ETF: 10.0})
        assert "一字跌停" in report.rejection_for(T1_ETF)
        assert portfolio.position(T1_ETF).shares == 1_000

    def test_flat_but_not_at_the_limit_still_trades(self, broker):
        """全天一个价位但没贴涨跌停，只是没人报价，不该被当成一字板。"""
        report = run(broker, [Order.buy(T1_ETF, 1_000)],
                     bars={T1_ETF: locked(10.2)}, prev_closes={T1_ETF: 10.0})
        assert len(report.fills) == 1

    def test_missing_previous_close_is_rejected_conservatively(self, broker):
        """拿不到前收盘价时宁可漏掉一笔，也不要把卖不掉当成卖掉了。"""
        report = run(broker, [Order.buy(T1_ETF, 1_000)], bars={T1_ETF: locked(10.0)})
        assert "保守拒单" in report.rejection_for(T1_ETF)

    def test_cross_border_etf_has_no_limit(self, broker):
        report = run(broker, [Order.buy(T0_ETF, 1_000)],
                     bars={T0_ETF: locked(1.1)}, prev_closes={T0_ETF: 1.0})
        assert len(report.fills) == 1

    def test_rule_can_be_disabled(self, portfolio):
        broker = Broker(portfolio, rules=TradingRules(reject_on_limit=False))
        report = run(broker, [Order.buy(T1_ETF, 1_000)],
                     bars={T1_ETF: locked(11.0)}, prev_closes={T1_ETF: 10.0})
        assert len(report.fills) == 1

    def test_ten_percent_is_the_limit_for_a_main_board_stock(self, broker):
        report = run(broker, [Order.buy(STOCK, 1_000)],
                     bars={STOCK: locked(11.0)}, prev_closes={STOCK: 10.0})
        assert "一字涨停" in report.rejection_for(STOCK)


class TestHaltedAndMissingData:
    def test_a_missing_bar_is_rejected(self, broker):
        report = run(broker, [Order.buy(T1_ETF, 1_000)], bars={})
        assert "无行情" in report.rejection_for(T1_ETF)

    def test_zero_volume_is_rejected(self, broker):
        report = run(broker, [Order.buy(T1_ETF, 1_000)],
                     bars={T1_ETF: bar(10.0, volume=0)})
        assert "零成交量" in report.rejection_for(T1_ETF)

    def test_zero_volume_rule_can_be_disabled(self, portfolio):
        broker = Broker(portfolio, rules=TradingRules(reject_zero_volume=False))
        report = run(broker, [Order.buy(T1_ETF, 1_000)],
                     bars={T1_ETF: bar(10.0, volume=0)})
        assert len(report.fills) == 1

    def test_a_zero_open_is_rejected(self, broker):
        report = run(broker, [Order.buy(T1_ETF, 1_000)],
                     bars={T1_ETF: bar(0.0, high=0.0, low=0.0)})
        assert "无效的成交参考价" in report.rejection_for(T1_ETF)

    def test_a_nan_open_is_rejected(self, broker):
        bars = {T1_ETF: bar(10.0)}
        bars[T1_ETF]["open"] = float("nan")
        assert run(broker, [Order.buy(T1_ETF, 1_000)], bars=bars).rejections

    def test_selling_something_you_do_not_own_is_rejected(self, broker):
        report = run(broker, [Order.sell(T1_ETF, 1_000)], bars={T1_ETF: bar(10.0)})
        assert "无持仓" in report.rejection_for(T1_ETF)

    def test_a_zero_share_order_is_rejected_rather_than_ignored(self, broker):
        """不足一手是"想买但买不到"，必须留痕。"""
        report = run(broker, [Order.buy(T1_ETF, 0)], bars={T1_ETF: bar(10.0)})
        assert "不足一手" in report.rejection_for(T1_ETF)


class TestCostAccounting:
    def test_buy_is_hand_computable(self, broker, portfolio):
        """手算：1000 股 × 10.002（含 2bp 滑点）= 10,002
        佣金 max(2.50, 5) = 5.00，过户费 0.10002 → 现金流出 10,007.10"""
        report = run(broker, [Order.buy(T1_ETF, 1_000)], bars={T1_ETF: bar(10.0)})
        fill = report.fills[0]
        assert fill.ref_price == pytest.approx(10.0)
        assert fill.price == pytest.approx(10.002)
        assert fill.gross == pytest.approx(10_002.0)
        assert fill.cost.commission == pytest.approx(5.0)
        assert fill.cost.transfer_fee == pytest.approx(0.10002)
        assert fill.cost.explicit_total == pytest.approx(5.10002)
        assert portfolio.cash == pytest.approx(100_000 - 10_007.10002)

    def test_etf_sell_pays_no_stamp_duty(self, broker, portfolio):
        run(broker, [Order.buy(T1_ETF, 1_000)], bars={T1_ETF: bar(10.0)})
        portfolio.settle()
        report = run(broker, [Order.sell(T1_ETF, 1_000)], date=DAY2,
                     bars={T1_ETF: bar(10.0)})
        fill = report.fills[0]
        assert fill.cost.stamp_duty == 0.0
        assert fill.price == pytest.approx(9.998)

    def test_stock_sell_pays_stamp_duty(self, broker, portfolio):
        run(broker, [Order.buy(STOCK, 1_000)], bars={STOCK: bar(10.0)})
        portfolio.settle()
        report = run(broker, [Order.sell(STOCK, 1_000)], date=DAY2,
                     bars={STOCK: bar(10.0)})
        # 9,998 × 0.05% = 4.999
        assert report.fills[0].cost.stamp_duty == pytest.approx(4.999)

    def test_stamp_duty_uses_the_trade_date_not_today(self, portfolio):
        """回测跑到 2022 年就必须按 0.1% 计——旧代码连成本都没有，更谈不上分段。"""
        broker = Broker(portfolio)
        run(broker, [Order.buy(STOCK, 1_000)], bars={STOCK: bar(10.0)})
        portfolio.settle()
        report = run(broker, [Order.sell(STOCK, 1_000)],
                     date=pd.Timestamp("2022-06-01"), bars={STOCK: bar(10.0)})
        assert report.fills[0].cost.stamp_duty == pytest.approx(9.998)

    def test_a_round_trip_loses_exactly_the_costs(self, broker, portfolio):
        run(broker, [Order.buy(T1_ETF, 1_000)], bars={T1_ETF: bar(10.0)})
        portfolio.settle()
        run(broker, [Order.sell(T1_ETF, 1_000)], date=DAY2, bars={T1_ETF: bar(10.0)})
        # 价格回到原点，亏损应当只剩手续费加滑点
        # 买：5.00 + 0.10002；卖：5.00 + 0.09998 → 10.20
        assert portfolio.cash < 100_000
        assert portfolio.total_fees == pytest.approx(10.20)
        assert portfolio.position(T1_ETF).is_empty

    def test_slippage_always_hurts(self, broker, portfolio):
        buy = run(broker, [Order.buy(T1_ETF, 1_000)], bars={T1_ETF: bar(10.0)}).fills[0]
        assert buy.price > buy.ref_price
        portfolio.settle()
        sell = run(broker, [Order.sell(T1_ETF, 1_000)], date=DAY2,
                   bars={T1_ETF: bar(10.0)}).fills[0]
        assert sell.price < sell.ref_price


class TestCashConstraint:
    def test_an_oversized_buy_is_shrunk_to_fit(self, broker, portfolio):
        report = run(broker, [Order.buy(T1_ETF, 99_999)], bars={T1_ETF: bar(10.0)})
        fill = report.fills[0]
        assert fill.shares < 99_999
        assert fill.gross + fill.cost.explicit_total <= 100_000
        assert portfolio.cash >= 0

    def test_shrinking_respects_whole_lots(self, broker, portfolio):
        report = run(broker, [Order.buy(T1_ETF, 99_999)], bars={T1_ETF: bar(10.0)})
        assert report.fills[0].shares % 100 == 0

    def test_an_unaffordable_buy_is_rejected(self, portfolio):
        small = Portfolio(initial_cash=100.0)
        broker = Broker(small)
        # 一手 100 股 × 10 元 = 1,000 元，买不起
        report = run(broker, [Order.buy(T1_ETF, 100)], bars={T1_ETF: bar(10.0)})
        assert "资金不足" in report.rejection_for(T1_ETF)
        assert small.cash == pytest.approx(100.0)

    def test_partial_fill_can_be_forbidden(self, portfolio):
        broker = Broker(portfolio, rules=TradingRules(allow_partial_fill=False))
        report = run(broker, [Order.buy(T1_ETF, 99_999)], bars={T1_ETF: bar(10.0)})
        assert report.was_rejected(T1_ETF)

    def test_spending_never_goes_negative(self, broker, portfolio):
        run(broker, [Order.buy(T1_ETF, 5_000), Order.buy(T0_ETF, 5_000)],
            bars={T1_ETF: bar(10.0), T0_ETF: bar(1.0)})
        assert portfolio.cash >= 0
        portfolio.check_invariant()


class TestExecutionOrder:
    def test_sells_fund_buys_within_a_batch(self, broker, portfolio):
        """满仓换股：没有"先卖后买"就会因资金不足少买，仓位对不上。"""
        run(broker, [Order.buy(T1_ETF, 9_900)], bars={T1_ETF: bar(10.0)})
        portfolio.settle()
        assert portfolio.cash < 1_000

        report = run(broker, [Order.clear(T1_ETF), Order.target_weight(T0_ETF, 1.0)],
                     date=DAY2, bars={T1_ETF: bar(10.0), T0_ETF: bar(1.0)},
                     prices={T1_ETF: 10.0, T0_ETF: 1.0})
        assert len(report.fills) == 2
        assert portfolio.position(T0_ETF).shares > 90_000
        assert portfolio.position(T1_ETF).is_empty

    def test_a_rejected_buy_does_not_block_a_sell(self, broker, portfolio):
        run(broker, [Order.buy(T1_ETF, 1_000)], bars={T1_ETF: bar(10.0)})
        portfolio.settle()
        report = run(broker, [Order.clear(T1_ETF), Order.buy(T0_ETF, 1_000)],
                     date=DAY2, bars={T0_ETF: bar(1.0)})   # T1_ETF 无行情
        assert report.rejection_for(T1_ETF) is not None
        assert len(report.of(T0_ETF)) == 1


class TestReport:
    def test_report_totals(self, broker):
        report = run(broker, [Order.buy(T1_ETF, 1_000), Order.buy(T0_ETF, 1_000)],
                     bars={T1_ETF: bar(10.0), T0_ETF: bar(1.0)})
        assert report.bought_value == pytest.approx(10_002.0 + 1_000.2)
        assert report.sold_value == 0.0
        assert report.total_cost > 0
        assert report.filled_codes == (T1_ETF, T0_ETF)

    def test_rejections_accumulate_across_batches(self, broker):
        run(broker, [Order.buy(T1_ETF, 1_000)], bars={})
        run(broker, [Order.buy(T0_ETF, 1_000)], date=DAY2, bars={})
        assert len(broker.rejections) == 2
        assert broker.rejections[0].date == DAY1
        assert broker.rejections[1].date == DAY2

    def test_fills_accumulate_across_batches(self, broker):
        run(broker, [Order.buy(T1_ETF, 1_000)], bars={T1_ETF: bar(10.0)})
        run(broker, [Order.buy(T0_ETF, 1_000)], date=DAY2, bars={T0_ETF: bar(1.0)})
        assert len(broker.fills) == 2
        assert all(f.date == DAY1 or f.date == DAY2 for f in broker.fills)

    def test_fill_cash_flow_matches_the_portfolio(self, broker, portfolio):
        report = run(broker, [Order.buy(T1_ETF, 1_000)], bars={T1_ETF: bar(10.0)})
        delta = portfolio.cash - 100_000
        assert delta == pytest.approx(report.fills[0].cash_flow)


class TestLotEnforcement:
    def test_buy_shares_are_rounded_to_lots_at_the_broker_too(self, broker, portfolio):
        """sizer 之外的显式下单也必须整手——两道防线各自独立。"""
        report = run(broker, [Order.buy(T1_ETF, 1_237)], bars={T1_ETF: bar(10.0)})
        assert report.fills[0].shares == 1_200

    def test_odd_lot_can_be_fully_liquidated(self, broker, portfolio):
        run(broker, [Order.buy(T1_ETF, 200)], bars={T1_ETF: bar(10.0)})
        portfolio.settle()
        run(broker, [Order.sell(T1_ETF, 100)], date=DAY2, bars={T1_ETF: bar(10.0)})
        portfolio.settle()
        report = run(broker, [Order.sell(T1_ETF, 100)], date=DAY2,
                     bars={T1_ETF: bar(10.0)})
        assert report.fills[0].shares == 100
        assert portfolio.position(T1_ETF).is_empty


class TestTargetWeightThroughTheBroker:
    def test_target_weight_ends_up_at_the_target(self, broker, portfolio):
        run(broker, [Order.target_weight(T1_ETF, 0.5)],
            bars={T1_ETF: bar(10.0)}, prices={T1_ETF: 10.0})
        weight = portfolio.position(T1_ETF).market_value / portfolio.equity
        assert weight == pytest.approx(0.5, abs=0.01)

    def test_going_to_cash_empties_the_book(self, broker, portfolio):
        run(broker, [Order.target_weight(T1_ETF, 1.0)],
            bars={T1_ETF: bar(10.0)}, prices={T1_ETF: 10.0})
        portfolio.settle()
        run(broker, [Order.clear(T1_ETF)], date=DAY2,
            bars={T1_ETF: bar(10.0)}, prices={T1_ETF: 10.0})
        assert portfolio.position(T1_ETF).is_empty
        assert portfolio.cash == pytest.approx(portfolio.equity)

    def test_switching_between_two_etfs(self, broker, portfolio):
        run(broker, [Order.target_weight(T1_ETF, 1.0)],
            bars={T1_ETF: bar(10.0)}, prices={T1_ETF: 10.0})
        portfolio.settle()
        run(broker, [Order.clear(T1_ETF), Order.target_weight(T0_ETF, 1.0)],
            date=DAY2, bars={T1_ETF: bar(10.0), T0_ETF: bar(1.0)},
            prices={T1_ETF: 10.0, T0_ETF: 1.0})
        assert portfolio.position(T1_ETF).is_empty
        assert portfolio.position(T0_ETF).shares > 0
        portfolio.check_invariant()
