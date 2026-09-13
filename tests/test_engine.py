"""引擎测试。

这里的数据是**手工构造**的，每一个数字都刻意选成整数，好让"净值该是多少"
能被直接算出来。合成数据的随机游走能测出"跑得通"，但测不出"算得对"。

核心验收断言来自方案：**零成本满仓买入持有的净值涨幅 == 标的涨幅**。
任何一处记账出错——费用口径、股数取整、净值推进、成交时点——都会让这个
等式立刻不成立。旧代码没有这样一个"显然正确"的对照物，所以它那两个策略
跑没跑通、算没算对，一直没有人能说清楚。
"""

from __future__ import annotations

import pandas as pd
import pytest

from quant.backtest import BacktestEngine, Order
from quant.data.sources import MemorySource
from quant.portfolio import CostModel
from quant.strategy import BuyAndHold, Strategy

ETF = "510300"

# 第一天收盘 10.0 → 第二天开盘 10.0 → 之后涨到 12.0。
# open 与 close 刻意取不同值，用来区分三种成交模式。
ROWS = {
    ETF: [
        {"date": "2024-01-02", "open": 10.0, "high": 10.1, "low": 9.9, "close": 10.0, "volume": 100_000},
        {"date": "2024-01-03", "open": 10.0, "high": 12.2, "low": 10.0, "close": 12.0, "volume": 100_000},
        {"date": "2024-01-04", "open": 12.0, "high": 12.2, "low": 11.8, "close": 12.0, "volume": 100_000},
        {"date": "2024-01-05", "open": 12.0, "high": 12.2, "low": 11.8, "close": 12.0, "volume": 100_000},
    ],
}

# open 与 close 明显不同，用来区分 next_open / same_close / legacy。
SPREAD_ROWS = {
    ETF: [
        {"date": "2024-01-02", "open": 9.0, "high": 10.2, "low": 8.9, "close": 10.0, "volume": 100_000},
        {"date": "2024-01-03", "open": 11.0, "high": 12.2, "low": 10.9, "close": 12.0, "volume": 100_000},
        {"date": "2024-01-04", "open": 12.0, "high": 12.2, "low": 11.8, "close": 12.0, "volume": 100_000},
    ],
}

#: 零费率 + 整手 100。用来把"成本"这个变量从手算里摘掉。
FREE = CostModel(
    commission_rate=0.0, commission_min=0.0,
    stamp_duty_rate=0.0, stamp_duty_rate_before_cut=0.0,
    transfer_fee_rate=0.0, slippage_bps=0.0,
)


@pytest.fixture
def source() -> MemorySource:
    return MemorySource.from_rows(ROWS)


@pytest.fixture
def spread_source() -> MemorySource:
    return MemorySource.from_rows(SPREAD_ROWS)


class TestHandComputedBuyAndHold:
    """零成本满仓买入持有：净值涨幅必须**恰好**等于标的涨幅。"""

    def test_final_equity_is_exactly_the_price_move(self, source):
        result = BacktestEngine(
            source, BuyAndHold([ETF]), initial_cash=1_000_000.0, cost=FREE,
        ).run()

        # 1,000,000 / 10.0 = 100,000 股，零成本下正好买满
        assert result.n_fills == 1
        assert result.fills.iloc[0]["shares"] == 100_000
        assert result.fills.iloc[0]["price"] == pytest.approx(10.0)

        # 标的 10.0 → 12.0 = +20%，净值必须逐位相同
        assert result.final_equity == pytest.approx(1_200_000.0)
        assert result.total_return == pytest.approx(0.20)
        assert result.total_fees == 0.0

    def test_cash_is_fully_deployed(self, source):
        result = BacktestEngine(
            source, BuyAndHold([ETF]), initial_cash=1_000_000.0, cost=FREE,
        ).run()
        assert result.cash.iloc[-1] == pytest.approx(0.0)

    def test_equity_is_flat_before_the_fill(self, source):
        """T 日收盘下单、T+1 开盘成交，所以第一天净值应当原封不动。"""
        result = BacktestEngine(
            source, BuyAndHold([ETF]), initial_cash=1_000_000.0, cost=FREE,
        ).run()
        assert result.equity.iloc[0] == pytest.approx(1_000_000.0)
        assert result.fills.iloc[0]["date"] == pd.Timestamp("2024-01-03")

    def test_equity_tracks_the_price_after_the_fill(self, source):
        result = BacktestEngine(
            source, BuyAndHold([ETF]), initial_cash=1_000_000.0, cost=FREE,
        ).run()
        assert result.equity.iloc[1] == pytest.approx(1_200_000.0)
        assert result.equity.iloc[2] == pytest.approx(1_200_000.0)


class TestHandComputedWithCosts:
    """带上真实费率后，净值差额必须能被费用逐项解释。

    手算：1000 股 × 10.002（含 2bp 滑点）= 10,002.0
          佣金 max(10,002 × 0.025%, 5) = 5.00
          过户费 10,002 × 0.001% = 0.10002
    """

    def test_round_trip_arithmetic(self):
        rows = {ETF: [
            {"date": "2024-01-02", "open": 10.0, "high": 10.1, "low": 9.9, "close": 10.0, "volume": 100_000},
            {"date": "2024-01-03", "open": 10.0, "high": 10.1, "low": 9.9, "close": 10.0, "volume": 100_000},
        ]}
        result = BacktestEngine(
            MemorySource.from_rows(rows), BuyAndHold([ETF]), initial_cash=10_000.0,
        ).run()
        fill = result.fills.iloc[0]
        assert fill["shares"] == 900                    # (10,000 / 10.002) 向下取整到手
        assert fill["price"] == pytest.approx(10.002)
        assert fill["ref_price"] == pytest.approx(10.0)
        assert fill["commission"] == pytest.approx(5.0)
        assert fill["transfer_fee"] == pytest.approx(900 * 10.002 * 1e-5)
        assert fill["stamp_duty"] == 0.0                # ETF 免税

    def test_costs_make_the_result_strictly_worse_than_free(self, source):
        free = BacktestEngine(source, BuyAndHold([ETF]), cost=FREE).run()
        real = BacktestEngine(source, BuyAndHold([ETF]), cost=CostModel()).run()
        assert real.final_equity < free.final_equity
        assert real.total_fees > 0

    def test_flat_prices_lose_exactly_the_costs(self):
        """价格原地不动时，亏损必须**恰好**等于显性费用 + 滑点。

        这是成本口径最干净的检验：没有任何价格波动来掩盖记账错误。
        零成本下买了 100,000 股，真实成本下只买得起 99,900 股——
        少买的那 100 股在平盘下不产生盈亏，所以差额纯粹是成本。
        """
        rows = {ETF: [
            {"date": "2024-01-02", "open": 10.0, "high": 10.1, "low": 9.9, "close": 10.0, "volume": 100_000},
            {"date": "2024-01-03", "open": 10.0, "high": 10.1, "low": 9.9, "close": 10.0, "volume": 100_000},
            {"date": "2024-01-04", "open": 10.0, "high": 10.1, "low": 9.9, "close": 10.0, "volume": 100_000},
        ]}
        result = BacktestEngine(
            MemorySource.from_rows(rows), BuyAndHold([ETF]), initial_cash=1_000_000.0,
        ).run()
        loss = 1_000_000.0 - result.final_equity
        assert loss == pytest.approx(result.total_costs, rel=1e-9)
        assert result.total_slippage > 0, "滑点必须被计入，否则总成本会被低估"

    def test_slippage_is_recorded_separately_from_fees(self, source):
        result = BacktestEngine(source, BuyAndHold([ETF]), cost=CostModel()).run()
        assert result.total_slippage == pytest.approx(99_900 * 10.0 * 2e-4)
        assert result.total_costs == pytest.approx(
            result.total_fees + result.total_slippage)


class TestFillModes:
    """三种成交模式的价格来源必须彼此不同——这正是前视偏差的所在。"""

    def test_next_open_fills_at_the_following_open(self, spread_source):
        result = BacktestEngine(spread_source, BuyAndHold([ETF]),
                                fill="next_open", cost=FREE).run()
        fill = result.fills.iloc[0]
        assert fill["date"] == pd.Timestamp("2024-01-03")
        assert fill["ref_price"] == pytest.approx(11.0)     # 次日开盘

    def test_same_close_fills_at_the_signal_close(self, spread_source):
        result = BacktestEngine(spread_source, BuyAndHold([ETF]),
                                fill="same_close", cost=FREE).run()
        fill = result.fills.iloc[0]
        assert fill["date"] == pd.Timestamp("2024-01-02")
        assert fill["ref_price"] == pytest.approx(10.0)     # 当日收盘

    def test_legacy_fills_at_the_same_days_open(self, spread_source):
        """复刻旧代码语义：用当日收盘算信号，却按当日**开盘**成交。

        9.0 这个价格在决策时刻已经过去了——决策依据的收盘价还没出现。
        """
        result = BacktestEngine(spread_source, BuyAndHold([ETF]),
                                fill="legacy", cost=FREE).run()
        fill = result.fills.iloc[0]
        assert fill["date"] == pd.Timestamp("2024-01-02")
        assert fill["ref_price"] == pytest.approx(9.0)      # 当日开盘

    def test_legacy_and_next_open_disagree(self, spread_source):
        """两者必须给出不同的结果，否则这个开关就是摆设。"""
        legacy = BacktestEngine(spread_source, BuyAndHold([ETF]),
                                fill="legacy", cost=FREE).run()
        honest = BacktestEngine(spread_source, BuyAndHold([ETF]),
                                fill="next_open", cost=FREE).run()
        assert legacy.final_equity != honest.final_equity
        # 这次旧的拿到了更低的价格，收益因此更高——偏差的方向就是这样来的。
        assert legacy.total_return > honest.total_return

    def test_unknown_mode_is_rejected(self, source):
        with pytest.raises(Exception):
            BacktestEngine(source, BuyAndHold([ETF]), fill="立刻成交")


class TestRejectedOrdersAreVisible:
    def test_a_limit_locked_leg_is_retried_and_recorded(self):
        """一字跌停买不进：拒单要留痕，且下一日必须重试。"""
        rows = {ETF: [
            {"date": "2024-01-02", "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0, "volume": 1000},
            {"date": "2024-01-03", "open": 9.0, "high": 9.0, "low": 9.0, "close": 9.0, "volume": 0},
            {"date": "2024-01-04", "open": 10.0, "high": 10.1, "low": 9.9, "close": 10.0, "volume": 100_000},
        ]}
        result = BacktestEngine(
            MemorySource.from_rows(rows), BuyAndHold([ETF]),
            initial_cash=1_000_000.0, cost=FREE,
        ).run()
        assert result.n_rejections >= 1
        assert result.n_fills == 1
        assert result.fills.iloc[0]["date"] == pd.Timestamp("2024-01-04")

    def test_diagnostics_carry_the_rejection_breakdown(self, source):
        result = BacktestEngine(source, BuyAndHold([ETF]), cost=FREE).run()
        d = result.diagnostics
        assert d["identity_ok"] is True
        assert d["fill_mode"] == "next_open"
        assert d["n_fills"] == result.n_fills
        assert d["dangling_orders"] == 0

    def test_rejections_land_in_a_dataframe(self, source):
        result = BacktestEngine(source, BuyAndHold([ETF]), cost=FREE).run()
        assert list(result.rejections.columns) == ["date", "code", "side", "shares", "reason"]


class TestDanglingOrders:
    def test_orders_on_the_last_day_never_fill(self):
        """最后一天下的单没有次日可以成交，必须被撤销而不是凭空消失。"""
        rows = {ETF: [
            {"date": "2024-01-02", "open": 10.0, "high": 10.1, "low": 9.9, "close": 10.0, "volume": 100_000},
        ]}
        result = BacktestEngine(
            MemorySource.from_rows(rows), BuyAndHold([ETF]), cost=FREE,
        ).run()
        assert result.n_fills == 0
        assert result.diagnostics["dangling_orders"] == 1
        assert result.final_equity == pytest.approx(1_000_000.0)


class TestMultiAsset:
    def test_equal_weight_splits_the_capital(self):
        rows = {
            "AAA": [
                {"date": "2024-01-02", "open": 10.0, "high": 10.1, "low": 9.9, "close": 10.0, "volume": 1000},
                {"date": "2024-01-03", "open": 10.0, "high": 10.1, "low": 9.9, "close": 10.0, "volume": 1000},
            ],
            "BBB": [
                {"date": "2024-01-02", "open": 20.0, "high": 20.2, "low": 19.8, "close": 20.0, "volume": 1000},
                {"date": "2024-01-03", "open": 20.0, "high": 20.2, "low": 19.8, "close": 20.0, "volume": 1000},
            ],
        }
        result = BacktestEngine(
            MemorySource.from_rows(rows), BuyAndHold(["AAA", "BBB"]),
            initial_cash=1_000_000.0, cost=FREE,
        ).run()
        assert result.n_fills == 2
        weights = result.weights.iloc[-1]
        assert weights["AAA"] == pytest.approx(0.5)
        assert weights["BBB"] == pytest.approx(0.5)

    def test_explicit_weights_are_normalized(self):
        rows = {
            "AAA": [
                {"date": "2024-01-02", "open": 10.0, "high": 10.1, "low": 9.9, "close": 10.0, "volume": 1000},
                {"date": "2024-01-03", "open": 10.0, "high": 10.1, "low": 9.9, "close": 10.0, "volume": 1000},
            ],
            "BBB": [
                {"date": "2024-01-02", "open": 10.0, "high": 10.1, "low": 9.9, "close": 10.0, "volume": 1000},
                {"date": "2024-01-03", "open": 10.0, "high": 10.1, "low": 9.9, "close": 10.0, "volume": 1000},
            ],
        }
        # 写 3:1 和写 0.75:0.25 应当等价
        result = BacktestEngine(
            MemorySource.from_rows(rows), BuyAndHold(["AAA", "BBB"], {"AAA": 3, "BBB": 1}),
            initial_cash=1_000_000.0, cost=FREE,
        ).run()
        weights = result.weights.iloc[-1]
        assert weights["AAA"] == pytest.approx(0.75)
        assert weights["BBB"] == pytest.approx(0.25)


class TestUniverseEdgeCases:
    def test_a_late_listing_asset_is_waited_for(self):
        """标的尚未上市时不下单，也不该靠"取不到价格就跳过"把错误吞掉。"""
        rows = {
            "AAA": [
                {"date": "2024-01-02", "open": 10.0, "high": 10.1, "low": 9.9, "close": 10.0, "volume": 1000},
                {"date": "2024-01-03", "open": 10.0, "high": 10.1, "low": 9.9, "close": 10.0, "volume": 1000},
                {"date": "2024-01-04", "open": 10.0, "high": 10.1, "low": 9.9, "close": 10.0, "volume": 1000},
            ],
            "BBB": [
                {"date": "2024-01-04", "open": 10.0, "high": 10.1, "low": 9.9, "close": 10.0, "volume": 1000},
            ],
        }
        result = BacktestEngine(
            MemorySource.from_rows(rows), BuyAndHold(["AAA", "BBB"]), cost=FREE,
        ).run()
        assert result.n_fills == 0, "BBB 上市前不该建仓"
        assert result.final_equity == pytest.approx(1_000_000.0)

    def test_warmup_gives_the_strategy_history_on_day_one(self):
        """没有预热窗口，策略在区间开头只能干看着。

        这里刻意不用合成数据源：它给每只标的都错开了上市日，预热区间里的
        bar 可能**根本不存在**，测出来的会是"标的还没上市"而不是预热失效。
        用一段自己生成的连续行情，预热前后才有可比的差别。
        """
        sessions = pd.bdate_range("2024-01-01", periods=60)
        rows = {ETF: [
            {"date": day, "open": 10.0, "high": 10.1, "low": 9.9,
             "close": 10.0, "volume": 100_000}
            for day in sessions
        ]}
        source = MemorySource.from_rows(rows)
        start, end = sessions[40], sessions[-1]

        seen: list[int] = []

        class NeedsHistory(Strategy):
            name = "needs-history"

            def on_bar(self, ctx):
                seen.append(ctx.history_length(ETF))
                return []

        BacktestEngine(source, NeedsHistory([ETF]), warmup=0).run(start, end)
        without = seen[0]
        assert without == 1, "无预热时首日只有当天这一根 bar"

        seen.clear()
        BacktestEngine(source, NeedsHistory([ETF]), warmup=30).run(start, end)
        assert seen[0] >= without + 25, "预热应当把可取的历史向前扩"


class TestBenchmark:
    def test_benchmark_is_aligned_and_normalized(self, source):
        rows = dict(ROWS)
        rows["000300"] = [
            {"date": "2024-01-02", "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1000},
            {"date": "2024-01-03", "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1000},
            {"date": "2024-01-04", "open": 110.0, "high": 111.0, "low": 109.0, "close": 110.0, "volume": 1000},
            {"date": "2024-01-05", "open": 110.0, "high": 111.0, "low": 109.0, "close": 110.0, "volume": 1000},
        ]
        result = BacktestEngine(
            MemorySource.from_rows(rows), BuyAndHold([ETF]),
            benchmark="000300", cost=FREE,
        ).run()
        assert result.benchmark is not None
        assert result.benchmark.iloc[0] == pytest.approx(1.0)
        assert result.benchmark.iloc[-1] == pytest.approx(1.10)
        assert result.benchmark.index.equals(result.equity_natural.index)

    def test_benchmark_is_not_traded(self, source):
        rows = dict(ROWS)
        rows["000300"] = [
            {"date": "2024-01-02", "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1000},
            {"date": "2024-01-03", "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1000},
        ]
        result = BacktestEngine(
            MemorySource.from_rows(rows), BuyAndHold([ETF]), benchmark="000300", cost=FREE,
        ).run()
        assert "000300" not in result.weights.columns

    def test_a_benchmark_that_is_also_traded_is_rejected(self, source):
        with pytest.raises(Exception):
            BacktestEngine(source, BuyAndHold([ETF]), benchmark=ETF)


class TestResultSurface:
    def test_nav_starts_at_one(self, source):
        result = BacktestEngine(source, BuyAndHold([ETF]), cost=FREE).run()
        assert result.nav.iloc[0] == pytest.approx(1.0)

    def test_to_dict_has_the_headline_numbers(self, source):
        result = BacktestEngine(source, BuyAndHold([ETF]), cost=FREE).run()
        d = result.to_dict()
        assert d["final_equity"] == pytest.approx(1_200_000.0)
        assert d["n_fills"] == 1

    def test_empty_activity_still_produces_a_series(self, source):
        class DoNothing(Strategy):
            name = "empty"

            def on_bar(self, ctx):
                return []

        result = BacktestEngine(source, DoNothing([ETF]), cost=FREE).run()
        assert len(result.equity) == 4
        assert result.total_return == 0.0
        assert result.n_fills == 0
