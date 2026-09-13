"""自然日对齐（carry-forward）测试。

CLAUDE.md 明确要求保留旧代码的一个行为：**非交易日沿用前一日的净值**。
它存在的理由是纯工程性的——策略曲线要和基准曲线落在同一个日期网格上，
否则两张图对不齐，而"对不齐"这件事在看图时极难发现。

新引擎把这件事换了个位置做：主循环只跑交易日（不空转），输出时再 `ffill`
补满自然日。**数学上必须与旧代码逐自然日推进完全等价**，这个等价性就是
本文件要证明的东西——否则"省掉空转"就变成了"偷偷改了语义"。

同时这里也钉住一个容易写错的口径：`equity`（交易日）与 `equity_natural`
（自然日）是**两条序列**，绩效计算只能用前者。把 ffill 出来的点喂进夏普比率
会人为压低波动率，年化数字随之虚高——旧代码只有一条自然日序列，
而且正是拿它算的指标。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.backtest import BacktestEngine
from quant.backtest.recorder import _carry_forward
from quant.data.sources import MemorySource
from quant.portfolio import CostModel
from quant.strategy import BuyAndHold
from quant.utils import natural_days

ETF = "510300"

#: 2024-01-02(二) ~ 2024-01-12(五)，中间夹一个完整的周末。
#: 刻意让区间跨周末，否则"自然日网格"和"交易日网格"分不出来。
TRADING_DAYS = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05",
                "2024-01-08", "2024-01-09", "2024-01-10", "2024-01-11",
                "2024-01-12"]

FREE = CostModel(
    commission_rate=0.0, commission_min=0.0,
    stamp_duty_rate=0.0, stamp_duty_rate_before_cut=0.0,
    transfer_fee_rate=0.0, slippage_bps=0.0,
)


@pytest.fixture
def result():
    """一段跨周末的满仓买入持有回测结果。"""
    rows = {ETF: [
        {"date": day, "open": 10.0, "high": 10.2, "low": 9.8,
         "close": 10.0 + 0.1 * i, "volume": 100_000}
        for i, day in enumerate(TRADING_DAYS)
    ]}
    return BacktestEngine(
        MemorySource.from_rows(rows), BuyAndHold([ETF]), cost=FREE,
    ).run()


def _naive_walk(equity: pd.Series, start, end, initial: float) -> pd.Series:
    """旧代码的推进方式：逐**自然日**走，当天没有行情就沿用前值。

    这是被复刻的对象。它故意写得笨——一个 for 循环、一个 dict，
    没有任何 pandas 技巧，这样"它算得对不对"可以靠肉眼判断。
    """
    known = {ts: float(v) for ts, v in equity.items()}
    out: dict[pd.Timestamp, float] = {}
    last = float(initial)
    for day in natural_days(start, end):
        last = known.get(day, last)
        out[day] = last
    return pd.Series(out)


class TestNaturalDayGrid:

    def test_grid_is_every_natural_day(self, result):
        """自然日序列的索引必须**一天不缺**，包括周末。"""
        expected = natural_days(result.start, result.end)
        assert result.equity_natural.index.equals(expected)
        assert len(expected) == 11, "1/2 ~ 1/12 共 11 个自然日"

    def test_trading_days_carry_the_trading_series(self, result):
        """网格上的交易日，取到的必须就是交易日序列本身。"""
        on_sessions = result.equity_natural.reindex(result.equity.index)
        pd.testing.assert_series_equal(on_sessions, result.equity, check_names=False)

    def test_the_two_series_can_differ_in_length(self, result):
        assert len(result.equity) == 9
        assert len(result.equity_natural) == 11
        assert len(result.equity_natural) > len(result.equity)

    def test_no_holes_anywhere(self, result):
        assert not result.equity_natural.isna().any()
        assert not result.equity.isna().any()


class TestCarryForwardSemantics:

    def test_equals_a_naive_natural_day_walk(self, result):
        """★ 核心断言：ffill 与"逐自然日推进"**逐点相等**。

        这一条成立，"主循环只跑交易日"才是纯粹的优化而不是语义变更。
        """
        expected = _naive_walk(result.equity, result.start, result.end,
                               result.initial_cash)
        # check_freq=False：`freq` 只是 DatetimeIndex 的元数据，两条序列
        # 一条来自 dict、一条来自 reindex，取值完全相同但 freq 标记不同。
        # 这里要钉的是**数值**逐点相等，不是索引对象的内部标记。
        pd.testing.assert_series_equal(result.equity_natural, expected,
                                       check_exact=True, check_names=False,
                                       check_freq=False)

    def test_weekends_are_flat(self, result):
        """周六周日的净值必须与前一日一模一样——不平就说明拿到了未来数据。"""
        for day in pd.to_datetime(["2024-01-06", "2024-01-07"]):
            assert day in result.equity_natural.index
            assert result.equity_natural.loc[day] == result.equity_natural.loc[day - pd.Timedelta(days=1)]

    def test_non_trading_days_never_move(self, result):
        """任何非交易日上的变化量都必须是 0。"""
        diff = result.equity_natural.diff()
        idle = result.equity_natural.index.difference(result.equity.index)
        assert len(idle) == 2
        assert (diff.reindex(idle) == 0.0).all()

    def test_first_and_last_points_span_the_whole_window(self, result):
        assert result.equity_natural.index[0] == result.start
        assert result.equity_natural.index[-1] == result.end

    def test_padding_fabricates_observations(self, result):
        """补出来的点是**编造的观测**，交易日序列里根本不存在这两天。"""
        daily = result.equity.pct_change().dropna()
        padded = result.equity_natural.pct_change().dropna()
        assert len(padded) == len(daily) + 2
        assert (padded == 0.0).sum() == 2
        assert pd.Timestamp("2024-01-06") not in daily.index
        assert pd.Timestamp("2024-01-06") in padded.index


class TestWhyTheTwoSeriesMustBeKeptApart:
    """两条序列必须分开，是**有量级**的理由，不是洁癖。

    上面那个九天的构造里，正收益几乎是常数，往里面塞两个 0 反而**抬高**了
    标准差——所以"补了就会低估波动率"这句话不能当定理用。真实的收益序列
    有波动，稀释才明确成立，量级也不小。用合成数据把它量出来。
    """

    def test_padding_dilutes_volatility_measurably(self, clean_source):
        result = BacktestEngine(
            clean_source, BuyAndHold(["AAA", "BBB"]), cost=FREE,
        ).run()
        daily = result.equity.pct_change().dropna()
        padded = result.equity_natural.pct_change().dropna()

        assert len(padded) > len(daily) * 1.4, "自然日网格比交易日网格多得多"
        ann_daily = float(daily.std()) * np.sqrt(252)
        ann_padded = float(padded.std()) * np.sqrt(252)
        assert ann_padded < ann_daily
        # 量级要够大才值得为它把接口拆成两条序列。
        assert ann_daily - ann_padded > 0.01, (
            f"稀释幅度 {(ann_daily - ann_padded):.2%} 太小，"
            "这个设计约束就不成立了，应当重新评估"
        )


class TestLeadingGap:

    def test_a_leading_gap_is_backfilled(self):
        """网格起点早于第一个快照时，用**第一个已知净值**向前补。

        实际回测里不会走到这条分支（`start` 就是首个交易日），
        但它是 `_carry_forward` 的兜底路径，写错了会让区间开头的曲线
        整段变成 NaN——而 NaN 在图上表现为"这条线从中间才开始"，
        很容易被当成绘图问题而不是数据问题。
        """
        equity = pd.Series([100.0, 101.0],
                           index=pd.to_datetime(["2024-01-05", "2024-01-08"]))
        out = _carry_forward(equity, "2024-01-02", "2024-01-08")
        assert not out.isna().any()
        assert out.loc["2024-01-02"] == 100.0
        assert out.loc["2024-01-08"] == 101.0

    def test_empty_equity_yields_an_empty_grid(self):
        out = _carry_forward(pd.Series(dtype=float), "2024-01-02", "2024-01-04")
        assert len(out) == 3
        assert out.isna().all()


class TestBenchmarkAlignment:
    """基准与策略必须落在同一个网格上，否则两条线在图上是错位的。"""

    @pytest.fixture
    def aligned(self):
        rows = {ETF: [
            {"date": day, "open": 10.0, "high": 10.2, "low": 9.8,
             "close": 10.0 + 0.1 * i, "volume": 100_000}
            for i, day in enumerate(TRADING_DAYS)
        ]}
        rows["000300"] = [
            {"date": day, "open": 100.0, "high": 102.0, "low": 98.0,
             "close": 100.0 + i, "volume": 1_000_000}
            for i, day in enumerate(TRADING_DAYS)
        ]
        return BacktestEngine(
            MemorySource.from_rows(rows), BuyAndHold([ETF]),
            benchmark="000300", cost=FREE,
        ).run()

    def test_benchmark_shares_the_natural_grid(self, aligned):
        assert aligned.benchmark is not None
        assert aligned.benchmark.index.equals(aligned.equity_natural.index)

    def test_benchmark_starts_at_one(self, aligned):
        assert aligned.benchmark.iloc[0] == pytest.approx(1.0)

    def test_benchmark_is_flat_over_the_weekend(self, aligned):
        assert aligned.benchmark.loc["2024-01-06"] == aligned.benchmark.loc["2024-01-05"]


class TestSuspensionGaps:
    """停牌在数据里表现为"整段 bar 缺失"，不能变成净值上的一个洞。"""

    def test_suspension_does_not_punch_a_hole(self, synthetic_source):
        result = BacktestEngine(
            synthetic_source, BuyAndHold(["沪深300ETF"]), cost=FREE,
        ).run()
        assert not result.equity.isna().any()
        assert not result.equity_natural.isna().any()
        # 网格必须仍然是完整连续的自然日，停牌不能把它截断。
        assert result.equity_natural.index.equals(
            natural_days(result.start, result.end))

    def test_a_suspended_stock_does_not_freeze_its_own_curve(self, synthetic_source):
        """停牌期间持仓估值沿用上一个有效价，净值曲线是平的，不是跳空的。"""
        result = BacktestEngine(
            synthetic_source, BuyAndHold(["沪深300ETF"]), cost=FREE,
        ).run()
        frame = synthetic_source.get_bars("沪深300ETF")
        idle = result.equity.index.difference(frame.index)
        # 合成数据里 513 只标的的交易日并集才构成日历；单只标的停牌的日子
        # 上，它的市值不变，但账户可能因别的标的而变动。这里只有一个标的，
        # 所以那些日子净值必然完全不动。
        if len(idle):
            moves = result.equity.diff().reindex(idle).abs()
            assert (moves < 1e-9).all()
