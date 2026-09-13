"""前视偏差探测。

旧代码的 `MomentumStrategy.backtest()` 在 T 日收盘算信号，却假设按 **T 日
开盘价**成交。当日开盘发生在收盘之前——这个价格在决策时刻还不存在。
这类错误靠人眼审代码抓不住，因为它看起来完全正常：`df['close'].loc[:date]`
和 `df['open'].loc[date]` 都"没写错"。

所以这里用两道互补的防线，且**都要证明自己有效**：

1. **结构防线**（`DataPortal` / `HistoryView`）：策略拿不到当日之后的数据，
   越界读取直接抛 `LookaheadError`。拦的是无意的错误。
2. **投毒探测**（本文件的核心）：把 cut 之后的 bar 全乘以 100，
   断言 cut **之前**的净值逐点不变。拦的是有意或架构性的绕过——
   `test_the_detector_has_teeth` 用一个故意前视的策略证明这个探测器
   不是永远通过的摆设。

最后诚实地记一笔：Python 里没有真沙箱，`ctx.history._portal.raw()` 仍然
摸得到全量数据。防线是"正常写法拿不到"，不是"物理上不可能"。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.backtest import BacktestEngine, Order
from quant.data.calendar import TradingCalendar
from quant.data.portal import DataPortal, HistoryView
from quant.exceptions import LookaheadError
from quant.portfolio import CostModel
from quant.strategy import MarketSlice, Strategy

FREE = CostModel(
    commission_rate=0.0, commission_min=0.0,
    stamp_duty_rate=0.0, stamp_duty_rate_before_cut=0.0,
    transfer_fee_rate=0.0, slippage_bps=0.0,
)

CODES = ["AAA", "BBB", "CCC"]


# --------------------------------------------------------------------- 策略

class WeightedMomentum(Strategy):
    """每日按动量分数分配权重。

    刻意做成对历史**连续依赖**：权重是归一化后的动量分数，历史里任何一个
    数字变了，权重就跟着变。相比之下"选出动量第一名"是个阶跃函数——
    只要排名没变，数据变了它也毫无反应，投毒测试会因为不够敏感而形同虚设。

    另外它**每天都会下新单**，而买入持有只在第一天决策一次：后者即便引擎
    真的前视，cut 之后的极端值也改不动它 cut 之前那唯一一次决策。
    """

    name = "weighted-momentum"

    def __init__(self, codes, lookback: int = 10) -> None:
        super().__init__(codes, lookback=lookback)
        self.lookback = lookback

    def on_bar(self, ctx: MarketSlice) -> list[Order]:
        scores: dict[str, float] = {}
        for code in ctx.codes:
            series = ctx.close(code)
            if len(series) >= self.lookback + 1:
                past = float(series.iloc[-self.lookback - 1])
                now = float(series.iloc[-1])
                if past > 0:
                    scores[code] = now / past - 1.0
        gross = sum(max(0.0, s) for s in scores.values())
        if gross <= 0:
            return [Order.clear(code) for code in ctx.held]
        targets = {c: max(0.0, s) / gross for c, s in scores.items() if s > 0}
        return ([Order.target_weight(c, w) for c, w in targets.items()]
                + [Order.clear(c) for c in ctx.held if c not in targets])


class FuturePeeking(Strategy):
    """故意前视：绕开 portal，直接攥着全量数据源。

    这正是旧代码的形态——策略自己持有 `data` dict，引擎给不给切片都拦不住。
    它读的是**整段序列最后一天的收盘价**，一个决策时刻根本不可能存在的数字。
    用来证明投毒探测抓得住前视偏差，而不是一个恒真的摆设。
    """

    name = "future-peeking"

    def __init__(self, codes, source) -> None:
        super().__init__(codes)
        self._frames = {code: source.get_bars(code) for code in codes}

    def on_bar(self, ctx: MarketSlice) -> list[Order]:
        orders = []
        for code in ctx.codes:
            price = ctx.price(code)
            frame = self._frames[code]
            if price is None or len(frame) == 0 or price <= 0:
                continue
            # 「今天到收盘能涨多少」——用的是未来的收盘价。投毒之后这个比值
            # 在 cut 之前就恒为巨大，于是它会天天满仓，而干净数据下只偶尔建仓。
            ratio = float(frame["close"].iloc[-1]) / price
            weight = min(1.0, max(0.0, ratio - 1.0))
            if weight > 0:
                orders.append(Order.target_weight(code, weight / len(ctx.codes)))
        return orders


def _run(source, strategy, **kw):
    return BacktestEngine(source, strategy, cost=FREE, **kw).run()


# --------------------------------------------------------------------- 结构防线

@pytest.fixture
def portal(clean_source) -> DataPortal:
    calendar = clean_source.calendar
    sessions = calendar.sessions()
    return DataPortal(clean_source, CODES, calendar, sessions[0], sessions[-1])


class TestGuardedPortal:

    def test_reading_the_future_raises(self, portal):
        sessions = portal.sessions
        portal.advance(sessions[5])
        with pytest.raises(LookaheadError, match="前视偏差"):
            portal.slice_upto("AAA", sessions[10])

    def test_reading_today_is_allowed(self, portal):
        sessions = portal.sessions
        portal.advance(sessions[5])
        frame = portal.slice_upto("AAA", sessions[5])
        assert len(frame) > 0
        assert frame.index[-1] == sessions[5]

    def test_the_cursor_cannot_rewind(self, portal):
        sessions = portal.sessions
        portal.advance(sessions[10])
        with pytest.raises(LookaheadError, match="不能回退"):
            portal.advance(sessions[5])

    def test_advancing_to_the_same_day_twice_is_allowed(self, portal):
        sessions = portal.sessions
        portal.advance(sessions[5])
        assert portal.advance(sessions[5]).current == sessions[5]

    def test_the_view_never_contains_rows_after_current(self, portal):
        """视图里**最后一行**就是当前日——多一行都是前视。"""
        sessions = portal.sessions
        view = portal.advance(sessions[20])
        series = view.close("AAA")
        assert series.index.max() == sessions[20]
        assert series.index.max() not in view.close("AAA").iloc[:-1].index

    def test_a_view_from_an_earlier_day_cannot_be_reused_later(self, portal):
        """视图绑定在创建它的那个时刻，不会随游标一起"长大"。"""
        sessions = portal.sessions
        early = portal.advance(sessions[5])
        portal.advance(sessions[30])
        assert early.close("AAA").index.max() == sessions[5]

    def test_raw_is_the_documented_escape_hatch(self, portal):
        """`raw()` 刻意不走游标检查——撮合必须知道 T+1 的开盘价。

        它的名字就是为了在代码审查里一眼认出"这里碰了全量数据"。
        """
        sessions = portal.sessions
        portal.advance(sessions[5])
        raw = portal.raw("AAA")
        assert raw.index.max() > sessions[5]


# --------------------------------------------------------------------- 投毒探测

class TestPoisoningDetector:

    @pytest.fixture
    def cut(self, clean_source):
        return clean_source.calendar.sessions()[240]

    def test_the_poison_actually_takes_effect(self, clean_source, cut):
        """先证明投毒本身有效——否则下面那条断言是在验证一个空操作。"""
        poisoned = clean_source.poison_after(cut)
        before = clean_source.get_bars("AAA")
        after = poisoned.get_bars("AAA")
        assert after.index.equals(before.index)
        mask = before.index > cut
        assert mask.any(), "cut 之后必须有数据可毒"
        assert np.allclose(after.loc[mask, "close"], before.loc[mask, "close"] * 100.0)
        assert np.allclose(after.loc[~mask, "close"], before.loc[~mask, "close"])

    def test_future_bars_do_not_affect_past_equity(self, clean_source, cut):
        """★ 核心断言：把 cut 之后的 bar 全乘以 100，cut 之前的净值逐点不变。

        任何形式的前视——策略直接读全量、引擎提前撮合、指标偷看未来——
        都会让这条断言失败。它把"靠人眼审代码"变成了 CI 拦得住的东西。
        """
        strategy = WeightedMomentum(CODES)
        clean = _run(clean_source, WeightedMomentum(CODES))
        poisoned = _run(clean_source.poison_after(cut), WeightedMomentum(CODES))

        assert len(clean.equity) == len(poisoned.equity)
        pd.testing.assert_series_equal(
            clean.equity.loc[:cut], poisoned.equity.loc[:cut],
            check_exact=True, check_freq=False,
        )
        del strategy

    def test_the_poison_does_change_the_future(self, clean_source, cut):
        """另一半：cut **之后**必须变。不变的话上面那条是恒真的。"""
        clean = _run(clean_source, WeightedMomentum(CODES))
        poisoned = _run(clean_source.poison_after(cut), WeightedMomentum(CODES))
        assert not np.allclose(clean.equity.loc[cut:], poisoned.equity.loc[cut:])

    def test_the_detector_has_teeth(self, clean_source, cut):
        """★★ 证明探测器**抓得住**前视偏差。

        用同一个 cut 对同一个故意前视的策略做投毒，cut 之前的净值**必须**
        发生变化。这一条如果通过不了，就意味着上面那条断言永远会绿——
        那它就不是防线，只是装饰。
        """
        clean = _run(clean_source, FuturePeeking(CODES, clean_source))
        poisoned = _run(clean_source.poison_after(cut),
                        FuturePeeking(CODES, clean_source.poison_after(cut)))
        # 投毒后它读到的"最后一天收盘价"被放大了 100 倍，于是 cut 之前也满仓。
        gap = float((clean.equity.loc[:cut] - poisoned.equity.loc[:cut]).abs().max())
        assert gap > 1000.0, (
            "故意前视的策略在投毒下 cut 之前居然没变化，说明探测方法失效了"
        )

    def test_a_momentum_signal_is_sensitive_to_the_input(self, clean_source, cut):
        """顺手钉住测试策略本身的敏感性，防止它被"优化"成阶跃函数。

        如果哪天有人把 `WeightedMomentum` 改成"只选第一名"，上面两条断言
        会一起变松——这条会先失败，把问题指向真正的原因。
        """
        clean = _run(clean_source, WeightedMomentum(CODES, lookback=5))
        other = _run(clean_source, WeightedMomentum(CODES, lookback=60))
        assert not np.allclose(clean.equity.loc[:cut], other.equity.loc[:cut]), (
            "换个回看窗口净值都不变，说明这个策略对输入不敏感"
        )


# --------------------------------------------------------------------- 无后门

class TestNoEscapeHatch:

    def test_market_slice_has_exactly_these_fields(self):
        """字段表是**刻意锁死**的。

        给 `MarketSlice` 加一个能摸到全量数据的字段（portal / source / data），
        前视防护会整体失效，而且失效得悄无声息。钉死字段名意味着加字段必须
        显式改这条断言——改的时候就被迫想一遍"这个字段会不会泄未来"。

        `calendar` 是按这条规矩加进来的：周期调仓要判断"该周期的首个交易日"，
        没有日历就做不了。加它之前确认过——日历只暴露哪天开市，不含价格，
        构不成前视的通道；真正的行情由 `history` 的游标拦着。
        """
        assert set(MarketSlice.__dataclass_fields__) == {
            "date", "prev_date", "history", "portfolio", "codes", "calendar",
        }

    def test_the_slice_offers_no_way_back_to_the_source(self, clean_source):
        seen: list[bool] = []

        class Probe(Strategy):
            name = "probe"

            def on_bar(self, ctx):
                seen.append(any(hasattr(ctx, name) for name in
                                ("portal", "source", "data", "raw", "frames")))
                return []

        _run(clean_source, Probe(CODES))
        assert seen and not any(seen)

    def test_a_determined_strategy_can_still_reach_the_portal(self, clean_source):
        """诚实地记一笔：**这不是沙箱**。

        `ctx.history._portal.raw()` 依然拿得到全量数据。Python 里没有真沙箱，
        硬要绕过总是绕得过。防线拦的是**无意**的前视——正常写法
        （`ctx.close()` / `ctx.history`）拿不到未来数据；真要有意绕过，
        投毒探测会把它抓出来。两句话缺一不可，所以这条测试留着。
        """
        reached: list[int] = []

        class Sneaky(Strategy):
            name = "sneaky"

            def on_bar(self, ctx):
                raw = ctx.history._portal.raw("AAA")
                reached.append(len(raw))
                return []

        _run(clean_source, Sneaky(CODES))
        sessions = clean_source.calendar.sessions()
        assert reached[0] == len(clean_source.get_bars("AAA")), (
            "私有属性依然能拿到全量数据——这是已知的，不是回归"
        )
        assert reached[0] > 1, "第一天就能看到整段序列，前视确实是可能的"

    def test_history_view_is_only_reachable_through_the_slice(self):
        """`HistoryView` 只能由 portal 创建，策略无法自己伪造一个"未来视图"。"""
        assert set(HistoryView.__slots__) == {"_portal", "_current", "_cache"}

    def test_the_portal_rejects_a_reversed_window(self, clean_source):
        sessions = clean_source.calendar.sessions()
        with pytest.raises(Exception):
            DataPortal(clean_source, CODES, clean_source.calendar,
                       sessions[-1], sessions[0])
