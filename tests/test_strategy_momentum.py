"""动量策略：与独立参照实现逐点对拍。

这是方案里 G1 级别的黄金标准——**本机、合成数据、强断言**。它回答的问题
只有一个："新策略选出来的标的，是不是动量第一名？"

为什么必须另写一份参照实现，而不是断言几个手算的期望值：动量策略的输出是一
条每天都可能变的标的序列，几百个交易日里手算不过来；只挑几天断言，又恰好会
漏掉"某些天才选错"的情况——旧实现的错误就是这种形状，它 57% 的日子是对的。

参照实现 `tests/reference/naive_momentum.py` 只有二十行、一个 for 循环，
它的正确性靠肉眼就能确认。两个独立实现逐点相等，才说明引擎这一路是通的。
"""

from __future__ import annotations

import pandas as pd
import pytest

from quant.backtest import BacktestEngine, Order
from quant.compat import LegacyMomentumStrategy
from quant.data.sources import MemorySource
from quant.exceptions import ConfigError
from quant.portfolio import CostModel
from quant.strategy import MomentumStrategy, Strategy
from tests.reference.naive_momentum import naive_holdings, naive_scores, naive_targets

FREE = CostModel(
    commission_rate=0.0, commission_min=0.0,
    stamp_duty_rate=0.0, stamp_duty_rate_before_cut=0.0,
    transfer_fee_rate=0.0, slippage_bps=0.0,
)

DAYS = 5


# --------------------------------------------------------------------- 数据

def _trend(start: float, step: float, n: int) -> list[float]:
    return [start + step * i for i in range(n)]


def _rows(closes: list[float], dates) -> list[dict]:
    return [{"date": date, "open": price, "high": price, "low": price,
             "close": price, "volume": 100_000}
            for date, price in zip(dates, closes)]


@pytest.fixture
def momentum_source():
    """三只标的，走势差异明显且方向会反转，保证换股真的发生。

    刻意不用随机游走：这里要验证的是**选择逻辑**，随机数据下"选对了"
    和"碰巧选对了"分不开。写死的价格序列让每一天谁该被选中都可以手推。
    """
    dates = pd.bdate_range("2024-01-01", periods=40)
    n = len(dates)
    # AAA 先涨后跌，BBB 一路缓涨，CCC 先跌后涨 —— 领先者在区间中途换人。
    aaa = _trend(10.0, 0.30, 20) + _trend(15.7, -0.30, 20)
    bbb = _trend(10.0, 0.05, n)
    ccc = _trend(20.0, -0.25, 22) + _trend(14.75, 0.40, 18)
    return MemorySource.from_rows({
        "AAA": _rows(aaa, dates),
        "BBB": _rows(bbb, dates),
        "CCC": _rows(ccc, dates),
    })


def _closes(source: MemorySource, codes) -> pd.DataFrame:
    return pd.DataFrame({code: source.get_bars(code)["close"] for code in codes})


def _held_per_day(result) -> dict[pd.Timestamp, str | None]:
    """从净值权重表反推每天的持仓。

    目标权重是 1.0，所以"持有了谁"就是权重接近 1 的那一列。空仓日全为 0。
    """
    weights = result.weights
    held: dict[pd.Timestamp, str | None] = {}
    for date, row in weights.iterrows():
        winners = [code for code, value in row.items() if value > 0.5]
        held[date] = winners[0] if winners else None
    return held


# --------------------------------------------------------------------- 对拍

class TestAgainstTheReference:

    def test_the_reference_itself_is_sane(self, momentum_source):
        """先确认参照实现不是一条恒为 None 的直线——否则对拍毫无意义。"""
        codes = ["AAA", "BBB", "CCC"]
        targets = naive_targets(_closes(momentum_source, codes), DAYS)
        picked = [code for code in targets.values() if code is not None]
        assert len(set(picked)) >= 2, "参照实现在整段区间里至少该选中过两只"
        assert len(picked) > len(targets) * 0.5, "大多数交易日该有正动量标的"

    def test_holdings_match_the_reference_point_by_point(self, momentum_source):
        """★ 核心断言：新策略每天的持仓与参照实现**逐点相同**。

        平移一天是因为 `fill='next_open'`：T 日收盘决策、T+1 开盘成交。
        参照实现用的是同一个平移（`naive_holdings(lag=1)`），所以这条断言
        同时也在钉"信号不会被当天执行"。
        """
        codes = ["AAA", "BBB", "CCC"]
        closes = _closes(momentum_source, codes)
        expected = naive_holdings(closes, DAYS, lag=1)

        result = BacktestEngine(
            momentum_source, MomentumStrategy(codes, DAYS), cost=FREE,
        ).run()
        actual = _held_per_day(result)

        mismatches = [
            (date, expected[date], actual.get(date))
            for date in expected
            if expected[date] != actual.get(date)
        ]
        assert not mismatches, f"与参照实现不一致的交易日：{mismatches[:5]}"

    def test_scores_match_the_reference(self, momentum_source):
        """分数本身也要对——持仓一致但分数算错，只是碰巧没影响选择。"""
        codes = ["AAA", "BBB", "CCC"]
        closes = _closes(momentum_source, codes)

        seen: dict = {}

        class Probe(MomentumStrategy):
            def _pick(self, scores, ctx):
                # 记**第一次**算得出分数的那天。分母必须是同一天的切片——
                # 拿整段区间的最后一天去比第一天算出的分数，比的是两个东西。
                if not seen and scores:
                    seen["date"] = ctx.date
                    seen["scores"] = dict(scores)
                return super()._pick(scores, ctx)

        BacktestEngine(momentum_source, Probe(codes, DAYS), cost=FREE).run()
        assert seen, "策略应当至少算出过一次分数"

        as_of = seen["date"]
        expected = naive_scores(closes.loc[:as_of], DAYS)
        assert set(seen["scores"]) == set(expected)
        for code, score in expected.items():
            assert seen["scores"][code] == pytest.approx(score, rel=1e-12), (
                f"{as_of.date()} 的 {code} 动量分数对不上"
            )


# --------------------------------------------------------------------- 缺陷 ②

class TestDefectTwo:

    """缺陷 ② 的定向回归守卫。

    上面那组对拍能抓住它，但抓不住"为什么"——它只会说"某天不一致"。
    这里构造一个**旧实现必错、新实现必对**的最小场景，让失败信息直接
    指向原因：领先者是 codes 里**第一**只，而旧实现永远选最后一只。
    """

    @pytest.fixture
    def leader_is_first(self):
        """AAA 涨得最猛，CCC 也在涨但涨幅最小，且排在 codes 最后。"""
        dates = pd.bdate_range("2024-01-01", periods=12)
        n = len(dates)
        return MemorySource.from_rows({
            "AAA": _rows(_trend(10.0, 0.80, n), dates),   # 涨得最猛
            "BBB": _rows(_trend(10.0, 0.20, n), dates),   # 中间
            "CCC": _rows(_trend(10.0, 0.02, n), dates),   # 也在涨，但最弱
        })

    def test_the_new_strategy_picks_the_leader(self, leader_is_first):
        codes = ["AAA", "BBB", "CCC"]
        result = BacktestEngine(
            leader_is_first, MomentumStrategy(codes, DAYS), cost=FREE,
        ).run()
        held = {code for code in _held_per_day(result).values() if code}
        assert held == {"AAA"}, f"应当只持有动量最强的 AAA，实际持有 {held}"

    def test_the_legacy_strategy_picks_the_last_code(self, leader_is_first):
        """同一份数据，旧语义选中的是 `codes` 里最后一只——缺陷 ② 的定义。"""
        codes = ["AAA", "BBB", "CCC"]
        result = BacktestEngine(
            leader_is_first, LegacyMomentumStrategy(codes, DAYS), cost=FREE,
        ).run()
        held = {code for code in _held_per_day(result).values() if code}
        assert held == {"CCC"}, f"旧语义应当选中最后一只 CCC，实际 {held}"

    def test_the_two_disagree_which_is_the_whole_point(self, leader_is_first):
        """把两者放在一起：同一份数据、同一个引擎，只有选股逻辑不同。"""
        codes = ["AAA", "BBB", "CCC"]
        new = _held_per_day(BacktestEngine(
            leader_is_first, MomentumStrategy(codes, DAYS), cost=FREE).run())
        old = _held_per_day(BacktestEngine(
            leader_is_first, LegacyMomentumStrategy(codes, DAYS), cost=FREE).run())
        differing = [d for d in new if new[d] != old.get(d)]
        assert len(differing) > len(new) * 0.5, (
            "新旧选股逻辑应当在大半个区间上给出不同结果，"
            f"实际只有 {len(differing)}/{len(new)} 天不同"
        )

    def test_order_of_codes_does_not_change_the_choice(self, leader_is_first):
        """反转 `codes` 顺序，新策略仍选 AAA（旧实现会跟着改成 CCC）。

        这是缺陷 ② 最锋利的判据：**"选谁"不该依赖列表顺序**。
        """
        forward = _held_per_day(BacktestEngine(
            leader_is_first, MomentumStrategy(["AAA", "BBB", "CCC"], DAYS),
            cost=FREE).run())
        backward = _held_per_day(BacktestEngine(
            leader_is_first, MomentumStrategy(["CCC", "BBB", "AAA"], DAYS),
            cost=FREE).run())
        for date in forward:
            assert forward[date] == backward.get(date), (
                f"{date.date()} 的选择随 codes 顺序变了："
                f"{forward[date]} vs {backward.get(date)}"
            )


# --------------------------------------------------------------------- 边界

class TestEdgeCases:

    def test_no_positive_momentum_means_cash(self):
        """全线下跌时清仓，而不是硬选一只跌得最少的。"""
        dates = pd.bdate_range("2024-01-01", periods=12)
        n = len(dates)
        source = MemorySource.from_rows({
            "AAA": _rows(_trend(20.0, -0.50, n), dates),
            "BBB": _rows(_trend(20.0, -0.30, n), dates),
        })
        result = BacktestEngine(
            source, MomentumStrategy(["AAA", "BBB"], DAYS), cost=FREE,
        ).run()
        assert set(_held_per_day(result).values()) == {None}
        assert result.final_equity == pytest.approx(result.initial_cash)

    def test_hold_cash_can_be_disabled(self):
        dates = pd.bdate_range("2024-01-01", periods=12)
        n = len(dates)
        source = MemorySource.from_rows({
            "AAA": _rows(_trend(20.0, -0.50, n), dates),
            "BBB": _rows(_trend(20.0, -0.30, n), dates),
        })
        result = BacktestEngine(
            source,
            MomentumStrategy(["AAA", "BBB"], DAYS, hold_cash_when_negative=False),
            cost=FREE,
        ).run()
        assert result.final_equity == pytest.approx(result.initial_cash), (
            "关掉清仓之后策略什么都不做，净值应当一动不动"
        )

    def test_insufficient_history_produces_no_orders(self):
        """上市太晚的标的在攒够 days 根 bar 之前不参与打分。"""
        dates = pd.bdate_range("2024-01-01", periods=20)
        source = MemorySource.from_rows({
            "AAA": _rows(_trend(10.0, 0.50, 20), dates),
            "BBB": _rows(_trend(10.0, 0.90, 6), dates[-6:]),      # 只有 6 根
        })
        closes = _closes(source, ["AAA", "BBB"])
        expected = naive_holdings(closes, DAYS, lag=1)
        result = BacktestEngine(
            source, MomentumStrategy(["AAA", "BBB"], DAYS), cost=FREE,
        ).run()
        actual = _held_per_day(result)
        for date, code in expected.items():
            assert actual.get(date) == code, f"{date.date()} 期望 {code}"

    def test_a_short_history_never_wins(self):
        """BBB 最近 3 天暴涨，但只有 6 根 bar、不足 days=5 之前的点也照样参与。

        这条钉的是"参不参与"的判据是 `len(series) >= days`，而不是"涨得好不好"。
        """
        dates = pd.bdate_range("2024-01-01", periods=12)
        source = MemorySource.from_rows({
            "AAA": _rows(_trend(10.0, 0.10, 12), dates),
            # BBB 只有最后 3 根，且价格翻倍——历史不足，必须被跳过。
            "BBB": _rows([10.0, 20.0, 40.0], dates[-3:]),
        })
        result = BacktestEngine(
            source, MomentumStrategy(["AAA", "BBB"], DAYS), cost=FREE,
        ).run()
        assert "BBB" not in {c for c in _held_per_day(result).values() if c}

    def test_days_must_be_at_least_two(self):
        with pytest.raises(ValueError, match="至少要 2"):
            MomentumStrategy(["AAA"], days=1)

    def test_rotation_clears_the_previous_holding(self, momentum_source):
        """换股必须把旧的卖掉，否则会同时持有两只、仓位超过 100%。"""
        codes = ["AAA", "BBB", "CCC"]
        result = BacktestEngine(
            momentum_source, MomentumStrategy(codes, DAYS), cost=FREE,
        ).run()
        assert (result.weights.sum(axis=1) <= 1.0 + 1e-9).all(), (
            "任何一天的权重之和都不该超过 1"
        )
        assert result.weights.sum(axis=1).max() > 0.9, "至少该有满仓的时候"

    def test_every_trade_carries_a_reason(self, momentum_source):
        """成交留痕：旧实现把失败分支 `continue` 掉了，没人知道调仓有没有生效。"""
        codes = ["AAA", "BBB", "CCC"]
        result = BacktestEngine(
            momentum_source, MomentumStrategy(codes, DAYS), cost=FREE,
        ).run()
        assert not result.fills.empty
        assert (result.fills["reason"] != "").all()
