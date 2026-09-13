"""调仓周期规则：六种 cycle 的调仓日序列。

**这是缺陷 ③ 的守卫。** 旧实现按自然日判断调仓日
（`date.month == 1 and date.day == 1`），而 1 月 1 日是法定假日、A 股必然休市，
当天取不到价格，调仓被静默跳过。后果是 `cycle='yearly'` **从不调仓**，
净值与买入持有逐位相同——实测两者都是 22.67%（`docs/semantics.md`）。

正确语义是"该周期的**首个交易日**"。下面每一条断言都用一个真实存在的
休市日来钉它，而不是构造一个假日历：2024 年的元旦、端午、国庆都恰好落在
周期的第一个自然日上，这是免费的、无法辩驳的测试素材。

    2024-01-01（元旦，周一）休市  → 年度调仓落到 2024-01-02
    2024-06-10（端午，周一）休市  → 周度调仓落到 2024-06-11
    2024-10-01 ~ 10-07（国庆）休市 → 月度调仓落到 2024-10-08
"""

from __future__ import annotations

import pandas as pd
import pytest

from quant.backtest import BacktestEngine
from quant.compat import LegacyCycleRule, LegacyDiversification
from quant.data.calendar import TradingCalendar
from quant.portfolio import CostModel
from quant.strategy import CYCLES, Diversification, RebalanceRule

FREE = CostModel(
    commission_rate=0.0, commission_min=0.0,
    stamp_duty_rate=0.0, stamp_duty_rate_before_cut=0.0,
    transfer_fee_rate=0.0, slippage_bps=0.0,
)


@pytest.fixture
def cal() -> TradingCalendar:
    return TradingCalendar()


def _due_days(rule: RebalanceRule, cal: TradingCalendar, start, end) -> list[str]:
    """在区间内逐交易日求值，返回判定应当调仓的日期。"""
    days, previous = [], None
    for day in cal.sessions(start, end):
        if rule.due(day, previous, cal):
            days.append(str(day.date()))
        previous = day
    return days


# --------------------------------------------------------------------- 基本约定

class TestContract:

    def test_every_documented_cycle_is_accepted(self):
        for cycle in CYCLES:
            assert RebalanceRule(cycle).cycle == cycle
        assert RebalanceRule(None).cycle is None

    def test_an_unknown_cycle_is_rejected_loudly(self):
        with pytest.raises(ValueError, match="未知的调仓周期"):
            RebalanceRule("fortnightly")

    def test_the_first_bar_always_rebalances(self, cal):
        """首日必须建仓。否则 `cycle=None` 的策略永远不开仓，净值是一条平线。"""
        for cycle in list(CYCLES) + [None]:
            assert RebalanceRule(cycle).due("2024-03-05", None, cal), cycle

    def test_buy_and_hold_only_acts_once(self, cal):
        days = _due_days(RebalanceRule(None), cal, "2024-01-01", "2024-12-31")
        assert days == ["2024-01-02"], "cycle=None 只该在首个交易日建仓一次"

    def test_daily_acts_every_session(self, cal):
        sessions = cal.sessions("2024-03-01", "2024-03-31")
        days = _due_days(RebalanceRule("daily"), cal, "2024-03-01", "2024-03-31")
        assert days == [str(d.date()) for d in sessions], (
            "daily 应当每个交易日都调仓，一天不漏也一天不多"
        )

    def test_a_non_session_date_is_refused(self, cal):
        """传入非交易日必须当场报错。

        旧实现的根本错误就是拿自然日当交易日。如果这里安静地返回 False，
        调用方会再次犯同样的错，而症状依旧是"某个周期不调仓"——最难查的那种。
        """
        assert not cal.is_session("2024-01-01")
        with pytest.raises(ValueError, match="不是交易日"):
            RebalanceRule("yearly").due("2024-01-01", "2023-12-29", cal)

    def test_a_missing_calendar_is_refused(self):
        with pytest.raises(ValueError, match="需要交易日历"):
            RebalanceRule("monthly").due("2024-03-05", "2024-03-04", None)


# --------------------------------------------------------------------- 周期首日

class TestPeriodStarts:

    def test_weekly_skips_a_holiday_monday(self, cal):
        """2024-06-10 是端午（周一）休市 → 该周调仓落到 06-11（周二）。

        旧实现的条件是 `date.weekday() == 0`，这一周**整周都不会调仓**。
        """
        assert not cal.is_session("2024-06-10")
        days = _due_days(RebalanceRule("weekly"), cal, "2024-06-01", "2024-06-30")
        assert "2024-06-11" in days
        assert "2024-06-10" not in days
        assert not any(d in days for d in
                       ("2024-06-12", "2024-06-13", "2024-06-14")), (
            "同一周只该调仓一次"
        )

    def test_monthly_skips_the_national_day_holiday(self, cal):
        """2024-10-01 ~ 10-07 休市 → 10 月的调仓落到 10-08。"""
        assert not cal.is_session("2024-10-01")
        days = _due_days(RebalanceRule("monthly"), cal, "2024-09-01", "2024-10-31")
        assert "2024-10-08" in days
        assert "2024-09-02" in days, "9 月首个交易日"
        assert not any(d.startswith("2024-10-0") and d < "2024-10-08" for d in days)

    def test_yearly_lands_on_the_second_of_january(self, cal):
        """★ 缺陷 ③ 的核心断言：2024-01-01 休市 → 年度调仓落到 01-02。

        旧实现在这里**什么都不做**，于是 `cycle='yearly'` 等于买入持有。
        """
        assert not cal.is_session("2024-01-01")
        assert cal.period_start("2024-01-02", "Y") == pd.Timestamp("2024-01-02")

        days = _due_days(RebalanceRule("yearly"), cal, "2024-01-01", "2024-12-31")
        assert days == ["2024-01-02"], "一年只该调仓一次，且落在首个交易日"

    def test_yearly_fires_once_per_year_across_years(self, cal):
        days = _due_days(RebalanceRule("yearly"), cal, "2022-01-01", "2024-12-31")
        assert len(days) == 3
        assert [d[:4] for d in days] == ["2022", "2023", "2024"]
        assert all(d[5:7] == "01" for d in days), "年度调仓必须落在 1 月"

    def test_half_yearly_fires_in_january_and_july(self, cal):
        days = _due_days(RebalanceRule("half-yearly"), cal, "2024-01-01", "2024-12-31")
        assert days == ["2024-01-02", "2024-07-01"]

    def test_monthly_fires_once_per_month(self, cal):
        days = _due_days(RebalanceRule("monthly"), cal, "2024-01-01", "2024-12-31")
        assert len(days) == 12
        assert days[0] == "2024-01-02"
        assert [d[:7] for d in days] == sorted({d[:7] for d in days})

    def test_weekly_fires_once_per_week(self, cal):
        days = _due_days(RebalanceRule("weekly"), cal, "2024-01-01", "2024-12-31")
        weeks = [pd.Timestamp(d).isocalendar()[:2] for d in days]
        assert len(weeks) == len(set(weeks)), "同一周不该出现两次调仓"
        assert 48 <= len(days) <= 53, f"一年的周数不合理：{len(days)}"


# --------------------------------------------------------------------- 新旧对照

class TestAgainstLegacy:

    def test_the_legacy_rule_never_fires_on_the_first_session(self, cal):
        """旧规则在 2024-01-02 上报 False——因为它只认"自然日 == 1 月 1 日"。"""
        legacy = LegacyCycleRule("yearly")
        assert legacy.due("2024-01-02", "2023-12-29", cal) is False
        assert RebalanceRule("yearly").due("2024-01-02", "2023-12-29", cal) is True

    def test_the_legacy_yearly_rule_fires_exactly_never(self, cal):
        days = []

        class _Legacy(LegacyCycleRule):
            pass

        rule = _Legacy("yearly")
        previous = None
        for day in cal.sessions("2022-01-01", "2024-12-31"):
            if rule.due(day, previous, cal):
                days.append(str(day.date()))
            previous = day
        assert days == ["2022-01-04"], (
            "旧规则只该在回测首日建仓一次；1 月 1 日永远休市，"
            f"此后一次都不会触发。实际：{days}"
        )

    def test_legacy_yearly_equals_a_plain_buy_and_hold(self, clean_source):
        """★ 独立证明缺陷 ③：旧的 `yearly` 净值 == 一次性建仓后不再动。

        这条断言的价值在于它**不依赖任何黄金数据**——它把"旧代码的 yearly
        从未调仓"这个发现，变成了一条永久生效的守卫。哪天有人"顺手"把
        `LegacyCycleRule` 改好了，这里会立刻失败。
        """
        codes = ["AAA", "BBB", "CCC"]
        weights = [0.4, 0.3, 0.3]

        legacy = BacktestEngine(
            clean_source,
            LegacyDiversification(codes, weights, cycle="yearly"), cost=FREE,
        ).run()
        hold = BacktestEngine(
            clean_source,
            Diversification(codes, weights, cycle=None), cost=FREE,
        ).run()

        pd.testing.assert_series_equal(legacy.equity, hold.equity,
                                       check_exact=True, check_freq=False)
        assert legacy.n_fills == len(codes), (
            f"旧 yearly 只该有建仓那一轮成交，实际 {legacy.n_fills} 笔"
        )

    def test_the_new_yearly_actually_rebalances(self, clean_source):
        """另一半：新实现必须真的调仓，否则上一条只是在证明两边都没动。"""
        codes = ["AAA", "BBB", "CCC"]
        result = BacktestEngine(
            clean_source,
            Diversification(codes, [0.4, 0.3, 0.3], cycle="yearly"), cost=FREE,
        ).run()
        assert result.n_fills > 3, (
            f"跨两个年度的年度调仓应当产生额外成交，实际只有 {result.n_fills} 笔"
        )

    def test_the_new_and_legacy_curves_differ(self, clean_source):
        """两条曲线必须不同——相同就说明新实现没修好缺陷 ③。"""
        codes = ["AAA", "BBB", "CCC"]
        weights = [0.4, 0.3, 0.3]
        new = BacktestEngine(
            clean_source, Diversification(codes, weights, cycle="yearly"),
            cost=FREE).run()
        old = BacktestEngine(
            clean_source, LegacyDiversification(codes, weights, cycle="yearly"),
            cost=FREE).run()
        assert not new.equity.equals(old.equity)
        assert (new.equity - old.equity).abs().max() > 1.0


# --------------------------------------------------------------------- 权重校验

class TestWeightValidation:

    def test_weights_must_match_the_codes(self):
        with pytest.raises(Exception, match="长度"):
            Diversification(["AAA", "BBB"], [0.5])

    def test_negative_weights_are_refused(self):
        """旧实现对此毫无检查，负权重会一路跑到回测里变成负仓位。"""
        with pytest.raises(Exception, match="为负"):
            Diversification(["AAA", "BBB"], [1.2, -0.2])

    def test_weights_over_one_are_refused(self):
        with pytest.raises(Exception, match="超过 1"):
            Diversification(["AAA", "BBB"], [0.9, 0.9])

    def test_the_remainder_is_allowed_to_stay_in_cash(self):
        """权重之和小于 1 是合法的——差额自动留作现金，不该被拦。"""
        strategy = Diversification(["AAA", "BBB"], [0.3, 0.3])
        assert sum(strategy.weights.values()) == pytest.approx(0.6)

    def test_equal_weight_is_the_default(self):
        strategy = Diversification(["AAA", "BBB", "CCC", "DDD"])
        assert strategy.weights == {"AAA": 0.25, "BBB": 0.25,
                                    "CCC": 0.25, "DDD": 0.25}
