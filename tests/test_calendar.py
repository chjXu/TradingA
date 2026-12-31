"""交易日历测试。

这个文件里最重要的一条是 `test_new_year_day_is_never_a_session`——
它是缺陷 ③ 的守卫。旧 `Diversification` 用"自然日恰好是 1 月 1 日"判断年度调仓，
而元旦每年都休市，所以 `cycle='yearly'` 从未生效过。这条测试把这个事实钉死：
只要元旦还是休市日，"按自然日判断"就永远不可能正确。
"""

from __future__ import annotations

import pandas as pd
import pytest

from quant.data.calendar import (
    A_SHARE_HOLIDAYS,
    PUBLISHED_SESSION_COUNTS,
    TradingCalendar,
    make_calendar,
)
from quant.utils import normalize_date


class TestSessionCountAudit:
    """审计节假日表：手写常量的正确性必须被机器验证，而不是靠人记得更新。"""

    @pytest.mark.parametrize("year,expected", sorted(PUBLISHED_SESSION_COUNTS.items()))
    def test_session_count_matches_published(self, calendar, year, expected):
        actual = len(calendar.sessions(f"{year}-01-01", f"{year}-12-31"))
        assert actual == expected, (
            f"{year} 年交易日数 {actual} 与交易所公布的 {expected} 不符，"
            f"说明 A_SHARE_HOLIDAYS 里这一年的休市日写错了"
        )

    def test_every_holiday_is_a_weekday(self):
        """周末本来就是休市，不该出现在表里——重复录入最容易写错年份。"""
        weekend_entries = sorted(d for d in A_SHARE_HOLIDAYS if d.weekday() >= 5)
        assert weekend_entries == [], f"这些休市日落在周末，应当从表中删除：{weekend_entries}"

    def test_table_covers_expected_range(self):
        years = {d.year for d in A_SHARE_HOLIDAYS}
        assert years == set(range(2020, 2028)), (
            f"节假日表覆盖的年份是 {sorted(years)}；"
            "新增年份时记得同步更新 PUBLISHED_SESSION_COUNTS"
        )


class TestNewYearDay:
    """缺陷 ③ 的守卫。"""

    @pytest.mark.parametrize("year", range(2020, 2028))
    def test_new_year_day_is_never_a_session(self, calendar, year):
        """元旦必定休市。

        旧代码 `date.month == 1 and date.day == 1` 这个条件因此永远无法
        配上任何有效行情，年度调仓静默失效。
        """
        assert calendar.is_session(f"{year}-01-01") is False

    @pytest.mark.parametrize("year", range(2020, 2028))
    def test_yearly_period_starts_on_first_trading_day(self, calendar, year):
        """正确的年度周期起点应是该年**首个交易日**，而不是 1 月 1 日。"""
        first = calendar.period_start(f"{year}-01-01", "Y")
        assert calendar.is_session(first)
        assert first.month == 1
        assert first.day > 1, "首个交易日不该是 1 月 1 日（元旦休市）"
        # 它必须是 1 月里最早的交易日。
        january = calendar.sessions(f"{year}-01-01", f"{year}-01-31")
        assert first == january[0]


class TestPeriodStart:
    """六种调仓周期的起点计算。"""

    def test_daily_is_the_day_itself(self, calendar):
        assert calendar.period_start("2024-03-15", "D") == normalize_date("2024-03-15")

    def test_weekly_returns_monday_of_that_week(self, calendar):
        # 2024-03-15 是周五，所属周的周一是 03-11。
        assert calendar.period_start("2024-03-15", "W") == normalize_date("2024-03-11")

    def test_weekly_when_monday_is_a_holiday(self, calendar):
        """周一休市时应顺延到该周第一个交易日，而不是整周不调仓。

        2024-05-01（周三）是劳动节，所在周的周一是 04-29，正常开市；
        用 2024-06-10（周一，端午节休市）那一周来测顺延：
        该周第一个交易日是 06-11。
        """
        assert not calendar.is_session("2024-06-10")
        assert calendar.period_start("2024-06-14", "W") == normalize_date("2024-06-11")

    def test_monthly_returns_first_trading_day(self, calendar):
        # 2024-01-01 元旦休市 → 一月首个交易日是 01-02。
        assert calendar.period_start("2024-01-20", "M") == normalize_date("2024-01-02")

    def test_half_yearly_starts_in_january_or_july(self, calendar):
        jan = calendar.period_start("2024-03-15", "2M")
        jul = calendar.period_start("2024-09-15", "2M")
        assert jan.month == 1 and calendar.is_session(jan)
        assert jul.month == 7 and calendar.is_session(jul)

    def test_yearly(self, calendar):
        assert calendar.period_start("2024-08-01", "Y") == normalize_date("2024-01-02")

    def test_unknown_frequency_raises(self, calendar):
        with pytest.raises(ValueError, match="不支持的周期"):
            calendar.period_start("2024-01-01", "Q")


class TestAdjacentSessions:
    def test_next_session_skips_weekend(self, calendar):
        # 2024-03-15 周五 → 下一个交易日是 03-18 周一。
        assert calendar.next_session("2024-03-15") == normalize_date("2024-03-18")

    def test_prev_session_skips_weekend(self, calendar):
        assert calendar.prev_session("2024-03-18") == normalize_date("2024-03-15")

    def test_next_session_across_spring_festival(self, calendar):
        # 2024 春节 2/9~2/17 休市，2/19（周一）开市。
        assert calendar.next_session("2024-02-08") == normalize_date("2024-02-19")

    def test_table_calendar_walks_into_the_future(self, calendar):
        """基于节假日表的日历没有上界：只要不是周末/节假日就一直往前找。

        这是合理的——它表达的是"按规则推算"，而不是"数据里有什么"。
        """
        assert calendar.is_session(calendar.next_session("2099-01-01"))

    def test_union_calendar_raises_when_data_runs_out(self):
        """union 日历的边界由数据决定，走到头必须报错而不是编一个日期出来。"""
        sessions = pd.DatetimeIndex(["2024-01-02", "2024-01-03"])
        cal = TradingCalendar.from_sessions(sessions)
        with pytest.raises(IndexError, match="不足"):
            cal.next_session("2024-01-03")
        with pytest.raises(IndexError, match="不足"):
            cal.prev_session("2024-01-02")


class TestUnionCalendar:
    """真实回测推荐的日历构造方式：由数据本身决定。"""

    def test_sessions_come_from_data(self):
        sessions = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-05"])
        cal = TradingCalendar.from_sessions(sessions)
        assert cal.is_session("2024-01-03")
        assert not cal.is_session("2024-01-04"), "数据里没有这一天，就不该是交易日"
        assert cal.is_session("2024-01-05"), "哪怕它是周五普通日，只要数据里有就算"

    def test_sessions_slicing(self):
        sessions = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-05"])
        cal = TradingCalendar.from_sessions(sessions)
        got = cal.sessions("2024-01-03", "2024-01-31")
        assert list(got) == [normalize_date("2024-01-03"), normalize_date("2024-01-05")]


class TestMakeCalendar:
    def test_modes(self):
        assert make_calendar("a_share").name == "a_share"
        assert make_calendar("weekday").name == "weekday"
        # weekday 模式忽略节假日：元旦也算交易日。
        assert make_calendar("weekday").is_session("2024-01-01")
        assert not make_calendar("a_share").is_session("2024-01-01")

    def test_unknown_mode_raises(self):
        with pytest.raises(ValueError, match="未知的日历模式"):
            make_calendar("martian")
