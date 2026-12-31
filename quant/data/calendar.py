"""交易日历。

为什么需要它：旧代码用 `pd.date_range(start, end, freq='D')` 遍历**自然日**，
再靠"当天查不到价格就沿用前值"来隐式表达休市。这个做法本身能对齐净值曲线，
但它把"休市"和"停牌"和"数据缺失"三件事混成了一件——于是
`Diversification` 的 `cycle='yearly'` 因为触发日 1 月 1 日必然休市，
调仓标志被置起后又被静默跳过，五年来一次都没生效过。

正确做法是把交易日历显式建模：引擎只跑交易日，"非交易日净值不变"由
最后的自然日重采样显式表达，而不是靠查不到数据的副作用。

⚠️ `A_SHARE_HOLIDAYS` 是**维护型常量**，需要每年更新。里面的日期逐条核对过
交易所公告（上交所 2020–2027 年休市安排通知），并且
`tests/test_calendar.py` 会断言每年的交易日数与公开数据一致（243/243/242/242/242/243），
写错表会被测试挡住。
"""

from __future__ import annotations

from datetime import date
from typing import Iterable

import pandas as pd

from ..exceptions import DateFormatError
from ..utils import normalize_date

__all__ = [
    "A_SHARE_HOLIDAYS",
    "TradingCalendar",
    "make_calendar",
    "latest_closed_session",
    "PUBLISHED_SESSION_COUNTS",
]

# 仅收录落在**工作日**的休市日；周末本来就是休市，不必列出。
# 每年更新一次：证监会发布次年放假安排后，交易所会同步发布休市通知。
A_SHARE_HOLIDAYS: frozenset[date] = frozenset(
    pd.Timestamp(d).date()
    for d in (
        # ---- 2020（春节因疫情延长至 2/2，2/3 开市）
        "2020-01-01",
        "2020-01-24", "2020-01-27", "2020-01-28", "2020-01-29",
        "2020-01-30", "2020-01-31",
        "2020-04-06",
        "2020-05-01", "2020-05-04", "2020-05-05",
        "2020-06-25", "2020-06-26",
        "2020-10-01", "2020-10-02", "2020-10-05", "2020-10-06",
        "2020-10-07", "2020-10-08",
        # ---- 2021
        "2021-01-01",
        "2021-02-11", "2021-02-12", "2021-02-15", "2021-02-16", "2021-02-17",
        "2021-04-05",
        "2021-05-03", "2021-05-04", "2021-05-05",
        "2021-06-14",
        "2021-09-20", "2021-09-21",
        "2021-10-01", "2021-10-04", "2021-10-05", "2021-10-06", "2021-10-07",
        # ---- 2022
        "2022-01-03",
        "2022-01-31", "2022-02-01", "2022-02-02", "2022-02-03", "2022-02-04",
        "2022-04-04", "2022-04-05",
        "2022-05-02", "2022-05-03", "2022-05-04",
        "2022-06-03",
        "2022-09-12",
        "2022-10-03", "2022-10-04", "2022-10-05", "2022-10-06", "2022-10-07",
        # ---- 2023（元旦假期跨年，2022-12-31 是周六不计）
        "2023-01-02",
        "2023-01-23", "2023-01-24", "2023-01-25", "2023-01-26", "2023-01-27",
        "2023-04-05",
        "2023-05-01", "2023-05-02", "2023-05-03",
        "2023-06-22", "2023-06-23",
        "2023-09-29",
        "2023-10-02", "2023-10-03", "2023-10-04", "2023-10-05", "2023-10-06",
        # ---- 2024（除夕 2/9 首次休市）
        "2024-01-01",
        "2024-02-09", "2024-02-12", "2024-02-13", "2024-02-14",
        "2024-02-15", "2024-02-16",
        "2024-04-04", "2024-04-05",
        "2024-05-01", "2024-05-02", "2024-05-03",
        "2024-06-10",
        "2024-09-16", "2024-09-17",
        "2024-10-01", "2024-10-02", "2024-10-03", "2024-10-04", "2024-10-07",
        # ---- 2025
        "2025-01-01",
        "2025-01-28", "2025-01-29", "2025-01-30", "2025-01-31",
        "2025-02-03", "2025-02-04",
        "2025-04-04",
        "2025-05-01", "2025-05-02", "2025-05-05",
        "2025-06-02",
        "2025-10-01", "2025-10-02", "2025-10-03",
        "2025-10-06", "2025-10-07", "2025-10-08",
        # ---- 2026（上交所上证公告〔2025〕45 号）
        "2026-01-01", "2026-01-02",
        "2026-02-16", "2026-02-17", "2026-02-18", "2026-02-19",
        "2026-02-20", "2026-02-23",
        "2026-04-06",
        "2026-05-01", "2026-05-04", "2026-05-05",
        "2026-06-19",
        "2026-09-25",
        "2026-10-01", "2026-10-02", "2026-10-05", "2026-10-06", "2026-10-07",
        # ---- 2027（上证函〔2026〕4229号）
        # https://www.sse.com.cn/disclosure/announcement/general/c/c_20261223_10841920.shtml
        "2027-01-01",
        "2027-02-05", "2027-02-08", "2027-02-09", "2027-02-10", "2027-02-11", "2027-02-12",
        "2027-04-05",
        "2027-05-03", "2027-05-04", "2027-05-05",
        "2027-06-09", "2027-09-15",
        "2027-10-01", "2027-10-04", "2027-10-05", "2027-10-06", "2027-10-07",
    )
)

# 公开的历年交易日数，用于审计上面那张表。
# 2020 与 2021 的 243 天、2022–2024 的 242 天、2025 的 243 天均为交易所公布数据。
PUBLISHED_SESSION_COUNTS: dict[int, int] = {
    2020: 243,
    2021: 243,
    2022: 242,
    2023: 242,
    2024: 242,
    2025: 243,
}


class TradingCalendar:
    """A 股交易日历。

    三种构造方式，按可靠性从高到低：

    1. `from_sessions(index)` —— **推荐用于真实回测**。直接用行情数据里实际出现
       的日期并集作为日历。这是最权威的来源：不需要维护节假日表，也不可能过期。
    2. `TradingCalendar()` —— 用内置的 `A_SHARE_HOLIDAYS`。用于合成数据与审计。
    3. `TradingCalendar(holidays=..., extra_sessions=...)` —— 自定义。
    """

    def __init__(
        self,
        holidays: Iterable[date] | None = None,
        extra_sessions: Iterable[date] | None = None,
        name: str = "a_share",
    ) -> None:
        base = A_SHARE_HOLIDAYS if holidays is None else frozenset(holidays)
        # extra_sessions 用于把调休上班日之类的情况补成交易日。
        self._holidays = frozenset(base) - frozenset(extra_sessions or ())
        self._extra_sessions = frozenset(extra_sessions or ())
        self.name = name

    # ------------------------------------------------------------ 构造

    @classmethod
    def from_sessions(cls, sessions: pd.DatetimeIndex, name: str = "union") -> "TradingCalendar":
        """用实际出现过的交易日构造日历（union 模式）。

        这是真实回测的默认选择：日历由数据自己说了算。
        """
        obj = cls(holidays=frozenset(), name=name)
        obj._explicit = pd.DatetimeIndex(sessions).normalize().unique().sort_values()
        return obj

    def __repr__(self) -> str:
        return f"TradingCalendar(name={self.name!r}, holidays={len(self._holidays)})"

    # ------------------------------------------------------------ 判定

    def _explicit_sessions(self) -> pd.DatetimeIndex | None:
        return getattr(self, "_explicit", None)

    def is_session(self, dt) -> bool:
        """该日是否开市。"""
        ts = normalize_date(dt)
        explicit = self._explicit_sessions()
        if explicit is not None:
            return bool(ts in explicit)
        if ts.weekday() >= 5:            # 周六周日
            return False
        return ts.date() not in self._holidays

    def sessions(self, start=None, end=None) -> pd.DatetimeIndex:
        """闭区间内的所有交易日（升序）。

        不传参数时返回日历本身覆盖的全部交易日。
        """
        explicit = self._explicit_sessions()
        if explicit is not None:
            if start is None and end is None:
                return explicit
            lo = normalize_date(start) if start is not None else explicit[0]
            hi = normalize_date(end) if end is not None else explicit[-1]
            return explicit[(explicit >= lo) & (explicit <= hi)]

        if start is None or end is None:
            raise ValueError("基于节假日表的日历必须传入 start 与 end")
        lo, hi = normalize_date(start), normalize_date(end)
        if lo > hi:
            raise ValueError(f"起始日期 {lo.date()} 晚于结束日期 {hi.date()}")
        all_days = pd.date_range(lo, hi, freq="D")
        # 向量化过滤：先挡周末，再挡节假日。
        weekday_mask = all_days.weekday < 5
        holiday_mask = ~pd.Index([d.date() in self._holidays for d in all_days])
        return all_days[weekday_mask & holiday_mask]

    # ------------------------------------------------------------ 相邻交易日

    def next_session(self, dt, n: int = 1) -> pd.Timestamp:
        """`dt` 之后的第 n 个交易日。`dt` 本身是交易日时从次日算起。"""
        ts = normalize_date(dt)
        explicit = self._explicit_sessions()
        if explicit is not None:
            future = explicit[explicit > ts]
            if len(future) < n:
                raise IndexError(f"{ts.date()} 之后不足 {n} 个交易日")
            return future[n - 1]

        cur = ts
        found = 0
        while found < n:
            cur += pd.Timedelta(days=1)
            if self.is_session(cur):
                found += 1
        return cur

    def prev_session(self, dt, n: int = 1) -> pd.Timestamp:
        """`dt` 之前的第 n 个交易日。`dt` 本身是交易日时从**前一日**算起。"""
        ts = normalize_date(dt)
        explicit = self._explicit_sessions()
        if explicit is not None:
            past = explicit[explicit < ts]
            if len(past) < n:
                raise IndexError(f"{ts.date()} 之前不足 {n} 个交易日")
            return past[-n]

        cur = ts
        found = 0
        while found < n:
            cur -= pd.Timedelta(days=1)
            if self.is_session(cur):
                found += 1
        return cur

    # ------------------------------------------------------------ 周期分组

    def period_start(self, dt, freq: str) -> pd.Timestamp:
        """`dt` 所属周期的**首个交易日**。

        这就是修正旧代码缺陷 ③ 的地方：旧实现判断"自然日是否恰好是 1 号/周一"，
        于是周期首日一旦休市，整个周期都不调仓。这里改为取该周期内实际存在的
        第一个交易日，1 月 1 日休市就顺延到 1 月 2 日或之后。

        freq 取值：'D' | 'W' | 'M' | '2M'(半年) | 'Y'
        """
        ts = normalize_date(dt)
        if freq == "D":
            return ts
        if freq == "W":
            # 周一为周期起点（ISO 周）。
            monday = ts - pd.Timedelta(days=ts.weekday())
            return self._first_session_on_or_after(monday)
        if freq == "M":
            return self._first_session_on_or_after(ts.replace(day=1))
        if freq == "2M":
            month = 1 if ts.month <= 6 else 7
            return self._first_session_on_or_after(ts.replace(month=month, day=1))
        if freq == "Y":
            return self._first_session_on_or_after(ts.replace(month=1, day=1))
        raise ValueError(f"不支持的周期 {freq!r}，可选：D/W/M/2M/Y")

    def _first_session_on_or_after(self, dt) -> pd.Timestamp:
        ts = normalize_date(dt)
        explicit = self._explicit_sessions()
        if explicit is not None:
            future = explicit[explicit >= ts]
            if len(future) == 0:
                raise IndexError(f"{ts.date()} 之后没有任何交易日")
            return future[0]
        cur = ts
        # 最多找一年，避免日历表损坏时死循环。
        for _ in range(400):
            if self.is_session(cur):
                return cur
            cur += pd.Timedelta(days=1)
        raise IndexError(f"从 {ts.date()} 起一年内找不到交易日，日历表可能已损坏")


def make_calendar(mode: str = "a_share", sessions: pd.DatetimeIndex | None = None) -> TradingCalendar:
    """按名字构造日历。

    mode:
      'a_share' —— 内置节假日表（合成数据、审计用）
      'union'   —— 用传入的 sessions 构造（真实回测推荐）
      'weekday' —— 只按周一到周五，忽略节假日（最粗糙，仅用于快速试验）
    """
    if mode == "a_share":
        return TradingCalendar()
    if mode == "weekday":
        return TradingCalendar(holidays=frozenset(), name="weekday")
    if mode == "union":
        if sessions is None:
            raise DateFormatError("mode='union' 需要传入 sessions")
        return TradingCalendar.from_sessions(sessions)
    raise ValueError(f"未知的日历模式 {mode!r}，可选：a_share/union/weekday")


def latest_closed_session(
    today=None,
    calendar: TradingCalendar | None = None,
) -> pd.Timestamp:
    """最近一个**已收盘**的交易日，即严格早于 `today` 的最后一个交易日。

    真实行情取到这个日期为止。★ 口径就是 `prev_session(today)` —— 它本来
    就写明"dt 本身是交易日时从**前一日**算起"，所以**不需要**新的日历方法；
    这里只是把"口径"固定成一个名字，将来要改成"含今天"也只有这一处可改。

    为什么取"严格早于今天"而不是"含今天"：

    * 当天盘中那根 K 线的"收盘价"其实是**当前价**。把它喂给回测，等于让策略
      用一根还没走完的 bar 做决策——这是前视的一种，而且是随运行时刻漂移的。
    * 同一天里无论 09:00 还是 20:00 跑，目标日期都是同一个。落盘缓存的判据
      因此稳定，不会因为"下午跑一次"就把上午那份缓存判成过期。

    代价：当天收盘后想立刻用当天的数据，得等到第二天。这是刻意选的。

    ⚠️ 默认日历用的是 `A_SHARE_HOLIDAYS`，那张表只覆盖到 **2027 年底**，
    之后所有工作日都会被当成交易日（见模块顶部"维护型常量"一节）。
    表过期不会让这个函数报错，只会让日期算偏一天——**每年要记得更新那张表**。
    """
    cal = calendar if calendar is not None else TradingCalendar()
    if today is None:
        today = pd.Timestamp.today()
    return cal.prev_session(normalize_date(today))
