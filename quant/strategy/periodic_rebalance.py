"""调仓周期规则。

**这是缺陷 ③ 的修复点，也是新旧语义差异最集中的地方。**

旧实现判断调仓日的写法是"自然日恰好是 1 号 / 周一"：

    elif self.cycle == 'yearly' and date.month == 1 and date.day == 1:
        rebalance = True

它错在把**日历日**当成了**交易日**。1 月 1 日是法定假日，A 股必然休市，
当天取不到价格，于是整个 `if not row.empty` 分支被跳过，调仓被静默吞掉——
`cycle='yearly'` 因此**等于买入持有**，而且两年都没人发现。

实测后果（`scripts/legacy_probe.py`，`docs/semantics.md` 有完整数据）：

    cycle         旧实现总收益率
    None              22.67%     ← 买入持有
    yearly            22.67%     ← 与买入持有**逐位相同**，调仓从未触发
    daily              0.00%     ← 另一个独立缺陷，见下

正确语义是"该周期的**首个交易日**"：1 月 1 日休市就顺延到 1 月 2 日或之后。
`TradingCalendar.period_start` 实现了它。

顺带记一个不该被复刻、但值得知道的事实：旧实现的 `cycle='daily'` 恒为 0%。
调仓分支写的是 `code_money[code] = total_money * pct`，收益分支才是
`code_money[code] *= (1 + yield_rate)`；`daily` 让调仓分支每天都命中，
收益分支永远走不到。只要 `sum(percent_list) == 1`，总市值就是一个不动点。
"""

from __future__ import annotations

import pandas as pd

from ..data.calendar import TradingCalendar
from ..utils import normalize_date

__all__ = ["RebalanceRule", "CYCLES"]

#: 周期名 → `TradingCalendar.period_start` 的频率码。
CYCLES: dict[str, str] = {
    "daily": "D",
    "weekly": "W",
    "monthly": "M",
    "half-yearly": "2M",
    "yearly": "Y",
}


class RebalanceRule:
    """判断某个交易日是否应当调仓。

    >>> from quant.data.calendar import TradingCalendar
    >>> rule = RebalanceRule("yearly")
    >>> cal = TradingCalendar()
    >>> rule.due("2024-01-02", "2023-12-29", cal)   # 1/1 休市，顺延到首个交易日
    True
    >>> rule.due("2024-01-03", "2024-01-02", cal)
    False
    """

    def __init__(self, cycle: str | None = None) -> None:
        if cycle is not None and cycle not in CYCLES:
            raise ValueError(
                f"未知的调仓周期 {cycle!r}，可选：None（买入持有）或 {sorted(CYCLES)}"
            )
        self.cycle = cycle

    @property
    def freq(self) -> str | None:
        return None if self.cycle is None else CYCLES[self.cycle]

    def due(
        self,
        date,
        prev_date=None,
        calendar: TradingCalendar | None = None,
    ) -> bool:
        """`date` 这一天是否应当调仓。

        `prev_date is None` 表示这是回测的第一个交易日——**必须建仓**，
        否则 `cycle=None` 的策略永远不会开仓。
        """
        ts = normalize_date(date)
        if prev_date is None:
            return True
        if self.cycle is None:
            # 买入持有：只在首日建仓，之后再也不动。
            return False
        if calendar is None:
            raise ValueError("周期调仓需要交易日历，请传入 calendar")
        return self._is_period_start(ts, calendar)

    def _is_period_start(self, ts: pd.Timestamp, calendar: TradingCalendar) -> bool:
        """`ts` 是否是其所属周期的首个交易日。

        先确认 `ts` 本身是交易日。这一步不是多余的防御——旧实现的根本错误
        就是拿自然日当交易日，把"1 月 1 日恰好休市"变成了"这一周期不调仓"。
        传进来一个非交易日，说明调用方又犯了同样的错，必须当场报出来，
        而不是返回一个看起来合理的 False。
        """
        if not calendar.is_session(ts):
            raise ValueError(
                f"{ts.date()} 不是交易日，调仓规则应当在交易日上求值"
            )
        return calendar.period_start(ts, self.freq) == ts

    def describe(self) -> str:
        return "买入持有（不调仓）" if self.cycle is None else f"{self.cycle} 调仓"

    def __repr__(self) -> str:
        return f"RebalanceRule(cycle={self.cycle!r})"
