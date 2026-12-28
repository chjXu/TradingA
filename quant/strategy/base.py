"""策略基类与它能看到的世界。

策略的职责被刻意压到最小：**看历史、产生下单意图**。成本、整手、涨跌停、
T+1、资金约束一概不出现——那些是 `Broker` 的事。

旧代码里两个策略各自重写了一遍日期对齐、净值推进、绘图，加起来 500 行，
其中一半是在处理"多少钱能买多少股"。换成目标权重之后，`on_bar()` 通常
十行以内就能写完。

前视偏差由架构拦截：`MarketSlice.history` 只到当日，未来数据不进入内存。
策略想犯错都难——见 `quant/data/portal.py` 的说明。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Sequence

import pandas as pd

from ..backtest.order import Order
from ..data.calendar import TradingCalendar
from ..data.portal import HistoryView
from ..portfolio.portfolio import PortfolioView

__all__ = ["MarketSlice", "RunContext", "Strategy"]


@dataclass(frozen=True)
class MarketSlice:
    """某一天的决策上下文。**这是策略唯一能看到的输入。**"""

    date: pd.Timestamp
    prev_date: pd.Timestamp | None
    history: HistoryView
    portfolio: PortfolioView
    codes: tuple[str, ...]
    #: 交易日历。周期调仓（"该周期的首个交易日"）需要它。
    #:
    #: 加这个字段时对着 `tests/test_no_lookahead.py` 里那张锁死的字段表
    #: 想过一遍：日历只暴露"哪天开市"，不含任何价格，构不成前视的通道。
    #: 真正会泄未来的是行情本身，而那由 `history` 的游标拦着。
    calendar: "TradingCalendar"

    # ------------------------------------------------------------ 行情快捷方式

    def bar(self, code: str) -> pd.Series | None:
        """当日 bar；停牌或未上市返回 None。"""
        return self.history.bar(code)

    def price(self, code: str) -> float | None:
        """当日收盘价；停牌返回 None（不是 0，也不是昨收）。"""
        bar = self.bar(code)
        return None if bar is None else float(bar["close"])

    def prices(self, codes: Sequence[str] | None = None) -> dict[str, float]:
        """多个标的的当日收盘价。停牌/未上市的标的**不在结果里**。

        刻意不填充——"停牌当天按昨收算"和"停牌当天不参与"是两种不同的
        策略语义，该由策略自己决定，框架不该替它选。
        """
        out: dict[str, float] = {}
        for code in (codes if codes is not None else self.codes):
            price = self.price(code)
            if price is not None:
                out[code] = price
        return out

    def close(self, code: str, n: int | None = None) -> pd.Series:
        """截至当日的收盘价序列（不含未来）。"""
        return self.history.close(code, n=n)

    def history_length(self, code: str) -> int:
        """该标的截至当日有多少根 bar——用来判断预热是否足够。"""
        return len(self.history.close(code))

    # ------------------------------------------------------------ 持仓快捷方式

    @property
    def held(self) -> tuple[str, ...]:
        return self.portfolio.held_codes

    def is_held(self, code: str) -> bool:
        return self.portfolio.is_held(code)

    def weight(self, code: str) -> float:
        return self.portfolio.weight(code)

    def shares(self, code: str) -> int:
        return self.portfolio.shares(code)

    def __repr__(self) -> str:
        return (f"MarketSlice({self.date:%Y-%m-%d}, "
                f"equity={self.portfolio.equity:,.0f}, held={len(self.portfolio.holdings)})")


@dataclass(frozen=True)
class RunContext:
    """回测开始/结束时给策略的上下文。"""

    codes: tuple[str, ...]
    start: pd.Timestamp
    end: pd.Timestamp
    calendar: "TradingCalendar"
    log: Callable[[str], None] = field(default=lambda _msg: None)

    def sessions(self) -> pd.DatetimeIndex:
        return self.calendar.sessions(self.start, self.end)


class Strategy(ABC):
    """策略基类。

    子类只需要实现 `on_bar()`，返回一串 `Order`。返回空列表表示什么都不做。

    下单用**目标权重**而不是股数：

        return [Order.target_weight("沪深300ETF", 0.5)]

    这比"买 N 股"稳定得多——净值涨了不用重算股数，换标的也不用重推算术。
    旧代码那 40 行"空仓 / 换股 / 继续持有"三分支因此收敛成一句。
    """

    #: 人类可读的名字，用于报告与日志。
    name: str = "strategy"

    # 在看到任何回测期行情之前确定的建仓意图，只在首次可交易的开盘提交一次。
    opening_orders: tuple[Order, ...] = ()

    def __init__(self, codes: Sequence[str], **params) -> None:
        if not codes:
            raise ValueError("策略至少要有一个标的")
        self.codes: tuple[str, ...] = tuple(codes)
        self.params: dict = dict(params)

    # ------------------------------------------------------------ 生命周期

    def on_start(self, ctx: RunContext) -> None:
        """回测开始前调用一次。适合做一次性校验或预热。"""

    @abstractmethod
    def on_bar(self, ctx: MarketSlice) -> list[Order]:
        """每个交易日调用一次，返回当日的下单意图。"""

    def on_finish(self, ctx: RunContext) -> None:
        """回测结束后调用一次。适合落盘诊断信息。"""

    # ------------------------------------------------------------ 辅助

    def describe(self) -> str:
        """一行摘要，写进报告的自检块。"""
        params = ", ".join(f"{k}={v}" for k, v in sorted(self.params.items()))
        head = f"{self.name}({', '.join(self.codes)}"
        return f"{head}{', ' + params if params else ''})"

    def __repr__(self) -> str:
        return f"{type(self).__name__}(codes={list(self.codes)}, params={self.params})"
