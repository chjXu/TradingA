"""在趋势为正的候选中比较风险调整动量，避免同时持有走势过于相似的标的。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from ..backtest.order import Order
from .base import MarketSlice, Strategy
from .periodic_rebalance import RebalanceRule


@dataclass(frozen=True)
class Candidate:
    code: str
    score: float
    returns: pd.Series
    momentum: float


class TrendRotation(Strategy):
    """趋势分散轮动。只使用截至决策日收盘的行情，未分配的份额留现金。"""

    name = "趋势分散轮动"
    trend_days = 120
    short_days = 20
    max_correlation = 0.85

    def __init__(self, codes: Sequence[str], lookback: int = 60, slots: int = 2,
                 cycle: str | None = "monthly") -> None:
        for value, lower, upper, label in ((lookback, 21, 119, "回看期"), (slots, 1, 10, "持仓名额")):
            if type(value) is not int or not lower <= value <= upper:
                raise ValueError(f"{label}须为 {lower} 至 {upper} 的整数。")
        super().__init__(codes, lookback=lookback, slots=slots, cycle=cycle)
        self.lookback = lookback
        self.slots = slots
        self.rule = RebalanceRule(cycle)

    def _candidate(self, ctx: MarketSlice, code: str, prices: pd.Series,
                   sessions: pd.DatetimeIndex) -> Candidate | None:
        bar = ctx.bar(code)
        if bar is None or not np.isfinite(bar["volume"]) or bar["volume"] <= 0:
            return None
        if len(prices) < self.trend_days or prices.index[-1] != ctx.date:
            return None
        values = prices.to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values <= 0).any():
            return None
        last = values[-1]
        momentum = last / values[-self.lookback-1] - 1
        if last <= values.mean() or last <= values[-self.short_days-1] or momentum <= 0:
            return None
        # 涨跌幅要求 N+1 个收盘。缺交易日时不把多日变化当成单日波动。
        recent = prices.iloc[-self.lookback-1:]
        if not recent.index.equals(sessions):
            return None
        returns = recent.pct_change(fill_method=None).iloc[1:]
        sigma = float(returns.std(ddof=1))
        if not np.isfinite(sigma) or sigma <= 1e-10:
            return None
        return Candidate(code, float(momentum / sigma), returns, float(momentum))

    def select(self, ctx: MarketSlice) -> list[Candidate]:
        # 回测并集日历只覆盖绩效期。预热日历从当时已知的报价构造。
        history = {code: ctx.close(code, n=self.trend_days) for code in ctx.codes}
        dates = pd.DatetimeIndex([])
        for series in history.values():
            dates = dates.union(series.index)
        if len(dates) < self.trend_days:
            return []
        sessions = dates.union(ctx.calendar.sessions(dates[-self.lookback-1], ctx.date))
        sessions = sessions[-self.lookback-1:]
        candidates = [item for code, prices in history.items()
                      if (item := self._candidate(ctx, code, prices, sessions)) is not None]
        selected: list[Candidate] = []
        for item in sorted(candidates, key=lambda obj: (-obj.score, obj.code)):
            if all(item.returns.corr(old.returns) < self.max_correlation for old in selected):
                selected.append(item)
                if len(selected) == self.slots:
                    break
        return selected

    def on_bar(self, ctx: MarketSlice) -> list[Order]:
        if not self.rule.due(ctx.date, ctx.prev_date, ctx.calendar):
            return []
        selected = self.select(ctx)
        kept = {item.code for item in selected}
        orders = [Order.clear(c, reason="未入选本期趋势组合") for c in ctx.held if c not in kept]
        for rank, item in enumerate(selected, 1):
            reason = (f"趋势排名 {rank} · {self.lookback} 日涨幅 {item.momentum:+.2%}"
                      f" · 风险调整得分 {item.score:.2f}")
            orders.append(Order.target_weight(item.code, 1 / self.slots, reason=reason))
        return orders
