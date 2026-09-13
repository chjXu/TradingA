"""组合层：持仓、账户、成本。

这一层回答"钱和仓位现在是什么状态"，不回答"下一步该做什么"——
后者是策略层的职责，两者的边界就是 `Portfolio`（可写，引擎持有）
与 `PortfolioView`（只读，交给策略）的区别。

>>> from quant.portfolio import Portfolio, CostModel
>>> p = Portfolio(initial_cash=100_000)
>>> p.equity
100000.0
"""

from __future__ import annotations

from .cost import ZERO_COST, CostBreakdown, CostModel
from .portfolio import HoldingView, Portfolio, PortfolioView
from .position import Position

__all__ = [
    "CostModel",
    "CostBreakdown",
    "ZERO_COST",
    "Position",
    "Portfolio",
    "PortfolioView",
    "HoldingView",
]
