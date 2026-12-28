"""策略层。

写一个新策略只需要继承 `Strategy` 并实现 `on_bar()`，返回一串目标权重订单：

    class MyStrategy(Strategy):
        def on_bar(self, ctx):
            if ctx.weight("沪深300ETF") < 0.5:
                return [Order.target_weight("沪深300ETF", 0.5)]
            return []

成本、整手、涨跌停、T+1、资金约束都不需要在这里出现——那是 `Broker` 的事。
"""

from __future__ import annotations

from .base import MarketSlice, RunContext, Strategy
from .buy_and_hold import BuyAndHold, EqualWeight
from .diversification import Diversification
from .momentum import GrowthMomentum, ManagedMomentum, MomentumStrategy, StableMomentum
from .trend_rotation import TrendRotation
from .vix_sp500 import BalancedVix, ExtremePanicVix, VixSP500, VixThreshold
from .periodic_rebalance import CYCLES, RebalanceRule
from .registry import available, build, register

__all__ = [
    "Strategy",
    "MarketSlice",
    "RunContext",
    "BuyAndHold",
    "EqualWeight",
    "MomentumStrategy",
    "ManagedMomentum",
    "GrowthMomentum",
    "StableMomentum",
    "TrendRotation",
    "VixSP500",
    "VixThreshold",
    "ExtremePanicVix",
    "BalancedVix",
    "Diversification",
    "RebalanceRule",
    "CYCLES",
    "register",
    "build",
    "available",
]
