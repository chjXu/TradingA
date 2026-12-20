"""回测层：订单、仓位换算、撮合、事件循环。

分工是单向的：

    Strategy → RiskManager → Sizer → Broker → Portfolio

`Sizer` 只做算术（权重 → 股数、整手、资金缩放），`Broker` 只管规则
（涨跌停、停牌、T+1、成本、资金校验）。把两者混在一起的话，
"资金不足时该缩多少"这种问题会被成本计算和规则判断搅成一团。

`BacktestEngine` 是惰性导出的：它依赖 `quant.strategy`，而策略层又依赖
本包的 `Order`。提前导入会形成环，所以放到首次访问时再加载
（与 `quant/__init__.py` 同一套做法）。
"""

from __future__ import annotations

from .broker import Broker, TradingRules
from .manifest import BacktestSpec, RunManifest
from .order import ExecutionReport, Fill, Order, OrderKind, Rejection, Side
from .recorder import BacktestResult, Recorder
from .risk import RiskLimits
from .sizer import resolve_orders, shares_for_weight

_LAZY_EXPORTS = {
    "BacktestEngine": "quant.backtest.engine",
    "FillMode": "quant.backtest.engine",
    "WalkForward": "quant.backtest.validation",
    "walk_forward": "quant.backtest.validation",
}


def __getattr__(name: str):
    module_path = _LAZY_EXPORTS.get(name)
    if module_path is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    value = getattr(importlib.import_module(module_path), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(list(globals().keys()) + list(_LAZY_EXPORTS))


__all__ = [
    "Side",
    "Order",
    "OrderKind",
    "Fill",
    "Rejection",
    "ExecutionReport",
    "TradingRules",
    "RiskLimits",
    "Broker",
    "resolve_orders",
    "shares_for_weight",
    "BacktestResult",
    "Recorder",
    "BacktestSpec",
    "RunManifest",
    *_LAZY_EXPORTS,
]
