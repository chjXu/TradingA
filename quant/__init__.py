"""A股量化回测框架。

设计要点
--------
* **框架核心零依赖行情 SDK**。`quant.data.DataSource` 是唯一的接入口，
  qstock 只是它的一个适配器且延迟导入。
* **策略只产生意图**。`Strategy.on_bar()` 返回目标权重，成本、持仓、
  整手、T+1、涨跌停全部由引擎统一处理，策略代码里不出现这些概念。
* **前视偏差由架构拦截**，不靠人工审查：策略拿到的历史窗口在
  `HistoryView` 里被物理截断，越界读取直接抛 `LookaheadError`。

快速上手
--------
>>> from quant.data.synthetic import SyntheticSource
>>> from quant.data.calendar import TradingCalendar
>>> from quant.strategy.momentum import MomentumStrategy
>>> from quant.backtest.engine import BacktestEngine
>>> source = SyntheticSource(codes=["A", "B"], start="2020-01-01", end="2024-12-31", seed=42)
>>> result = BacktestEngine(source, MomentumStrategy(["A", "B"], days=20)).run()
>>> result.metrics["annual_return"]        # doctest: +SKIP
"""

from __future__ import annotations

__version__ = "0.1.0"

from .exceptions import (
    ConfigError,
    DataError,
    DataSourceUnavailable,
    DateFormatError,
    InsufficientCash,
    LookaheadError,
    NoDataError,
    OrderError,
    OrderRejected,
    QuantError,
)
from .utils import DateLike, as_date_index, natural_days, normalize_date, to_compact

# 上层模块（backtest/strategy/analytics/report）按需惰性导入，
# 这样 `import quant` 不必付出 matplotlib 的启动开销。
_LAZY_EXPORTS = {
    "AssetClass": "quant.data.instrument",
    "Instrument": "quant.data.instrument",
    "DataSource": "quant.data.base",
    "TradingCalendar": "quant.data.calendar",
    "make_calendar": "quant.data.calendar",
    "SyntheticSource": "quant.data.synthetic",
    "BacktestEngine": "quant.backtest.engine",
    "BacktestSpec": "quant.backtest.manifest",
    "RunManifest": "quant.backtest.manifest",
    # `BacktestResult` 与 `Recorder` 同住 `recorder` 模块——**没有**
    # `quant.backtest.result` 这个模块。惰性导出会把写错的路径藏到
    # 第一次真正取用该属性的时候，所以这类错误能一直活到线上。
    "BacktestResult": "quant.backtest.recorder",
    "Strategy": "quant.strategy.base",
    "MarketSlice": "quant.strategy.base",
    "MomentumStrategy": "quant.strategy.momentum",
    # 类名是 `Diversification`；曾经写成 `DiversificationStrategy`，
    # 同样因为惰性取值而没被发现。
    "Diversification": "quant.strategy.diversification",
    "RebalanceRule": "quant.strategy.periodic_rebalance",
    "Order": "quant.backtest.order",
    "CostModel": "quant.portfolio.cost",
    "TradingRules": "quant.backtest.broker",
    "PaperAccount": "quant.paper",
    # 绩效分析
    "summarize": "quant.analytics.summary",
    "sanity_checks": "quant.analytics.summary",
    "max_drawdown": "quant.analytics.metrics",
    "annual_return": "quant.analytics.returns",
    # UI 层里**不依赖 streamlit** 的那两个模块可以在这里导出。
    # `quant.ui.__init__` 是空文档字符串、`runner.py` 只 import 引擎与
    # schema，所以取用它们不会把 streamlit 拖进来——一旦有人往
    # `quant/ui/__init__.py` 里加了 import，这条就会变成"`import quant`
    # 顺带要求装 streamlit"，由 `tests/test_ui_runner.py` 的
    # import-skip 退化来报警。
    "RunSpec": "quant.ui.runner",
    "RunOutcome": "quant.ui.runner",
}


def __getattr__(name: str):
    module_path = _LAZY_EXPORTS.get(name)
    if module_path is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module = importlib.import_module(module_path)
    value = getattr(module, name)
    globals()[name] = value          # 缓存，后续访问不再走 __getattr__
    return value


def __dir__():
    return sorted(list(globals().keys()) + list(_LAZY_EXPORTS.keys()))


__all__ = [
    "__version__",
    # 异常
    "QuantError", "DataError", "DateFormatError", "NoDataError",
    "DataSourceUnavailable", "LookaheadError", "OrderError",
    "OrderRejected", "InsufficientCash", "ConfigError",
    # 工具
    "DateLike", "normalize_date", "to_compact", "natural_days", "as_date_index",
    # 惰性导出
    *sorted(_LAZY_EXPORTS),
]
