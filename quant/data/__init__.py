"""数据层：数据源抽象、标的识别、交易日历、前视防护。

依赖方向是单向的：本包只依赖 `quant.exceptions` 与 `quant.utils`，
**不依赖** backtest/strategy/portfolio 中的任何东西。数据源实现
（qstock、CSV、合成、内存）全部藏在 `sources` 与 `synthetic` 里，
通过 `DataSource` 接口与上层解耦。
"""

from .base import DataSource, standardize_bars
from .calendar import A_SHARE_HOLIDAYS, PUBLISHED_SESSION_COUNTS, TradingCalendar, make_calendar
from .instrument import AssetClass, Instrument
from .portal import DataPortal, HistoryView
from .synthetic import SyntheticConfig, SyntheticSource

__all__ = [
    # 接口
    "DataSource",
    "standardize_bars",
    # 标的
    "AssetClass",
    "Instrument",
    # 日历
    "TradingCalendar",
    "make_calendar",
    "A_SHARE_HOLIDAYS",
    "PUBLISHED_SESSION_COUNTS",
    # 前视防护
    "DataPortal",
    "HistoryView",
    # 合成数据
    "SyntheticSource",
    "SyntheticConfig",
]
