"""数据层：数据源抽象、标的识别、交易日历、前视防护。

依赖方向是单向的：本包只依赖 `quant.exceptions` 与 `quant.utils`，
**不依赖** backtest/strategy/portfolio 中的任何东西。数据源实现
（qstock、CSV、合成、内存）全部藏在 `sources` 与 `synthetic` 里，
通过 `DataSource` 接口与上层解耦。
"""

from .base import DataSource, standardize_bars
from .cache import DEFAULT_CACHE_ROOT, DiskBarCache
from .calendar import (
    A_SHARE_HOLIDAYS,
    PUBLISHED_SESSION_COUNTS,
    TradingCalendar,
    latest_closed_session,
    make_calendar,
)
from .instrument import AssetClass, Instrument
from .portal import DataPortal, HistoryView
from .sources.web_source import HttpQuoteSource
from .synthetic import SyntheticConfig, SyntheticSource

__all__ = [
    # 接口
    "DataSource",
    "standardize_bars",
    # 真实行情（标准库实现，不依赖任何 SDK）
    "HttpQuoteSource",
    # 真实行情的落盘缓存（装饰器，包住上面那条）
    "DiskBarCache",
    "DEFAULT_CACHE_ROOT",
    # 标的
    "AssetClass",
    "Instrument",
    # 日历
    "TradingCalendar",
    "make_calendar",
    "latest_closed_session",
    "A_SHARE_HOLIDAYS",
    "PUBLISHED_SESSION_COUNTS",
    # 前视防护
    "DataPortal",
    "HistoryView",
    # 合成数据
    "SyntheticSource",
    "SyntheticConfig",
]
