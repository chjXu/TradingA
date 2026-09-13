"""共享测试夹具。

原则：**单元测试用手算得来的小数集，集成测试才用合成大数集**。
`tiny_source` 里的每一个数字都是刻意选的整数或简单小数，断言失败时
能立刻判断是哪一步算错，而不用对着上千根随机 K 线反推。
"""

from __future__ import annotations

import pandas as pd
import pytest

from quant.data.calendar import TradingCalendar
from quant.data.sources import MemorySource
from quant.data.synthetic import SyntheticConfig, SyntheticSource

# --------------------------------------------------------------------- 日历

@pytest.fixture
def calendar() -> TradingCalendar:
    """内置 A 股节假日表的日历。"""
    return TradingCalendar()


# --------------------------------------------------------------------- 微型数据

# 三只标的、走势刻意设计成"好算"：
#   UP   每天 +1%，单调上涨，用来验证年化/夏普的解析解
#   DOWN 每天 -1%，单调下跌
#   FLAT 恒定为 10，用来验证零收益时的指标边界
TINY_ROWS = {
    "UP": [
        {"date": "2024-01-02", "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0, "volume": 1000},
        {"date": "2024-01-03", "open": 10.1, "high": 10.1, "low": 10.1, "close": 10.1, "volume": 1000},
        {"date": "2024-01-04", "open": 10.2, "high": 10.2, "low": 10.2, "close": 10.2, "volume": 1000},
        {"date": "2024-01-05", "open": 10.3, "high": 10.3, "low": 10.3, "close": 10.3, "volume": 1000},
    ],
    "DOWN": [
        {"date": "2024-01-02", "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0, "volume": 1000},
        {"date": "2024-01-03", "open": 9.9, "high": 9.9, "low": 9.9, "close": 9.9, "volume": 1000},
        {"date": "2024-01-04", "open": 9.8, "high": 9.8, "low": 9.8, "close": 9.8, "volume": 1000},
        {"date": "2024-01-05", "open": 9.7, "high": 9.7, "low": 9.7, "close": 9.7, "volume": 1000},
    ],
    "FLAT": [
        {"date": "2024-01-02", "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0, "volume": 1000},
        {"date": "2024-01-03", "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0, "volume": 1000},
        {"date": "2024-01-04", "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0, "volume": 1000},
        {"date": "2024-01-05", "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0, "volume": 1000},
    ],
}


@pytest.fixture
def tiny_source() -> MemorySource:
    return MemorySource.from_rows(TINY_ROWS)


# --------------------------------------------------------------------- 合成数据

@pytest.fixture
def synthetic_source() -> SyntheticSource:
    """中等规模的合成数据，带全套"现实的麻烦"。

    注意标的用的是真实的跨境 ETF 名称，因为 `Instrument` 会据此判定
    T+0/T+1 与涨跌幅，测试应当覆盖真实用到的标的类型。
    """
    return SyntheticSource(
        ["沪深300ETF", "纳指科技ETF", "黄金ETF基金"],
        "2021-01-01",
        "2024-12-31",
        SyntheticConfig(seed=20240101),
    )


@pytest.fixture
def clean_source() -> SyntheticSource:
    """没有停牌、没有涨跌停、没有错位上市的干净数据。

    用于那些**只关心策略语义**的测试——麻烦事留给专门的测试去覆盖，
    否则一个失败信号会同时指向五个可能原因。
    """
    return SyntheticSource(
        ["AAA", "BBB", "CCC"],
        "2022-01-01",
        "2023-12-31",
        SyntheticConfig(
            seed=7,
            listing_jitter=False,
            with_gaps=False,
            with_limits=False,
            with_zero_volume=False,
        ),
    )
