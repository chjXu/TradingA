"""公共工具：日期归一化与日历网格。

旧代码最反复出问题的就是日期。`API.get_data` 要 qstock 的紧凑格式 `'20250101'`，
策略内部又全程 `strftime('%Y-%m-%d')`，两边混用导致过至少一个静默 bug：
`Diversification.run` 拿 `'%Y-%m-%d'` 格式的 `date_str` 去和调用方传入的
`'20200101'` 做**字符串相等**比较，首日分支因此永远不触发。

这里的策略是：**只在边界处归一化一次**，框架内部一律 `pd.Timestamp`，
对外调数据源时再显式转成 qstock 格式。
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Union

import numpy as np
import pandas as pd

from .exceptions import DateFormatError

__all__ = [
    "DateLike",
    "normalize_date",
    "to_compact",
    "natural_days",
    "as_date_index",
]

DateLike = Union[str, int, date, datetime, pd.Timestamp, np.datetime64]

# 按"最可能先命中"的顺序排列。'%Y%m%d' 放最前，因为 qstock 用这个格式。
_DATE_FORMATS = ("%Y%m%d", "%Y-%m-%d", "%Y/%m/%d", "%Y.%m.%d", "%Y-%m", "%Y%m")


def normalize_date(value: DateLike) -> pd.Timestamp:
    """把任意常见日期表示统一成归零到午夜的 `pd.Timestamp`。

    >>> normalize_date('20200101') == normalize_date('2020-01-01')
    True
    """
    if isinstance(value, pd.Timestamp):
        return value.normalize()

    # datetime 是 date 的子类，这里不需要分开处理。
    if isinstance(value, date):
        return pd.Timestamp(value).normalize()

    if isinstance(value, np.datetime64):
        return pd.Timestamp(value).normalize()

    # bool 是 int 的子类，得先挡掉，否则 True 会被当成 1 去解析。
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        value = str(int(value))

    if isinstance(value, str):
        text = value.strip()
        for fmt in _DATE_FORMATS:
            try:
                return pd.Timestamp(datetime.strptime(text, fmt)).normalize()
            except ValueError:
                continue
        raise DateFormatError(
            f"无法解析日期 {value!r}，支持的格式：{', '.join(_DATE_FORMATS)}"
        )

    raise DateFormatError(f"不支持的日期类型 {type(value).__name__}: {value!r}")


def to_compact(value: DateLike) -> str:
    """转成 qstock 需要的紧凑格式 `'20250101'`。

    只在调用外部数据源的边界上使用；框架内部不要用它做比较。
    """
    return normalize_date(value).strftime("%Y%m%d")


def natural_days(start: DateLike, end: DateLike) -> pd.DatetimeIndex:
    """闭区间内的**每一个自然日**，含周末与节假日。

    旧代码用 `pd.date_range(start, end, freq='D')` 逐自然日推进，非交易日
    沿用前一日净值。CLAUDE.md 要求保留这个行为，因为它保证策略净值曲线与
    基准曲线落在同一个日期网格上。本框架的做法是：引擎内部只跑交易日，
    最后由这个函数生成自然日网格，用 `reindex(...).ffill()` 对齐输出。
    """
    start_ts, end_ts = normalize_date(start), normalize_date(end)
    if start_ts > end_ts:
        raise ValueError(f"起始日期 {start_ts.date()} 晚于结束日期 {end_ts.date()}")
    return pd.date_range(start_ts, end_ts, freq="D")


def as_date_index(index) -> pd.DatetimeIndex:
    """把任意索引安全地转成归零后的 `DatetimeIndex`。

    行情数据的索引有时是 `DatetimeIndex`，有时是字符串——qstock 在不同接口
    上并不一致。统一在这里处理，避免 `'2025-01-02' not in df.index` 那种
    拿字符串比 `DatetimeIndex` 却恒为 True 的静默失效。
    """
    if isinstance(index, pd.DatetimeIndex):
        return index.normalize()
    return pd.DatetimeIndex([normalize_date(v) for v in index])
