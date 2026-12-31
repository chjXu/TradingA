"""数据源抽象。

框架核心**不依赖任何行情 SDK**。qstock 只是 `DataSource` 的一个适配器，
装在 `sources/qstock_source.py` 里，且是延迟导入——没装 qstock 时
`import quant` 和全部离线测试都不受影响。

这么做不是为了洁癖。★ 实测（2026-09-13）更正过一次判断：qstock 与它那条
重依赖链（`pywencai` 拉 ipykernel、`py-mini-racer` 2019 年的 V8 二进制、
`sdist` 的 func-timeout 等）在本机其实**都装得动**；真正不成立的是取数——
`import qstock` 自己就会联网，而本机东财行情域名被拒（详见
`requirements-qstock.txt` 与 `sources/qstock_source.py` 顶部）。
零依赖的真实行情通道是 `sources/web_source.py`。把数据源隔离出去的收益是实打实的：
引擎、成本模型、绩效分析、参数扫描都能用合成数据在本机真实跑通并验证，
核心只依赖 numpy/pandas/matplotlib。见 `quant/data/sources/__init__.py`。

数据源的约定
------------
`get_bars` 必须返回**规整过的** DataFrame：
  * 索引：`DatetimeIndex`，已归零到午夜，升序，无重复
  * 列：至少含 open / high / low / close / volume，全为 float
统一用 `standardize_bars()` 收口，避免各家接口返回的列名、索引类型不一致
把问题带到引擎里——旧代码正是被这件事反复咬到。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable, NoReturn, Sequence

import numpy as np
import pandas as pd

from ..exceptions import DataError, NoDataError
from ..utils import normalize_date

__all__ = [
    "DataSource", "standardize_bars", "raise_all_channels_failed",
    "empty_bars", "REQUIRED_COLUMNS", "validate_bars",
]

REQUIRED_COLUMNS = ("open", "high", "low", "close", "volume")


def validate_bars(frame, *, adjusted: bool = False) -> None:
    """检查原始日线，避免聚合或生成信号时掩盖异常。"""
    if frame is None or frame.empty:
        raise ValueError("没有可显示的本地行情。")
    if not frame.index.is_monotonic_increasing or not frame.index.is_unique or frame.index.hasnans:
        raise ValueError("日线日期需要按交易日递增且不重复。")
    prices = frame[["open", "high", "low", "close"]]
    invalid = (~np.isfinite(prices).all(axis=1)
               | (prices.high < prices.max(axis=1)) | (prices.low > prices.min(axis=1))
               | ~np.isfinite(frame.volume) | (frame.volume < 0))
    # 前复权缓存可能包含低于零的早期价格；只在未复权序列上要求严格正数。
    if not adjusted:
        invalid |= (prices <= 0).any(axis=1)
    if invalid.any():
        raise ValueError(f"{frame.index[invalid][0]:%Y-%m-%d} 的开高低收或成交量异常，请检查本地缓存。")


def empty_bars() -> pd.DataFrame:
    """没有行情的标准空表，用于批量取数中的未上市/无数据标的。"""
    return pd.DataFrame(
        {column: pd.Series(dtype="float64") for column in REQUIRED_COLUMNS},
        index=pd.DatetimeIndex([]),
    )

# qstock 的部分接口返回中文列名，统一映射成英文。
_COLUMN_ALIASES = {
    "日期": "date", "时间": "date", "trade_date": "date",
    "开盘": "open", "开盘价": "open",
    "最高": "high", "最高价": "high",
    "最低": "low", "最低价": "low",
    "收盘": "close", "收盘价": "close",
    "成交量": "volume", "成交额": "amount", "成交金额": "amount",
    "涨跌幅": "pct_chg",
}


def standardize_bars(df: pd.DataFrame, code: str = "") -> pd.DataFrame:
    """把任意数据源返回的行情表规整成框架内部统一形态。

    做四件事：列名归一、索引归一、排序去重、类型定型。
    缺必需列时直接抛 `DataError`，不要让它带着半成品进引擎。
    """
    if df is None or len(df) == 0:
        raise NoDataError(f"{code or '标的'} 在给定区间内没有任何行情数据")

    frame = df.copy()

    # 先做列名归一化，再判断有没有日期列——顺序不能反。
    # 反过来的话，中文列名 '日期' 还没映射成 'date'，索引提升就找不到它，
    # 于是 DataFrame 保留默认的 0/1/2 整数索引，最后在解析日期时炸掉。
    frame.columns = [
        _COLUMN_ALIASES.get(str(c).strip(), str(c).strip().lower())
        for c in frame.columns
    ]
    # 同一列出现多个别名时保留第一个。
    frame = frame.loc[:, ~frame.columns.duplicated()]

    # 日期既可能是一列，也可能已经是索引。
    if "date" in frame.columns:
        frame = frame.set_index("date")

    try:
        frame.index = pd.DatetimeIndex(
            [normalize_date(v) for v in frame.index]
        )
    except Exception as exc:
        raise DataError(f"{code or '标的'} 的索引无法解析为日期：{exc}") from exc

    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise DataError(
            f"{code or '标的'} 缺少必需列 {missing}，实际列为 {list(frame.columns)}"
        )

    frame = frame.sort_index()
    frame = frame[~frame.index.duplicated(keep="last")]

    for col in REQUIRED_COLUMNS:
        frame[col] = pd.to_numeric(frame[col], errors="coerce").astype("float64")

    # 收盘价缺失的行没有意义，直接剔除；成交量缺失按 0 处理（可能只是未返回）。
    frame = frame.dropna(subset=["close"])
    frame["volume"] = frame["volume"].fillna(0.0)
    if len(frame) == 0:
        raise NoDataError(f"{code or '标的'} 的行情数据在清洗后为空")

    return frame


def raise_all_channels_failed(
    code: str, failures: Sequence[tuple[str, Exception]]
) -> NoReturn:
    """所有通道都失败时，抛**最说明问题的那一个**。

    全是 `NoDataError`（都返回空）→ 抛 `NoDataError`；只要有一个是硬故障
    （通道不通、响应无法解析），就抛它——那才是用户要修的东西。消息里带上
    全部通道的原因，免得用户换了个通道又撞一次。

    ★ 放在这里而不是某个源文件里：这是**"通道们全挂了怎么办"的政策**，
    `HttpQuoteSource`（腾讯 / 新浪之间）与 `FallbackSource`（qstock / 腾讯
    之间）是同一层决策，两处各写一份的话，改了一边就会有两种报错风格。
    """
    detail = "；".join(f"{name}：{exc}" for name, exc in failures) or "没有任何通道"
    hard = [(name, exc) for name, exc in failures if not isinstance(exc, NoDataError)]
    if hard:
        _, first = hard[0]
        raise type(first)(f"{code} 取数失败。所有通道的结果——{detail}") from first
    raise NoDataError(f"{code} 在所有通道里都没有行情——{detail}")


class DataSource(ABC):
    """行情数据源接口。"""

    #: 人类可读的名字，用于报告与错误信息。
    name: str = "unknown"

    # ------------------------------------------------------------ 必须实现

    @abstractmethod
    def get_bars(
        self,
        code: str,
        start=None,
        end=None,
        freq: str = "d",
        fqt: int = 1,
    ) -> pd.DataFrame:
        """取单个标的的日线行情。

        参数
        ----
        code : 标的代码或中文简称（旧代码大量使用中文名，如 '沪深300ETF'）
        start / end : 接受 '20200101'、'2020-01-01'、`pd.Timestamp` 等任意常见形式
        freq : 'd' 日线
        fqt : 复权方式，1=前复权 2=后复权 0=不复权

        返回
        ----
        规整过的 DataFrame：`DatetimeIndex` + open/high/low/close/volume。
        区间无数据时应抛 `NoDataError` 而不是返回空表。
        """

    # ------------------------------------------------------------ 可选覆写

    def get_panel(
        self,
        codes: Sequence[str],
        start=None,
        end=None,
        freq: str = "d",
        fqt: int = 1,
    ) -> dict[str, pd.DataFrame]:
        """批量取多个标的；无数据的代码映射为空表，不影响同批其他代码。

        默认逐个调用 `get_bars`，支持批量接口的数据源（如 qstock）可以覆写。
        """
        panel = {}
        for code in codes:
            try:
                panel[code] = self.get_bars(
                    code, start=start, end=end, freq=freq, fqt=fqt,
                )
            except NoDataError:
                panel[code] = empty_bars()
        return panel

    def list_symbols(self, market: str = "沪深A") -> pd.DataFrame:
        """列出某市场的全部标的（代码 + 名称）。"""
        raise NotImplementedError(f"{type(self).__name__} 暂不支持 list_symbols")

    def index_members(self, index: str = "hs300") -> pd.DataFrame:
        """列出指数成分股。"""
        raise NotImplementedError(f"{type(self).__name__} 暂不支持 index_members")

    # ------------------------------------------------------------ 通用能力

    def sessions(
        self,
        codes: Iterable[str],
        start=None,
        end=None,
    ) -> pd.DatetimeIndex:
        """取这批标的在区间内实际出现过的交易日并集。

        这是真实回测里最可靠的交易日历来源——不需要维护节假日表，
        也不可能因表过期而出错。缺数据的标的（例如尚未上市的跨境 ETF）
        自然会被并集吸收掉，与旧代码"纳指科技ETF 要从某日才有数据"的现象一致。
        """
        codes = list(codes)
        collected: list[pd.DatetimeIndex] = []
        try:
            panel = self.get_panel(codes, start=start, end=end)
        except NoDataError:
            # 兼容仍以整批 `NoDataError` 表示部分缺失的旧适配器。
            panel = {}
            for code in codes:
                try:
                    panel[code] = self.get_bars(code, start=start, end=end)
                except NoDataError:
                    continue
        for code in codes:
            bars = panel.get(code)
            if bars is not None and not bars.empty:
                collected.append(pd.DatetimeIndex(bars.index))
        if not collected:
            raise NoDataError(f"标的 {list(codes)} 在给定区间内都没有行情数据")
        union = collected[0]
        for idx in collected[1:]:
            union = union.union(idx)
        return union.sort_values()
