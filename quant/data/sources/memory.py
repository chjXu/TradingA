"""内存数据源：手工构造的极小数据集，用于单元测试。

单元测试要的是**能手算的期望值**。三只标的 × 二十个交易日，每一行的价格
都写死在测试里，断言失败时能一眼看出是哪一行的哪一步算错了，
而不是对着 1200 根随机 K 线猜。
"""

from __future__ import annotations

from typing import Mapping, Sequence

import pandas as pd

from ...exceptions import NoDataError
from ...utils import normalize_date
from ..base import DataSource, standardize_bars

__all__ = ["MemorySource"]


class MemorySource(DataSource):
    """把已经存在于内存里的 DataFrame 包装成 `DataSource`。

    >>> import pandas as pd
    >>> idx = pd.to_datetime(["2024-01-02", "2024-01-03"])
    >>> df = pd.DataFrame({"open": [1.0, 2.0], "high": [1.1, 2.1],
    ...                    "low": [0.9, 1.9], "close": [1.0, 2.0],
    ...                    "volume": [100, 200]}, index=idx)
    >>> src = MemorySource({"TEST": df})
    >>> len(src.get_bars("TEST"))
    2
    """

    name = "memory"

    def __init__(self, frames: Mapping[str, pd.DataFrame]) -> None:
        if not frames:
            raise ValueError("frames 不能为空")
        # 统一规整一遍，保证测试喂进来的数据与真实数据源同形态。
        self._frames = {
            str(code): standardize_bars(frame, str(code))
            for code, frame in frames.items()
        }
        self.codes = list(self._frames)
        # 与 SyntheticSource 保持同一套属性，引擎才能统一地取默认回测区间。
        union = self._frames[self.codes[0]].index
        for code in self.codes[1:]:
            union = union.union(self._frames[code].index)
        self.start = union[0]
        self.end = union[-1]

    @classmethod
    def from_rows(
        cls,
        rows: Mapping[str, Sequence[Mapping]],
        date_key: str = "date",
    ) -> "MemorySource":
        """从"记录列表"构造，写测试时比手搓 DataFrame 更省事。

        >>> src = MemorySource.from_rows({"A": [
        ...     {"date": "2024-01-02", "open": 10, "high": 11, "low": 9, "close": 10, "volume": 1},
        ...     {"date": "2024-01-03", "open": 10, "high": 12, "low": 10, "close": 12, "volume": 1},
        ... ]})
        >>> src.get_bars("A")["close"].tolist()
        [10.0, 12.0]
        """
        frames = {}
        for code, records in rows.items():
            frame = pd.DataFrame(list(records))
            if date_key not in frame.columns:
                raise ValueError(f"{code} 的记录缺少 {date_key!r} 字段")
            frame[date_key] = [normalize_date(v) for v in frame[date_key]]
            frames[code] = frame.set_index(date_key)
        return cls(frames)

    def get_bars(self, code: str, start=None, end=None, freq: str = "d", fqt: int = 1):
        if code not in self._frames:
            raise NoDataError(f"内存数据源没有标的 {code!r}，现有：{self.codes}")
        frame = self._frames[code]
        if start is not None:
            frame = frame[frame.index >= normalize_date(start)]
        if end is not None:
            frame = frame[frame.index <= normalize_date(end)]
        if len(frame) == 0:
            raise NoDataError(f"{code} 在 {start} ~ {end} 区间内没有数据")
        return frame.copy()

    def list_symbols(self, market: str = "沪深A") -> pd.DataFrame:
        return pd.DataFrame({"code": self.codes, "name": self.codes})
