"""一次性读取研究区间。网格与滚动窗口共享底层行情，各自创建独立游标。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from ..exceptions import DataError, NoDataError
from ..utils import normalize_date
from .base import DataSource, empty_bars, standardize_bars
from .calendar import TradingCalendar


class DailySnapshot(DataSource):
    name = "日线快照"
    freq = "d"
    fqt = 1

    def __init__(self, upstream: DataSource, frames: dict[str, pd.DataFrame]) -> None:
        self.upstream = upstream
        self._frames = frames

    def get_bars(self, code, start=None, end=None, freq="d", fqt=1) -> pd.DataFrame:
        if freq != self.freq or fqt != self.fqt:
            raise DataError("该快照只提供前复权日线。")
        frame = self._frames.get(code)
        if frame is None or frame.empty:
            raise NoDataError(f"{code} 没有可用行情")
        return frame.loc[start:end].copy()


@dataclass(frozen=True)
class Sample:
    source: DailySnapshot
    sessions: pd.DatetimeIndex
    notes: tuple[str, ...]


def prepare_sample(upstream: DataSource, codes: Sequence[str], benchmark: str | None,
                   start, end, *, warmup: int, common_start: bool) -> Sample:
    start, end = normalize_date(start), normalize_date(end)
    lo = TradingCalendar().prev_session(start, warmup) if warmup else start
    universe = [*codes, *([benchmark] if benchmark else [])]
    panel = upstream.get_panel(universe, start=lo, end=end)
    frames = {}
    union = pd.DatetimeIndex([])
    common = None
    notes = []
    for code in universe:
        raw = panel.get(code)
        if raw is None or raw.empty:
            frame = empty_bars()
        else:
            frame = standardize_bars(raw, code).loc[lo:end].copy()
            prices = frame[["open", "high", "low", "close"]]
            invalid = (~np.isfinite(prices) | (prices <= 0)).any(axis=1)
            invalid |= (frame.high < prices.max(axis=1)) | (frame.low > prices.min(axis=1))
            invalid |= (frame.volume < 0) | ~np.isfinite(frame.volume)
            if invalid.any():
                day = invalid[invalid].index[0]
                raise DataError(f"{code} 在 {day:%Y-%m-%d} 的价格或成交量异常，请检查数据源。")
        frames[code] = frame
        if code == benchmark:
            continue
        dates = frame.loc[start:end].index
        union = union.union(dates)
        common = dates if common is None else common.intersection(dates)
    if union.empty:
        raise NoDataError("回测区间内没有可用的标的行情。")
    if common_start:
        if common is None or common.empty:
            raise NoDataError("找不到所有标的都有报价的起始日，请调整标的或区间。")
        if common[0] > union[0]:
            notes.append(f"首个共同报价日为 {common[0]:%Y-%m-%d}，此前不计入绩效。")
        union = union[union >= common[0]]
    if len(union) < 2:
        raise NoDataError("有效区间少于两个交易日。")
    if union[-1] < end:
        notes.append(f"最后一个有行情的交易日为 {union[-1]:%Y-%m-%d}，请求截止 {end:%Y-%m-%d}。")
    return Sample(DailySnapshot(upstream, frames), union, tuple(notes))
