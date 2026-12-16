"""数据门户与前视防护。

旧代码的前视偏差不是"某一行写错了"，而是**架构上没有任何东西阻止它**：
`MomentumStrategy.backtest()` 在 `date` 这一天读 `df['close'].loc[:date]` 算出信号，
转头就假设按同一天的开盘价成交。当日开盘发生在收盘之前，这个信息在决策时刻
根本不存在。这类错误靠人眼审代码是抓不住的——因为它看起来完全正常。

这里的做法是让它在物理上不可能发生：

1. `DataPortal` 持有全量数据，但**只肯开放到自己的游标**。游标只前进不后退。
2. 策略拿到的是 `HistoryView`，它对每个标的都做 `[:current]` 切片，
   未来数据根本不进入策略可见的内存。
3. 任何越界请求（比如引擎自己写错）会撞上 `LookaheadError`，而不是静默返回未来数据。

配套的 `tests/test_no_lookahead.py` 用"投毒"法验证：把 cut 之后的 bar 全乘以 100，
cut 之前的净值曲线必须逐点不变。两者合起来，前视偏差从"靠自觉"变成"CI 拦得住"。
"""

from __future__ import annotations

from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from ..exceptions import LookaheadError, NoDataError
from ..utils import normalize_date
from .base import DataSource, empty_bars, standardize_bars
from .calendar import TradingCalendar
from .fingerprint import fingerprint_frames

__all__ = ["HistoryView", "DataPortal"]


class HistoryView:
    """截至某一时刻的历史数据视图。

    策略只能通过这个对象访问历史。所有访问都经过 `DataPortal` 的游标检查，
    拿不到 `current` 之后的任何一行。
    """

    __slots__ = ("_portal", "_current", "_cache")

    def __init__(self, portal: "DataPortal", current: pd.Timestamp) -> None:
        self._portal = portal
        self._current = current
        self._cache: dict[str, pd.DataFrame] = {}

    # ------------------------------------------------------------ 元信息

    @property
    def current(self) -> pd.Timestamp:
        return self._current

    @property
    def codes(self) -> tuple[str, ...]:
        return self._portal.codes

    # ------------------------------------------------------------ 取数

    def has(self, code: str) -> bool:
        """该标的**截至当前**是否有任何数据（未上市或全被停牌则为 False）。"""
        return len(self._frame(code)) > 0

    def bar(self, code: str) -> pd.Series | None:
        """当前交易日的 bar；当天没有成交（停牌）时返回 None。"""
        frame = self._frame(code)
        if len(frame) == 0 or frame.index[-1] != self._current:
            return None
        return frame.iloc[-1]

    def frame(self, code: str, n: int | None = None) -> pd.DataFrame:
        """截至当前的历史行情，可选只取最近 n 行。"""
        frame = self._frame(code)
        return frame if n is None else frame.iloc[-n:]

    def close(self, code: str, n: int | None = None) -> pd.Series:
        """截至当前的收盘价序列。"""
        frame = self._frame(code)
        series = frame["close"]
        return series if n is None else series.iloc[-n:]

    def closes(self, codes: Sequence[str], n: int | None = None) -> pd.DataFrame:
        """多标的收盘价对齐成宽表。缺失值不填充——填充口径应由策略自己决定。"""
        data = {}
        for code in codes:
            series = self.close(code, n=n)
            if len(series):
                data[code] = series
        if not data:
            return pd.DataFrame()
        return pd.DataFrame(data)

    def latest(self, code: str) -> float:
        """最新收盘价。无数据时抛 `NoDataError`。"""
        series = self.close(code)
        if len(series) == 0:
            raise NoDataError(f"{code} 截至 {self._current.date()} 还没有任何数据")
        return float(series.iloc[-1])

    def __len__(self) -> int:
        return len(self._frame(self._portal.codes[0])) if self._portal.codes else 0

    def __repr__(self) -> str:
        return f"HistoryView(as_of={self._current.date()}, codes={len(self._portal.codes)})"

    # ------------------------------------------------------------ 内部

    def _frame(self, code: str) -> pd.DataFrame:
        cached = self._cache.get(code)
        if cached is None:
            cached = self._portal.slice_upto(code, self._current)
            self._cache[code] = cached
        return cached


class DataPortal:
    """引擎与数据源之间的中间层：预取全量数据、推进游标、产出 `HistoryView`。

    游标 (`cursor`) 是防前视的核心。它只被 `advance()` 推着往前走，
    任何要求 `cursor` 之后数据的请求都会抛 `LookaheadError`。
    """

    def __init__(
        self,
        source: DataSource,
        codes: Sequence[str],
        calendar: TradingCalendar,
        start,
        end,
        warmup: int | object = 0,
    ) -> None:
        if not codes:
            raise ValueError("codes 不能为空")

        self.source = source
        self.codes: tuple[str, ...] = tuple(codes)
        self.calendar = calendar
        self.start = normalize_date(start)
        self.end = normalize_date(end)
        self.sessions = calendar.sessions(self.start, self.end)
        if len(self.sessions) == 0:
            raise NoDataError(f"{self.start.date()} ~ {self.end.date()} 内没有交易日")

        # 预热窗口：取数区间向前扩，但**主循环仍然只跑 start..end**。
        # 没有它的话，20 日动量策略要等到第 20 个交易日才可能建仓，
        # 前面那段现金空转会被误读成"策略保守"。
        self.data_start = self._resolve_data_start(warmup)

        # 一次性预取全量数据。区间外的部分也留着，方便算指标时用预热窗口。
        try:
            panel = source.get_panel(
                self.codes, start=self.data_start, end=self.end,
            )
        except NoDataError:
            # 兼容旧的批量适配器：某个代码无数据时可能让整批抛
            # `NoDataError`。重新逐只取，保留其他标的的有效行情。
            panel = {}
            for code in self.codes:
                try:
                    panel[code] = source.get_bars(
                        code, start=self.data_start, end=self.end,
                    )
                except NoDataError:
                    panel[code] = empty_bars()

        self._frames: dict[str, pd.DataFrame] = {}
        for code in self.codes:
            frame = panel.get(code)
            if frame is None or frame.empty:
                self._frames[code] = empty_bars()
                continue
            try:
                self._frames[code] = standardize_bars(frame, code)
            except NoDataError:
                # 尚未上市的标的（例如跨境 ETF）允许缺席——旧代码里
                # "纳指科技ETF 要从 2023-09-18 才有数据"就是这种情况。
                self._frames[code] = empty_bars()

        # 在策略首次读到历史前保存输入指纹，确保凭证描述的是引擎实际载入的快照。
        self._data_fingerprint: str | None = fingerprint_frames(self._frames)
        self._cursor: pd.Timestamp | None = None
        self._view: HistoryView | None = None

    def _resolve_data_start(self, warmup) -> pd.Timestamp:
        """把 `warmup`（交易日数或日期）解析成取数起点。"""
        if not warmup:
            return self.start
        if isinstance(warmup, int):
            if warmup <= 0:
                return self.start
            try:
                return self.calendar.prev_session(self.start, warmup)
            except (IndexError, ValueError):
                # 日历走不到那么早（并集日历的边界），就用已有的最早一天。
                return self.start
        candidate = normalize_date(warmup)
        return min(candidate, self.start)

    # ------------------------------------------------------------ 游标

    @property
    def cursor(self) -> pd.Timestamp | None:
        """当前时刻。`None` 表示还没开始推进。"""
        return self._cursor

    def advance(self, dt) -> HistoryView:
        """把游标推到 `dt`，返回该时刻的历史视图。

        游标**只能前进**。回退会抛 `LookaheadError`——合法的回测不需要时间倒流，
        而允许回退就等于给前视偏差开了后门。
        """
        ts = normalize_date(dt)
        if self._cursor is not None and ts < self._cursor:
            raise LookaheadError(
                f"游标不能回退：当前 {self._cursor.date()}，试图退到 {ts.date()}"
            )
        self._cursor = ts
        self._view = HistoryView(self, ts)
        return self._view

    def view(self) -> HistoryView:
        if self._view is None:
            raise RuntimeError("请先调用 advance(dt) 再取视图")
        return self._view

    # ------------------------------------------------------------ 取数

    def slice_upto(self, code: str, upto) -> pd.DataFrame:
        """取该标的截至 `upto`（含）的全部历史。

        这是全框架唯一一处"可能拿到未来数据"的地方，所以检查放在这里：
        任何越过游标的请求立刻抛错，而不是安静地返回。
        """
        ts = normalize_date(upto)
        if self._cursor is not None and ts > self._cursor:
            raise LookaheadError(
                f"请求 {code} 截至 {ts.date()} 的数据，但当前时刻只有 "
                f"{self._cursor.date()}——这是前视偏差"
            )
        frame = self._frames.get(code)
        if frame is None or len(frame) == 0:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"],
                                index=pd.DatetimeIndex([]))
        # searchsorted('right') 得到"<= ts 的元素个数"，正好是切片右边界。
        pos = int(np.searchsorted(frame.index.values, np.datetime64(ts), side="right"))
        return frame.iloc[:pos]

    def raw(self, code: str) -> pd.DataFrame:
        """全量数据（含未来）。**仅供引擎撮合与绩效计算使用**，策略不得调用。

        刻意不走游标检查，因为撮合必须知道 T+1 的开盘价。把它命名为 `raw`
        是为了在代码审查里一眼看出"这里碰了全量数据"。
        """
        frame = self._frames.get(code)
        return frame if frame is not None else pd.DataFrame()

    def bar_on(self, dt, code: str) -> pd.Series | None:
        """取某日 bar，用于撮合定价。不属于策略可见接口。"""
        frame = self._frames.get(code)
        if frame is None or len(frame) == 0:
            return None
        ts = normalize_date(dt)
        pos = int(np.searchsorted(frame.index.values, np.datetime64(ts), side="left"))
        if pos >= len(frame) or frame.index[pos] != ts:
            return None
        return frame.iloc[pos]

    def next_session(self, dt) -> pd.Timestamp | None:
        """`dt` 之后的下一个交易日；已是最后一个则返回 None。"""
        ts = normalize_date(dt)
        pos = int(np.searchsorted(self.sessions.values, np.datetime64(ts), side="right"))
        return self.sessions[pos] if pos < len(self.sessions) else None

    def available_codes(self) -> list[str]:
        """至少有一天数据的标的。"""
        return [c for c in self.codes if len(self._frames.get(c, ())) > 0]

    def data_fingerprint(self) -> str:
        """已标准化行情快照的 SHA-256；不含路径、缓存状态或网络响应顺序。"""
        if self._data_fingerprint is None:
            self._data_fingerprint = fingerprint_frames(self._frames)
        return self._data_fingerprint

    def data_coverage(self) -> list[dict[str, object]]:
        """按标的汇总实际读入的数据范围，供运行凭证和审计页面使用。"""
        coverage = []
        for code in self.codes:
            frame = self._frames.get(code)
            if frame is None or frame.empty:
                coverage.append({
                    "code": code,
                    "bars": 0,
                    "test_period_bars": 0,
                    "first_bar": None,
                    "last_bar": None,
                    "zero_volume_bars": 0,
                })
                continue
            tested = frame.loc[(frame.index >= self.start) & (frame.index <= self.end)]
            coverage.append({
                "code": code,
                "bars": len(frame),
                "test_period_bars": len(tested),
                "first_bar": frame.index[0].date().isoformat(),
                "last_bar": frame.index[-1].date().isoformat(),
                "zero_volume_bars": int((frame["volume"] <= 0).sum()),
            })
        return coverage

    def __repr__(self) -> str:
        cursor = self._cursor.date() if self._cursor is not None else "未开始"
        return (f"DataPortal(codes={len(self.codes)}, "
                f"sessions={len(self.sessions)}, cursor={cursor})")
