"""按顺序回退的通道容器：**qstock 优先，不行就换下一个**。

## 为什么需要这一层

`HttpQuoteSource` 内部已经有一套"腾讯→新浪"的回退（`web_source.py:406`）。
但那两个是**同一族**通道——都是本仓库自己写的 stdlib HTTP，共用
`QuoteTransport` 协议和 `standardize_bars`。

qstock 是另一族：它是个 SDK，自己封装了接口与列名（见 `qstock_source.py`）。
要把它排在腾讯前面，需要一层**比 `QuoteTransport` 更高**的抽象，
也就是这个类——内层退化成完整的 `DataSource`，于是 `QstockSource` 原样复用，
`_strip()` / 中文列名 / `code` 列拆表那些都不用重写一遍。

于是实际链路是：

    qstock  ──失败──▶  HttpQuoteSource ──失败──▶  （它自己再退到新浪）

## 本机的实际情况（2026-09-13 实测，见 `qstock_source.py` 顶部）

东财行情域名被 RST，而 `import qstock` 自己就联网 —— 所以第一条**每次都
不可用**，实际走的仍是腾讯。这不是降级失败，正是这个类存在的意义：
换到东财可达的机器上，qstock 那一格就会自己生效，代码不用改。

## 回退的判据

只认 `DataSourceUnavailable` / `DataError` / `NoDataError` 三种，**其余异常
一律放行**：`KeyError` 那种是框架 bug，需要一个完整调用栈，而不是被这里
翻译成"换个通道再试试"——那会把一个真 bug 藏成一次偶发的取数失败。
"""

from __future__ import annotations

from typing import Mapping, Sequence

import pandas as pd

from ...exceptions import DataError, DataSourceUnavailable, NoDataError
from ..base import DataSource, empty_bars, raise_all_channels_failed, standardize_bars

__all__ = ["FallbackSource"]

#: 可以触发回退的异常。★ 顺序无关，都是 `DataError` 的兄弟类。
_FALLBACK_ON = (DataSourceUnavailable, DataError, NoDataError)

#: 回退时要跳过的异常 = 上面三种 + "这个源**根本不支持**这个能力"。
#:
#: ★ `NotImplementedError` 这一条是**必需**的，不是保险。`DataSource` 给
#: `list_symbols` / `index_members` 留了个抛 `NotImplementedError` 的**桩**，
#: 于是 `hasattr(inner, "list_symbols")` 对**每一个**子类都为真——包括
#: 根本没实现它的 `QstockSource`。漏掉这一条，回退会停在第一个"嘴上说支持、
#: 一调就抛"的源上，后面真正支持的那条轮不到（实测：新浪的整市场名单
#: 就是这么被 qstock 挡在外面的）。
_SKIP_ON = _FALLBACK_ON + (NotImplementedError,)


class FallbackSource(DataSource):
    """一串数据源，按顺序试，第一个成功的说了算。

    ★ 它把"这次到底是谁给的数据"记在 `last_source` / `last_transport` 上。
    后者这个名字是有意的：`data/cache.py:242` 就是从上游的 `last_transport`
    读通道名写进缓存元数据的，所以回退这一层插进去之后，**缓存里记的仍然是
    真正取数的那条通道**，而不是笼统的 "fallback"。
    """

    name = "fallback"

    def __init__(self, sources: Sequence[DataSource]) -> None:
        self.sources = tuple(sources)
        if not self.sources:
            raise ValueError("至少要有一个数据源")
        #: 最近一次取数真正用上的那个内层源的名字。
        self.last_source: str | None = None
        #: 同一次取数里那条源实际用的通道（腾讯 / 新浪 / qstock…）。
        self.last_transport: str | None = None
        #: 要给用户看的话——目前只有"某条通道跳过"这一类。
        self.notes: list[str] = []

    def get_bars(self, code: str, start=None, end=None,
                 freq: str = "d", fqt: int = 1) -> pd.DataFrame:
        self.last_source = None
        self.last_transport = None
        self.notes = []

        failures: list[tuple[str, Exception]] = []
        for inner in self.sources:
            label = getattr(inner, "name", type(inner).__name__)
            try:
                bars = inner.get_bars(code, start=start, end=end, freq=freq, fqt=fqt)
            except _FALLBACK_ON as exc:
                failures.append((label, exc))
                if not isinstance(exc, NoDataError):
                    # ★ 一律记下来。用户看到的"为什么不是 qstock"的答案就在
                    #   这一行里——没有它，界面只会显示"用的是腾讯"，
                    #   而没人知道 qstock 那条为什么没走。
                    self.notes.append(f"{label} 通道不可用，已跳过：{exc}")
                continue

            self.last_source = label
            self.last_transport = getattr(inner, "last_transport", None) or label
            self.notes.extend(getattr(inner, "notes", None) or ())
            return bars

        raise_all_channels_failed(code, failures)

    def get_panel(self, codes, start=None, end=None, freq="d", fqt=1):
        """优先批量取数，再只为缺失代码尝试下一个通道。

        qstock 支持 `get_data(code_list=...)`，多标的回测因此可以一次请求；
        某个代码无数据时仍会单独回退，不会拖掉同批其他标的。
        """
        requested = list(dict.fromkeys(str(code) for code in codes))
        self.last_source = None
        self.last_transport = None
        self.notes = []
        if not requested:
            return {}

        panel: dict[str, pd.DataFrame] = {}
        failures: dict[str, list[tuple[str, Exception]]] = {
            code: [] for code in requested
        }
        sources_used: dict[str, str] = {}
        transports_used: dict[str, str] = {}
        remaining = list(requested)

        for inner in self.sources:
            if not remaining:
                break
            label = getattr(inner, "name", type(inner).__name__)
            try:
                batch = inner.get_panel(
                    remaining, start=start, end=end, freq=freq, fqt=fqt,
                )
            except _SKIP_ON as exc:
                for code in remaining:
                    failures[code].append((label, exc))
                if not isinstance(exc, NoDataError):
                    self.notes.append(f"{label} 通道不可用，已跳过：{exc}")
                continue

            if not isinstance(batch, Mapping):
                raise TypeError(
                    f"{label}.get_panel() 应返回代码到行情表的映射，"
                    f"实际是 {type(batch).__name__}"
                )

            transport = getattr(inner, "last_transport", None) or label
            for code in remaining:
                frame = batch.get(code)
                try:
                    if frame is None or frame.empty:
                        raise NoDataError(f"{code} 在 {start} ~ {end} 没有行情")
                    panel[code] = standardize_bars(frame, code)
                except _SKIP_ON as exc:
                    failures[code].append((label, exc))
                    if not isinstance(exc, NoDataError):
                        self.notes.append(f"{label} 通道的 {code} 数据不可用，已跳过：{exc}")
                    continue
                sources_used[code] = label
                transports_used[code] = transport

            remaining = [code for code in remaining if code not in panel]
            self.notes.extend(getattr(inner, "notes", None) or ())

        for code in remaining:
            code_failures = failures[code]
            if any(not isinstance(exc, NoDataError) for _, exc in code_failures):
                raise_all_channels_failed(code, code_failures)
            panel[code] = empty_bars()

        used_sources = list(dict.fromkeys(sources_used.values()))
        used_transports = list(dict.fromkeys(transports_used.values()))
        self.last_source = used_sources[0] if len(used_sources) == 1 else (
            "mixed" if used_sources else None
        )
        self.last_transport = " + ".join(used_transports) if used_transports else None
        return panel

    def list_symbols(self, market: str = "沪深A") -> pd.DataFrame:
        """名字搜索：用**第一条支持它**的源——这类请求与行情是两回事，
        没有必要为它跑一遍回退（qstock 不可用时腾讯的搜索接口照样好使）。

        ★ 判据是 `_SKIP_ON` 而不是 `_FALLBACK_ON`：不支持的源要**跳过去**，
        而不是把 `NotImplementedError` 抛给调用方。见 `_SKIP_ON` 的注释。
        """
        for inner in self.sources:
            if hasattr(inner, "list_symbols"):
                try:
                    return inner.list_symbols(market)
                except _SKIP_ON:
                    continue
        raise NotImplementedError(f"{type(self).__name__} 的各个通道都不支持 list_symbols")

    def index_members(self, index: str = "hs300") -> pd.DataFrame:
        """同 `list_symbols`。"""
        for inner in self.sources:
            if hasattr(inner, "index_members"):
                try:
                    return inner.index_members(index)
                except _SKIP_ON:
                    continue
        raise NotImplementedError(f"{type(self).__name__} 的各个通道都不支持 index_members")

    def __repr__(self) -> str:
        return f"FallbackSource({[getattr(s, 'name', type(s).__name__) for s in self.sources]})"
