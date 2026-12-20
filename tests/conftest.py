"""共享测试夹具。

原则：**单元测试用手算得来的小数集，集成测试才用合成大数集**。
`tiny_source` 里的每一个数字都是刻意选的整数或简单小数，断言失败时
能立刻判断是哪一步算错，而不用对着上千根随机 K 线反推。
"""

from __future__ import annotations

import pandas as pd
import pytest

from quant.data.base import DataSource
from quant.data.calendar import TradingCalendar
from quant.data.sources import MemorySource
from quant.data.synthetic import SyntheticConfig, SyntheticSource
from quant.exceptions import DataSourceUnavailable
from quant.ui.presets import ASSET_DEFAULT_CODES, DEFAULT_BENCHMARK, REAL_CODE_PRESETS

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


# ------------------------------------------------------- UI 的离线"真实行情"

#: 离线行情默认覆盖的代码：`REAL_CODE_PRESETS` + 默认基准。
#: 从 `presets` 里取而不是抄一份——侧栏改了默认值而这里没跟上时，
#: 症状是"某个标的静默消失"，而屏幕上看不出来。
_DEFAULT_CODES: tuple[str, ...] = (*REAL_CODE_PRESETS, DEFAULT_BENCHMARK, *ASSET_DEFAULT_CODES["ETF"])

#: 默认窗口：往前铺几年（`warmup` 与指标预热要取 `start` 之前的数），
#: 往后铺到今天之后（结束日的初值是"最近一个已收盘交易日"）。
_DEFAULT_START = "2020-06-01"
_DEFAULT_END = "2026-12-31"


class _FakeChannel(DataSource):
    """可随回测结果一同序列化的离线行情通道。"""

    name = "fake-quote"

    def __init__(self, inner):
        self.inner = inner
        self.calls = 0

    def get_bars(self, code, start=None, end=None, freq="d", fqt=1):
        self.calls += 1
        assert fqt == 1, "行情固定前复权——退到别的口径会让两次运行不可比"
        return self.inner.get_bars(code, start=start, end=end, freq=freq, fqt=fqt)


def _drop_cached_results() -> None:
    """清掉 `app._cached_run` 那一层**进程级**缓存。

    ★ `st.cache_data` 是跨 `AppTest` 实例共享的（实测：同一个进程里两条
    用例跑同一份 `RunSpec`，第二条直接拿回第一条的结果，回测根本没执行）。
    这在"只验接线"的用例里无害，但——**换上一份离线行情之后就不是了**：
    上一个用例按另一份行情算出来的 `RunOutcome` 会被原样返回，于是
    "运行真的落盘了吗"断言的是一个与本用例无关的目录，
    "拒单表里的日子在浏览页也标着吗"比的是两份不同行情的日期。

    streamlit 没装时**静默跳过**：那时 UI 用例整个不收集（见
    `test_ui_app.py` 的 `importorskip`），这里无事可做。
    """
    try:
        import streamlit as st
    except ImportError:
        return
    st.cache_data.clear()


@pytest.fixture
def make_offline_real(monkeypatch, tmp_path):
    """工厂：把界面的行情通道换成**离线**的，返回落盘缓存对象。

    ★ 只 monkeypatch `runner.real_cache` 这**一个**函数。`build_source` 走它
    拿缓存对象，于是单次回测 / 参数扫描 / 数据浏览三条路**同时**变成离线的
    ——包括 `browse.py`（它 import 的是同一个函数对象，函数体里解析的
    `real_cache` 仍然在 `runner` 的命名空间里找）。生产代码里不需要为测试
    开任何后门。

    ★ 默认的时间窗与标的（`_DEFAULT_WINDOW` / `_DEFAULT_CODES`）要能覆盖
    **侧栏的默认配置**：股票、ETF 和默认基准，以及 2022-01-01 →
    "最近一个已收盘交易日"（今天 2026 年，所以窗口要一直铺到 2026 年底）。
    少铺一个代码的话 `DataPortal` 会（正确地）把那只标的当成"尚未上市"
    静默吞掉——回测照跑，但形态与真实使用完全不同，而屏幕上看不出区别。

    需要自己造麻烦（停牌 / 一字板 / 零成交）时传一个 `inner` 源，
    或用 `MemorySource.from_rows({...})` 手写几根 bar。
    """

    # ★ 计数器必须在闭包**之前**绑定。写在 `_install` 后面虽然也能跑
    # （调用时名字已存在），但 `len(_installed)` 每次都从零开始的话，
    # 每个 root 都叫 `bars0`——两份不同的数据装进同一个目录时，第二份会
    # 命中第一份的缓存（缓存判据只认"窗口被覆盖"，不认内容）。
    _installed: list = []

    def _install(inner=None) -> "DiskBarCache":
        from quant.data.cache import DiskBarCache
        from quant.data.sources import web_source
        from quant.data.synthetic import SyntheticSource
        from quant.ui import runner

        if inner is None:
            inner = SyntheticSource(
                list(_DEFAULT_CODES), _DEFAULT_START, _DEFAULT_END
            )
        root = tmp_path / f"bars{len(_installed)}"
        _installed.append(root)
        cache = DiskBarCache(_FakeChannel(inner), root=root)
        monkeypatch.setattr(runner, "real_cache", lambda: cache)
        # ★ 名字搜索也得堵上。侧栏的代码框现在**没有表就联网查名字**
        #   （`names.resolve`——表里没有的非代码项会走一次 suggest），于是
        #   "往代码框里填了个中文"这种用例会真的发出一次请求：慢、看运气，
        #   而且和这个仓库"联网测试在收集时门控"的规矩冲突。
        #   这里把它换成一句明确的失败，而不是让它悄悄发出去。
        def _no_search(query, **kw):
            raise DataSourceUnavailable(
                "UI 测试不联网搜名字：给用例注入一张表"
                "（`names.NameTable` + `monkeypatch.setattr(names, '_TABLE', …)`），"
                "或自己 monkeypatch 掉搜索通道"
            )

        monkeypatch.setattr(web_source, "search_instruments", _no_search)
        _drop_cached_results()
        return cache

    return _install


@pytest.fixture
def offline_real(make_offline_real):
    """默认的那一份离线行情（不联网），供只关心"跑得通"的测试用。"""
    return make_offline_real()


@pytest.fixture(scope="module")
def offline_quotes(tmp_path_factory):
    """**模块级**的离线行情：一个模块装一次，多次回测共用。

    ★ 和 `make_offline_real` 的区别只有作用域。需要它是因为有些模块把
    "跑一次真回测"的结果挂在 module 作用域的 fixture 上（`test_report_tables.py`
    的 `outcome` / `churn_outcome` / `browse_data`），而 function 作用域的
    fixture **不能**被 module 作用域的 fixture 消费——那条路只能靠把每个
    fixture 都降到 function 作用域来走，代价是同一个回测被重跑十几遍。

    ★ `pytest.MonkeyPatch` 手工实例化（而不是要 `monkeypatch` 参数）：后者是
    function 作用域的。`tmp_path_factory` 同理——模块里只建一个目录。
    """
    from quant.data.cache import DiskBarCache
    from quant.data.synthetic import SyntheticSource
    from quant.ui import runner

    source = SyntheticSource(list(_DEFAULT_CODES), _DEFAULT_START, _DEFAULT_END)
    cache = DiskBarCache(_FakeChannel(source), root=tmp_path_factory.mktemp("bars"))
    patch = pytest.MonkeyPatch()
    patch.setattr(runner, "real_cache", lambda: cache)
    yield cache
    patch.undo()
