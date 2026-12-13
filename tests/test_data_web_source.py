"""真实行情源（`quant/data/sources/web_source.py` 与 `qstock_source.py`）的测试。

**全部离线**：两个通道的网络调用都收在一个可注入的 `fetch_json` 里，测试传一个
假函数进去。这不是"为了不用联网而绕"，而是因为真实接口**不稳定**——本机实测东财
的行情域名 0.1 秒被 RST，而且一次会话里几个请求之后就开始限流。把断言建立在
"此刻恰好连得上"上，测试就会时绿时红。

★ 这里最要紧的一条是**列序**：腾讯的日线行是
`[date, open, **close**, high, low, volume]`，**不是 OHLC**。按 OHLC 读会把开盘
与收盘、最高与最低全部对调，而**任何一边都不会报错**——画出来的还是一根像模像样
的蜡烛，回测照样跑完。夹具用的是 2024-12-18 贵州茅台**两个通道的真实返回值**，
并断言"按 OHLC 读会不一样"，所以这条测试真的能红。
"""

from __future__ import annotations

import importlib.util
import os
import signal
import subprocess
import sys
import textwrap
import threading
import types

import pandas as pd
import pytest

from quant.data.sources import (
    HttpQuoteSource,
    SinaTransport,
    TencentTransport,
    TencentUsTransport,
)
from quant.data.sources.qstock_source import _tolerate_signal_in_worker, QstockSource
from quant.data.sources.web_source import (
    _decode,
    _secid,
    is_quote_code,
    search_instruments,
)
from quant.exceptions import DataError, DataSourceUnavailable, NoDataError

# --------------------------------------------------------------------------- 真实夹具

#: 腾讯 `fqkline` 的真实返回（2024-12-16 ~ 2024-12-20 贵州茅台，不复权）。
#: 最后一行带第 7 个元素——腾讯在除权除息日会附一条分红信息，实测长这样。
_ROWS = [
    ["2024-12-16", "1521.000", "1527.200", "1529.000", "1510.710", "32537.000"],
    ["2024-12-17", "1527.320", "1536.000", "1546.990", "1520.740", "28784.000"],
    ["2024-12-18", "1557.970", "1571.500", "1577.000", "1547.100", "41162.000"],
    ["2024-12-19", "1566.000", "1568.500", "1578.880", "1551.220", "28446.000"],
    ["2024-12-20", "1531.130", "1522.000", "1541.800", "1520.020", "28158.000",
     {"nd": "2024", "fh_sh": "238.82", "djr": "2024-12-19",
      "cqr": "2024-12-20", "FHcontent": "10派238.82元"}],
]

TENCENT_PAYLOAD = {
    "code": 0, "msg": "",
    "data": {"sh600519": {
        # ★ 三个节点给同一份行是**夹具的简化**：实测三者价格不同（2024-12-31
        #   前复权 1444.419 / 不复权 1524.000），但本文件要钉的是**字段形态与
        #   列序**，不是复权算法——复权价差由 `TestLive` 对着真接口验。
        "day": _ROWS, "qfqday": _ROWS, "hfqday": _ROWS,
        "qt": {}, "prec": "0", "version": "6",
    }},
}

#: 新浪同一天的返回。字段是**标准 OHLC**，成交量单位是**股**。
SINA_PAYLOAD = [
    {"day": "2024-12-16", "open": "1521.000", "high": "1529.000", "low": "1510.710",
     "close": "1527.200", "volume": "3253721"},
    {"day": "2024-12-17", "open": "1527.320", "high": "1546.990", "low": "1520.740",
     "close": "1536.000", "volume": "2878426"},
    {"day": "2024-12-18", "open": "1557.970", "high": "1577.000", "low": "1547.100",
     "close": "1571.500", "volume": "4116226"},
    {"day": "2024-12-19", "open": "1566.000", "high": "1578.880", "low": "1551.220",
     "close": "1568.500", "volume": "2844663"},
    {"day": "2024-12-20", "open": "1531.130", "high": "1541.800", "low": "1520.020",
     "close": "1522.000", "volume": "2815829"},
]

_START, _END = "2024-12-16", "2024-12-20"


def _both_payloads(url, params, timeout):
    """一个假 fetcher：按域名分发到上面的两份真实返回。"""
    return TENCENT_PAYLOAD if "ifzq" in url else SINA_PAYLOAD


def _indexed(frame: pd.DataFrame) -> pd.DataFrame:
    """把通道返回的**原始**表按日期取索引。

    ★ 通道的职责只是"把对方的字段翻译成 open/high/low/close/volume + date"，
    规整（索引提升、排序去重、类型定型）是 `standardize_bars` 的事，只有
    `HttpQuoteSource` 会做。所以在通道这一层断言，得自己 `set_index`——
    忘了它，`bars.loc[Timestamp(...)]` 会在整数索引上抛 KeyError。
    """
    return frame.set_index("date")


class _Recorder:
    """记录每次请求的 url 与 params，同时按 `route` 给返回。"""

    def __init__(self, route):
        self.route = route
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, url, params, timeout):
        self.calls.append((url, dict(params)))
        return self.route(url, params, timeout)

    @property
    def params(self) -> list[dict]:
        return [p for _, p in self.calls]


# --------------------------------------------------------------------------- 市场前缀

class TestSecid:
    @pytest.mark.parametrize("code,expected", [
        ("600519", "sh600519"),      # 沪市主板
        ("688981", "sh688981"),      # 科创板
        ("900901", "sh900901"),      # 沪市 B 股
        ("510300", "sh510300"),      # 沪市 ETF
        ("000001", "sz000001"),      # 深市主板
        ("300750", "sz300750"),      # 创业板
        ("159509", "sz159509"),      # 深市 ETF
        ("430047", "bj430047"),      # 北交所
        ("920001", "bj920001"),      # ★ 北交所新代码段：首位是 9，但不是沪市
        ("sh000300", "sh000300"),    # 显式前缀原样保留
        ("SH600519", "sh600519"),    # 大写也认
        ("usDJI", "usDJI"),          # ★ 境外：大小写**不**归一，见下
        ("usIXIC", "usIXIC"),
    ])
    def test_prefix_by_code(self, code, expected):
        assert _secid(code) == expected

    def test_a_us_code_keeps_its_case(self):
        """★ `lower()` 会把 `usDJI` 变成一个**取不到数**的代码。

        腾讯那边 `usdji` 回的是 `{"msg":"param error"}`（实测 2026-09-16），
        而报出来的症状是"这只标的没行情"——把"前缀大小写错了"说成"没有行情"，
        正好把人往错方向指。所以境外那一段必须原样透传。

        A 股的空格照旧要 strip（`" 600519 "` 那种粘贴进来的）。
        """
        assert _secid("usDJI") == "usDJI"
        assert _secid("  usDJI  ") == "usDJI"
        assert _secid("usdji") == "usdji"      # 归一了就等于替用户猜，不猜——错了由通道报
        assert is_quote_code("usDJI")

    def test_a_chinese_name_is_rejected_before_any_request(self):
        """真实行情取不了中文名，而且要**在发请求之前**就拒绝。"""
        with pytest.raises(DataError, match="6 位"):
            _secid("沪深300ETF")

    @pytest.mark.parametrize("bad", ["12345", "abcdef", "6005190", ""])
    def test_malformed_codes_are_rejected(self, bad):
        with pytest.raises(DataError):
            _secid(bad)

    def test_an_index_code_needs_an_explicit_prefix(self):
        """`000300` 是沪深300指数，而深市没有这只股票——规则只能猜，猜错就该报错。

        这里钉住的是"猜错时会得到 sz000300（一个不存在的标的）"，所以 docstring
        里必须让用户显式传 `sh000300`。这条测试是给那条文档的一句话看的。
        """
        assert _secid("000300") == "sz000300"
        assert _secid("sh000300") == "sh000300"


# --------------------------------------------------------------------------- 腾讯通道

class TestTencentTransport:
    def _fetch(self, **kw):
        recorder = _Recorder(_both_payloads)
        transport = TencentTransport(recorder)
        return recorder, transport.fetch("600519", _START, _END, **kw)

    def test_the_column_order_is_date_open_close_high_low(self):
        """★ 全套测试里最值钱的一条：腾讯的第 2 列是收盘，第 3 列才是最高。

        夹具是**同一天两个通道的真实返回**：腾讯的
        `['2024-12-18', '1557.970', '1571.500', '1577.000', '1547.100', ...]`
        与新浪的 `open=1557.970 high=1577.000 low=1547.100 close=1571.500`。
        """
        _, raw = self._fetch(fqt=0)
        row = _indexed(raw).loc[pd.Timestamp("2024-12-18")]
        assert (row["open"], row["high"], row["low"], row["close"]) == (
            1557.97, 1577.0, 1547.10, 1571.5)

        # 非空性：**按 OHLC 读**会得到完全不同的四个数。没有这一步，这条测试
        # 在"列序弄反"的实现下也可能碰巧通过（比如哪天两个价格正好相等）。
        raw = TENCENT_PAYLOAD["data"]["sh600519"]["day"][2]
        naive = (float(raw[1]), float(raw[2]), float(raw[3]), float(raw[4]))
        assert naive != (1557.97, 1577.0, 1547.10, 1571.5), "夹具本身分不出列序，测试是空的"

    def test_it_agrees_with_sina_bar_for_bar(self):
        """两个通道的同一根 bar 必须逐位相同（★ 这也顺带钉住成交量的量纲）。"""
        _, raw = self._fetch(fqt=0)
        tencent = _indexed(raw)
        sina = HttpQuoteSource(transports=(SinaTransport(_Recorder(_both_payloads)),))
        sina_bars = sina.get_bars("600519", _START, _END, fqt=0)

        assert list(tencent.index) == list(sina_bars.index)
        for col in ("open", "high", "low", "close"):
            assert tencent[col].tolist() == pytest.approx(sina_bars[col].tolist()), col
        # 腾讯是**手**、新浪是**股**：换算之后比值为 1（零股那点差是取整）。
        ratio = (tencent["volume"] / sina_bars["volume"]).round(3)
        assert ratio.tolist() == [1.0] * len(ratio)

    def test_volume_hands_become_shares(self):
        _, raw = self._fetch(fqt=0)
        assert _indexed(raw).loc[pd.Timestamp("2024-12-18"), "volume"] == pytest.approx(41162.0 * 100)

    def test_a_row_with_dividend_info_still_parses(self):
        """除权除息那行多一个 dict（7 个元素）。取前 6 个，不要炸。"""
        _, raw = self._fetch(fqt=0)
        assert _indexed(raw).loc[pd.Timestamp("2024-12-20"), "close"] == pytest.approx(1522.0)

    @pytest.mark.parametrize("fqt,suffix,node", [
        (0, "", "day"), (1, "qfq", "qfqday"), (2, "hfq", "hfqday"),
    ])
    def test_the_request_suffix_and_the_response_node_differ(self, fqt, suffix, node):
        """请求里是 `qfq`，响应里是 `qfqday`——两处不同名，实测。"""
        payload = {"data": {"sh600519": {node: TENCENT_PAYLOAD["data"]["sh600519"]["day"]}}}
        recorder = _Recorder(lambda *a: payload)
        bars = TencentTransport(recorder).fetch("600519", _START, _END, fqt=fqt)
        assert recorder.params[0]["param"] == f"sh600519,day,{_START},{_END},640,{suffix}"
        assert len(_indexed(bars)) == 5

    def test_an_unsupported_fqt_is_rejected_before_any_request(self):
        recorder = _Recorder(_both_payloads)
        with pytest.raises(DataError, match="fqt=5"):
            TencentTransport(recorder).fetch("600519", _START, _END, fqt=5)
        assert recorder.calls == [], "参数不合法时不该发出请求"

    def test_an_empty_response_is_no_data(self):
        recorder = _Recorder(lambda url, params, timeout: {"data": {"sh600519": {}}})
        with pytest.raises(NoDataError):
            TencentTransport(recorder).fetch("600519", _START, _END, fqt=0)

    def test_a_network_failure_is_not_no_data(self):
        """★ 通道不通**必须**是 `DataSourceUnavailable`。

        报成 `NoDataError` 的话，`DataPortal` 会把它当成"这只标的尚未上市"而
        吞掉（`portal.py:150-160`），净值里凭空少一条线且界面一字不报。
        """
        def boom(url, params, timeout):
            raise DataSourceUnavailable("ConnectionError: RemoteDisconnected")

        with pytest.raises(DataSourceUnavailable):
            TencentTransport(boom).fetch("600519", _START, _END, fqt=0)


class TestTencentPagination:
    """实测：一次最多约 640 根，多要会被**悄悄**截回 640，所以必须翻页。"""

    @staticmethod
    def _vendor(payload_rows):
        """忠实模拟接口语义：从**区间末尾**往回给最多 `page_rows` 根。"""
        def route(url, params, timeout):
            _, _, start, end, count, _ = params["param"].split(",")
            window = [r for r in payload_rows if start <= r[0] <= end]
            page = window[-int(count):]
            return {"data": {"sh600519": {"day": page}}}
        return route

    @pytest.fixture
    def rows(self):
        """1200 个交易日的连续行情（首列就是日期，价格随意但递增）。"""
        days = pd.bdate_range("2020-01-01", periods=1200)
        return [[f"{d:%Y-%m-%d}", f"{100 + i}", f"{101 + i}",
                 f"{102 + i}", f"{99 + i}", "1000"] for i, d in enumerate(days)]

    def test_it_walks_backwards_until_it_covers_the_range(self, rows):
        recorder = _Recorder(self._vendor(rows))
        raw = TencentTransport(recorder).fetch("600519", "2020-01-01", "2024-12-31", fqt=0)
        bars = _indexed(raw)

        assert len(recorder.calls) > 1, "只发了一次请求 → 根本没翻页"
        # 非空性：单页装不下，所以"翻页"这件事真的被用到了。
        assert len(bars) > TencentTransport.page_rows
        assert bars.index[0] == pd.Timestamp(rows[0][0]), "没有走到区间起点"
        assert bars.index[-1] == pd.Timestamp(rows[-1][0]), "没有走到区间终点"
        assert bars.index.is_monotonic_increasing
        assert not bars.index.has_duplicates, "翻页把重叠的那一根重复取了"

    def test_pages_do_not_overlap(self, rows):
        """第二页的 end 必须是第一页首根的前一天，否则边界那根会被取两次。"""
        recorder = _Recorder(self._vendor(rows))
        TencentTransport(recorder).fetch("600519", "2020-01-01", "2025-06-30", fqt=0)
        ends = [p["param"].split(",")[3] for p in recorder.params]
        assert ends[0] == "2025-06-30"
        # 后一页的 end 严格早于前一页的 end。
        assert all(pd.Timestamp(a) > pd.Timestamp(b) for a, b in zip(ends, ends[1:]))


class TestTheReasonForAnEmptyPage:
    """★ 「没有这只标的」和「没有它的复权价」是两件事，报错不能混。

    实测 `sz159655`（标普500ETF华夏，2026-09-13）：请求 `qfq` 回来的节点里
    **没有** `qfqday`，只有不复权的 `day`。旧写法只看 `qfqday`，取空就报
    「没有 159655 的行情」—— 把前者说成了后者，使用者会去查代码写错没有，
    而真正该做的是换标的或换口径。同批另外 7 只 ETF 都正常，所以这不是普遍现象。
    """

    #: 腾讯对 159655 的**真实**返回形态：只有 `day`，没有 `qfqday` / `hfqday`。
    _UNADJUSTED_ONLY = {"data": {"sz159655": {"day": _ROWS, "qt": {}, "prec": "0"}}}

    @staticmethod
    def _transport(payload):
        return TencentTransport(fetch_json=_Recorder(lambda *_: payload))

    def test_it_says_the_instrument_has_no_adjusted_series(self):
        transport = self._transport(self._UNADJUSTED_ONLY)

        with pytest.raises(NoDataError) as excinfo:
            transport.fetch("159655", _START, _END, fqt=1)

        msg = str(excinfo.value)
        assert "没有它的前复权序列" in msg
        assert "没有 159655 的行情" not in msg      # ★ 就是这句在误导

    def test_it_does_not_quietly_hand_back_the_unadjusted_series(self):
        """★ 空节点不能被当成兜底数据：那是不复权价，除权日的跳空会被当成真实跌幅。

        所以这里照样抛 `NoDataError`，异常类型不变——只把话说准。
        """
        transport = self._transport(self._UNADJUSTED_ONLY)

        with pytest.raises(NoDataError):
            transport.fetch("159655", _START, _END, fqt=1)

    def test_it_names_the_right_adjustment_kind(self):
        """后复权也要说"后复权"，不能笼统说成"复权"。"""
        transport = self._transport(self._UNADJUSTED_ONLY)

        with pytest.raises(NoDataError, match="没有它的后复权序列"):
            transport.fetch("159655", _START, _END, fqt=2)

    def test_a_real_absence_still_says_there_is_no_data(self):
        """两个节点都没有，才是真的没数据——这句不能跟着改掉。"""
        transport = self._transport({"data": {"sz000001": {}}})

        with pytest.raises(NoDataError, match="没有 000001 的行情"):
            transport.fetch("000001", _START, _END, fqt=1)


# --------------------------------------------------------------------------- 腾讯美股

#: 美股那条接口（`usfqkline/get`）的真实形态：节点名**永远是 `day`**，
#: 哪怕请求里给的是 `qfq`；`data[code]` 里没有 `qfqday` 这个键。
US_PAYLOAD = {
    "code": 0, "msg": "",
    "data": {"usDJI": {
        "day": [
            ["2024-12-16", "43800.00", "43720.00", "43900.00", "43700.00", "310000000"],
            ["2024-12-17", "43720.00", "43450.00", "43760.00", "43300.00", "330000000"],
            ["2024-12-18", "43450.00", "42330.00", "43500.00", "42250.00", "410000000"],
            ["2024-12-19", "42330.00", "42350.00", "42900.00", "42200.00", "380000000"],
            ["2024-12-20", "42350.00", "42840.00", "43000.00", "42300.00", "350000000"],
            ["2024-12-23", "42840.00", "42900.00", "43100.00", "42700.00", "290000000"],
        ],
        "qt": {}, "prec": "0", "version": "6",
    }},
}


class TestTencentUsTransport:
    """美股指数是**另一个接口**。这里钉的是三条会让"取不到数"被误诊的差异。"""

    def _transport(self, payload=None):
        recorder = _Recorder(lambda url, params, timeout: payload or US_PAYLOAD)
        return recorder, TencentUsTransport(recorder)

    def test_it_makes_exactly_one_request_and_sends_no_dates(self):
        """★ 防的是分页空转。

        这条接口**忽略起止日期**，只认"最近 N 根"。父类那段"把 `end` 往前挪
        一页"的循环在这里每一页拿回的都是同一批，`first <= start` 永远不成立，
        会一路转到 `max_pages=400`——400 次请求换回同一份数据，**而且不报错**。
        """
        recorder, transport = self._transport()
        transport.fetch("usDJI", _START, _END, fqt=0)

        assert len(recorder.calls) == 1, f"只该发一次请求，实际 {len(recorder.calls)} 次"
        url, params = recorder.calls[0]
        assert url.endswith("/usfqkline/get"), url
        assert params["param"] == "usDJI,day,,,640,qfq", params["param"]

    def test_the_suffix_is_a_switch_not_an_adjustment(self):
        """后缀 `qfq` 只是"请给数据"的开关——实测不带后缀回的是零行。

        所以这条通道 `supports(1)` 必须是 **False**：它拿回来的数字无论请求里
        写的是 `qfq` 还是 `hfq` 都**一模一样**，把它说成"前复权"是在一个根本
        没做复权的地方挂上"前复权"这个说法。
        """
        _, transport = self._transport()
        assert transport.supports(0) is True
        assert transport.supports(1) is False
        assert transport.supports(2) is False

        with pytest.raises(DataError, match="美股指数没有复权序列"):
            transport.fetch("usDJI", _START, _END, fqt=1)

    def test_it_reads_the_day_node_not_qfqday(self):
        """节点名永远是 `day`。按父类那张表去找 `qfqday` 会取空。"""
        _, transport = self._transport()
        frame = transport.fetch("usDJI", _START, _END, fqt=0)

        assert len(frame) == 5, "夹具里 12-23 在区间外，应被裁掉"
        assert frame["date"].iloc[-1] == pd.Timestamp("2024-12-20")

    def test_it_does_not_multiply_the_volume_by_a_hundred(self):
        """★ 同一个列名，两个市场**不是一个量纲**：A 股给「手」，美股给**股数**。

        沿用父类的 ×100 不会报错——图上只是柱子矮了一截，看着完全正常。
        """
        _, transport = self._transport()
        frame = transport.fetch("usDJI", _START, _END, fqt=0)
        assert frame["volume"].iloc[0] == 310_000_000

    def test_the_column_order_is_the_same_as_the_a_share_endpoint(self):
        """第 2 列收盘、第 3 列最高——和 A 股那条接口一致，别在美股这边读成 OHLC。"""
        _, transport = self._transport()
        row = transport.fetch("usDJI", _START, _END, fqt=0).iloc[0]
        assert (row["open"], row["high"], row["low"], row["close"]) == (
            43800.0, 43900.0, 43700.0, 43720.0)

    def test_the_a_share_endpoint_refuses_us_codes_outright(self):
        """★ 门卫在**父类**这边。

        父类那条接口对美股**不报错、回一根当天**（实测 `usDJI` 请求一个月只给
        1 行）——那是个成功的返回值，回退链会就此停下，屏幕上出现一根孤零零的
        K 线。所以必须在这里就拒绝，让回退链走到美股那条去。
        """
        recorder = _Recorder(lambda url, params, timeout: US_PAYLOAD)
        transport = TencentTransport(recorder)
        with pytest.raises(DataSourceUnavailable, match="不服务美股"):
            transport.fetch("usDJI", _START, _END, fqt=0)
        assert recorder.calls == [], "拒绝要在**发请求之前**，不然就是白跑一趟"

    def test_the_default_chain_routes_us_codes_to_the_us_transport(self):
        """端到端：默认通道链拿到 `usDJI` 会走到美股那条，而不是就地返回一根。"""
        recorder = _Recorder(lambda url, params, timeout: US_PAYLOAD)
        source = HttpQuoteSource(fetch_json=recorder)
        frame = source.get_bars("usDJI", _START, _END, fqt=0)

        assert source.last_transport == "腾讯美股"
        assert len(frame) == 5
        assert len(recorder.calls) == 1, \
            f"腾讯那条应当在发请求前就拒绝，实际发生 {len(recorder.calls)} 次请求"


# --------------------------------------------------------------------------- 新浪通道

class TestSinaTransport:
    def test_it_refuses_to_pretend_it_can_adjust(self):
        """★ 不复权就是不复权。悄悄给一份不复权价、让用户以为拿到了复权价，
        比直接失败坏得多——除权日的跳空会被策略当成真实跌幅。"""
        recorder = _Recorder(_both_payloads)
        with pytest.raises(DataSourceUnavailable, match="不复权"):
            SinaTransport(recorder).fetch("600519", _START, _END, fqt=1)
        assert recorder.calls == []

    def test_volume_is_not_scaled(self):
        """新浪本来就是股，再乘 100 就错了 100 倍——而没有任何东西会报错。"""
        bars = HttpQuoteSource(transports=(SinaTransport(_Recorder(_both_payloads)),)
                               ).get_bars("600519", _START, _END, fqt=0)
        assert bars.loc[pd.Timestamp("2024-12-18"), "volume"] == pytest.approx(4116226.0)

    def test_datalen_is_capped_at_the_measured_limit(self):
        recorder = _Recorder(_both_payloads)
        SinaTransport(recorder).fetch("600519", "2000-01-01", "2024-12-31", fqt=0)
        assert int(recorder.params[0]["datalen"]) == SinaTransport.max_rows

    def test_a_missing_field_is_a_data_error_not_no_data(self):
        recorder = _Recorder(lambda *a: [{"day": "2024-12-18", "open": "1"}])
        with pytest.raises(DataError, match="缺少"):
            SinaTransport(recorder).fetch("600519", _START, _END, fqt=0)

    def test_an_empty_list_is_no_data(self):
        recorder = _Recorder(lambda *a: [])
        with pytest.raises(NoDataError):
            SinaTransport(recorder).fetch("600519", _START, _END, fqt=0)

    def test_a_window_in_the_past_still_comes_back(self):
        """★ 新浪**没有起止日期**，只给"到今天为止的最后 N 根"。

        所以 `datalen` 必须按 start → **今天**估。按窗口长度估的话，一个 2024 年的
        窗口会拿回最近的 N 根（今天的），裁完什么都不剩 → 报 `NoDataError`，
        而那个窗口里明明有数据。这个 bug 是**联网冒烟测试**抓出来的：离线夹具
        当时给的是固定几行，两种估法都"通过"。
        """
        today = pd.Timestamp.today().normalize()
        series = [f"{d:%Y-%m-%d}" for d in pd.bdate_range("2020-01-01", today)]

        def vendor(url, params, timeout):
            n = int(params["datalen"])
            # 忠实模拟：**最后 n 根**，与请求的区间无关。
            return [{"day": day, "open": "10", "high": "11", "low": "9",
                     "close": "10", "volume": "1000"} for day in series[-n:]]

        bars = HttpQuoteSource(transports=(SinaTransport(_Recorder(vendor)),)
                               ).get_bars("600519", _START, _END, fqt=0)
        assert len(bars) == 5
        assert bars.index[0] == pd.Timestamp(_START)

        # 非空性：按窗口长度估出来的那 22 根**够不到** 2024 年。没有这一步，
        # 这条测试在两种估法下会一样绿。
        assert [d for d in series[-22:] if _START <= d <= _END] == [], \
            "夹具分不出两种估法，测试是空的"


# --------------------------------------------------------------------------- 组合与回退

class TestHttpQuoteSource:
    def _source(self, *transports):
        return HttpQuoteSource(transports=transports)

    def test_it_requires_an_explicit_window(self):
        """真实行情没有"上市那天"这种自然边界，无界请求=把整个历史拉下来。"""
        source = self._source(TencentTransport(_Recorder(_both_payloads)))
        with pytest.raises(DataError, match="start"):
            source.get_bars("600519")
        with pytest.raises(DataError, match="start"):
            source.get_bars("600519", start=_START)

    def test_only_daily_bars(self):
        source = self._source(TencentTransport(_Recorder(_both_payloads)))
        with pytest.raises(NotImplementedError, match="日线"):
            source.get_bars("600519", _START, _END, freq="w")

    def test_a_reversed_window_is_reported(self):
        source = self._source(TencentTransport(_Recorder(_both_payloads)))
        with pytest.raises(DataError, match="晚于"):
            source.get_bars("600519", _END, _START)

    def test_it_falls_back_to_the_next_transport(self):
        def broken(url, params, timeout):
            raise DataSourceUnavailable("东财域名被拒")

        source = self._source(TencentTransport(broken), SinaTransport(_Recorder(_both_payloads)))
        bars = source.get_bars("600519", _START, _END, fqt=0)
        assert source.last_transport == "新浪"
        assert len(bars) == 5

    def test_the_first_transport_wins_when_it_works(self):
        source = HttpQuoteSource(fetch_json=_Recorder(_both_payloads))
        source.get_bars("600519", _START, _END, fqt=0)
        assert source.last_transport == "腾讯", "腾讯在前是因为它给前复权"

    def test_when_everything_fails_it_reports_the_hard_failure(self):
        """全是空 → `NoDataError`；只要有一个是硬故障 → 报硬故障。

        报错的类型决定了 `DataPortal` 会不会把它吞掉，所以这条不是文案问题。
        """
        def broken(url, params, timeout):
            raise DataSourceUnavailable("东财域名被拒")

        empty = _Recorder(lambda *a: {"data": {"sh600519": {}}})
        source = self._source(TencentTransport(broken), SinaTransport(empty))
        with pytest.raises(DataSourceUnavailable) as info:
            source.get_bars("600519", _START, _END, fqt=0)
        # 消息里带上**每一个**通道的原因，否则用户换一个通道又撞一次墙。
        assert "腾讯" in str(info.value) and "新浪" in str(info.value)

    def test_all_empty_is_no_data_and_not_a_data_source_error(self):
        empty = _Recorder(lambda *a: {"data": {"sh600519": {}}})
        empty_sina = _Recorder(lambda *a: [])
        source = self._source(TencentTransport(empty), SinaTransport(empty_sina))
        with pytest.raises(NoDataError):
            source.get_bars("600519", _START, _END, fqt=0)

    def test_a_truncated_window_is_announced(self):
        """★ 通道有上限（新浪 1023 根）。拿不到更早的数据时**要说出来**，
        否则用户以为回测跑了五年，其实只有四年。"""
        source = HttpQuoteSource(transports=(SinaTransport(_Recorder(_both_payloads)),))
        bars = source.get_bars("600519", "2010-01-01", _END, fqt=0)
        assert len(bars) == 5
        assert source.notes, "区间被前面截掉了一截，却什么都没说"
        assert "被前面截掉" in source.notes[0]

    def test_a_full_window_has_no_notes(self):
        source = HttpQuoteSource(transports=(SinaTransport(_Recorder(_both_payloads)),))
        source.get_bars("600519", _START, _END, fqt=0)
        assert source.notes == []

    def test_notes_do_not_leak_between_calls(self):
        """`notes` 是每次取数重置的。留上一次的话，界面上会出现一句
        与当前图表无关的警告——比不警告更糟。"""
        source = HttpQuoteSource(transports=(SinaTransport(_Recorder(_both_payloads)),))
        source.get_bars("600519", "2010-01-01", _END, fqt=0)
        source.get_bars("600519", _START, _END, fqt=0)
        assert source.notes == []

    def test_no_transport_is_an_error(self):
        with pytest.raises(ValueError, match="通道"):
            HttpQuoteSource(transports=())


class TestItPlugsIntoThePortal:
    """它得真的能替换进引擎那条路，而不只是自己跑得通。"""

    def test_the_portal_consumes_it(self):
        from quant.data.calendar import make_calendar
        from quant.data.portal import DataPortal

        source = HttpQuoteSource(fetch_json=_Recorder(_both_payloads))
        bars = source.get_bars("600519", _START, _END, fqt=1)
        calendar = make_calendar("union", sessions=bars.index)
        portal = DataPortal(source, ["600519"], calendar,
                            pd.Timestamp(_START), pd.Timestamp(_END))
        portal.advance(pd.Timestamp("2024-12-18"))
        view = portal.view()
        # `close()` 给的是**到游标为止的序列**，`latest()` 才是当天的标量。
        assert view.latest("600519") == pytest.approx(1571.5)
        assert len(view.close("600519")) == 3
        assert portal.raw("600519").index[0] == pd.Timestamp(_START)


# --------------------------------------------------------------------------- qstock

def _fake_qs(frame):
    class FakeQS:
        def __init__(self):
            self.calls: list[dict] = []

        def get_data(self, **kwargs):
            self.calls.append(kwargs)
            return frame() if callable(frame) else frame

    return FakeQS()


def _qstock_frame():
    """qstock `get_data` 的真实返回形态（实测的列名与索引）。"""
    rows = [
        ["贵州茅台", "600519", "2024-12-18", 1557.97, 1571.50, 1577.00, 1547.10,
         4116200.0, 6.3e9, 0.55, 8.6, 0.33],
        ["贵州茅台", "600519", "2024-12-19", 1566.00, 1568.50, 1578.88, 1551.22,
         2844600.0, 4.4e9, 0.16, 2.5, 0.23],
    ]
    frame = pd.DataFrame(rows, columns=[
        "name", "code", "date", "open", "close", "high", "low",
        "volume", "amount", "涨幅", "涨跌", "换手率"])
    frame.index = pd.to_datetime(frame["date"])
    return frame


class TestQstockSource:
    def test_it_standardizes_and_keeps_amount(self):
        bars = QstockSource(qs=_fake_qs(_qstock_frame())).get_bars("600519", _START, _END)
        assert list(bars.columns) == ["open", "close", "high", "low", "volume", "amount"]
        assert bars.loc[pd.Timestamp("2024-12-18"), "close"] == pytest.approx(1571.50)
        assert bars.loc[pd.Timestamp("2024-12-18"), "amount"] == pytest.approx(6.3e9)

    def test_it_drops_the_vendor_extras(self):
        """`name/code/涨幅/涨跌/换手率` 不是 bar 的一部分。

        留着的话 qstock 会成为**唯一**一个 frame 里多几列的数据源，下游任何
        `frame.columns` 的断言都得给它开一个分支。`成交额` 例外，它映射成 amount。
        """
        bars = QstockSource(qs=_fake_qs(_qstock_frame())).get_bars("600519", _START, _END)
        for extra in ("name", "code", "涨幅", "涨跌", "换手率"):
            assert extra not in bars.columns

    def test_dates_go_out_in_compact_form(self):
        """qstock 要 `'20241218'`；框架内部一律 `'2024-12-18'`。
        边界上换格式，换错了 qstock 会当成两个都不认识而返回空。"""
        qs = _fake_qs(_qstock_frame())
        QstockSource(qs=qs).get_bars("600519", "2024-12-01", "2024-12-31", fqt=2)
        assert qs.calls[0]["start"] == "20241201"
        assert qs.calls[0]["end"] == "20241231"
        assert qs.calls[0]["fqt"] == 2
        assert qs.calls[0]["code_list"] == ["600519"]

    def test_an_omitted_window_does_not_send_none(self):
        """★ `end=None` 会让 qstock 自己调一次 `latest_trade_date()`——又一次联网。
        不传日期就不给这个键，让 qstock 用它自己的默认值。"""
        qs = _fake_qs(_qstock_frame())
        QstockSource(qs=qs).get_bars("600519")
        assert "start" not in qs.calls[0] and "end" not in qs.calls[0]

    def test_an_empty_frame_is_no_data(self):
        with pytest.raises(NoDataError):
            QstockSource(qs=_fake_qs(pd.DataFrame())).get_bars("600519", _START, _END)

    def test_the_concat_ValueError_is_not_no_data(self):
        """★ 实测：全部标的都取不到时，qstock 内部走到 `pd.concat([])`，抛的是
        `ValueError: No objects to concatenate`——它把"通道不通"和"代码不存在"
        **混成同一个异常**。这里一律按通道不通处理：宁可吵，也不要在
        `DataPortal` 里被静默吞成"该标的尚未上市"。"""
        def boom(**kwargs):
            raise ValueError("No objects to concatenate")

        qs = _fake_qs(_qstock_frame())
        qs.get_data = boom
        with pytest.raises(DataSourceUnavailable, match="ValueError"):
            QstockSource(qs=qs).get_bars("600519", _START, _END)

    def test_get_panel_makes_one_call_for_all_codes(self):
        """qstock 接受 code 列表，多标的返回的是**纵向拼接**的一张表，靠 code 列区分。"""
        frame = _qstock_frame()
        other = frame.copy()
        other["code"] = "000001"
        other["name"] = "平安银行"
        both = pd.concat([frame, other], axis=0)
        qs = _fake_qs(both)

        panel = QstockSource(qs=qs).get_panel(["600519", "000001"], _START, _END)
        assert len(qs.calls) == 1, "批量取数应该只发一次请求"
        assert set(panel) == {"600519", "000001"}
        assert panel["000001"].loc[pd.Timestamp("2024-12-18"), "close"] == pytest.approx(1571.50)

    def test_a_code_without_rows_is_an_empty_frame_not_an_exception(self):
        """★ 没有数据的标的交给 `DataPortal` 的 `NoDataError` 分支处理，
        这里不能提前炸——否则一只跨境 ETF 没上市就会让整场回测失败。"""
        qs = _fake_qs(_qstock_frame())
        panel = QstockSource(qs=qs).get_panel(["600519", "159509"], _START, _END)
        assert len(panel["159509"]) == 0

    def test_panel_without_a_code_column_is_explained(self):
        qs = _fake_qs(_qstock_frame().drop(columns=["code"]))
        with pytest.raises(DataError, match="code"):
            QstockSource(qs=qs).get_panel(["600519"], _START, _END)

    def test_a_missing_sdk_is_data_source_unavailable(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "qstock", None)   # `import qstock` → ImportError
        with pytest.raises(DataSourceUnavailable, match="qstock 不可用"):
            QstockSource().get_bars("600519", _START, _END)

    def test_an_import_that_blows_up_on_the_network_is_also_unavailable(self, monkeypatch):
        """★ 本机实测的头号事实：`import qstock` 自己就会联网
        （`qstock/stock/ths_em_pool.py:15` 在模块级调 `latest_trade_date()`），
        而东财行情域名被拒 → 抛的是 `ConnectionError`，**不是** `ImportError`。
        所以捕获必须是 `Exception`；只写 `except ImportError` 会让这条路径
        冒出一个和"缺依赖"完全无关的原始 traceback。"""

        class Boom:
            def find_spec(self, name, path=None, target=None):
                if name == "qstock":
                    raise ConnectionError("Remote end closed connection without response")
                return None

        monkeypatch.delitem(sys.modules, "qstock", raising=False)
        monkeypatch.setattr(sys, "meta_path", [Boom(), *sys.meta_path])
        with pytest.raises(DataSourceUnavailable, match="ConnectionError"):
            QstockSource().get_bars("600519", _START, _END)

    def test_the_replacement_channel_is_named_in_the_error(self, monkeypatch):
        """报"用不了"还不够，得告诉用户改用什么。"""
        monkeypatch.setitem(sys.modules, "qstock", None)
        with pytest.raises(DataSourceUnavailable, match="HttpQuoteSource"):
            QstockSource().get_bars("600519", _START, _END)

    def test_constructing_it_does_not_import_qstock(self, monkeypatch):
        """构造 `QstockSource` 不该有副作用——`RunSpec` 那条路上没人取数。"""
        monkeypatch.setitem(sys.modules, "qstock", None)
        QstockSource()   # 不抛
        QstockSource(qs=_fake_qs(_qstock_frame()))


class TestTheImportStaysLazy:
    """`import quant` 与全部离线测试都不该被 qstock 的安装状况影响。"""

    def test_importing_the_package_does_not_import_qstock(self):
        code = textwrap.dedent("""
            import sys
            sys.path.insert(0, %r)
            import quant
            import quant.data
            from quant.data.sources import MemorySource, HttpQuoteSource
            assert "qstock" not in sys.modules, "qstock 被连带导入了"
            print("ok")
        """ % os.getcwd())
        result = subprocess.run([sys.executable, "-c", code],
                                capture_output=True, text=True, timeout=180)
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip().endswith("ok")

    def test_the_lazy_attribute_still_resolves(self):
        from quant.data import sources

        assert sources.QstockSource is QstockSource


class TestSignalInAWorkerThread:
    """`import qstock` 在非主线程必炸：`qstock/data/trade.py:25` 是**模块级**的
    `signal.signal(signal.SIGINT, multitasking.killall)`，而它只能主线程调。

    ★ 这条在 Streamlit 里**必然**触发（脚本跑在 ScriptRunner 的工线程里），
    跟东财、跟 pyfolio 是**互相独立的三道坎**，症状却都是"qstock 不可用"。
    `_tolerate_signal_in_worker` 是绕开它的那一层。

    **全部离线**：只碰 stdlib 的 signal，不 import 真 qstock、不联网。
    """

    def test_a_worker_thread_can_register_a_handler_inside_the_patch(self):
        """★ 这条在打补丁之前会抛 ValueError —— 就是用户碰到的那个。"""
        got: dict = {}

        def work():
            try:
                with _tolerate_signal_in_worker():
                    signal.signal(signal.SIGINT, signal.SIG_IGN)
                got["ok"] = True
            except ValueError as exc:                     # pragma: no cover
                got["err"] = str(exc)

        thread = threading.Thread(target=work)
        thread.start()
        thread.join()

        assert got.get("ok"), got.get("err", "工线程没跑起来")

    def test_the_real_signal_module_is_restored(self):
        """★ 补丁只在 with 里活着。留着不还原会污染整个进程。"""
        real = signal.signal

        with _tolerate_signal_in_worker():
            assert signal.signal is not real

        assert signal.signal is real

    def test_it_restores_even_when_the_body_raises(self):
        """import 炸了也得还原——那正是最需要还原的时候。"""
        real = signal.signal

        with pytest.raises(RuntimeError):
            with _tolerate_signal_in_worker():
                raise RuntimeError("炸了")

        assert signal.signal is real

    def test_it_forwards_to_the_real_one_on_the_main_thread(self):
        """主线程里必须**原样转发**——这正是它敢无条件包住 import 的理由。"""
        previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            with _tolerate_signal_in_worker():
                signal.signal(signal.SIGINT, previous)

            assert signal.getsignal(signal.SIGINT) is previous   # 真的装上了
        finally:
            signal.signal(signal.SIGINT, previous)

    def test_load_imports_qstock_inside_the_patch(self, monkeypatch):
        """★ 光有补丁不够 —— `_load` 得真把它用上，否则 UI 里照样炸。

        用一个假的 `qstock` **复刻那次模块级的 `signal.signal`**：没套补丁时
        `_load` 抛 `DataSourceUnavailable`，套上就正常返回。**全程离线**。
        """
        module = types.ModuleType("qstock")

        class _Loader:
            def create_module(self, spec):
                return module

            def exec_module(self, target):
                # ★ 就是 `qstock/data/trade.py:25` 那一句的复刻
                signal.signal(signal.SIGINT, signal.SIG_IGN)

        class _Finder:
            def find_spec(self, name, path=None, target=None):
                if name == "qstock":
                    return importlib.util.spec_from_loader(name, _Loader())
                return None

        monkeypatch.delitem(sys.modules, "qstock", raising=False)
        monkeypatch.setattr(sys, "meta_path", [_Finder(), *sys.meta_path])

        got: dict = {}

        def work():
            try:
                got["module"] = QstockSource._load()
            except Exception as exc:                      # pragma: no cover
                got["err"] = type(exc).__name__

        thread = threading.Thread(target=work)
        thread.start()
        thread.join()

        assert got.get("module") is module, got.get("err", "没导进来")


# --------------------------------------------------------------------------- 按名字搜代码

#: 腾讯 suggest 的真实返回**形状**之一（2026-09-13 本机实测 `q=沪深300ETF`
#: 等几个查询后剪裁）：中文是真的、编码是 **GBK**。另一种形状见下面那份。
#: `v_hint="…";` 外层带引号与分号，条目以 `^` 分隔，
#: 字段是 `market~code~name~pinyin~kind`。
_SEARCH_PAYLOAD = (
    'v_hint="'
    "sh~000300~沪深300~hs300~ZS"
    "^sz~399300~沪深300~hs300~ZS"
    "^sh~510300~沪深300ETF华泰柏瑞~hs300etfhtbr~ETF"
    "^sz~159919~沪深300ETF嘉实~hs300etfjs~ETF"
    "^sh~600519~贵州茅台~gzmt~GP-A"
    "^sz~000001~平安银行~payh~GP-A"
    "^sh~000001~上证指数~szzs~ZS"
    '";'
)


#: 同一条通道的**另一种形状**（2026-09-19 实测，剪裁自 `q=标普500ETF` 的
#: 真实返回）：整个响应**纯 ASCII**，中文全被转义成字面量 `\uXXXX`。
#: ★ 两种形状都真的量到过，不是"新的把旧的替掉了"——`_unescape` 要同时认。
_ESCAPED_SEARCH_PAYLOAD = (
    'v_hint="'
    r"sh~513500~\u6807\u666e500ETF\u535a\u65f6~bp500etfbs~QDII-ETF"
    r"^sz~159612~\u6807\u666e500ETF\u56fd\u6cf0~bp500etfgt~QDII-ETF"
    r"^sh~600519~\u8d35\u5dde\u8305\u53f0~gzmt~GP-A"
    '";'
)


def _search_fetcher(text=_SEARCH_PAYLOAD):
    """一个假搜索通道：记录请求，返回固定的文本。"""
    return _Recorder(lambda url, params, timeout: text)


class TestNameSearch:
    """`search_instruments`：名字 → 候选代码列表。

    ★ 这个函数的产物会**直接填进取数用的代码框**，所以每条测试问的都是
    "填进去之后取数认不认"：候选的 code 必须过得了 `is_quote_code`。
    """

    def test_fields_are_read_in_the_order_the_interface_sends_them(self):
        """字段序是 `市场~代码~名称~拼音~类型`——错一位会静默换出别的标的。"""
        hits = search_instruments("沪深300ETF", fetch_text=_search_fetcher())

        assert [h.code for h in hits] == [
            "sh000300", "399300", "510300", "159919",
            "600519", "000001", "sh000001",
        ]
        assert [h.name for h in hits] == [
            "沪深300", "沪深300", "沪深300ETF华泰柏瑞", "沪深300ETF嘉实",
            "贵州茅台", "平安银行", "上证指数",
        ]
        assert [h.kind for h in hits] == [
            "指数", "指数", "ETF", "ETF", "股票", "股票", "指数",
        ]

    def test_the_label_shows_code_name_and_kind(self):
        """候选按钮上写什么。★ 代码要露出来：名称是给人看的，代码才是要填的。"""
        hit = search_instruments("沪深300ETF", fetch_text=_search_fetcher())[2]
        assert hit.label == "510300 · 沪深300ETF华泰柏瑞 · ETF"

    def test_an_index_gets_a_prefix_and_a_stock_does_not(self):
        """★ 指数的裸代码会被取数**当成另一只标的**读出来，所以必须带前缀。

        `000300` 裸着填进去，`_secid` 会读成深市的 `sz000300`——一个不存在的
        代码，或者更坏：另一个真标的。`510300` 反过来，带 `sh` 前缀虽然能取到，
        但用户手敲的代码和他框里的对不上。
        """
        by_code = {h.code: h for h in search_instruments("x", fetch_text=_search_fetcher())}

        assert by_code["sh000300"].market == "sh"
        assert by_code["399300"].market == "sz", "399300 本来就是深市的"
        assert by_code["510300"].code == "510300", "ETF 不带前缀"
        assert by_code["600519"].code == "600519", "个股不带前缀"

    def test_the_000001_trap_is_resolved_by_the_market_field(self):
        """★ 同一个 `000001` 在两条记录里是两个不同的标的：深市平安银行、
        沪市上证指数。谁被漏掉都是一个"看着很正常"的错误答案。"""
        hits = search_instruments("x", fetch_text=_search_fetcher())
        pairs = {(h.code, h.name) for h in hits}

        assert ("000001", "平安银行") in pairs
        assert ("sh000001", "上证指数") in pairs

    def test_every_hit_is_something_the_quote_channel_accepts(self):
        """★ 这是这组测试真正要钉的东西：搜出来的代码**必须是取数认的**。

        搜索是给取数服务的。一个好看但取不到数的候选，比不给候选更坏——
        用户会以为代码是对的，然后在几十秒的网络往返之后收到一个通道错误。
        """
        for hit in search_instruments("x", fetch_text=_search_fetcher()):
            assert is_quote_code(hit.code), hit

    def test_the_request_goes_to_the_suggest_endpoint_with_the_query(self):
        """URL 与参数是接口约定的一部分，写错了会拿到一份不是搜索结果的文本。"""
        fetch = _search_fetcher()
        search_instruments("贵州茅台", fetch_text=fetch)

        assert len(fetch.calls) == 1
        url, params = fetch.calls[0]
        assert url == "https://smartbox.gtimg.cn/s3/"
        assert params == {"v": 2, "q": "贵州茅台", "t": "all"}

    def test_the_limit_caps_the_candidates(self):
        """接口会一口气返回几十条，列表全渲染出来会把侧栏淹掉。"""
        hits = search_instruments("x", limit=3, fetch_text=_search_fetcher())
        assert len(hits) == 3
        assert [h.code for h in hits] == ["sh000300", "399300", "510300"]

    @pytest.mark.parametrize("text", [
        'v_hint="";',            # 一个字都没匹配上（实测形状）
        "",                      # 连变量都没有
        "something else",        # 不是 suggest 的返回（比如被劫持到了登录页）
    ])
    def test_no_match_is_an_empty_list_not_an_error(self, text):
        """★ 搜不到 ≠ 出错。报错的话用户会去查网络，而实际上该做的是换个词。"""
        assert search_instruments("zzz", fetch_text=_search_fetcher(text)) == []

    def test_a_malformed_entry_is_skipped_rather_than_poisoning_the_list(self):
        """对方多塞一列、少塞一列、或者来个别的市场，都不该让整次搜索失败。"""
        text = (
            'v_hint="'
            "sh~510300~沪深300ETF~hs300etf~ETF"      # 正常
            "^sh~600519"                             # 字段不够
            "^us~AAPL~苹果~pg~GP"                    # 不认识的市场
            "^sh~~空代码~kdm~GP"                     # 代码是空的
            "^sz~159919~沪深300ETF嘉实~hs300etfjs~ETF"
            '";'
        )
        hits = search_instruments("x", fetch_text=_search_fetcher(text))
        assert [h.code for h in hits] == ["510300", "159919"]

    def test_an_unknown_kind_is_shown_as_it_came(self):
        """类型表是**逐年变**的（分级基金已经没了）。不认识就照原样显示，
        别偷偷归到"股票"里去——那是在替用户猜。"""
        hits = search_instruments("x", fetch_text=_search_fetcher(
            'v_hint="sh~511990~华宝添益~hbty~MMF^sh~000001~上证指数~szzs~";'))
        assert hits[0].kind == "MMF"
        assert hits[1].kind == "?"

    def test_the_payload_is_gbk_not_utf8(self):
        """★ GBK 是实测口径。当成 UTF-8 解会抛 `UnicodeDecodeError`（中文名
        全是多字节），而那条异常不是 `QuantError`，会一路冒到界面上。"""
        raw = 'v_hint="sh~600519~贵州茅台~gzmt~GP-A";'.encode("gbk")
        hits = search_instruments("x", fetch_text=_search_fetcher(_decode(raw)))
        assert hits[0].name == "贵州茅台"

    def test_a_name_escaped_as_backslash_u_is_unescaped(self):
        """★ 用户报的"搜索 `标普500ETF` 出来一片乱码"就是这个：通道把中文回成
        字面量 `\\u6807\\u666e500ETF\\u535a\\u65f6`，原样送进界面就是那串东西。

        ★ 钉两件事：①转义串还原成中文；②真中文那一路**一个字符都不动**
        ——同一台机器上量到过两种形状，别拿一种替掉另一种。
        """
        hits = search_instruments("x", fetch_text=_search_fetcher(_ESCAPED_SEARCH_PAYLOAD))

        assert [h.code for h in hits] == ["513500", "159612", "600519"]
        assert [h.name for h in hits] == ["标普500ETF博时", "标普500ETF国泰", "贵州茅台"]

    def test_the_escaped_payload_is_pure_ascii(self):
        """把**形状**本身钉住：这份夹具里一个非 ASCII 字节都没有，中文全是
        `\\uXXXX`。★ 这就是它最坏的地方——`_decode` 那一层完全正常
        （字节本来就是 ASCII），所以"编码回退链"永远救不了它。"""
        assert _ESCAPED_SEARCH_PAYLOAD.isascii()

    def test_a_surrogate_pair_comes_back_as_one_character(self):
        """★ 非 BMP 字符是**两个**转义拼出来的一个字（`\\ud83d\\ude00` → 😀）。
        只做 `\\uXXXX` → `chr` 会留下两个**孤立代理**，而它一声不响，直到
        写名称表那一步才炸 `UnicodeEncodeError`。"""
        text = r'v_hint="sh~511990~\ud83d\ude00\u57fa\u91d1~jj~MMF";'
        hits = search_instruments("x", fetch_text=_search_fetcher(text))

        assert hits[0].name == "😀基金"
        assert hits[0].name.encode("utf-8"), "含孤立代理的话这一行当场抛"

    def test_a_dead_channel_is_unavailable_not_an_empty_result(self):
        """★ 通道不通必须和"没搜到"分开。混在一起的话，用户看到的是
        "没有这只标的"，而真相是网络断了——他会去找别的代码。"""
        def dead(url, params, timeout):
            raise DataSourceUnavailable("连不上")

        with pytest.raises(DataSourceUnavailable):
            search_instruments("贵州茅台", fetch_text=dead)


# --------------------------------------------------------------------------- 真实接口

#: ★ 联网的冒烟测试**只在显式打开时被收集**（`SOXA_LIVE=1`）。
#: 用"不收集"而不是 `pytest.mark.skip`，因为本仓库的不变量是**零跳过**：
#: 一个长期显示"skipped"的测试最后会被所有人无视（`docs/semantics.md` §2.5）。
if os.environ.get("SOXA_LIVE") == "1":

    class TestLive:
        """真实通道的冒烟测试。会联网、会受对方限流影响，所以默认不收集。"""

        def test_tencent_and_sina_agree_on_the_same_day(self):
            tencent = HttpQuoteSource(transports=(TencentTransport(),))
            sina = HttpQuoteSource(transports=(SinaTransport(),))
            a = tencent.get_bars("600519", "2024-12-16", "2024-12-20", fqt=0)
            b = sina.get_bars("600519", "2024-12-16", "2024-12-20", fqt=0)
            for col in ("open", "high", "low", "close"):
                assert a[col].tolist() == pytest.approx(b[col].tolist()), col

        def test_tencent_gives_an_adjusted_series(self):
            source = HttpQuoteSource(transports=(TencentTransport(),))
            front = source.get_bars("600519", "2024-12-16", "2024-12-20", fqt=1)
            back = source.get_bars("600519", "2024-12-16", "2024-12-20", fqt=2)
            raw = source.get_bars("600519", "2024-12-16", "2024-12-20", fqt=0)
            assert front["close"].tolist() != raw["close"].tolist(), "前复权没有生效"
            assert back["close"].tolist() != raw["close"].tolist(), "后复权没有生效"

        def test_search_finds_the_right_code_for_a_name(self):
            """★ 联网验一次"按名字搜"：这条线是用户唯一的取名入口。

            断言的是**几只真实的、名字有歧义的标的**——「沪深300ETF」在沪市
            和深市各有一只，正确行为是两只都给出来，而不是替用户挑一只。
            """
            etfs = search_instruments("沪深300ETF")
            assert any(h.code == "510300" for h in etfs), [h.label for h in etfs]
            assert len(etfs) > 1, "同名标的应该都列出来，让用户自己挑"

            mao = search_instruments("贵州茅台")
            assert mao and mao[0].code == "600519", [h.label for h in mao]

            # 指数带前缀：裸着填 000001 会被当成平安银行。
            idx = search_instruments("上证指数")
            assert any(h.code == "sh000001" for h in idx), [h.label for h in idx]

        def test_a_long_window_needs_pagination(self):
            source = HttpQuoteSource(transports=(TencentTransport(),))
            bars = source.get_bars("600519", "2020-01-01", "2024-12-31", fqt=1)
            assert len(bars) > TencentTransport.page_rows
