"""落盘缓存（`quant/data/cache.py`）的测试。

**全部离线**：上游是一个计数用的假源，盘上是一个 `tmp_path`。既不联网，也不碰
仓库里真实的 `data/cache/`。

★ 本文件里最要紧的两条，都是"**悄悄错**"而不是"报错"的类型：

1. **`as_of` 陈旧还能命中。** 前复权价每次除权都会被追溯改写，缓存判据一旦只
   看"文件在不在"，你会拿到一条用旧基准折算的历史，而它看起来完全正常。
2. **缓存自己的毛病被报成 `NoDataError`。** `DataPortal` 只吞 `NoDataError`
   （`portal.py:150-160`），于是"CSV 坏了"会变成"这只标的尚未上市"——
   回测少一只标的、界面一字不报，数字还照样出来。
"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from quant.data.base import DataSource
from quant.data.cache import DiskBarCache
from quant.data.calendar import latest_closed_session
from quant.data.portal import DataPortal
from quant.data.sources import MemorySource
from quant.data.calendar import TradingCalendar
from quant.exceptions import DataSourceUnavailable, NoDataError

# --------------------------------------------------------------------------- 夹具

_DAYS = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]


def _rows(code: str = "AAA", start: float = 10.0) -> list[dict]:
    """四根好算的日线：每天 +0.1。"""
    return [
        {"date": day, "open": start + i / 10, "high": start + i / 10 + 0.05,
         "low": start + i / 10 - 0.05, "close": start + i / 10, "volume": 1000 + i}
        for i, day in enumerate(_DAYS)
    ]


class CountingSource(DataSource):
    """包住一个真源，记下每一次 `get_bars` 的实参。

    "命中时上游一次都没被调用"这种断言，只有计数器能证。
    """

    name = "counting"

    def __init__(self, inner: DataSource) -> None:
        self.inner = inner
        self.calls: list[tuple] = []

    def get_bars(self, code, start=None, end=None, freq="d", fqt=1):
        self.calls.append((code, start, end, freq, fqt))
        return self.inner.get_bars(code, start=start, end=end, freq=freq, fqt=fqt)


class BoomSource(DataSource):
    """按指令炸的源，用来验错误语义。"""

    name = "boom"

    def __init__(self, exc: Exception) -> None:
        self.exc = exc
        self.calls = 0

    def get_bars(self, code, start=None, end=None, freq="d", fqt=1):
        self.calls += 1
        raise self.exc


@pytest.fixture
def upstream() -> CountingSource:
    return CountingSource(MemorySource.from_rows({"AAA": _rows()}))


@pytest.fixture
def cache(tmp_path, upstream) -> DiskBarCache:
    """as_of 钉在 2024-02-01（晚于夹具数据的最后一天）。"""
    return DiskBarCache(upstream, tmp_path, as_of_now=lambda: pd.Timestamp("2024-02-01"))


def _window(cache, code="AAA", start="2024-01-02", end="2024-01-05", **kw):
    return cache.get_bars(code, start=start, end=end, **kw)


# --------------------------------------------------------------------------- 基本命中


class TestHitAndMiss:
    def test_second_call_does_not_touch_the_upstream(self, cache, upstream):
        first = _window(cache)
        second = _window(cache)
        assert len(upstream.calls) == 1, "第二次应当命中缓存，不再问上游"
        assert cache.hits == 1 and cache.misses == 1
        pd.testing.assert_frame_equal(first, second)

    def test_writing_to_disk_does_not_fetch_a_second_time(self, cache, upstream):
        """★ 写盘不能触发第二次取数——真实行情下那是多一次网络往返。"""
        _window(cache)
        assert len(upstream.calls) == 1

    def test_the_cached_frame_is_the_same_data(self, cache, upstream):
        _window(cache)
        cached = _window(cache)
        expected = upstream.inner.get_bars("AAA", start="2024-01-02", end="2024-01-05")
        pd.testing.assert_frame_equal(cached, expected)

    def test_a_narrower_window_is_cut_out_of_the_cached_file(self, cache, upstream):
        _window(cache, start="2024-01-02")
        narrowed = _window(cache, start="2024-01-04")
        assert len(upstream.calls) == 1, "更窄的窗口应当直接截取，不必重取"
        assert [d.strftime("%Y-%m-%d") for d in narrowed.index] == ["2024-01-04", "2024-01-05"]

    def test_nothing_is_written_when_the_cache_is_disabled(self, tmp_path, upstream):
        off = DiskBarCache(upstream, tmp_path, enabled=False,
                           as_of_now=lambda: pd.Timestamp("2024-02-01"))
        _window(off)
        _window(off)
        assert len(upstream.calls) == 2
        assert not list(tmp_path.rglob("*.csv"))

    def test_a_window_less_request_bypasses_the_cache(self, cache, upstream):
        """没有区间就不缓存——真实源本来也会因为缺区间报 DataError。"""
        cache.upstream = MemorySource.from_rows({"AAA": _rows()})
        cache.get_bars("AAA", start=None, end=None)
        assert not list(cache.root.rglob("*.csv"))

    def test_fqt_is_part_of_the_cache_key(self, cache, upstream):
        _window(cache, fqt=1)
        _window(cache, fqt=0)
        assert len(upstream.calls) == 2
        names = {p.name for p in cache.root.iterdir()}
        assert names == {"d_fqt1", "d_fqt0"}, "不同复权口径的价格不是一回事，必须分开放"


# --------------------------------------------------------------------------- 陈旧判据


class TestFreshness:
    def test_a_stale_as_of_forces_a_refetch(self, upstream, tmp_path):
        """★ 上游当时只到 01-04，却要 01-05 的数据 → 不能当命中。"""
        stale = DiskBarCache(upstream, tmp_path, as_of_now=lambda: pd.Timestamp("2024-01-04"))
        stale.get_bars("AAA", start="2024-01-02", end="2024-01-05")
        stale.get_bars("AAA", start="2024-01-02", end="2024-01-05")
        assert len(upstream.calls) == 2, "as_of 没覆盖到截止日，必须重取"

    def test_as_of_never_claims_more_than_was_asked_for(self, cache):
        """★ 只取到 01-04 的人，不能声称自己有到 02-01 的数据。"""
        cache.get_bars("AAA", start="2024-01-02", end="2024-01-04")
        entry = cache.entries()[0]
        assert entry["as_of"] == "2024-01-04"

    def test_a_later_end_than_the_cached_one_refetches(self, cache, upstream):
        cache.get_bars("AAA", start="2024-01-02", end="2024-01-04")
        cache.get_bars("AAA", start="2024-01-02", end="2024-01-05")
        assert len(upstream.calls) == 2

    def test_an_earlier_start_than_the_cached_one_refetches(self, cache, upstream):
        cache.get_bars("AAA", start="2024-01-03", end="2024-01-05")
        cache.get_bars("AAA", start="2024-01-02", end="2024-01-05")
        assert len(upstream.calls) == 2, "缓存是从 01-03 起要的，给不出 01-02"

    def test_a_late_listing_does_not_make_the_cache_useless(self, tmp_path, upstream):
        """★ 上市晚于 start 的股票，第一根 bar 就是上市日——不能因此永远不命中。

        判据用的是 `requested_start`（我**要过**哪天），不是"文件里第一根是哪天"。
        """
        src = CountingSource(MemorySource.from_rows({
            "LATE": [r for r in _rows("LATE") if r["date"] >= "2024-01-04"],
        }))
        late = DiskBarCache(src, tmp_path, as_of_now=lambda: pd.Timestamp("2024-02-01"))
        late.get_bars("LATE", start="2024-01-02", end="2024-01-05")   # 要到 01-02，只有 01-04 起
        late.get_bars("LATE", start="2024-01-02", end="2024-01-05")   # 必须命中
        assert len(src.calls) == 1


# --------------------------------------------------------------------------- 坏缓存


class TestBrokenCacheIsAlwaysAMiss:
    """★ 缓存的任何毛病都只能导致"重取"，**绝不能**变成 `NoDataError`。"""

    def _bar_file(self, cache) -> "object":
        return next(cache.root.rglob("*.csv"))

    def _meta_file(self, cache):
        return next(cache.root.rglob("_meta.json"))

    def test_a_corrupt_csv_is_refetched(self, cache, upstream):
        _window(cache)
        self._bar_file(cache).write_text("这不是,一个csv\n随便,写点\n", encoding="utf-8")
        bars = _window(cache)                       # 不能抛异常
        assert len(upstream.calls) == 2, "坏掉的 CSV 应当重取"
        assert bars["close"].tolist() == [10.0, 10.1, 10.2, 10.3]

    def test_a_truncated_csv_is_refetched(self, cache, upstream):
        _window(cache)
        path = self._bar_file(cache)
        path.write_text("date,open,high,low,close,volume\n", encoding="utf-8")
        _window(cache)
        assert len(upstream.calls) == 2

    def test_a_corrupt_meta_file_is_a_miss(self, cache, upstream):
        _window(cache)
        self._meta_file(cache).write_text("{ 这不是 json", encoding="utf-8")
        bars = _window(cache)
        assert len(upstream.calls) == 2
        assert len(bars) == 4

    def test_meta_with_a_missing_field_is_a_miss(self, cache, upstream):
        _window(cache)
        path = self._meta_file(cache)
        path.write_text(json.dumps({"AAA": {"as_of": "2024-01-05"}}), encoding="utf-8")
        _window(cache)
        assert len(upstream.calls) == 2

    def test_a_deleted_csv_with_meta_intact_is_a_miss(self, cache, upstream):
        _window(cache)
        self._bar_file(cache).unlink()
        bars = _window(cache)
        assert len(upstream.calls) == 2
        assert len(bars) == 4

    def test_the_repair_reaches_the_disk_so_later_runs_are_clean(self, cache, upstream, tmp_path):
        """坏文件修好之后，**盘上的内容**必须是好的。

        只断言"文件被删了"是不够的——删完紧接着又会写一份新的，所以真正要看的是
        "下一个进程从盘上读到的数据对不对"。这里另起一个缓存实例（内存里什么都
        没有）去读同一个目录。
        """
        _window(cache)
        self._bar_file(cache).write_text("坏了\n", encoding="utf-8")
        _window(cache)
        fresh_process = DiskBarCache(
            upstream, tmp_path, as_of_now=lambda: pd.Timestamp("2024-02-01"))
        bars = fresh_process.get_bars("AAA", start="2024-01-02", end="2024-01-05")
        assert bars["close"].tolist() == [10.0, 10.1, 10.2, 10.3]

    def test_a_deleted_cache_directory_is_a_miss(self, cache, upstream):
        _window(cache)
        cache.clear()
        cache._readers.clear()
        bars = _window(cache)
        assert len(bars) == 4


# --------------------------------------------------------------------------- 错误语义


class TestErrorsPropagate:
    """上游的失败必须原样透传，而且**不落盘**。"""

    def test_upstream_nodata_propagates(self, tmp_path):
        """代码不存在 → `NoDataError`（允许 `DataPortal` 吞掉，当作尚未上市）。"""
        boom = BoomSource(NoDataError("没有这只标的"))
        c = DiskBarCache(boom, tmp_path, as_of_now=lambda: pd.Timestamp("2024-02-01"))
        with pytest.raises(NoDataError):
            c.get_bars("NOPE", start="2024-01-02", end="2024-01-05")

    def test_upstream_unavailable_is_not_reported_as_nodata(self, tmp_path):
        """★ 通道不通 → 必须是 `DataSourceUnavailable`。

        报成 `NoDataError` 的话，`DataPortal` 会把网络故障静默变成"该标的
        尚未上市"，回测里那只标的凭空消失而界面一字不报。
        """
        boom = BoomSource(DataSourceUnavailable("通道不通"))
        c = DiskBarCache(boom, tmp_path, as_of_now=lambda: pd.Timestamp("2024-02-01"))
        with pytest.raises(DataSourceUnavailable):
            c.get_bars("AAA", start="2024-01-02", end="2024-01-05")

    def test_a_failure_is_never_cached(self, tmp_path):
        """★ 一次网络抖动不能被钉成永久结论。"""
        boom = BoomSource(DataSourceUnavailable("通道不通"))
        c = DiskBarCache(boom, tmp_path, as_of_now=lambda: pd.Timestamp("2024-02-01"))
        for _ in range(3):
            with pytest.raises(DataSourceUnavailable):
                c.get_bars("AAA", start="2024-01-02", end="2024-01-05")
        assert boom.calls == 3, "每次都该重新尝试"
        assert not list(tmp_path.rglob("*.csv"))
        assert not list(tmp_path.rglob("_meta.json"))

    def test_nodata_is_not_cached_but_a_later_success_is(self, tmp_path):
        """先失败后成功：失败不该在盘上留下任何东西挡住后面的成功。"""
        calls = {"n": 0}

        class Flaky(DataSource):
            name = "flaky"

            def get_bars(self, code, start=None, end=None, freq="d", fqt=1):
                calls["n"] += 1
                if calls["n"] == 1:
                    raise NoDataError("第一次还没有")
                return MemorySource.from_rows({code: _rows()}).get_bars(
                    code, start=start, end=end)

        c = DiskBarCache(Flaky(), tmp_path, as_of_now=lambda: pd.Timestamp("2024-02-01"))
        with pytest.raises(NoDataError):
            c.get_bars("AAA", start="2024-01-02", end="2024-01-05")
        bars = c.get_bars("AAA", start="2024-01-02", end="2024-01-05")
        assert len(bars) == 4
        assert calls["n"] == 2


# --------------------------------------------------------------------------- 精度


class TestRoundTrip:
    def test_prices_survive_the_csv_round_trip_exactly(self, tmp_path):
        """★ 钉住 `csv_source.py:73-76` 那个坑。

        pandas 3 默认的浮点解析**不是无损的**，实测能把
        `101.10681984648953` 读成 `...951`，差 1 个 ULP。价格被悄悄扰动一个
        ULP 听起来无所谓，但它会顺着净值曲线一路放大，而且**没有任何地方会报错**。
        """
        price = 101.10681984648953
        src = MemorySource.from_rows({"AAA": [
            {"date": "2024-01-02", "open": price, "high": price,
             "low": price, "close": price, "volume": 1},
        ]})
        c = DiskBarCache(src, tmp_path, as_of_now=lambda: pd.Timestamp("2024-02-01"))
        fresh = c.get_bars("AAA", start="2024-01-02", end="2024-01-05")
        cached = c.get_bars("AAA", start="2024-01-02", end="2024-01-05")
        assert fresh["close"].iloc[0] == price
        assert cached["close"].iloc[0] == price, "从盘上读回来必须一模一样"
        pd.testing.assert_frame_equal(fresh, cached)


# --------------------------------------------------------------------------- 交易日历


class TestSessions:
    def test_sessions_goes_through_the_cache(self, cache, upstream):
        """★ `sessions()` 不能转发给上游——那会绕开缓存，白取一遍。

        基类实现（`base.py:162-186`）是逐只调 `self.get_bars`，而 `self` 就是
        这一层，所以自动命中。
        """
        cache.sessions(["AAA"], start="2024-01-02", end="2024-01-05")
        idx = cache.sessions(["AAA"], start="2024-01-02", end="2024-01-05")
        assert len(upstream.calls) == 1
        assert len(idx) == 4

    def test_sessions_skips_a_missing_code(self, tmp_path, upstream):
        c = DiskBarCache(MemorySource.from_rows({"AAA": _rows(), "BBB": _rows()}),
                         tmp_path, as_of_now=lambda: pd.Timestamp("2024-02-01"))
        idx = c.sessions(["AAA", "NOPE"], start="2024-01-02", end="2024-01-05")
        assert len(idx) == 4

    def test_latest_closed_session_is_strictly_before_today(self):
        """口径：严格早于今天。周日 → 上周五。"""
        cal = TradingCalendar()
        # 2026-09-13 是周日，它的前一个交易日是周五 09-11。
        assert latest_closed_session("2026-09-13", cal).strftime("%Y-%m-%d") == "2026-09-11"
        # 周四 → 前一天周三，**不是**周四自己（当天还没收盘）。
        assert latest_closed_session("2026-09-10", cal).strftime("%Y-%m-%d") == "2026-09-09"
        # 周一 → 上周五。
        assert latest_closed_session("2026-09-14", cal).strftime("%Y-%m-%d") == "2026-09-11"

    def test_latest_closed_session_skips_a_whole_holiday(self):
        """10-08 的"前一个交易日"要跨过整个国庆假期，落到 09-30。

        ⚠️ 这里刻意**不用** 10-09 举例：10-08 本身是交易日（2026 年国庆休市是
        10-01/02/05/06/07，见 `A_SHARE_HOLIDAYS`），所以 10-09 的答案只是 10-08，
        跨不过假期，测不出"跳过"这件事。
        """
        cal = TradingCalendar()
        assert latest_closed_session("2026-10-08", cal).strftime("%Y-%m-%d") == "2026-09-30"

    def test_latest_closed_session_skips_the_spring_festival(self):
        """春节：02-24 的"前一个交易日"要跨过 02-16 ~ 02-23（含中间那个周末）。"""
        cal = TradingCalendar()
        assert latest_closed_session("2026-02-24", cal).strftime("%Y-%m-%d") == "2026-02-13"


# --------------------------------------------------------------------------- 与门户/引擎对接


class TestItPlugsIntoThePortal:
    def test_the_portal_consumes_a_cached_source(self, cache, upstream):
        portal = DataPortal(cache, ["AAA"], TradingCalendar(),
                            "2024-01-02", "2024-01-05", warmup=0)
        assert len(portal.sessions) == 4
        assert len(portal.raw("AAA")) == 4
        assert len(upstream.calls) <= 2, "门户取数应当走缓存，不该反复打上游"


# --------------------------------------------------------------------------- 维护


class TestMaintenance:
    def test_describe_reports_count_size_and_as_of(self, cache):
        assert cache.describe() == "缓存为空"
        _window(cache)
        text = cache.describe()
        assert "缓存 1 只" in text
        assert "截止 2024-01-05" in text

    def test_entries_expose_provenance(self, cache):
        _window(cache)
        (entry,) = cache.entries()
        assert entry["code"] == "AAA"
        assert entry["requested_start"] == "2024-01-02"
        assert entry["as_of"] == "2024-01-05"
        assert entry["rows"] == 4
        assert entry["dir"] == "d_fqt1"

    def test_clear_removes_the_files_and_resets_counters(self, cache):
        _window(cache)
        cache.clear()
        assert not cache.root.exists()
        assert cache.hits == 0 and cache.misses == 0
        assert cache.describe() == "缓存为空"

    def test_clearing_an_empty_cache_is_harmless(self, cache):
        cache.clear()
        cache.clear()
        assert not cache.root.exists()

    def test_the_cache_dir_is_outside_the_package(self, cache):
        """★ 默认位置必须在仓库根下的 `data/`（已被 .gitignore 忽略），

        放进 `quant/` 里就会被提交进仓库。
        """
        from quant.data.cache import DEFAULT_CACHE_ROOT

        assert "quant" not in DEFAULT_CACHE_ROOT.parts
        assert DEFAULT_CACHE_ROOT.parts[-1] == "bars"

    def test_the_name_says_it_is_a_cache(self, cache, upstream):
        assert cache.name == "cache(counting)"
        assert "DiskBarCache" in repr(cache)
