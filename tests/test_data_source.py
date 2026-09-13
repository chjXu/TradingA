"""数据源与前视防护测试。"""

from __future__ import annotations

import pandas as pd
import pytest

from quant.data.base import standardize_bars
from quant.data.portal import DataPortal
from quant.data.sources import CsvSource, MemorySource
from quant.data.synthetic import SyntheticSource
from quant.exceptions import DataError, LookaheadError, NoDataError


class TestStandardizeBars:
    """列名归一化。qstock 在不同接口上返回的列名并不一致。"""

    def test_chinese_columns_are_mapped(self):
        raw = pd.DataFrame({
            "日期": ["2024-01-02", "2024-01-03"],
            "开盘": [1.0, 2.0], "最高": [1.1, 2.1],
            "最低": [0.9, 1.9], "收盘": [1.0, 2.0],
            "成交量": [10, 20],
        })
        out = standardize_bars(raw, "测试")
        assert list(out.columns) == ["open", "high", "low", "close", "volume"]
        assert isinstance(out.index, pd.DatetimeIndex)
        assert out["close"].tolist() == [1.0, 2.0]

    def test_date_column_is_promoted_to_index(self):
        raw = pd.DataFrame({
            "date": ["2024-01-02"],
            "open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0], "volume": [1],
        })
        out = standardize_bars(raw, "测试")
        assert out.index[0] == pd.Timestamp("2024-01-02")

    def test_compact_date_strings_are_parsed(self):
        """'20240102' 与 '2024-01-02' 必须归一成同一个索引。"""
        raw = pd.DataFrame({
            "date": ["20240102"],
            "open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0], "volume": [1],
        })
        assert standardize_bars(raw, "测试").index[0] == pd.Timestamp("2024-01-02")

    def test_missing_required_column_raises(self):
        raw = pd.DataFrame({"date": ["2024-01-02"], "open": [1.0], "close": [1.0]})
        with pytest.raises(DataError, match="缺少必需列"):
            standardize_bars(raw, "测试")

    def test_empty_frame_raises(self):
        with pytest.raises(NoDataError):
            standardize_bars(pd.DataFrame(), "测试")

    def test_duplicate_dates_keep_last(self):
        raw = pd.DataFrame({
            "date": ["2024-01-02", "2024-01-02"],
            "open": [1.0, 5.0], "high": [1.0, 5.0], "low": [1.0, 5.0],
            "close": [1.0, 5.0], "volume": [1, 5],
        })
        out = standardize_bars(raw, "测试")
        assert len(out) == 1 and out["close"].iloc[0] == 5.0

    def test_rows_without_close_are_dropped(self):
        raw = pd.DataFrame({
            "date": ["2024-01-02", "2024-01-03"],
            "open": [1.0, 2.0], "high": [1.0, 2.0], "low": [1.0, 2.0],
            "close": [1.0, None], "volume": [1, 2],
        })
        assert len(standardize_bars(raw, "测试")) == 1


class TestMemorySource:
    def test_reads_and_slices(self, tiny_source):
        assert len(tiny_source.get_bars("UP")) == 4
        assert len(tiny_source.get_bars("UP", start="2024-01-03")) == 3
        assert len(tiny_source.get_bars("UP", end="2024-01-03")) == 2

    def test_unknown_code_raises(self, tiny_source):
        with pytest.raises(NoDataError, match="没有标的"):
            tiny_source.get_bars("NOPE")

    def test_empty_slice_raises(self, tiny_source):
        with pytest.raises(NoDataError, match="区间内没有数据"):
            tiny_source.get_bars("UP", start="2025-01-01")


class TestCsvRoundTrip:
    """P1 的验收条件：导出再读回，必须逐位相等。"""

    def test_round_trip_is_bit_exact(self, synthetic_source, tmp_path):
        codes = list(synthetic_source.codes)
        CsvSource.dump(synthetic_source, codes, tmp_path)
        back = CsvSource(tmp_path)
        for code in codes:
            original = synthetic_source.get_bars(code)
            restored = back.get_bars(code)
            assert original.equals(restored), (
                f"{code} 往返后不相等——CSV 序列化或解析损失了精度。"
                "注意 CsvSource 用的是 float_precision='round_trip'"
            )

    def test_dump_skips_unavailable_symbols(self, clean_source, tmp_path):
        """尚未上市的标的应被跳过，而不是让整个导出失败。"""
        written = CsvSource.dump(clean_source, ["AAA", "不存在的标的"], tmp_path)
        assert [p.stem for p in written] == ["AAA"]

    def test_available_codes(self, synthetic_source, tmp_path):
        CsvSource.dump(synthetic_source, list(synthetic_source.codes), tmp_path)
        assert sorted(CsvSource(tmp_path).available_codes()) == sorted(synthetic_source.codes)

    def test_missing_directory_raises(self, tmp_path):
        with pytest.raises(NoDataError, match="目录不存在"):
            CsvSource(tmp_path / "nope")


class TestSyntheticSource:
    def test_deterministic_for_same_seed(self):
        kwargs = dict(codes=["X"], start="2022-01-01", end="2023-12-31", seed=99)
        assert SyntheticSource(**kwargs).get_bars("X").equals(
            SyntheticSource(**kwargs).get_bars("X")
        )

    def test_different_seeds_differ(self):
        a = SyntheticSource(["X"], "2022-01-01", "2023-12-31", seed=1).get_bars("X")
        b = SyntheticSource(["X"], "2022-01-01", "2023-12-31", seed=2).get_bars("X")
        assert not a.equals(b)

    def test_adding_a_symbol_does_not_disturb_the_others(self):
        """参数扫描会改股票池，已有标的的序列不应该跟着漂移。"""
        one = SyntheticSource(["A"], "2022-01-01", "2023-12-31", seed=5).get_bars("A")
        two = SyntheticSource(["A", "B"], "2022-01-01", "2023-12-31", seed=5).get_bars("A")
        assert one.equals(two)

    def test_ohlc_invariants_hold(self, synthetic_source):
        """high 必须不小于 open/close，low 必须不大于它们。"""
        for code in synthetic_source.codes:
            bars = synthetic_source.get_bars(code)
            assert (bars["high"] >= bars[["open", "close"]].max(axis=1) - 1e-9).all()
            assert (bars["low"] <= bars[["open", "close"]].min(axis=1) + 1e-9).all()

    def test_prices_are_positive(self, synthetic_source):
        for code in synthetic_source.codes:
            assert (synthetic_source.get_bars(code)[["open", "high", "low", "close"]] > 0).all().all()

    def test_listing_jitter_delays_some_symbols(self, synthetic_source):
        """必须复现"某些标的比别人晚上市"这个现实——旧代码为此加过注释。"""
        starts = {c: synthetic_source.get_bars(c).index[0] for c in synthetic_source.codes}
        assert len(set(starts.values())) > 1, "所有标的同日上市，等于没测到缺数据的分支"

    def test_gaps_create_missing_sessions(self, synthetic_source):
        """停牌缺口：bar 数应当少于日历上的交易日数。"""
        for code in synthetic_source.codes:
            bars = synthetic_source.get_bars(code)
            full = synthetic_source.calendar.sessions(bars.index[0], bars.index[-1])
            assert len(bars) < len(full), f"{code} 没有停牌缺口"

    def test_limits_produce_flat_bars(self, synthetic_source):
        """一字板：high == low。"""
        total = sum(
            int((synthetic_source.get_bars(c)["high"] == synthetic_source.get_bars(c)["low"]).sum())
            for c in synthetic_source.codes
        )
        assert total > 0, "没有生成任何一字板，涨跌停拒单逻辑将无法被测到"

    def test_unknown_symbol_raises(self, synthetic_source):
        with pytest.raises(NoDataError, match="没有标的"):
            synthetic_source.get_bars("不存在")


class TestPoisoning:
    """投毒法：证明合成数据源本身可用来检出前视偏差。"""

    def test_poison_leaves_the_past_untouched(self, synthetic_source):
        cut = "2023-06-01"
        poisoned = synthetic_source.poison_after(cut)
        for code in synthetic_source.codes:
            before_clean = synthetic_source.get_bars(code).loc[:cut]
            before_poisoned = poisoned.get_bars(code).loc[:cut]
            pd.testing.assert_frame_equal(before_clean, before_poisoned, check_exact=True)

    def test_poison_changes_the_future(self, synthetic_source):
        cut = "2023-06-01"
        poisoned = synthetic_source.poison_after(cut)
        code = synthetic_source.codes[0]
        assert not synthetic_source.get_bars(code).loc[cut:].equals(
            poisoned.get_bars(code).loc[cut:]
        )


class TestDataPortal:
    """前视防护的核心。"""

    def _portal(self, source, start, end):
        from quant.data.calendar import TradingCalendar

        cal = TradingCalendar.from_sessions(source.calendar.sessions())
        return DataPortal(source, list(source.codes), cal, start, end)

    def test_view_cannot_see_the_future(self, clean_source):
        portal = self._portal(clean_source, "2022-01-01", "2023-12-31")
        view = portal.advance("2023-06-01")
        for code in clean_source.codes:
            series = view.close(code)
            assert len(series) > 0
            assert series.index[-1] <= pd.Timestamp("2023-06-01")

    def test_slice_beyond_cursor_raises(self, clean_source):
        portal = self._portal(clean_source, "2022-01-01", "2023-12-31")
        portal.advance("2022-06-01")
        with pytest.raises(LookaheadError, match="前视偏差"):
            portal.slice_upto("AAA", "2023-01-01")

    def test_cursor_cannot_rewind(self, clean_source):
        portal = self._portal(clean_source, "2022-01-01", "2023-12-31")
        portal.advance("2023-01-01")
        with pytest.raises(LookaheadError, match="不能回退"):
            portal.advance("2022-06-01")

    def test_view_reflects_advancing_cursor(self, clean_source):
        portal = self._portal(clean_source, "2022-01-01", "2023-12-31")
        early = len(portal.advance("2022-06-01").close("AAA"))
        later = len(portal.advance("2023-06-01").close("AAA"))
        assert later > early

    def test_bar_returns_none_on_a_halted_day(self, synthetic_source):
        """停牌日 `bar()` 应为 None——它是"这一天能否成交"的唯一依据。"""
        portal = self._portal(synthetic_source, "2021-01-01", "2024-12-31")
        code = synthetic_source.codes[0]
        full = synthetic_source.calendar.sessions()
        missing = full.difference(synthetic_source.get_bars(code).index)
        assert len(missing) > 0, "该数据源没有停牌日，无法测这个分支"
        view = portal.advance(missing[0])
        assert view.bar(code) is None

    def test_bar_returns_a_row_on_a_trading_day(self, synthetic_source):
        portal = self._portal(synthetic_source, "2021-01-01", "2024-12-31")
        code = synthetic_source.codes[0]
        day = synthetic_source.get_bars(code).index[50]
        view = portal.advance(day)
        assert view.bar(code) is not None
        assert float(view.bar(code)["close"]) == float(
            synthetic_source.get_bars(code).iloc[50]["close"]
        )

    def test_view_before_any_advance_raises(self, clean_source):
        portal = self._portal(clean_source, "2022-01-01", "2023-12-31")
        with pytest.raises(RuntimeError, match="advance"):
            portal.view()

    def test_missing_symbol_is_tolerated(self, clean_source):
        """尚未上市的标的应被容忍，而不是让整个回测起不来。"""
        from quant.data.calendar import TradingCalendar

        cal = TradingCalendar.from_sessions(clean_source.calendar.sessions())
        portal = DataPortal(clean_source, ["AAA", "还不存在"], cal, "2022-01-01", "2023-12-31")
        view = portal.advance("2022-06-01")
        assert view.has("AAA")
        assert not view.has("还不存在")
        assert view.bar("还不存在") is None

    def test_bar_on_returns_execution_prices(self, clean_source):
        """`bar_on` 供撮合使用，不受游标限制——这是引擎的合法需求。"""
        portal = self._portal(clean_source, "2022-01-01", "2023-12-31")
        portal.advance("2022-06-01")
        bars = clean_source.get_bars("AAA")
        day = bars.index[10]
        assert portal.bar_on(day, "AAA")["close"] == bars.iloc[10]["close"]
        # 非交易日
        assert portal.bar_on("2022-06-04", "AAA") is None   # 周六


class TestSessionsUnion:
    def test_union_covers_all_symbols(self, synthetic_source):
        """并集必须覆盖每个标的的每一根 bar。

        注意方向：不能反过来断言"并集里的每一天都在某只标的的行情里"——
        停牌日会让这条不成立，而那是正确行为。
        """
        union = synthetic_source.sessions(list(synthetic_source.codes))
        for code in synthetic_source.codes:
            bars = synthetic_source.get_bars(code)
            assert bars.index.isin(union).all(), f"{code} 有 bar 落在并集之外"

    def test_all_missing_raises(self, clean_source):
        with pytest.raises(NoDataError):
            clean_source.sessions(["不存在A", "不存在B"])
