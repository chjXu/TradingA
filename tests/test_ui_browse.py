"""数据浏览层测试。**全部不依赖 streamlit。**

## 这个文件里每条"有牙"的断言都配了一条反面

浏览页最大的风险不是崩，是**标记变成噪声**——`docs/semantics.md` §2.5：一条会对
健康结果报警的检查，最终会被所有人忽略。所以这里到处都是成对的断言：

* 停牌集合非空 ↔ `source.calendar` 减出来是空（别换成并集日历）
* 首根 bar 之前的日子**不在**停牌里 ↔ 不夹取就会多出 13 天
* 贴板标记是精确的那一批 ↔ 单侧比较会多认 25~29 个，且全在真涨跌停次日
* 一字板非空 ↔ `with_limits=False` 一个都没有
* 20% 标的的一字板**都不算拒单** ↔ 10% 标的的全部算（两个幅度各说各的事）

只写前半句的话，把实现改成"永远返回空集"也能全绿。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.backtest.engine import BacktestEngine
from quant.data.calendar import TradingCalendar
from quant.data.instrument import Instrument
from quant.data.synthetic import SyntheticSource
from quant.exceptions import ConfigError, NoDataError
from quant.strategy.registry import build
from quant.ui import browse
from quant.ui.browse import (
    MA_WINDOWS,
    BrowseData,
    _at_limit,
    _suspension,
    build_browse,
    mark_self_check,
)
from quant.ui.presets import SOURCE_REAL, cost_model_for
from quant.ui.runner import RunSpec, build_source

START, END = "2022-01-01", "2024-12-31"

#: 有停牌缺口的种子。seed=42 的 `沪深300ETF` 恰好一天都不缺（真实存在的巧合），
#: 所以凡是需要缺口非空的断言都用 7——用 42 会以为实现坏了。
GAP_SEED = 7


def _spec(**kwargs) -> RunSpec:
    kwargs.setdefault("start", START)
    kwargs.setdefault("end", END)
    kwargs.setdefault("seed", GAP_SEED)
    return RunSpec(strategy="buy_and_hold", codes=kwargs.pop("codes", ("A",)), **kwargs)


def _browse(code: str = "A", **kwargs) -> BrowseData:
    spec = _spec(**kwargs)
    return build_browse(spec, code)


# ------------------------------------------------------------------ 停牌

class TestSuspension:
    def test_suspension_is_calendar_minus_frame_clipped_to_the_bars(self):
        """停牌 = 真日历 − 行情，且夹在首末 bar 之间。

        三条一起断：在日历里、不在行情里、在首末 bar 之间。少任何一条都会
        把"还没上市"或"根本不是交易日"混进来。
        """
        data = _browse()
        grid = TradingCalendar().sessions(data.start, data.end)

        assert len(data.suspended) > 0, "seed=7 这份数据实测有停牌，为 0 说明取数变了"
        assert data.suspended.isin(grid).all()
        assert not data.suspended.isin(data.bars.index).any()
        assert data.suspended.min() >= data.bars.index[0]
        assert data.suspended.max() <= data.bars.index[-1]

    def test_suspended_days_are_weekdays_never_weekends(self):
        """★ "不对健康结果报警"的可执行版本。

        位置轴（而不是日期轴）的全部意义就在这里：周末不占格子，所以停牌标记
        永远不会落到周末上。落在周末 = 说明有人把 x 轴换成了日期轴。
        """
        data = _browse()
        assert all(day.weekday() < 5 for day in data.suspended)

    def test_the_union_calendar_would_find_nothing(self):
        """★ 反面：`source.calendar` 绝不能用来算停牌。

        `DataSource.calendar` 是各标的 frame 的**并集**（`synthetic.py:96-100`），
        单标的源里它就等于那唯一的 frame——差集永远是空，一个停牌都找不到。
        而 UI 默认那 3 个标的的并集恰好覆盖全部交易日（**再加上基准就更覆盖了**），
        所以这个 bug 在端到端冒烟里**看不出来**：真实日历有洞，并集日历没有。

        这条直接对着数据源断，就是为了让"顺手改成 source.calendar"立刻变红。
        洞里到底几个不重要（随区间变，实测 9 个），重要的是**一个有、一个是零**。
        """
        src = SyntheticSource(["A"], START, END, seed=GAP_SEED)
        frame = src.get_bars("A")
        lo, hi = frame.index[0], frame.index[-1]
        true_grid = TradingCalendar().sessions(lo, hi)

        assert len(true_grid.difference(frame.index)) >= 5, "真日历里有洞"
        assert len(src.calendar.sessions(lo, hi).difference(frame.index)) == 0, (
            "并集日历减出来必须是空的——这正是它不能用来算停牌的原因"
        )

    def test_the_leading_gap_is_not_listed_as_suspension(self):
        """★ 夹取：首根 bar 之前的空格是"还没上市"，不是停牌。

        ★ 直接测纯函数。默认取数路径够不到这一段——`SOURCE_PAD`（420 自然日
        ≈290 个交易日）大于 `max_listing_delay`（250），所以标的在区间起点
        总是已经上市（见下面 `test_listed_late_is_inert_on_the_default_path`）。
        够不到不等于可以不算：绕过 `build_source` 的调用方（含本文件的
        `TestSameDataAsTheEngine`）就会走到这条路上。
        """
        grid = TradingCalendar().sessions("2022-01-04", "2022-12-30")
        # 晚 13 个交易日才上市，中间再停牌 2 天。
        bars = grid[13:].delete([3, 4])

        suspended, listed_late = _suspension(grid, bars)

        assert listed_late is True
        assert len(suspended) == 2, "上市的 13 个交易日不算停牌，只剩中间那 2 天"
        assert not suspended.isin(grid[:13]).any()
        assert suspended.isin(grid[13:]).all()

    def test_listed_late_is_inert_on_the_default_path(self):
        """默认取数路径下 `listed_late` 恒为 False——因为 `SOURCE_PAD` 足够大。

        写出来是免得有人看见这个字段以为它天天在报。真正会走到它的地方是
        `_suspension` 的直接测试（上一条）。
        """
        assert _browse().listed_late is False

    def test_suspension_runs_merge_across_weekends(self):
        """停牌按**格子相邻**合并成段，不是按日期相邻。

        按日期差判的话，每个周末都会把一段停牌断成两截——"停牌 3 段"变成
        "停牌 9 段"，而每一段看着都像真的。
        """
        data = _browse()
        runs = data.suspension_runs()

        assert sum(days for _, _, days in runs) == len(data.suspended)
        assert len(runs) == len(_runs_by_position(data))
        # 段内相邻、段间不相邻——这才是"合并过了"的意思。
        for first, last, days in runs:
            assert first <= last and days >= 1
        positions = [data.x_of(pd.DatetimeIndex([first]))[0] for first, _, _ in runs]
        assert len(set(positions)) == len(runs)

    def test_empty_window_reports_why_instead_of_crashing(self, monkeypatch):
        """整段没行情的日子当区间：0 根 bar，但报得出原因、不抛。

        `set_ylim(NaN, NaN)` 会抛 `ValueError`（实测），所以"0 根 bar"必须是
        一条走到黑的路，而不是留给绘图去炸。

        ★ 这里必须**钉住数据源**：行情依赖请求的区间（随机数序列是按顺序取的），
        所以"A 在那个区间里停牌的那天"换一个区间去查，那天**可能就有行情了**
        （实测踩过）。所以造一份跨全区的源、找出它自己的一整段停牌，再让浏览页
        只查那一段。

        （区间取成整段停牌，而不是某一天：既然是同一份数据，"整个窗口都在停牌"
        完全真实，而且 `start == end` 被共用的日期检查拦着——那条规则回测与浏览
        同一条，不该为了测试放宽。）
        """
        source = SyntheticSource(["A"], "2020-11-08", END, seed=GAP_SEED)
        frame = source.get_bars("A")
        grid = TradingCalendar().sessions(frame.index[0], END)
        holes = grid.difference(frame.index)

        positions = grid.get_indexer(holes)
        breaks = np.flatnonzero(np.diff(positions) != 1)
        starts = np.concatenate([[0], breaks + 1])
        ends = np.concatenate([breaks, [len(positions) - 1]])
        first, last = max(zip(starts, ends), key=lambda pair: pair[1] - pair[0])
        assert last > first, "需要一段至少两天的停牌，否则窗口会退化成一天"

        monkeypatch.setattr(browse, "build_source", lambda spec: (source, []))
        empty = build_browse(
            _spec(start=f"{holes[first]:%Y-%m-%d}", end=f"{holes[last]:%Y-%m-%d}"), "A")

        assert empty.n_bars == 0
        # 整个窗口都在日历里、都没有行情 → 全是停牌，而且合成一段。
        assert len(empty.suspended) == empty.n_sessions > 1
        assert len(empty.suspension_runs()) == 1
        assert any("一根 bar 都没有" in note for note in empty.notes)
        assert empty.counts_text().count("0") >= 3, "计数行要把 0 写出来"
        assert empty.at_limit.equals(pd.DatetimeIndex([]))
        assert all(len(values) == 0 for values in empty.ma.values())


# ------------------------------------------------------------------ 涨跌停

class TestLimits:
    def test_one_word_days_are_exactly_the_flat_bars(self):
        data = _browse()
        flat = data.bars.index[data.bars["high"] == data.bars["low"]]
        assert data.one_word.equals(flat)
        assert len(data.one_word) > 0

    def test_switching_the_flag_off_leaves_nothing(self):
        """★ 反面：`with_limits=False` 必须一个标记都没有。"""
        off = _browse(with_limits=False)
        assert len(off.one_word) == 0
        assert len(off.at_limit) == 0
        assert off.self_check is None, "开关关着时自检不许报警"

    def test_the_limit_argument_is_really_used(self):
        """★ 幅度是参数，不是写死的 0.10。

        拿同一份 10% 的数据，分别按 10% 和 5% 判：前者非空、后者必须是空的。
        实现里若把幅度写死成 0.10，第二次调用就会返回非空 → 红。
        """
        data = _browse()
        move = (data.bars["open"] / data.prev_close - 1.0)

        assert len(_at_limit(data.bars.index, move, 0.10)) > 0
        assert len(_at_limit(data.bars.index, move, 0.05)) == 0

    def test_the_limit_comes_from_the_instrument_not_the_generator(
        self, monkeypatch
    ):
        """★ 幅度取**标的自己的**规则，**不**取生成器造板的那个字段。

        换一个用 5% 造板的源：那 15 天的开盘价精确落在 ±5% 上，但 `"A"` 这个
        代码对应的涨跌停是 ±10%——所以它们**一个都不该被标成贴板**，因为在
        回测里那 15 天全都成交得了。

        ★ 判据本来就是这样（`BrowseData.locked` 一直用 `Instrument`），只有
        画标记这一处曾经读生成器配置，于是同一页上"画着贴板标记"和"回测里
        没拒单"自相矛盾。把 `Instrument.from_code` 换回 `source.config.limit_pct`
        这条立刻红——那正是这条测试守着的东西。
        """
        source = SyntheticSource(["A"], "2020-11-08", END, seed=GAP_SEED,
                                 limit_pct=0.05)
        monkeypatch.setattr(browse, "build_source", lambda spec: (source, []))
        data = build_browse(_spec(), "A")

        move = (data.bars["open"] / data.prev_close - 1.0).to_numpy()
        five = data.bars.index[np.abs(np.abs(move) - 0.05) < 1e-6]

        assert len(five) > 0, "这份数据确实是按 5% 造的"
        assert Instrument.from_code("A").limit_pct == 0.10, (
            "这条测试的全部意义在于两个幅度**不一样**"
        )
        assert len(data.at_limit) == 0, "5% 的板不是这只标的的涨跌停"
        assert data.self_check is None

    def test_at_limit_matches_the_generators_signature_exactly(self):
        """★ `at_limit` 与"精确签名"逐日相同：零假阳、零漏检。

        生成器把开盘价**精确**写成 `前收 × (1 ± limit_pct)`（`synthetic.py:188`），
        所以真值集可以算得比实现更严（1e-9）。用**无缺口**的那份，免得"行被
        挖掉"混进来（那是另一回事，见下一条）。
        """
        data = _browse(with_gaps=False)
        move = (data.bars["open"] / data.prev_close - 1.0).to_numpy()
        fine = np.isfinite(move)
        truth = data.bars.index[fine & (np.abs(np.abs(move) - 0.10) < 1e-9)]

        assert len(truth) > 0
        assert data.at_limit.equals(truth)

    def test_a_one_sided_rule_would_manufacture_a_fake_pattern(self):
        """★ 反面，而且是最重要的那一条：单侧比较会**造出一个规律**。

        `_apply_limits` 只改写当日 OHLC，而**次日的开盘价是用改写前的价格路径
        算好的**（`synthetic.py` 里 `opens` 早于 `_apply_limits`）——于是跌停
        之后的那一天，开盘价相对当日收盘会凭空跳出 +10%~+18%。只看 `open` 的
        单侧规则会把它们全判成涨停，而且**全部挤在真涨跌停的次日**，在图上排成
        "跌停次日必反包"。

        这条测试用同一份数据算一遍那个**被否决的**规则，把差距钉在原地：以后
        有人把双侧改成单侧、或者把容差放回 1e-3，这里会红。
        """
        data = _browse(with_gaps=False)
        move = (data.bars["open"] / data.prev_close - 1.0).to_numpy()
        fine = np.isfinite(move)
        loose = data.bars.index[fine & ((move >= 0.10 - 1e-4) | (move <= -(0.10 - 1e-4)))]
        extra = loose.difference(data.at_limit)
        previous = data.bars.index[data.bars.index.get_indexer(extra) - 1]

        assert len(extra) >= 15, "单侧规则实测多认 25~29 个；少了说明数据变了"
        # 多出来的**每一个**都紧跟在一个真涨跌停日之后——这才是它成为"规律"的原因。
        assert previous.isin(data.at_limit).all()

    def test_gaps_never_manufacture_a_mark(self):
        """★ 双胞胎：有缺口那份的标记必须是没缺口那份的子集。

        少掉的是"行本身被挖掉了"和"前一根被挖掉了"（`_carve_gaps` 在
        `_apply_limits` **之后**跑，用的是同一串 rng，所以涨跌停的位置逐位相同）
        ——这是已知漏检，写在 docstring 里，这里要求它**可解释**。
        反向的一条更重要：缺口绝不能**多**出标记。
        """
        gapped = _browse(with_gaps=True)
        whole = _browse(with_gaps=False)

        assert len(gapped.at_limit) < len(whole.at_limit), "这份数据确实被挖掉了行"
        assert not len(gapped.at_limit.difference(whole.at_limit)), "缺口不该造出新标记"
        assert not len(gapped.one_word.difference(whole.one_word))

        carved = whole.bars.index.difference(gapped.bars.index)
        assert len(carved) > 0
        # 被挖掉那天的"下一根 bar"——它的前收盘因此换了人。
        successor = whole.bars.index[
            whole.bars.index.get_indexer(carved, method="bfill")]
        missing = whole.at_limit.difference(gapped.at_limit)
        assert (missing.isin(carved) | missing.isin(successor)).all(), (
            "少掉的标记必须都能用「那天的行被挖了」或「前一根被挖了」解释"
        )

    @pytest.mark.parametrize("code", ["沪深300ETF", "300750", "纳指科技ETF"])
    def test_locked_uses_the_instruments_own_limit(self, code):
        """★ 两个幅度回答两个不同的问题，都要在。

        合成器对所有标的都用 10% 造板；而标的自己的规则可能是 20% 或没有限制。
        用同一个幅度报"回测里卖不掉"，就会跟侧栏的标的说明自相矛盾——
        图上有三十个"一字板"，而引擎**一天都没拦过**。

        * `沪深300ETF`（±10%）：一字板全部真的拒单
        * `300750`（创业板 ±20%）：一个都不拒
        * `纳指科技ETF`（跨境，无限制）：一个都不拒
        """
        data = _browse(code=code, codes=(code,))

        assert len(data.one_word) > 0, "这份数据有板，否则本测试无意义"
        assert data.locked.isin(data.one_word).all()
        if data.limit_pct == float("inf"):
            assert len(data.locked) == 0
            assert "无涨跌幅限制" in data.counts_text()
        elif data.limit_pct >= 0.2:
            assert len(data.locked) == 0, "10% 的一字板够不到 20% 的限"
            assert "±20%" in data.counts_text()
        else:
            assert len(data.locked) == len(data.one_word)


# ------------------------------------------------------------------ 零成交

class TestZeroVolume:
    def test_zero_volume_rows_exist_and_are_not_suspensions(self):
        data = _browse()
        assert len(data.zero_volume) > 0
        assert data.zero_volume.isin(data.bars.index).all()
        assert (data.bars.loc[data.zero_volume, "volume"] == 0).all()
        assert not len(data.zero_volume.intersection(data.suspended))

    def test_switching_the_flag_off_leaves_nothing(self):
        """★ 反面：`with_zero_volume=False` 一个都没有。"""
        assert len(_browse(with_zero_volume=False).zero_volume) == 0


# ------------------------------------------------- 与回测同一份行情

class TestSameDataAsTheEngine:
    """★ 这一页画出来的，必须是**回测看到的那一份**。"""

    def test_frames_match_the_engine_portal_and_so_do_the_moving_averages(self):
        """对着引擎自己造的 `DataPortal` 比，而不是对着本模块的取数比。

        比"自己和自己"是废话：`build_browse` 内部就是用 `DataPortal` 取的。
        有牙的是**换一条构造路径**——`BacktestEngine._make_portal` 用的是引擎
        默认的并集日历，`build_browse` 传的是真日历，两者都必须给出同一份
        行情（含 `warmup` 的前缀，所以 MA 也必须是同一条线）。
        """
        spec = _spec(codes=("A", "B"), seed=7, warmup=20)
        source, _ = build_source(spec)
        engine = BacktestEngine(
            source, build(spec.to_build_spec()), initial_cash=1e6,
            cost=cost_model_for("realistic"), benchmark=None,
            fill="next_open", warmup=spec.warmup,
        )
        engine_frame = engine._make_portal(spec.start, spec.end).raw("A")

        data = build_browse(spec, "A")
        window = engine_frame[engine_frame.index >= data.start]

        assert window.equals(data.bars)
        for window_len in MA_WINDOWS:
            expected = (engine_frame["close"].rolling(window_len).mean()
                        .reindex(data.bars.index).to_numpy())
            np.testing.assert_allclose(data.ma[window_len], expected)

    def test_warmup_supplies_the_moving_average_prefix(self):
        """★ `warmup > 0` 时区间第一根 bar 的 MA20 就有值。

        不取前缀的话它是 NaN——页面上"MA20 从第 20 个交易日起"看着挺合理，
        而策略那边早就有值了，口径说明写着"与策略同口径"就成了空话。

        配一条对照：`warmup=0` 时它必须是 NaN（否则上一条可能恒真）。
        """
        warm = _browse(codes=("A",), seed=7, warmup=20)
        cold = _browse(codes=("A",), seed=7, warmup=0)

        assert not np.isnan(warm.ma[20][0])
        assert np.isnan(cold.ma[20][0])

    def test_moving_average_counts_bars_not_calendar_days(self):
        """★ 均线按**有行情的 bar** 算，不是按日历天。

        配反面：如果按日历 reindex 之后再 rolling（缺口处是 NaN，会把窗口吃掉），
        算出来的值不一样——所以这条口径说明不是空话。
        """
        data = _browse()
        by_bars = data.ma[5]
        by_calendar = (data.bars["close"].reindex(data.grid).rolling(5).mean()
                       .reindex(data.bars.index).to_numpy())

        np.testing.assert_allclose(by_bars, data.bars["close"].rolling(5).mean().to_numpy())
        assert not np.allclose(np.nan_to_num(by_bars), np.nan_to_num(by_calendar))
        assert int(np.isnan(by_bars).sum()) < int(np.isnan(by_calendar).sum())

    def test_the_same_spec_gives_the_same_data_twice(self):
        first, second = _browse(), _browse()
        assert first.bars.equals(second.bars)
        assert first.suspended.equals(second.suspended)
        assert first.one_word.equals(second.one_word)


# ------------------------------------------------------------ 真实行情（离线）

class TestRealSource:
    """真实模式在这一页的**三处必要的分叉**。全部离线：源是内存造的，
    外面套一层落盘缓存（`tmp_path`），`build_source` 被换掉。

    ★ 这里能测的不是"数取回来了没有"（那是 `test_data_web_source.py` 的
    事），而是**这一页对真实数据的说法**：涨跌停幅度取自哪里、缺口该不该
    被叫做停牌、自检会不会对着健康数据报警。
    """

    #: 有缺口的真实行情：2024-01-02 起连续 5 个交易日，然后**跳过一周**，
    #: 再接 3 天。缺的那一周就是"数据缺口"。
    _GAP_DAYS = ("2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05",
                 "2024-01-08", "2024-01-16", "2024-01-17", "2024-01-18")

    @staticmethod
    def _frame() -> pd.DataFrame:
        idx = pd.to_datetime(list(TestRealSource._GAP_DAYS))
        price = pd.Series(np.arange(10.0, 10.0 + len(idx)), index=idx)
        return pd.DataFrame({
            "open": price, "high": price + 0.10,
            "low": price - 0.10, "close": price + 0.05,
            "volume": 1000.0,
        }, index=idx)

    @pytest.fixture
    def real_source(self, monkeypatch, tmp_path):
        from quant.data.cache import DiskBarCache
        from quant.data.sources import MemorySource

        src = DiskBarCache(MemorySource({"600519": self._frame()}), root=tmp_path)
        monkeypatch.setattr(browse, "build_source", lambda spec: (src, []))
        return src

    @staticmethod
    def _real_spec(**kwargs) -> RunSpec:
        kwargs.setdefault("start", "2024-01-01")
        kwargs.setdefault("end", "2024-01-31")
        kwargs.setdefault("codes", ("600519",))
        return RunSpec(strategy="buy_and_hold", source=SOURCE_REAL, **kwargs)

    def test_the_disk_cache_source_has_no_config_and_no_codes(self, real_source):
        """★ 这条是**其它几条的前提**，所以单独钉住。

        `DiskBarCache` 既没有 `.config` 也没有 `.codes`——旧代码那两行
        （读 `source.config.limit_pct`、查 `code not in source.codes`）在
        真实模式下是 `AttributeError`，也就是**这一页根本打不开**。这一条
        保证下面那些测试真的在覆盖那个分叉，而不是被某个恰好有这个属性的
        假源蒙混过去。
        """
        assert not hasattr(real_source, "config")
        assert not hasattr(real_source, "codes")

    def test_the_page_builds_at_all(self, real_source):
        data = build_browse(self._real_spec(), "600519")
        assert data.is_real
        assert data.n_bars == len(self._GAP_DAYS)
        assert len(data.suspended) > 0, "这份数据里确实缺了一周"

    def test_the_limit_comes_from_the_instrument_not_a_generator(self, real_source):
        """★ 幅度取自标的代码，不取自生成器配置——真实源**没有**配置可读。

        把 `Instrument.from_code(code)` 换回 `source.config.limit_pct`，
        `test_the_page_builds_at_all` 会以 `AttributeError` 变红。
        """
        data = build_browse(self._real_spec(), "600519")
        assert data.limit_pct == Instrument.from_code("600519").limit_pct
        assert data.limit_pct == 0.10
        assert data.limit_rule_text() == "涨跌停 ±10%"

    def test_a_gap_is_not_reported_as_a_suspension(self, real_source):
        """★ 真实模式下**不下"停牌"结论**。

        同一个缺口可能是真停牌、可能还没上市、也可能只是通道那天没拿到。
        在合成数据里"日历减 frame"只有一种成因，所以那里可以叫停牌；真实
        数据里这么叫就是把一个猜测写成事实。所以：
        计数行、图例、明细表三处**同时**换说法，而且**一处都不许留下
        「停牌」**（留下任何一处都意味着屏幕上自相矛盾）。
        """
        data = build_browse(self._real_spec(), "600519")

        assert data.gap_label == "数据缺口"
        assert "数据缺口" in data.counts_text()
        assert "停牌" not in data.counts_text()
        assert data.mark_labels() == {"suspended": "数据缺口"}

        rows = data.mark_rows()
        gaps = [row for row in rows if row["类别"] != "一字板"]
        assert gaps, "缺口的明细行必须真的存在——否则这条测试是空的"
        assert all(row["类别"] == "数据缺口" for row in gaps)
        assert any("成因未知" in row["说明"] for row in gaps), (
            "说明里必须写明成因未知，不能只换个名字"
        )

    def test_the_marks_still_line_up_with_the_gaps(self, real_source):
        """换说法**不改判据**：缺口天数与图上标记仍然一一对应。"""
        data = build_browse(self._real_spec(), "600519")
        positions = data.marks_for_chart()["suspended"]
        assert len(positions) == len(data.suspended)
        assert sorted(positions) == sorted(data.x_of(data.suspended))

    def test_the_self_check_is_silent_for_real_data(self, real_source):
        """★ 真实模式下不做"一个涨跌停标记都没有"那条自检。

        它的前提是"合成器一定会造涨跌停"；真实行情里一只宽基 ETF 一年真的
        可以一天板都没有。那时报警就是对着健康数据大喊大叫——正是
        `mark_self_check` 自己 docstring 里说要防的那种检查。
        """
        data = build_browse(self._real_spec(), "600519")
        assert len(data.one_word) == 0 and len(data.at_limit) == 0
        assert data.self_check is None

    def test_the_notes_say_the_gap_may_not_be_a_suspension(self, real_source):
        data = build_browse(self._real_spec(), "600519")
        assert any("成因未知" in note or "停牌" in note for note in data.notes)

    @pytest.mark.parametrize("bad", ["沪深300ETF", "60051", ""])
    def test_a_name_that_the_channel_cannot_take_is_refused_here(
        self, real_source, bad, monkeypatch
    ):
        """★ 浏览模式**不走 `_preflight`**，所以这条校验必须在 `build_browse` 里。

        中文简称只在合成模式里有意义；真实通道要 6 位数字。放过它的话，
        错误会一路走到 `web_source._secid` 才炸，报出来的是给开发者看的
        前缀规则说明。
        """
        with pytest.raises(ConfigError, match="6 位"):
            build_browse(self._real_spec(codes=(bad,) if bad else ()), bad)

    def test_the_synthetic_page_is_unchanged(self):
        """★ 分叉不能把默认那条路带偏：合成模式照旧说「停牌」。"""
        data = _browse()
        assert not data.is_real
        assert data.gap_label == "停牌"
        assert "停牌" in data.counts_text()
        assert data.mark_labels() == {}


# ------------------------------------------------------------------ 自检与展示

class TestSelfCheckAndPresentation:
    @pytest.mark.parametrize(
        ("with_limits", "sessions", "marks", "fires"),
        [
            (False, 500, 0, False),    # 开关关着——不报警
            (True, 100, 0, False),     # 区间太短，真的可能没有
            (True, 250, 0, True),      # ★ 唯一该报警的情形
            (True, 500, 3, False),     # 有标记
            (True, 726, 0, True),
            (True, 249, 0, False),     # 边界：刚好差一天
        ],
    )
    def test_table(self, with_limits, sessions, marks, fires):
        """自检只在"开关开着 + 区间够长 + 一个标记都没有"时报。

        ★ **不查停牌**：实测沪深300ETF 的 20/20 个一年窗口停牌数都是 0——
        对停牌报警就是"对健康结果报警"，最终会被所有人忽略。

        ★ 它只抓"全灭"，抓不到部分失效（单侧比较多认那 25 个）。后者由
        `TestLimits` 里那两条负责，分工写在 `mark_self_check` 的 docstring 里。
        """
        message = mark_self_check(
            with_limits=with_limits, n_sessions=sessions, n_limit_marks=marks)
        assert (message is not None) is fires

    def test_a_healthy_window_does_not_trigger_it(self):
        """★ 反面：正常配置**不许**报警。"""
        assert _browse().self_check is None

    def test_every_mark_is_a_trading_day_in_the_grid(self):
        data = _browse()
        marks = data.marks_for_chart()
        for kind, positions in marks.items():
            assert (positions >= 0).all(), f"{kind} 落到了非交易日上"
            assert (positions < data.n_sessions).all()
        assert set(marks) == {
            "suspended", "one_word_locked", "one_word_open", "at_limit", "zero_volume"}

    def test_the_counts_and_the_marks_come_from_one_place(self):
        """★ 计数行与图上标记必须数得一样。

        两边各算一遍的话，改了一边忘另一边，屏幕上会出现"停牌 29 天"配 0 个
        标记，而两边都不报错。
        """
        data = _browse()
        marks = data.marks_for_chart()

        assert len(marks["suspended"]) == len(data.suspended)
        assert len(marks["at_limit"]) == len(data.at_limit)
        assert len(marks["zero_volume"]) == len(data.zero_volume)
        # 一字板拆成"真拒单"与"可成交"两类，合起来还是一个字板数。
        assert (len(marks["one_word_locked"]) + len(marks["one_word_open"])
                == len(data.one_word))

        text = data.counts_text()
        for number in (len(data.suspended), len(data.one_word),
                       len(data.at_limit), len(data.zero_volume)):
            assert str(number) in text

    def test_mark_rows_cover_every_mark(self):
        data = _browse()
        rows = data.mark_rows()
        by_kind: dict[str, int] = {}
        for row in rows:
            by_kind[row["类别"]] = by_kind.get(row["类别"], 0) + int(row["交易日"])

        assert by_kind["停牌"] == len(data.suspended)
        assert by_kind["一字板"] == len(data.one_word)
        assert by_kind["开盘贴板"] == len(data.at_limit)
        assert by_kind["零成交"] == len(data.zero_volume)
        # 停牌按段合并：段数少于天数时才叫合并。
        assert len([r for r in rows if r["类别"] == "停牌"]) == len(data.suspension_runs())

    def test_rejection_rows_use_the_brokers_own_wording(self):
        """★ 明细表的"说明"与拒单表**同一份词汇**。

        `broker.limit_locked` 是从引擎里提出来的（撮合与这一页共用），它返回的
        原因串（"一字涨停 +10.00%，买不进"）直接进表，所以两个页面对得上。
        自己再写一套措辞迟早会漂。
        """
        data = _browse()
        rows = [row for row in data.mark_rows() if row["类别"] == "一字板"]
        from_broker = [
            row for row in rows
            if "买不进" in row["说明"] or "卖不出" in row["说明"]
        ]

        assert len(rows) == len(data.one_word)
        assert len(from_broker) == len(data.locked) > 0
        # 剩下那些必须说清楚"为什么不拒单"——否则用户以为标错了。
        for row in rows:
            if row not in from_broker:
                assert "回测里可成交" in row["说明"]

    def test_an_untradeable_one_word_day_says_so(self):
        """★ 反面：20% 的标的一字板**不该**报"买不进/卖不出"。

        这一条和上一条合起来才说明"两个幅度各说各的事"：合成器造的是 10% 的板，
        而这只标的的规则是 20%，回测里它们全都能成交。
        """
        rows = [row for row in _browse(code="300750", codes=("300750",)).mark_rows()
                if row["类别"] == "一字板"]
        assert rows and all("回测里可成交" in row["说明"] for row in rows)


def _runs_by_position(data: BrowseData) -> list[list[int]]:
    """参照实现：按格子下标切段。只给 `suspension_runs` 当对照。"""
    positions = list(data.x_of(data.suspended))
    runs: list[list[int]] = []
    for position in positions:
        if runs and position == runs[-1][-1] + 1:
            runs[-1].append(position)
        else:
            runs.append([position])
    return runs


class TestDataPortalWiring:
    def test_a_code_outside_the_config_is_rejected_with_a_readable_message(self):
        with pytest.raises(ConfigError) as caught:
            build_browse(_spec(codes=("A", "B")), "C")
        assert "不在这次配置里" in str(caught.value)

    def test_a_range_that_runs_backwards_is_rejected_with_a_readable_message(self):
        """`start > end` 要在**这一层**说清楚，不能甩 traceback。

        `validate_params` 不管日期（那是 `runner._preflight` 的活），而浏览模式
        不走那一层。少了这道检查，异常会从 `SyntheticSource` 的日历里冒出来
        （"起始日期 2023-11-06 晚于结束日期 2022-01-05"——注意那是**补过 pad 的
        日期**，用户会以为自己填错了），而且回测与浏览两个页面会给出不同的错。
        """
        with pytest.raises(ConfigError) as caught:
            build_browse(_spec(start="2024-12-30", end="2022-01-05"), "A")
        assert "必须早于" in str(caught.value)

    def test_the_grid_is_the_true_calendar_not_the_union(self):
        """★ 格子是真交易日历，**不是** `source.calendar`（并集）。

        单标的最能说明问题：并集日历来自那唯一的 frame，所以**停牌日根本不在
        并集里**——用它的后果不是"标记不准"，而是那几天从网格上消失，图上
        连空档都不会有（比错标更难发现）。

        所以：格子 = 真日历 = 并集 + 停牌日，条数逐一对上。

        ★ 必须把基准去掉（`benchmark=None`）。默认基准会被
        `build_source` 追加到 codes 末尾，而**基准自己的缺口在别处**——
        两份 frame 一并，停牌日就又被覆盖了（实测就是这样，这正是这个坑在
        默认界面配置下看不见的原因）。
        """
        spec = _spec(codes=("A",), benchmark=None)
        data = build_browse(spec, "A")
        source, _ = build_source(spec)
        union = source.calendar.sessions(data.start, data.end)

        assert source.codes == ["A"], "这条测试的前提是源里只有 A"
        assert data.grid.equals(TradingCalendar().sessions(data.start, data.end))
        assert len(data.suspended) > 0
        assert not data.suspended.isin(union).any(), "停牌日不在并集日历里"
        assert len(data.grid) == len(union) + len(data.suspended)
        assert data.bars.index.isin(data.grid).all()
