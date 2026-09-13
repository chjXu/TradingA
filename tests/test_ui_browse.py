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

## 数据从哪来

界面只剩真实通道，所以这一页默认会去联网。文件里有个 **autouse** 的
`offline` 夹具把 `browse.build_source` 换成内存里的 `SyntheticSource`——所有
用例都在它上面跑。要别的数据（5% 的板、没有缺口、别的代码）就在用例里再调
一次 `offline(_synthetic(...))`。

★ 这里说的"停牌"是**字段名**（`BrowseData.suspended`）。页面上那句话现在
一律是 `GAP_LABEL`（「数据缺口」）——同一个缺口可能是真停牌、可能还没上市、
也可能只是通道那天没拿到，从 frame 上分不出来。断言文案时用常量，别抄字面量。
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
import pytest

from quant.backtest.engine import BacktestEngine
from quant.data.calendar import TradingCalendar
from quant.data.instrument import Instrument
from quant.data.synthetic import SyntheticConfig, SyntheticSource
from quant.exceptions import ConfigError
from quant.strategy.registry import build
from quant.ui import browse
from quant.ui.browse import (
    GAP_LABEL,
    MA_WINDOWS,
    BrowseData,
    _at_limit,
    _suspension,
    build_browse,
)
from quant.ui.presets import cost_model_for
from quant.ui.runner import RunSpec

START, END = "2022-01-01", "2024-12-31"

#: 标的代码。★ **必须是 6 位数字**：界面只剩真实通道，而 `build_browse` 用
#: `is_quote_code` 把别的形态挡在门外（真实通道不认中文简称）。三个代码恰好
#: 对应三种规则——沪市股票 / 深市股票 / 沪市 ETF——和侧栏默认那三个一致。
CODES: tuple[str, ...] = ("600519", "000001", "510300")

#: 只用第一个标的那套断言用这个别名，读起来比 `CODES[0]` 清楚。
CODE = CODES[0]

#: 有数据缺口的种子。seed=42 的第一个标的恰好一天都不缺（真实存在的巧合），
#: 所以凡是需要缺口非空的断言都用 7——用 42 会以为实现坏了。
GAP_SEED = 7

#: 合成源的窗口起点。**必须往前铺到 `START` 之前**，两个理由：`warmup` 要取
#: 区间之前的数；而随机序列是**从窗口起点开始取**的——换一个起点，整份行情
#: 都会变，下面那些"实测 25~29 个"的断言就全对不上了。
SOURCE_START = "2020-11-08"


def _synthetic(codes: Iterable[str] = CODES, **overrides) -> SyntheticSource:
    """离线行情。`overrides` 直接进 `SyntheticConfig`（`with_gaps` / `limit_pct` 等）。"""
    return SyntheticSource(
        list(codes), SOURCE_START, END, SyntheticConfig(seed=GAP_SEED, **overrides)
    )


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """把浏览页的数据源换成**离线**的；返回一个"再装一份"的工厂。

    ★ 界面只剩真实通道了，所以这一页默认会去取真实行情——不注入的话整个
    文件会变成"今天腾讯通不通"。注入点是 `browse.build_source`（`build_browse`
    走它拿源），生产代码里**不需要为测试开任何后门**。

    ★ 装的是 `SyntheticSource` 而不是 `DiskBarCache`：这一页要验的是标记口径，
    而贴板/一字板/零成交/缺口这些"现实的麻烦"只有生成器造得出来。真实通道那
    个形状（没有 `.config`、没有 `.codes`）由 `TestAQuoteSourceWithNoConfig`
    单独覆盖。

    要自己的数据时调 `offline(_synthetic(...))`——后装的那份覆盖默认那份。
    """

    def _install(source=None):
        source = _synthetic() if source is None else source
        monkeypatch.setattr(browse, "build_source", lambda spec: (source, []))
        return source

    _install()
    return _install


def _spec(**kwargs) -> RunSpec:
    kwargs.setdefault("start", START)
    kwargs.setdefault("end", END)
    return RunSpec(strategy="buy_and_hold", codes=kwargs.pop("codes", (CODE,)), **kwargs)


def _browse(code: str = CODE, **kwargs) -> BrowseData:
    """★ `code` 必须在注入的那份源里。默认源有 `CODES` 三个；查别的代码
    （如创业板的 `300750`）要先 `offline(_synthetic((code,)))`。"""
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
        src = SyntheticSource([CODE], START, END, seed=GAP_SEED)
        frame = src.get_bars(CODE)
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

    def test_empty_window_reports_why_instead_of_crashing(self, offline):
        """整段没行情的日子当区间：0 根 bar，但报得出原因、不抛。

        `set_ylim(NaN, NaN)` 会抛 `ValueError`（实测），所以"0 根 bar"必须是
        一条走到黑的路，而不是留给绘图去炸。

        ★ 这里必须**钉住数据源**：行情依赖请求的区间（随机数序列是按顺序取的），
        所以"那只标在那个区间里停牌的那天"换一个区间去查，那天**可能就有行情了**
        （实测踩过）。所以先把默认那份源拿在手里、找出它自己的一整段停牌，
        再让浏览页只查那一段。

        （区间取成整段停牌，而不是某一天：既然是同一份数据，"整个窗口都在停牌"
        完全真实，而且 `start == end` 被共用的日期检查拦着——那条规则回测与浏览
        同一条，不该为了测试放宽。）
        """
        source = offline(_synthetic())
        frame = source.get_bars(CODE)
        grid = TradingCalendar().sessions(frame.index[0], END)
        holes = grid.difference(frame.index)

        positions = grid.get_indexer(holes)
        breaks = np.flatnonzero(np.diff(positions) != 1)
        starts = np.concatenate([[0], breaks + 1])
        ends = np.concatenate([breaks, [len(positions) - 1]])
        first, last = max(zip(starts, ends), key=lambda pair: pair[1] - pair[0])
        assert last > first, "需要一段至少两天的停牌，否则窗口会退化成一天"

        empty = build_browse(
            _spec(start=f"{holes[first]:%Y-%m-%d}", end=f"{holes[last]:%Y-%m-%d}"), CODE)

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

    def test_switching_the_flag_off_leaves_nothing(self, offline):
        """★ 反面：生成器不造板（`with_limits=False`）时一个标记都没有。"""
        offline(_synthetic(with_limits=False))
        off = _browse()
        assert len(off.one_word) == 0
        assert len(off.at_limit) == 0

    def test_the_limit_argument_is_really_used(self):
        """★ 幅度是参数，不是写死的 0.10。

        拿同一份 10% 的数据，分别按 10% 和 5% 判：前者非空、后者必须是空的。
        实现里若把幅度写死成 0.10，第二次调用就会返回非空 → 红。
        """
        data = _browse()
        move = (data.bars["open"] / data.prev_close - 1.0)

        assert len(_at_limit(data.bars.index, move, 0.10)) > 0
        assert len(_at_limit(data.bars.index, move, 0.05)) == 0

    def test_the_limit_comes_from_the_instrument_not_the_generator(self, offline):
        """★ 幅度取**标的自己的**规则，**不**取生成器造板的那个字段。

        换一个用 5% 造板的源：那些天的开盘价精确落在 ±5% 上，但 `CODE` 这个
        代码对应的涨跌停是 ±10%——所以它们**一个都不该被标成贴板**，因为在
        回测里那些天全都成交得了。

        ★ 判据本来就是这样（`BrowseData.locked` 一直用 `Instrument`），只有
        画标记这一处曾经读生成器配置，于是同一页上"画着贴板标记"和"回测里
        没拒单"自相矛盾。把 `Instrument.from_code` 换回 `source.config.limit_pct`
        这条立刻红——那正是这条测试守着的东西。
        """
        offline(_synthetic(limit_pct=0.05))
        data = _browse()

        move = (data.bars["open"] / data.prev_close - 1.0).to_numpy()
        five = data.bars.index[np.abs(np.abs(move) - 0.05) < 1e-6]

        assert len(five) > 0, "这份数据确实是按 5% 造的"
        assert Instrument.from_code(CODE).limit_pct == 0.10, (
            "这条测试的全部意义在于两个幅度**不一样**"
        )
        assert len(data.at_limit) == 0, "5% 的板不是这只标的的涨跌停"

    def test_at_limit_matches_the_generators_signature_exactly(self, offline):
        """★ `at_limit` 与"精确签名"逐日相同：零假阳、零漏检。

        生成器把开盘价**精确**写成 `前收 × (1 ± limit_pct)`（`synthetic.py:188`），
        所以真值集可以算得比实现更严（1e-9）。用**无缺口**的那份，免得"行被
        挖掉"混进来（那是另一回事，见下一条）。
        """
        offline(_synthetic(with_gaps=False))
        data = _browse()
        move = (data.bars["open"] / data.prev_close - 1.0).to_numpy()
        fine = np.isfinite(move)
        truth = data.bars.index[fine & (np.abs(np.abs(move) - 0.10) < 1e-9)]

        assert len(truth) > 0
        assert data.at_limit.equals(truth)

    def test_a_one_sided_rule_would_manufacture_a_fake_pattern(self, offline):
        """★ 反面，而且是最重要的那一条：单侧比较会**造出一个规律**。

        `_apply_limits` 只改写当日 OHLC，而**次日的开盘价是用改写前的价格路径
        算好的**（`synthetic.py` 里 `opens` 早于 `_apply_limits`）——于是跌停
        之后的那一天，开盘价相对当日收盘会凭空跳出 +10%~+18%。只看 `open` 的
        单侧规则会把它们全判成涨停，而且**全部挤在真涨跌停的次日**，在图上排成
        "跌停次日必反包"。

        这条测试用同一份数据算一遍那个**被否决的**规则，把差距钉在原地：以后
        有人把双侧改成单侧、或者把容差放回 1e-3，这里会红。
        """
        offline(_synthetic(with_gaps=False))
        data = _browse()
        move = (data.bars["open"] / data.prev_close - 1.0).to_numpy()
        fine = np.isfinite(move)
        loose = data.bars.index[fine & ((move >= 0.10 - 1e-4) | (move <= -(0.10 - 1e-4)))]
        extra = loose.difference(data.at_limit)
        previous = data.bars.index[data.bars.index.get_indexer(extra) - 1]

        assert len(extra) >= 15, "单侧规则实测多认 25~29 个；少了说明数据变了"
        # 多出来的**每一个**都紧跟在一个真涨跌停日之后——这才是它成为"规律"的原因。
        assert previous.isin(data.at_limit).all()

    def test_gaps_never_manufacture_a_mark(self, offline):
        """★ 双胞胎：有缺口那份的标记必须是没缺口那份的子集。

        少掉的是"行本身被挖掉了"和"前一根被挖掉了"（`_carve_gaps` 在
        `_apply_limits` **之后**跑，用的是同一串 rng，所以涨跌停的位置逐位相同）
        ——这是已知漏检，写在 docstring 里，这里要求它**可解释**。
        反向的一条更重要：缺口绝不能**多**出标记。
        """
        offline(_synthetic(with_gaps=True))
        gapped = _browse()
        offline(_synthetic(with_gaps=False))
        whole = _browse()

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

    @pytest.mark.parametrize("code", ["510300", "300750", "513100"])
    def test_locked_uses_the_instruments_own_limit(self, code, offline):
        """★ 两个幅度回答两个不同的问题，都要在。

        合成器对所有标的都用 10% 造板；而标的自己的规则可能是 20% 或没有限制。
        用同一个幅度报"回测里卖不掉"，就会跟侧栏的标的说明自相矛盾——
        图上有三十个"一字板"，而引擎**一天都没拦过**。

        * `510300`（沪市 ETF ±10%）：一字板全部真的拒单
        * `300750`（创业板 ±20%）：一个都不拒
        * `513100`（跨境 ETF，无限制）：一个都不拒

        ★ 每换一个代码就要换一份源：生成器按**标的在源里的序号**取随机种子，
        而三份源里它都是第 0 个，所以三次的数据是同一份——这正是这条测试
        想要的（"同一份行情、三种规则"）。
        """
        offline(_synthetic((code,)))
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

    def test_switching_the_flag_off_leaves_nothing(self, offline):
        """★ 反面：`with_zero_volume=False` 一个都没有。"""
        offline(_synthetic(with_zero_volume=False))
        assert len(_browse().zero_volume) == 0


# ------------------------------------------------- 与回测同一份行情

class TestSameDataAsTheEngine:
    """★ 这一页画出来的，必须是**回测看到的那一份**。"""

    def test_frames_match_the_engine_portal_and_so_do_the_moving_averages(
            self, offline):
        """对着引擎自己造的 `DataPortal` 比，而不是对着本模块的取数比。

        比"自己和自己"是废话：`build_browse` 内部就是用 `DataPortal` 取的。
        有牙的是**换一条构造路径**——`BacktestEngine._make_portal` 用的是引擎
        默认的并集日历，`build_browse` 传的是真日历，两者都必须给出同一份
        行情（含 `warmup` 的前缀，所以 MA 也必须是同一条线）。
        """
        source = offline(_synthetic())
        spec = _spec(codes=CODES, warmup=20)
        engine = BacktestEngine(
            source, build(spec.to_build_spec()), initial_cash=1e6,
            cost=cost_model_for("realistic"), benchmark=None,
            fill="next_open", warmup=spec.warmup,
        )
        engine_frame = engine._make_portal(spec.start, spec.end).raw(CODE)

        data = build_browse(spec, CODE)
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
        warm = _browse(warmup=20)
        cold = _browse(warmup=0)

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


# -------------------------------------------------- 行情通道那个形状（离线）

class TestAQuoteSourceWithNoConfig:
    """★ 这条是**其它几条的前提**，也是**唯一那条路**。

    `DiskBarCache`（真实通道外面套的落盘缓存）既没有 `.config` 也没有
    `.codes`——旧代码那两行（读 `source.config.limit_pct`、查
    `code not in source.codes`）在这个形状上是 `AttributeError`，也就是
    **这一页根本打不开**。界面现在只剩这个形状，所以旧代码那两行今天
    一天都活不下来。

    源是内存造的、外面套一层落盘缓存（`tmp_path`），所以这一段离线。
    """

    #: 有缺口的真实行情：2024-01-02 起连续 5 个交易日，然后**跳过一周**，
    #: 再接 3 天。缺的那一周就是"数据缺口"。
    _GAP_DAYS = ("2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05",
                 "2024-01-08", "2024-01-16", "2024-01-17", "2024-01-18")

    @staticmethod
    def _frame() -> pd.DataFrame:
        idx = pd.to_datetime(list(TestAQuoteSourceWithNoConfig._GAP_DAYS))
        price = pd.Series(np.arange(10.0, 10.0 + len(idx)), index=idx)
        return pd.DataFrame({
            "open": price, "high": price + 0.10,
            "low": price - 0.10, "close": price + 0.05,
            "volume": 1000.0,
        }, index=idx)

    @pytest.fixture
    def real_source(self, offline, tmp_path):
        from quant.data.cache import DiskBarCache
        from quant.data.sources import MemorySource

        return offline(
            DiskBarCache(MemorySource({CODE: self._frame()}), root=tmp_path)
        )

    @staticmethod
    def _quote_spec(**kwargs) -> RunSpec:
        kwargs.setdefault("start", "2024-01-01")
        kwargs.setdefault("end", "2024-01-31")
        kwargs.setdefault("codes", (CODE,))
        return RunSpec(strategy="buy_and_hold", **kwargs)

    def test_the_disk_cache_source_has_no_config_and_no_codes(self, real_source):
        """★ 这条是**其它几条的前提**，所以单独钉住。

        这一条保证下面那些测试真的在覆盖那个形状，而不是被某个恰好有
        `.config` 的假源蒙混过去——有 `.config` 的实现会一路绿到底，
        而真实行情下这一页打不开。
        """
        assert not hasattr(real_source, "config")
        assert not hasattr(real_source, "codes")

    def test_the_page_builds_at_all(self, real_source):
        data = build_browse(self._quote_spec(), CODE)
        assert data.n_bars == len(self._GAP_DAYS)
        assert len(data.suspended) > 0, "这份数据里确实缺了一周"

    def test_the_limit_comes_from_the_instrument_not_a_generator(self, real_source):
        """★ 幅度取自标的代码，不取自生成器配置——这份源**没有**配置可读。

        把 `Instrument.from_code(code)` 换回 `source.config.limit_pct`，
        这条会以 `AttributeError` 变红（上一条也一样）。
        """
        data = build_browse(self._quote_spec(), CODE)
        assert data.limit_pct == Instrument.from_code(CODE).limit_pct
        assert data.limit_pct == 0.10
        assert data.limit_rule_text() == "涨跌停 ±10%"

    def test_a_gap_is_never_called_a_suspension(self, real_source):
        """★ **不下"停牌"这个结论**——计数行、图例、明细表三处一起。

        同一个缺口可能是真停牌、可能还没上市、也可能只是通道那天没拿到。
        说成"停牌"就是把一句推断当成交易所事实告诉用户。三处**同一份措辞**，
        而且**一处都不许留下「停牌」**：留下任何一处都意味着屏幕上自相矛盾。
        """
        data = build_browse(self._quote_spec(), CODE)

        assert "数据缺口" in data.counts_text()
        assert "停牌" not in data.counts_text()
        assert data.mark_labels() == {"suspended": GAP_LABEL}

        rows = data.mark_rows()
        gaps = [row for row in rows if row["类别"] != "一字板"]
        assert gaps, "缺口的明细行必须真的存在——否则这条测试是空的"
        assert all(row["类别"] == GAP_LABEL for row in gaps)
        assert any("成因未知" in row["说明"] for row in gaps), (
            "说明里必须写明成因未知，不能只换个名字"
        )
        assert any("三种" in note for note in data.notes), (
            "页面顶上的口径说明也要说清楚成因不止一种"
        )

    def test_the_marks_still_line_up_with_the_gaps(self, real_source):
        """换说法**不改判据**：缺口天数与图上标记仍然一一对应。"""
        data = build_browse(self._quote_spec(), CODE)
        positions = data.marks_for_chart()["suspended"]
        assert len(positions) == len(data.suspended)
        assert sorted(positions) == sorted(data.x_of(data.suspended))

    def test_a_window_with_no_limit_marks_is_not_reported_as_a_problem(
            self, real_source):
        """★ 一个涨跌停标记都没有**不是**告警条件。

        旧实现对着这个报"一个标记都没有，多半是标记逻辑坏了"——它的前提是
        "合成器一定会造涨跌停"。真实行情里一只宽基 ETF 一年真的可以一天板
        都没有，那时报警就是对着健康数据大喊大叫（`docs/semantics.md` §2.5：
        这种检查最后会被所有人无视）。

        今天这一页**没有**告警通道，所以这条钉的是"没有"：计数行照常把 0
        写出来，标记是空数组，而 `build_browse` 不抛。
        """
        data = build_browse(self._quote_spec(), CODE)
        assert len(data.one_word) == 0 and len(data.at_limit) == 0
        assert "一字板 0 天" in data.counts_text()
        assert len(data.marks_for_chart()["at_limit"]) == 0

    @pytest.mark.parametrize("bad", ["沪深300ETF", "60051", ""])
    def test_a_name_that_the_channel_cannot_take_is_refused_here(self, bad):
        """★ 浏览模式**不走 `_preflight`**，所以这条校验必须在 `build_browse` 里。

        中文简称在这个界面里**哪儿都用不了**（界面只剩真实通道，它要 6 位
        数字）。放过它的话，错误会一路走到 `web_source._secid` 才炸，
        报出来的是给开发者看的前缀规则说明——而且要等一次几十秒的网络往返。
        """
        with pytest.raises(ConfigError, match="6 位"):
            build_browse(_spec(codes=(bad,) if bad else ()), bad)


# ------------------------------------------------------------------ 展示

class TestPresentation:
    """★ 这一页**没有自检告警**了。

    旧实现里有一条 `mark_self_check`：区间够长却一个涨跌停标记都没有时喊
    "多半是标记逻辑坏了"。它的前提是"合成器一定会造涨跌停"，界面只剩真实
    行情之后这个前提不成立——所以整条连同它的参数表一起删了。这里剩下的是
    三处**对账**：计数行、图上标记、明细表说的必须是同一件事。
    """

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

        两边各算一遍的话，改了一边忘另一边，屏幕上会出现"数据缺口 29 天"配
        0 个标记，而两边都不报错。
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

        assert by_kind[GAP_LABEL] == len(data.suspended)
        assert by_kind["一字板"] == len(data.one_word)
        assert by_kind["开盘贴板"] == len(data.at_limit)
        assert by_kind["零成交"] == len(data.zero_volume)
        # 缺口按段合并：段数少于天数时才叫合并。
        assert len([r for r in rows if r["类别"] == GAP_LABEL]) == len(
            data.suspension_runs())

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

    def test_an_untradeable_one_word_day_says_so(self, offline):
        """★ 反面：20% 的标的一字板**不该**报"买不进/卖不出"。

        这一条和上一条合起来才说明"两个幅度各说各的事"：合成器造的是 10% 的板，
        而这只标的的规则是 20%，回测里它们全都能成交。
        """
        offline(_synthetic(("300750",)))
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
    def test_a_code_the_channel_has_nothing_for_shows_as_an_empty_window(self):
        """★ 通道里取不到的代码：0 根 bar，**不崩**。

        （旧实现这里报的是 `ConfigError("……不在这次配置里")`——那时候源是
        合成源，它**预先声明**全部标的，所以"不在清单里"是个能提前问出来的
        问题。真实通道是**按需取数**的：它懒到连有哪些标的都不知道，而且
        `DataPortal` 会把 `NoDataError` 吞掉当成"尚未上市"。所以这条路今天
        走的是上面那条 `test_empty_window_reports_why_instead_of_crashing`
        ——整窗 0 根 bar，报得出原因。）
        """
        data = build_browse(_spec(codes=(CODE, "510500")), "510500")

        assert data.n_bars == 0
        assert data.n_sessions > 0, "格子仍然是真日历，不能因为没行情就不画"
        assert len(data.suspended) == data.n_sessions
        assert "有行情 0 天" in data.counts_text()
        assert any("一根 bar 都没有" in note for note in data.notes)

    def test_a_range_that_runs_backwards_is_rejected_with_a_readable_message(self):
        """`start > end` 要在**这一层**说清楚，不能甩 traceback。

        `validate_params` 不管日期（那是 `runner._preflight` 的活），而浏览模式
        不走那一层。少了这道检查，异常会从数据源的日历里冒出来（"起始日期
        2023-11-06 晚于结束日期 2022-01-05"），而且回测与浏览两个页面会给出
        不同的错。
        """
        with pytest.raises(ConfigError) as caught:
            build_browse(_spec(start="2024-12-30", end="2022-01-05"), CODE)
        assert "必须早于" in str(caught.value)

    def test_the_grid_is_the_true_calendar_not_the_union(self, offline):
        """★ 格子是真交易日历，**不是** `source.calendar`（并集）。

        单标的最能说明问题：并集日历来自那唯一的 frame，所以**缺口那几天根本
        不在并集里**——用它的后果不是"标记不准"，而是那几天从网格上消失，图上
        连空档都不会有（比错标更难发现）。

        所以：格子 = 真日历 = 并集 + 缺口日，条数逐一对上。

        ★ 源里**只有一只标的**是这条测试的前提。多一只的话并集就把缺口天
        覆盖掉了——那正是这个坑在真实的多标的配置下看不见的原因。
        """
        source = offline(_synthetic((CODE,)))
        spec = _spec(codes=(CODE,), benchmark=None)
        data = build_browse(spec, CODE)
        union = source.calendar.sessions(data.start, data.end)

        assert source.codes == [CODE], "这条测试的前提是源里只有这一只标的"
        assert data.grid.equals(TradingCalendar().sessions(data.start, data.end))
        assert len(data.suspended) > 0
        assert not data.suspended.isin(union).any(), "停牌日不在并集日历里"
        assert len(data.grid) == len(union) + len(data.suspended)
        assert data.bars.index.isin(data.grid).all()
