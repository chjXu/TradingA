"""数据浏览：一只标的的行情，加上三种"麻烦"的日期集合。

**不 import streamlit**——和 `runner.py` / `keys.py` / `sweep.py` 同一条铁律，
所以它能在没装 streamlit 的环境里被单测（`TestStreamlitIsNotRequired` 里
有这一条）。

## 这个模块要回答的问题

"这份行情长什么样？"——在读净值之前先知道数据里有什么。合成数据刻意造了三种
麻烦（停牌缺口 / 涨跌停一字板 / 零成交量），而它们在结果页里**只以"拒单原因"
的形式出现**：日频轮动策略 55% 的拒单是「不足一手」，真正的停牌与一字板全被
淹在里面。这里把它们算成**日期集合**，交给 `views` 画出来。

## ★ 标记最大的风险是变成噪声

`docs/semantics.md` §2.5：一条会对健康结果报警的检查，最终会被所有人忽略。
所以下面每条规则都偏向"宁可漏标，不可错标"，而且每条都配了一条**反面**测试
（见 `tests/test_ui_browse.py` 的文件头）。

## 三条"显然的做法都是错的"

1. **停牌不能拿 `source.calendar` 去减。** `DataSource.calendar` 是各标的 frame
   的**并集**（`synthetic.py:96-100`）——单标的源里它**就是**那唯一的 frame，
   减出来永远是空集；而 UI 默认 3 标的时并集恰好覆盖全部交易日，于是这个 bug
   在端到端冒烟里**看不出来**。实测 seed=1..11：真日历有 9~27 个空洞，并集
   日历 0 个。真值走 `TradingCalendar()`，那是生成器自己用的同一份定义。
2. **缺口必须夹到 `[首根 bar, 末根 bar]`。** 首根 bar 之前的空格是"还没上市"，
   不是停牌，而从 frame 上**两者一模一样**（实测：无 pad 的源里首根 bar 之前
   有 13 个交易日）。不夹的话会把上市前那十几个交易日标成"停牌 13 天"——
   正是"对健康结果报警"。
3. **x 轴是交易日的位置轴，不是日期轴。** 日期轴上每个周末都留一个空白，
   停牌与周末长得完全一样；位置轴上周末根本不占格子。

## ★ P9′ 接真实行情时不要顺手复用这个模块

第 1、2 条的**前提在真实数据里不成立**：真实停牌有交易所公告，退市与长期停牌
也不在这套"整行缺失"的语义里。真实行情该走 `Instrument` 与交易所日历，
而不是"日历减 frame"。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from ..backtest.broker import limit_locked
from ..data.calendar import TradingCalendar
from ..data.instrument import Instrument
from ..data.portal import DataPortal
from ..data.sources.web_source import is_quote_code
from ..exceptions import ConfigError
from .presets import SOURCE_REAL, SOURCE_SYNTHETIC
from .runner import RunSpec, build_source, check_window

__all__ = [
    "MA_WINDOWS",
    "LIMIT_TOL",
    "MIN_SESSIONS_FOR_SELF_CHECK",
    "BrowseData",
    "build_browse",
    "mark_self_check",
]

#: 均线窗口。与 `MomentumStrategy` 的默认 `days` 无关——这里只要求"看得见
#: 短期与中期趋势"，不假装是策略参数。
MA_WINDOWS: tuple[int, ...] = (5, 10, 20)

#: 判"开盘贴板"时允许的相对误差。
#:
#: ★ 这是**浮点误差**的余量，不是"数据不精确"的余量。生成器把开盘价
#: **精确**写成 `前收 × (1 ± limit_pct)`（`synthetic.py:188`），所以真值集
#: 与"精确相等"逐日相同——四个种子实测**零假阳、零漏检**。
#:
#: 别把它放宽：本机实测放宽到 1e-4 就开始混进假标记（seed=7 多 1 个），
#: 而多出来的那些**又恰好落在真涨跌停的次日**（成因见 `_at_limit`）。
#: 如果哪天生成器开始给价格四舍五入，标记会整体消失——那时 `mark_self_check`
#: 会直接报警，而不是让一个假规律悄悄回到图上。
LIMIT_TOL = 1e-6

#: 自检的最短区间：一年（约 250 个交易日）。
#:
#: 取这个数是因为生成器**每月**造 1~2 天涨跌停，一年至少有十几天；区间短于
#: 一年时"一个标记都没有"完全可能是真的没有，那时候报警就是误报。
MIN_SESSIONS_FOR_SELF_CHECK = 250


@dataclass(frozen=True)
class BrowseData:
    """一只标的在一个区间内的全部标记。**这是计数与标记的唯一来源。**

    ★ 界面上的"停牌 29 天"和图上那 29 个标记必须来自同一个对象。两边各算
    一遍的话，改了一边忘另一边，屏幕上就会出现"停牌 29 天"配 0 个标记，
    而两边都不报错。所以 `counts_text()` 与 `marks_for_chart()` 都读这里。
    """

    code: str
    #: 区间，**已夹到实际交易日**：2022-01-01（周六）会变成 2022-01-04。
    start: pd.Timestamp
    end: pd.Timestamp
    #: 真交易日历的格子（`TradingCalendar`），x 轴的位置就是它的下标。
    grid: pd.DatetimeIndex
    #: 区间内**有行情**的行。整段停牌时是空的。
    bars: pd.DataFrame
    #: 均线：窗口 → 与 `bars` 等长的数组。
    #:
    #: ★ 按**有行情的 bar 数**算（`close.rolling(w).mean()`）——与
    #: `MomentumStrategy` 同一个口径（它数的是 frame 里的 bar，不是日历天）。
    #:
    #: ★ **跨停牌不断开**：停牌那几天根本没有行，均线直接连过去，图上是一段
    #: 直线。这不是缺陷，是"和策略看到的是同一条线"的必然结果——但看着像
    #: "那段有数据"，所以空白只能由**蜡烛的缺失**和停牌标记来表达，不能指望
    #: 均线断开来提示。（实测 纳指科技ETF/2022-2024：29 天停牌，均线的 NaN
    #: 个数恰好是 `w-1`，即只有区间开头预热不够的那几个。）
    ma: Mapping[int, np.ndarray]
    #: 前收盘：**上一个有行情的** bar 的收盘价，与 `bars` 对齐。
    #:
    #: ★ 取自**含预热前缀**的序列。区间第一根 bar 的前收盘在区间之外，
    #: 只取区间内的话它是 NaN，那天的一字板就判不出来。
    prev_close: pd.Series

    #: 停牌：日历上有、行情里没有（且夹在首末 bar 之间）。
    suspended: pd.DatetimeIndex
    #: 有行情但成交量是 0。
    zero_volume: pd.DatetimeIndex
    #: 一字板：`high == low`，全天一个价位。
    one_word: pd.DatetimeIndex
    #: `one_word` 的子集：按**标的自己的**涨跌幅规则，券商真的会拒单。
    locked: pd.DatetimeIndex
    #: 开盘贴板：开盘价贴在生成器的 ±`limit_pct` 上。
    at_limit: pd.DatetimeIndex

    #: 首根 bar 晚于区间起点（"还没上市"，不是停牌）。
    #:
    #: ★ 在本页的默认取数路径下**恒为 False**：`SOURCE_PAD`（420 自然日
    #: ≈ 290 个交易日）大于 `max_listing_delay`（250），所以标的在区间起点
    #: 时总是已经上市。它对绕过 `build_source` 的调用方（含测试）仍然成立。
    listed_late: bool
    #: 自检的结论；`None` 表示"没发现问题"。界面按 `st.warning` 渲染。
    self_check: str | None
    #: 必须告诉用户、但不算问题的说明（歧义、口径）。
    notes: tuple[str, ...] = ()
    #: 这份行情是哪来的（`SOURCE_SYNTHETIC` / `SOURCE_REAL`）。
    #:
    #: ★ 它**不是**给界面显示用的，而是决定 `suspended` 那一类该怎么说
    #: （见 `gap_label`）。"日历减 frame"这个判据在真实数据里前提不成立，
    #: 于是同一批日期集合在两种数据源下**是不同的东西**，名字也必须不同。
    source: str = SOURCE_SYNTHETIC

    # ------------------------------------------------------------------ 派生

    @property
    def is_real(self) -> bool:
        return self.source == SOURCE_REAL

    @property
    def gap_label(self) -> str:
        """`suspended` 那一类的说法：计数行、图例、明细表**三处共用**。

        ★ 合成数据里它是**停牌**——判据是"真日历上有、生成器造的 frame 里
        没有"，而生成器只在停牌时整行不造。真实行情里同一批日期集合的成因
        至少三种（真停牌 / 还没上市 / 通道那天就是没数据），从 frame 上分不
        出来。所以真实模式只说「数据缺口」，把成因作为**未知**留给用户——
        这正是 `browse.py` 文件头那条"宁可漏标，不可错标"。
        """
        return "数据缺口" if self.is_real else "停牌"

    @property
    def n_sessions(self) -> int:
        return len(self.grid)

    @property
    def n_bars(self) -> int:
        return len(self.bars)

    @property
    def instrument(self) -> Instrument:
        return Instrument.from_code(self.code)

    @property
    def limit_pct(self) -> float:
        """标的自己的涨跌幅限制。跨境 ETF 是 `inf`。"""
        return self.instrument.limit_pct

    def limit_rule_text(self) -> str:
        """标的规则的人话，用于计数行。"""
        limit = self.limit_pct
        return "无涨跌幅限制" if limit == float("inf") else f"涨跌停 ±{limit:.0%}"

    def x_of(self, dates: Sequence[pd.Timestamp] | pd.DatetimeIndex) -> np.ndarray:
        """日期 → 格子下标。**只有这一处把日期换成位置。**

        `get_indexer` 对不在格子里的日期返回 -1——那意味着"标记落在了一个
        不是交易日的日期上"，只可能是本模块算错了，所以直接抛。
        """
        positions = self.grid.get_indexer(pd.DatetimeIndex(dates))
        if len(positions) and (positions < 0).any():
            missing = pd.DatetimeIndex(dates)[positions < 0]
            raise ValueError(f"标记落在了非交易日上：{list(missing[:3])}……（这是个 bug）")
        return positions

    def suspension_runs(self) -> list[tuple[pd.Timestamp, pd.Timestamp, int]]:
        """把停牌按**相邻段**合并：`(起, 止, 交易日数)`。

        ★ "相邻"是**格子上相邻**，不是日期相邻：周五和下周一隔着两天，
        但中间没有交易日，属于同一段。按日期差判会把每个周末都断成两段，
        于是"停牌 3 段"变成"停牌 9 段"，而每一段看着都像真的。
        """
        if not len(self.suspended):
            return []
        pos = self.x_of(self.suspended)
        breaks = np.flatnonzero(np.diff(pos) != 1)
        starts = np.concatenate([[0], breaks + 1])
        ends = np.concatenate([breaks, [len(pos) - 1]])
        return [
            (self.suspended[a], self.suspended[b], int(b - a + 1))
            for a, b in zip(starts, ends)
        ]

    def counts_text(self) -> str:
        """一行计数。**0 也要写出来。**

        没有这一行的话，"没有标记"和"标记逻辑坏了"在屏幕上是同一个样子。
        """
        return (
            f"区间内 {self.n_sessions} 个交易日 · 有行情 {self.n_bars} 天："
            f"{self.gap_label} {len(self.suspended)} 天"
            f"（{len(self.suspension_runs())} 段）· "
            f"一字板 {len(self.one_word)} 天"
            f"（{self.limit_rule_text()}，回测里真拒单 {len(self.locked)} 天）· "
            f"开盘贴板 {len(self.at_limit)} 天 · "
            f"零成交 {len(self.zero_volume)} 天"
        )

    def marks_for_chart(self) -> dict[str, np.ndarray]:
        """→ 图上五类标记的格子下标。键名就是 `kline_figure` 的标记名。

        ★ 一字板按"回测里卖不卖得掉"**拆成两类**，这不是装饰：合成器对所有
        标的都用 10% 造板，而标的自己的规则可能是 20% 或没有限制——那时这些
        日子在回测里**全都能成交**。合成一类画上去，就等于告诉用户"这里有
        三十天买不进"，而引擎一天都没拦过。
        """
        return {
            "suspended": self.x_of(self.suspended),
            "one_word_locked": self.x_of(self.locked),
            "one_word_open": self.x_of(self.one_word.difference(self.locked)),
            "at_limit": self.x_of(self.at_limit),
            "zero_volume": self.x_of(self.zero_volume),
        }

    def mark_labels(self) -> dict[str, str]:
        """`marks_for_chart()` 的键 → 图上该显示的说法。只给要改的那些。"""
        if self.is_real:
            return {"suspended": self.gap_label}
        return {}

    def mark_rows(self) -> list[dict[str, Any]]:
        """标记明细表的行。停牌按段一行，其余按天一行（口径写在表头里）。"""
        rows: list[dict[str, Any]] = []

        # 真实模式下**不下"停牌"结论**：同一个缺口可能是通道那天没数据，
        # 而这句话会被用户当成交易所事实读。
        gap_why = (
            "整段没有行情（交易日历上有、这份行情里没有；"
            "成因未知：停牌 / 未上市 / 通道缺失）"
            if self.is_real else "整段没有行情（按交易日历判定）"
        )

        for first, last, days in self.suspension_runs():
            span = (f"{first:%Y-%m-%d}" if days == 1
                    else f"{first:%Y-%m-%d} → {last:%Y-%m-%d}")
            rows.append({
                "类别": self.gap_label, "区间": span, "交易日": days,
                "说明": gap_why,
            })

        for date in self.one_word:
            bar = self.bars.loc[date]
            locked, why = limit_locked(bar, self.prev_close.loc[date], self.limit_pct)
            rows.append({
                "类别": "一字板",
                "区间": f"{date:%Y-%m-%d}",
                "交易日": 1,
                "说明": why or (
                    f"一字板（{self._move(date):+.2%}），"
                    f"但标的{self.limit_rule_text()}，回测里可成交"
                ),
            })

        for date in self.at_limit:
            rows.append({
                "类别": "开盘贴板", "区间": f"{date:%Y-%m-%d}", "交易日": 1,
                "说明": f"开盘 {self._move(date):+.2%}（{self._limit_source_text()}）",
            })

        for date in self.zero_volume:
            rows.append({
                "类别": "零成交", "区间": f"{date:%Y-%m-%d}", "交易日": 1,
                "说明": "有行情但成交量为 0",
            })

        return rows

    def _limit_source_text(self) -> str:
        """「开盘贴板」这个幅度是**谁定的**。

        ★ 合成模式下是**生成规则**（生成器一律按 ±10% 造板），与标的自己
        的交易所规则无关——所以那句话必须说成"生成器按 ±10% 造板"，否则
        用户会把它读成"这只票的涨跌停是 10%"。判据本身两种模式相同
        （`_at_limit` 拿 `limit_pct` 双侧比），差的是这个幅度从哪来。
        """
        if self.is_real:
            return f"贴着{self.limit_rule_text()}"
        return "生成器按 ±10% 造板"

    def _move(self, date: pd.Timestamp) -> float:
        """开盘相对前收盘的涨跌幅。"""
        previous = self.prev_close.loc[date]
        return self.bars.loc[date, "open"] / previous - 1.0


# ---------------------------------------------------------------- 主入口

def build_browse(spec: RunSpec, code: str) -> BrowseData:
    """一只标的在一个区间内的行情与标记。

    收 `RunSpec` 是刻意的：数据源由 `runner.build_source` 造，那是**唯一**
    知道"每个标的的种子怎么算、区间要往前补多少"的地方。浏览页自己调一次
    `SyntheticSource` 会画出一份**看着完全正常但其实不是**回测用的行情。

    抛 `ConfigError`（日期区间不合法、标的根本不在这次配置里）与
    `NoDataError`（区间内没有交易日）——调用方负责变成一句人话。
    """
    # ★ 日期先查：浏览模式不走 `runner._preflight`（它不需要策略参数），
    # 少了这一步 `start > end` 不是**崩**，而是给出一句**看着像别人的错**的
    # 话——本机实测（2025-01-01 → 2022-01-01）：
    #
    #   check_window 在 → 「起始日期 2025-01-01 必须早于结束日期 2022-01-01。」
    #   拿掉之后      → 「起始日期 2023-11-08 晚于结束日期 2022-01-01。」
    #
    # 那个 2023-11-08 是**内部补的 `SOURCE_PAD`（420 天）**，用户从来没输过
    # 这个日期——他会去查自己哪里填了 2023-11-08。这是比 traceback 更难查的
    # 一种坏：句子通顺、指着一个不存在的输入。（`natural_days` 从
    # `SyntheticSource` 里抛出来，`_browse_page` 接住并渲染。）
    check_window(spec.start, spec.end)
    source, _ = build_source(spec)
    real = spec.source == SOURCE_REAL
    if real:
        # ★ 真实源**没有 `.codes`**（它懒到连有哪些标的都不知道）。
        # 这里能查的只有"这个字符串形态上取不取得到"——真正的判据是网络，
        # 而那件事由 `DataPortal` 那次取数去做（失败会抛
        # `DataSourceUnavailable`，由 `_browse_page` 变成一句话）。
        #
        # ★ 浏览模式**不走 `runner._preflight`**（它不需要策略参数），所以
        # 这条格式校验必须在**这里**再做一遍，否则中文简称会一路走到
        # `web_source._secid` 才炸，报出来的话是给开发者看的。
        if not is_quote_code(code):
            raise ConfigError(
                f"{code!r} 不是真实通道取得到的代码——真实模式只认 **6 位数字**"
                "（如 600519 / 000001 / 510300）。中文简称只在合成模式里有意义；"
                "真实模式要中文名，走侧栏的「按名字搜索」。此外，指数要带 "
                "sh/sz 前缀（如 sh000300）。"
            )
    elif code not in source.codes:
        raise ConfigError(
            f"标的 {code!r} 不在这次配置里（可选：{'、'.join(source.codes)}）"
        )

    # ★ `calendar` 传 `TradingCalendar()`，不传引擎默认的并集日历。
    #
    # 格子必须是**真交易日**：并集日历会把"当天所有标的都没行情"的那一天
    # 从网格里删掉——而那一天正是最该被看见的停牌（画面上连空档都不会有）。
    # 代价是：引擎按并集推进、本页按真日历画，两者在那一档上差一天。
    #
    # 顺带拿到三件事：`raw()` 就是引擎那次取数的结果；`sessions` 是格子；
    # 区间里没有交易日时直接抛 `NoDataError`（`start > end` 的兜底）。
    portal = DataPortal(
        source, [code], TradingCalendar(), spec.start, spec.end,
        warmup=spec.warmup,
    )
    grid = portal.sessions
    all_bars = portal.raw(code)
    bars = all_bars[all_bars.index >= grid[0]]

    # ★ 涨跌停幅度取**标的自己的**（`Instrument.from_code`，纯代码离线推导），
    # 不取生成器配置里的那个。真实源根本没有 `.config`，所以这同时是"真实
    # 模式不崩"的必需改法；而它顺带修掉了合成模式里一处既有的自相矛盾——
    # 同文件判"回测里真拒单"早就用 `Instrument` 了，只有画标记用生成器的
    # 10%。副作用要如实说：生成器**仍按 10% 造板**，所以对 20% 或无限涨跌停
    # 的标的，贴板标记会比生成器实际制造的板少（13/15 位代码尤其明显），
    # 而那一类标的的「一字板·拒单」本来就更少——两个方向都是对的。
    limit_pct = Instrument.from_code(code).limit_pct
    prev_close = all_bars["close"].shift(1)
    move = all_bars["open"] / prev_close - 1.0

    # 均线按**有行情的 bar 数**算（`rolling` 跳不过缺口，因为缺口不在 frame
    # 里）。先在全序列（含预热前缀）上算、再切到区间——这样 `warmup > 0` 时
    # 页面的 MA 与策略看到的是同一条线。
    ma = {
        window: all_bars["close"].rolling(window).mean()
                             .reindex(bars.index).to_numpy()
        for window in MA_WINDOWS
    }

    one_word = bars.index[bars["high"] == bars["low"]]
    at_limit = _at_limit(bars.index, move, limit_pct)
    zero_volume = bars.index[bars["volume"] == 0]
    suspended, listed_late = _suspension(grid, bars.index)

    prev_close_win = prev_close.reindex(bars.index)
    limit_pct_of_code = Instrument.from_code(code).limit_pct
    locked = pd.DatetimeIndex([
        date for date in one_word
        if limit_locked(bars.loc[date], prev_close_win.loc[date], limit_pct_of_code)[0]
    ])

    notes: list[str] = []
    if real:
        notes.append(
            "真实行情：下面那一类日期只叫「数据缺口」。真停牌、还没上市、"
            "通道那天没取到——这三种在行情里长得一模一样，所以这里**不下"
            "「停牌」的结论**。要确认是不是停牌，得看交易所公告。"
        )
    if len(bars) == 0:
        # 从 frame 上分不出"整段停牌"和"整段还没上市"——两者都是"一行都没有"。
        # 与其猜一个，不如把话说全。
        notes.append(
            "这个区间里一根 bar 都没有：可能是整段停牌，也可能是这段时间还没上市"
            "——从行情本身分不出这两者，所以下面把这段日子全按交易日列出来。"
        )
    if listed_late:
        notes.append(
            f"{bars.index[0]:%Y-%m-%d} 之前没有行情：那是**还没上市**，"
            "不是停牌（引擎那边的措辞是合并的：「无行情：停牌或尚未上市」）。"
        )

    if real:
        notes.append(
            "涨跌停按**标的自己的**规则判定（上表里的「开盘贴板」同理）；"
            "真实模式固定用**前复权**价，不提供不复权/后复权选项。"
        )

    return BrowseData(
        code=code, start=grid[0], end=grid[-1], grid=grid, bars=bars, ma=ma,
        prev_close=prev_close_win,
        suspended=suspended, zero_volume=zero_volume, one_word=one_word,
        locked=locked, at_limit=at_limit, listed_late=listed_late,
        # ★ 真实模式**不做这条自检**。它的前提是"合成器一定会造涨跌停"，
        # 所以"区间够长却一个都没认出来"才说明逻辑坏了。真实行情里某只
        # 宽基 ETF 一年真的可以一天板都没有——那时报警就是对着健康结果
        # 大喊大叫（`docs/semantics.md` §2.5），比不报更坏。
        self_check=None if real else mark_self_check(
            with_limits=spec.with_limits, n_sessions=len(grid),
            n_limit_marks=len(one_word) + len(at_limit),
        ),
        notes=tuple(notes), source=spec.source,
    )


# --------------------------------------------------------------------- 内部

def _at_limit(
    index: pd.DatetimeIndex, move: pd.Series, limit_pct: float
) -> pd.DatetimeIndex:
    """开盘**贴在**生成器的涨跌停幅度上的日子。

    ★ 比较必须**双侧**（`| |move| - limit | < tol`），不能写成
    `move >= limit - tol`。

    生成器改写的只是当日 OHLC，而**次日的开盘价是用改写前的价格路径算好的**
    （`synthetic.py` 里 `opens` 早于 `_apply_limits`）——所以跌停砸下来的那天
    之后，开盘价相对**当日收盘**会凭空跳出 +10%~+14%。任何只看 `open` 的单侧
    规则都会把它们判成涨停，四个种子实测**多认 25~29 个**，而且**全部紧跟在
    真涨跌停的次日**（25/25、29/29、26/26），在图上排成一条"跌停次日必反包"
    的规律。双侧比较要求"正好等于 ±limit"，那些（10.01%~18.2%）全部落选。
    """
    values = move.reindex(index).to_numpy()
    hit = np.abs(np.abs(values) - limit_pct) < LIMIT_TOL
    return index[hit]


def _suspension(
    grid: pd.DatetimeIndex, bar_index: pd.DatetimeIndex
) -> tuple[pd.DatetimeIndex, bool]:
    """缺口日期集合，以及"首根 bar 晚于区间起点"。

    ★ 缺口夹在 `[首根 bar, 末根 bar]` 之间。首根 bar 之前的空格是"还没上市"
    ——从 frame 上它和停牌一模一样（都是"这一天没有行"），不夹的话就会把
    上市前那十几个交易日标成"停牌"。

    ★ 返回的这批日期**是什么成因，这里判不出来**。合成数据里成因只有一种
    （生成器只在停牌时整行不造），所以调用方可以叫它"停牌"；真实行情里
    至少三种，调用方因此改用「数据缺口」这个说法（见 `BrowseData.gap_label`）。
    """
    if len(bar_index) == 0:
        # 一根 bar 都没有：夹取无从下手，整个区间都算"没有行情"。
        # 是不是停牌，由 `build_browse` 的 `notes` 说清楚，不在这里猜。
        return grid, False

    first, last = bar_index[0], bar_index[-1]
    inside = grid[(grid >= first) & (grid <= last)]
    return inside.difference(bar_index), bool(first > grid[0])


def mark_self_check(
    *,
    with_limits: bool,
    n_sessions: int,
    n_limit_marks: int,
    min_sessions: int = MIN_SESSIONS_FOR_SELF_CHECK,
) -> str | None:
    """自检：开关开着、区间够长，却一个涨跌停标记都没认出来 → 返回一句警告。

    **只查涨跌停，不查停牌。** 实测沪深300ETF 的 20 个一年窗口里，
    有 20 个的停牌数是 0——对停牌报警就是"对健康结果报警"，正是
    `docs/semantics.md` §2.5 说的那种最终会被所有人忽略的检查。

    ★ 它只能抓"全灭"（一个都没认出来），**抓不到符号或比较方式写错**那种
    部分失效（例如单侧比较多认了 23 个假涨停）。后者由 `_at_limit` 的双侧
    注释 + 测试里的双胞胎对照钉住，两者分工不同，别以为这条自检兜住了。
    """
    if not with_limits:
        return None
    if n_sessions < min_sessions:
        return None
    if n_limit_marks > 0:
        return None
    return (
        f"「涨跌停」开关是开着的，区间也有 {n_sessions} 个交易日，"
        "但一个涨跌停标记都没认出来——多半是标记逻辑坏了，"
        "不是这段时间真的没有涨跌停。"
    )
