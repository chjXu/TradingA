"""数据浏览：一只标的的行情，加上三种"麻烦"的日期集合。

**不 import streamlit**——和 `runner.py` / `keys.py` / `sweep.py` 同一条铁律，
所以它能在没装 streamlit 的环境里被单测（`TestStreamlitIsNotRequired` 里
有这一条）。

## 这个模块要回答的问题

"这份行情长什么样？"——在读净值之前先知道数据里有什么。真实行情里停牌、
涨跌停一字板、零成交都**真的存在**，但它们在结果页里**只以"拒单原因"的形式
出现**：日频轮动策略 55% 的拒单是「不足一手」，真正的停牌与一字板全被淹在
里面。这里把它们算成**日期集合**，交给 `views` 画出来。

## ★ 标记最大的风险是变成噪声

`docs/semantics.md` §2.5：一条会对健康结果报警的检查，最终会被所有人忽略。
所以下面每条规则都偏向"宁可漏标，不可错标"，而且每条都配了一条**反面**测试
（见 `tests/test_ui_browse.py` 的文件头）。

## 两条"显然的做法都是错的"

1. **缺口就是缺口，不能叫"停牌"。** 本模块判缺口用的是"交易日历上有、这份
   行情里没有"——这个判据在真实数据里**分不出成因**：真停牌、还没上市、
   通道那天没取到，从 frame 上长得一模一样。所以下面一律说「数据缺口」，
   把成因作为未知留给用户。合成数据时代那个"日历减 frame ⇒ 停牌"的结论
   （生成器只在停牌时整行不造）在这里**不成立**，别顺手复用。
2. **缺口必须夹到 `[首根 bar, 末根 bar]`。** 首根 bar 之前的空格是"还没上市"
   或"区间之前就没取到"，而从 frame 上它与真停牌**一模一样**。不夹的话会把
   上市前那十几个交易日标成缺口——正是"对健康结果报警"。
3. **x 轴是交易日的位置轴，不是日期轴。** 日期轴上每个周末都留一个空白，
   缺口与周末长得完全一样；位置轴上周末根本不占格子。
   （真值走 `TradingCalendar()`，那是引擎推进用的同一份定义。）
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
from .runner import RunSpec, build_source, check_window

__all__ = [
    "MA_WINDOWS",
    "LIMIT_TOL",
    "GAP_LABEL",
    "BrowseData",
    "build_browse",
]

#: 均线窗口。与 `MomentumStrategy` 的默认 `days` 无关——这里只要求"看得见
#: 短期与中期趋势"，不假装是策略参数。
#:
#: ★ **2026-09-18 从三条加到五条**（5/10/20 → 5/10/20/30/60）。用户拿东方
#:   财富 App 的 K 线页当参照，那一页的均线行就是这五条，`5/10/20/30/60`
#:   也是 A 股的主流约定。这张表是**行情页和浏览页共用的一份**
#:   （`market.MA_WINDOWS` 直接 import 这里），所以两张 K 线一起变。
#:   颜色在 `report.figures.MA_COLORS`——**加窗口必须同时补颜色**，
#:   不然行情页那一侧是直接下标、当场 `KeyError`。
#:
#: ★ 加窗口**不是白拿的**：`presets.MARKET_PERIODS` 的 `lookback_years`
#:   按"默认视野 + 最长均线的预热"定，最长窗口从 20 变成 60 之后**月线那一档
#:   当场不够了**（10 年月线 120 根 < 视野 63 + 预热 60）——那里的注释记着。
MA_WINDOWS: tuple[int, ...] = (5, 10, 20, 30, 60)

#: 缺口那一类的说法：计数行、图例、明细表**三处共用**。
#:
#: ★ 为什么不叫「停牌」：本模块的判据是"交易日历上有、这份行情里没有"，
#: 而**成因至少三种**（真停牌 / 还没上市 / 通道缺失）——从 frame 上分不出来。
#: 把它叫成"停牌"等于把一句推断当成交易所事实告诉用户。
GAP_LABEL = "数据缺口"

#: 判"开盘贴板"时允许的相对误差。
#:
#: ★ 这是**浮点误差**的余量，不是"数据不精确"的余量：判据是
#: "开盘相对前收的涨跌幅**正好等于** ±`limit_pct`"，而真实行情里真一字板
#: 的开盘价本来就精确等于涨停价（交易所算出来的）。放宽会让"接近但不贴板"
#: 的日子混进来——那些日子在回测里**是能成交的**，标上去就是错标。
LIMIT_TOL = 1e-6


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

    #: 首根 bar 晚于区间起点：那是"**还没上市**"，不是缺口。
    #:
    #: ★ 在本页的默认取数路径下它通常为 False（真实通道给的是标的**全部**
    #: 历史，区间起点通常落在上市之后）。它为 True 的典型场景是"用户把区间
    #: 起点设在 2000 年、而这只票 2010 年才上市"。
    listed_late: bool
    #: 必须告诉用户、但不算问题的说明（歧义、口径）。
    notes: tuple[str, ...] = ()

    # ------------------------------------------------------------------ 派生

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
            f"{GAP_LABEL} {len(self.suspended)} 天"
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
        return {"suspended": GAP_LABEL}

    def mark_rows(self) -> list[dict[str, Any]]:
        """标记明细表的行。缺口按段一行，其余按天一行（口径写在表头里）。"""
        rows: list[dict[str, Any]] = []

        # ★ **不下"停牌"这个结论**：同一个缺口可能是通道那天没数据，
        #   而这句话会被用户当成交易所事实读。
        gap_why = (
            "整段没有行情（交易日历上有、这份行情里没有；"
            "成因未知：停牌 / 未上市 / 通道缺失）"
        )

        for first, last, days in self.suspension_runs():
            span = (f"{first:%Y-%m-%d}" if days == 1
                    else f"{first:%Y-%m-%d} → {last:%Y-%m-%d}")
            rows.append({
                "类别": GAP_LABEL, "区间": span, "交易日": days,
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
                "说明": f"开盘 {self._move(date):+.2%}"
                        f"（贴着{self.limit_rule_text()}）",
            })

        for date in self.zero_volume:
            rows.append({
                "类别": "零成交", "区间": f"{date:%Y-%m-%d}", "交易日": 1,
                "说明": "有行情但成交量为 0",
            })

        return rows

    def _move(self, date: pd.Timestamp) -> float:
        """开盘相对前收盘的涨跌幅。"""
        previous = self.prev_close.loc[date]
        return self.bars.loc[date, "open"] / previous - 1.0


# ---------------------------------------------------------------- 主入口

def build_browse(spec: RunSpec, code: str) -> BrowseData:
    """一只标的在一个区间内的行情与标记。

    收 `RunSpec` 是刻意的：数据源由 `runner.build_source` 造，那是**唯一**
    构造回测数据源的地方（通道、复权口径、落盘缓存都在那里定）。
    浏览页自己另造一个源，画出来就可能**看着完全正常但其实不是**回测用的
    那份行情。

    抛 `ConfigError`（日期区间不合法、代码形态取不到）与
    `NoDataError`（区间内没有交易日）——调用方负责变成一句人话。
    """
    # ★ 日期先查：浏览模式不走 `runner._preflight`（它不需要策略参数），
    # 少了这一步 `start > end` 不是**崩**，而是给出一句**看着像别人的错**的
    # 话——本机实测（2025-01-01 → 2022-01-01）：
    #
    #   check_window 在 → 「起始日期 2025-01-01 必须早于结束日期 2022-01-01。」
    #   拿掉之后      → 「起始日期 2025-01-01 晚于结束日期 2022-01-01。」
    #                    附「取数失败。检查一下网络……」
    #
    # 后半句是关键：句子通顺、数字也对，但把用户推去查网络，而真正填错的
    # 是他左边那两个日期框。
    check_window(spec.start, spec.end)
    source, _ = build_source(spec)

    # ★ 真实源**没有 `.codes`**（它懒到连有哪些标的都不知道）。这里能查的
    # 只有"这个字符串形态上取不取得到"——真正的判据是网络，而那件事由
    # `DataPortal` 那次取数去做（失败会抛 `DataSourceUnavailable`，由
    # `_browse_page` 变成一句话）。
    #
    # ★ 浏览模式**不走 `runner._preflight`**（它不需要策略参数），所以这条
    # 格式校验必须在**这里**再做一遍，否则中文简称会一路走到
    # `web_source._secid` 才炸，报出来的话是给开发者看的。
    if not is_quote_code(code):
        raise ConfigError(
            f"{code!r} 不是行情通道取得到的代码——只认 **6 位数字**"
            "（如 600519 / 000001 / 510300）。侧栏的代码框可以直接填名字"
            "（中文名 / 拼音），指数要带 sh/sz 前缀（如 sh000300）。"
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

    # ★ 涨跌停幅度取**标的自己的**（`Instrument.from_code`，纯代码离线推导）：
    # 创业板/科创板 20%、北交所 30%、跨境 ETF 无限制、其余 10%。
    # 与引擎拒单用的是同一条规则（`limit_locked` 吃的就是这个 `limit_pct`）。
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

    notes: list[str] = [
        "下面那一类日期只叫「数据缺口」。真停牌、还没上市、通道那天没取到"
        "——这三种在行情里长得一模一样，所以这里**不下「停牌」的结论**。"
        "要确认是不是停牌，得看交易所公告。",
        "涨跌停按**标的自己的**规则判定；行情固定用**前复权**价，"
        "不提供不复权/后复权选项（前复权价在每次除权时会追溯改写）。",
    ]
    if len(bars) == 0:
        # 从 frame 上分不出"整段没有行情"和"整段还没上市"——两者都是"一行
        # 都没有"。与其猜一个，不如把话说全。
        notes.append(
            "这个区间里一根 bar 都没有：可能是整段没有行情，也可能是这段时间"
            "还没上市——从行情本身分不出这两者，所以下面把这段日子全按交易日"
            "列出来。"
        )
    if listed_late:
        notes.append(
            f"{bars.index[0]:%Y-%m-%d} 之前没有行情：那是**还没上市**，"
            "不是缺口（引擎那边的措辞是合并的：「无行情：停牌或尚未上市」）。"
        )

    return BrowseData(
        code=code, start=grid[0], end=grid[-1], grid=grid, bars=bars, ma=ma,
        prev_close=prev_close_win,
        suspended=suspended, zero_volume=zero_volume, one_word=one_word,
        locked=locked, at_limit=at_limit, listed_late=listed_late,
        notes=tuple(notes),
    )


# --------------------------------------------------------------------- 内部

def _at_limit(
    index: pd.DatetimeIndex, move: pd.Series, limit_pct: float
) -> pd.DatetimeIndex:
    """开盘**正好贴在**涨跌停价上的日子。

    ★ 比较必须**双侧**（`| |move| - limit | < tol`），不能写成
    `move >= limit - tol`：单侧规则会把"跌停砸下来之后的次日跳空"全判成涨停
    （那个跳空能到 +10%~+14%，成因见引擎 `limit_locked` 的注释）。

    ★ **已知问题（未修，2026-09-13 实测）**：这个标记在**真实行情上基本认不
    出东西**。交易所把涨跌停价取整到最小变动单位（股票 0.01 元），于是
    `开盘/前收 - 1` 与 `limit_pct` 的差是一个随前收大小变化的量（中位
    1e-5，前收越小时越大），而 `LIMIT_TOL` 是 1e-6。实测 601127 的 1381 根
    bar 里有 1 个一字板、全样本最小残差 0.2%——一个都没命中。
    修法是把判据改成"开盘价 == 交易所算出的涨跌停价（按最小变动单位取整）"，
    但同一条规则也在引擎的**拒单路径**上（`broker.limit_locked`），
    改它会影响成交结果，所以单独一轮做。
    """
    values = move.reindex(index).to_numpy()
    hit = np.abs(np.abs(values) - limit_pct) < LIMIT_TOL
    return index[hit]


def _suspension(
    grid: pd.DatetimeIndex, bar_index: pd.DatetimeIndex
) -> tuple[pd.DatetimeIndex, bool]:
    """缺口日期集合，以及"首根 bar 晚于区间起点"。

    ★ 缺口夹在 `[首根 bar, 末根 bar]` 之间。首根 bar 之前的空格是"还没上市"
    ——从 frame 上它和真缺口一模一样（都是"这一天没有行"），不夹的话就会把
    上市前那十几个交易日标成缺口——正是"对健康结果报警"。

    ★ 返回的这批日期**是什么成因，这里判不出来**：真停牌、还没上市、通道
    那天没取到，从 frame 上长得一模一样。所以调用方一律说「数据缺口」
    （`GAP_LABEL`），不替交易所下结论。
    """
    if len(bar_index) == 0:
        # 一根 bar 都没有：夹取无从下手，整个区间都算"没有行情"。
        # 具体是哪一种，由 `build_browse` 的 `notes` 说清楚，不在这里猜。
        return grid, False

    first, last = bar_index[0], bar_index[-1]
    inside = grid[(grid >= first) & (grid <= last)]
    return inside.difference(bar_index), bool(first > grid[0])
