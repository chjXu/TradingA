"""图表构造函数。每个函数返回一个 `matplotlib.figure.Figure`。

**不 import `matplotlib.pyplot`。** pyplot 维护一个全局 figure 注册表
（`Gcf`），`plt.subplots()` 造出来的图不会被垃圾回收；而 Streamlit 每次
交互都重跑整个脚本，一个长会话能攒下几百张图。`Figure()` 自带
`FigureCanvasBase`，`savefig` 与 `st.pyplot` 都直接可用（本机 matplotlib
3.11.2 实测），所以 pyplot 一个都不需要。

同理，**不用 `Series.plot()` / `DataFrame.plot()`**（不传 `ax=` 时它们会隐式
走 pyplot）。

## 分类刻度一律用合并式 `set_xticks(pos, labels=...)`

**不要**拆成 `set_xticks` + `set_xticklabels`。本机 mpl 3.11.2 实测三种情形：

* 先 `set_ticks` 且数量**相等** → 静默；
* 数量**不等** → `ValueError: The number of FixedLocator locations (5),
  usually from a call to set_ticks, does not match the number of labels (3)`；
* **没先 `set_ticks`** 就调 → `UserWarning: set_ticklabels() should only be
  used with a fixed number of ticks, i.e. after set_ticks() or using a
  FixedLocator. Otherwise, ticks may be mislabeled.`

合并式是**一条**调用同时定死位置与文案，上面三种都不可能发生。

★ 这里以前写的理由是"会触发 FixedFormatter/FixedLocator 告警，而本仓库的
`filterwarnings` 会把 `quant.*` 的 `FutureWarning` 升级成 error"——**实测
不成立**：那条是 `UserWarning`，而 `pyproject.toml` 里只有
`error::FutureWarning:quant.*`，管不到它。留着这句比不写更糟：下一个人会
以为自己有保护，而实际上唯一的保护是"位置与文案出自同一次调用"这个习惯。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from matplotlib import colormaps, dates as mdates
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from ..analytics.metrics import drawdown_series, max_drawdown
from ..backtest.recorder import BacktestResult
from . import style as _style
from .tables import format_value

__all__ = [
    "equity_figure",
    "drawdown_figure",
    "equity_drawdown_figure",
    "weights_figure",
    "kline_figure",
    "heatmap_figure",
    "MARK_STYLES",
    "MarkStyle",
    "MAX_WEIGHT_SERIES",
    "MAX_ANNOTATED_CELLS",
    "UP_COLOR",
    "DOWN_COLOR",
    "MA_COLORS",
    "BOLL_COLORS",
]

#: 堆叠面积图最多画几条。超过就按期间平均权重取前 N-1 条，其余并入"其他"——
#: 三十条堆叠在一起的颜色谁也分不清，只会把图变成噪声。
MAX_WEIGHT_SERIES = 8

_STRATEGY_COLOR = "#1f6fb4"
_BENCHMARK_COLOR = "#c0504d"
_DRAWDOWN_COLOR = "#c0504d"
_MUTED = "#8a8a8a"


def _ensure_style() -> None:
    """幂等地确保全局样式已配好（中文字体 + 负号）。"""
    if not _style.is_applied():
        _style.apply_style()


def _style_axis(ax) -> None:
    """给时间轴配上刻度格式。

    ★ 用 `set_major_locator` / `set_major_formatter`，**不要**用
    `set_xticklabels()`。这里的理由是**它配上去会被下一次绘制丢掉或错位**：
    `AutoDateLocator` 每次绘制都重算刻度位置，而你塞进去的文案是死的
    （`FixedFormatter`）——两者对不上就是静默错标。标签用 `%Y-%m` 足够短，
    不需要旋转，所以也不用 `autofmt_xdate()`（它会插手 formatter）。
    """
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.margins(x=0.01)


def _empty(figsize=(9, 4.2)) -> tuple[Figure, object]:
    fig = Figure(figsize=figsize, dpi=110)
    return fig, fig.add_subplot(111)


def _draw_equity(ax, result: BacktestResult, *, title: str | None = None,
                 log_y: bool = False) -> None:
    """把净值曲线画进**给定的** axes。`equity_figure` 与合并图共用这一半。

    `title=None` 时用默认标题（策略名 + 起止日）；合并图自己传标题进来。

    ★ **用 `equity_natural` 而不是 `equity`。**

    `equity` 只含交易日，而基准在 `engine._attach_benchmark` 里是对齐到
    `equity_natural` 的**自然日**网格的。两条线画在同一个 x 轴上时，
    交易日序列会在周末与节假日处断开，与基准错位。

    （指标反过来必须用 `equity`：把补满自然日的序列丢进夏普，波动率会被
    稀释，年化数字随之失真。分工见 `analytics.summary`。）

    单轴，**绝不双轴**：两条净值曲线的量纲完全相同，双轴只会让"哪个涨得快"
    变成一个取决于左右刻度怎么选的视觉把戏。
    """
    if len(result.equity_natural):
        nav = result.equity_natural / result.initial_cash
        ax.plot(nav.index, nav.to_numpy(), lw=1.6,
                color=_STRATEGY_COLOR, label=result.strategy_name)

    benchmark = result.benchmark
    if benchmark is not None and len(benchmark):
        ax.plot(benchmark.index, benchmark.to_numpy(), lw=1.2, ls="--",
                color=_BENCHMARK_COLOR, label="基准")
        # 基准晚上市是常态（合成数据里 `listing_jitter` 就是干这个的）。
        # 开头那段它根本不存在，画成灰底并标注，免得被误读成"基准原地不动"。
        first = benchmark.first_valid_index()
        if first is not None and first != benchmark.index[0]:
            ax.axvspan(benchmark.index[0], first, color=_MUTED, alpha=0.12)
            ax.annotate(
                f"基准 {first:%Y-%m-%d} 才有数据",
                xy=(first, 0.03), xycoords=("data", "axes fraction"),
                fontsize=8, color="#666666",
            )

    if log_y:
        ax.set_yscale("log")
    ax.axhline(1.0, color=_MUTED, lw=0.8)
    ax.set_ylabel("净值（起点 1.0）")
    ax.set_title(title or f"{result.strategy_name}　{result.start:%Y-%m-%d} → {result.end:%Y-%m-%d}",
                 fontsize=11)
    ax.legend(loc="best", fontsize=9)
    _style_axis(ax)


def equity_figure(
    result: BacktestResult,
    *,
    title: str | None = None,
    log_y: bool = False,
) -> Figure:
    """净值曲线：策略 vs 基准，起点归一为 1.0。**单独一张。**

    画法与理由在 `_draw_equity`（合并图用的是同一份）。需要"净值 + 回撤
    一起看"时用 `equity_drawdown_figure`——那条路只有一条时间轴。
    """
    _ensure_style()
    fig, ax = _empty()
    _draw_equity(ax, result, title=title, log_y=log_y)
    return fig


def _draw_drawdown(ax, result: BacktestResult) -> None:
    """把回撤水下图画进**给定的** axes。`drawdown_figure` 与合并图共用这一半。

    ★ 与净值图用同一条序列（`equity_natural`），所以两图的时间轴与形状是对得
    上的。这里不会和 `metrics["max_drawdown"]` 打架：净值补满自然日只是把同一个
    数重复了几天，`cummax` 的取值只可能在交易日被刷新，因此**逐日回撤在交易日上
    与 `equity` 版本完全相同**，深度与三个日期都不变。

    这张图**全靠负号表达**，也正是旧代码 `axes.unicode_minus` 缺失时
    整张图变成方框的那张。
    """
    if not len(result.equity_natural):
        ax.set_ylabel("回撤")
        return

    nav = result.equity_natural / result.initial_cash
    dd = drawdown_series(nav)
    ax.fill_between(dd.index, dd.to_numpy(), 0.0,
                    color=_DRAWDOWN_COLOR, alpha=0.28, lw=0)
    ax.plot(dd.index, dd.to_numpy(), color=_DRAWDOWN_COLOR, lw=0.9)

    peak = max_drawdown(nav)
    if peak is not None and peak.depth < 0:
        ax.plot([peak.trough], [peak.depth], marker="v", ms=6,
                color="#7f2f2c", zorder=5)
        ax.annotate(
            f"最大回撤 {peak.depth:.2%}",
            xy=(peak.trough, peak.depth), xycoords="data",
            xytext=(8, -10), textcoords="offset points",
            fontsize=9, color="#7f2f2c",
        )
        if peak.recovery is not None:
            ax.axvline(peak.recovery, color=_MUTED, lw=0.8, ls=":")
        else:
            ax.annotate("尚未修复", xy=(1.0, 0.06), xycoords="axes fraction",
                        ha="right", fontsize=8, color="#666666")

    ax.axhline(0.0, color=_MUTED, lw=0.8)
    ax.set_ylabel("回撤")
    ax.yaxis.set_major_formatter(lambda v, _pos: f"{v:.0%}")
    _style_axis(ax)


def drawdown_figure(result: BacktestResult) -> Figure:
    """回撤水下图，并标出最大回撤的峰、谷与修复日。**单独一张。**

    画法与理由在 `_draw_drawdown`。
    """
    _ensure_style()
    fig, ax = _empty(figsize=(9, 2.8))
    _draw_drawdown(ax, result)
    return fig


def equity_drawdown_figure(
    result: BacktestResult,
    *,
    title: str | None = None,
    log_y: bool = False,
) -> Figure:
    """净值 + 回撤**上下叠在一张图里，共用一条时间轴**。

    ★ 为什么要有这张：分成两张全宽的图时，"哪一段回撤对应净值上哪一段"
      要靠上下滚动去对——而回撤的形状本来就是净值的导数，两件事分开看等于
      让读者自己在脑子里叠。叠起来之后，同一根竖线同时穿过两边的同一个日子，
      **回撤的颜色带直接长在净值曲线的正下方**。

    ★ 高度比 2.6 : 1。回撤是配角，给它一半高度会让净值的形态压扁；而给得
      太小（<0.8）则最深的那一段挤成一条线，深度看不出来。

    ★ 只有**下面**那条轴有日期标签（`labelbottom=False`）：共享 x 轴时两排
      一模一样的日期只是噪声，中间那行还会和图例抢位置。

    ★ **这张图显式关掉自动布局**（`set_layout_engine("none")`），这是必需的，
      不是洁癖。本项目的样式开了 `figure.autolayout`（`style.apply_style`），
      每张图绘制时都会跑一遍 tight_layout；而 mpl 3.11.2 **实测**：只要
      GridSpec 带了自定义 kwargs（`height_ratios` / `hspace`），
      `get_subplotspec_list()` 对这张图的每一条轴都返回 `None` —— tight_layout
      于是整张跳过，**并每次绘制都打一条** `UserWarning: ... not compatible
      with tight_layout`。`st.pyplot` 内部就是 `savefig`，所以那是**每渲染
      一次一条**，会把日志淹掉（实测：`tests/test_ui_app.py` 一次跑出 16 条）。

      关掉之后拿到的是**默认 `figure.subplot.*` 边距 + gridspec 自己的比例**，
      正好是想要的：2.6:1 的高度比是这张图存在的意义，而它丢掉的只是自动
      外边距——两条轴共用 x 轴、上面那条不画日期标签，边距够用。
    """
    _ensure_style()
    fig = Figure(figsize=(9, 5.6), dpi=110)
    fig.set_layout_engine("none")      # 见上面那条 ★：本图的位置由 gridspec 定死
    grid = fig.add_gridspec(2, 1, height_ratios=[2.6, 1.0], hspace=0.10)
    ax_nav = fig.add_subplot(grid[0])
    ax_dd = fig.add_subplot(grid[1], sharex=ax_nav)

    _draw_equity(ax_nav, result, title=title, log_y=log_y)
    _draw_drawdown(ax_dd, result)
    ax_nav.tick_params(labelbottom=False)
    return fig


def weights_figure(result: BacktestResult) -> Figure:
    """各标的的持仓权重堆叠面积。

    ★ 用 `result.weights`（**交易日**索引）而不是补到自然日网格上：权重只在
    交易日变化，补到自然日只是把台阶拉宽，不增加任何信息。

    `weights` 之和可以小于 1（差额是现金），所以纵轴到 100% 会留下一段空白，
    那段空白就是现金——这比把它填满更容易读懂。
    """
    _ensure_style()
    fig, ax = _empty(figsize=(9, 3.0))

    weights = result.weights
    if weights.empty:
        ax.set_ylabel("权重")
        ax.set_ylim(0, 1)
        _style_axis(ax)
        return fig

    frame = _top_n(weights, MAX_WEIGHT_SERIES)
    ax.stackplot(frame.index, *[frame[c].to_numpy() for c in frame.columns],
                 labels=[str(c) for c in frame.columns], alpha=0.85)

    ax.set_ylim(0, 1)
    ax.set_ylabel("权重")
    ax.yaxis.set_major_formatter(lambda v, _pos: f"{v:.0%}")
    ax.legend(loc="upper left", fontsize=8, ncols=min(4, len(frame.columns)))
    _style_axis(ax)
    return fig


def _top_n(weights, n: int):
    """按期间平均权重取前 n-1 列，其余并入"其他"。列数不超过 n 时原样返回。"""
    if weights.shape[1] <= n:
        return weights
    order = weights.mean().sort_values(ascending=False)
    keep = list(order.index[: n - 1])
    frame = weights[keep].copy()
    frame["其他"] = weights.drop(columns=keep).sum(axis=1)
    return frame


# ---------------------------------------------------------------------- K 线

#: 蜡烛配色。**红涨绿跌**（A 股惯例）——用西方惯例会主动误导一半的读者。
#:
#: ★ 公开（不带下划线）是有意的：行情页那张 K 线是 plotly 画的（静态 PNG
#:   缩放不了，那一页要的是可缩放、可拖动），**配色必须和这张一致**——
#:   同一个涨，两张图一个深红一个浅红，用户来回看会以为有一张画错了。
UP_COLOR = "#c0504d"          # 沿用净值图里基准的那支红
#: ★ 跌色 **2026-09-17 换过一代**：`#2e8b57`（海绿）→ `#0d8a80`（青绿）。
#:   色相取自东方财富 App 的 K 线页——用户拿那张截图当参照，实测它的跌色是
#:   青绿家族的 `#58e0d8`（从实心色块采样，14400 个像素、两个区域一致）。
#:   **但那个色号不能直接用**：它在**白底**上的对比度只有 **1.61**，几乎是看不见的
#:   ——东财那一页是**深色底**（实测 `#080808`），亮青绿是为黑底调的。
#:   quant 的底是白的，而且必须是白的（`report/` 画的 matplotlib 图是白底，
#:   深色页面上会变成一块块亮斑）。所以做法是**保色相、压暗到原来的对比度**：
#:   色相 176.5° → 175.3°（基本没动），对比度 4.25 → **4.23**。
#:   `tests/test_report_figures.py` 有一条对白底对比度 ≥ 4.0 的下限钉着，
#:   防止以后有人把东财那个亮青绿直接搬过来。
DOWN_COLOR = "#0d8a80"
#: 均线配色。窗口不在表里时退到灰。
#:
#: ★ 公开（不带下划线）是有意的，理由和 `UP_COLOR` 一样：行情页那张 K 线是
#:   plotly 画的，两根 MA5 得是**同一个蓝**——浏览页一个蓝、行情页一个绿，
#:   用户来回看会以为有一张画错了。行情页直接下标这张表（不 `.get(w, 灰)`），
#:   所以**加窗口时这里必须有对应的颜色**，否则那一页会当场报 `KeyError`。
#:
#: ★ **2026-09-18 从三条加到五条**（5/10/20 → 5/10/20/30/60）。用户第二轮
#:   又拿东方财富 App 的 K 线页当参照，那一页的均线行就是这五条
#:   （`MA5 / 10 / 20 / 30 / 60`，也是 A 股的主流约定）。窗口表跟着一起加，
#:   见 `ui/browse.py` 的 `MA_WINDOWS`。
#:   ★ 东财那五条**一个都不能直接搬**——那一页是深色底（实测 `#080808`），
#:   它的 MA5 / MA60 是**纯白**（白底对比度 **1.00**，等于没画）、MA10 是
#:   亮黄 `#ffd700`（**1.40**）、MA20 是洋红 `#ff00ff`（3.14）、MA30 是
#:   亮绿 `#00c000`（2.46）。做法和跌色那一次**同一条**：**保色相、压到白底
#:   看得见**。新加的两条就是照这条定的——MA30 取东财那个绿（色相 122°）、
#:   MA60 取它那条无彩色的（深青灰），对比度 5.13 / 7.24。
#:   ★ 顺手查出来一个**已经存在的毛病**：MA10 那支橙 `#e08214` 在白底上只有
#:   **2.85**，连 WCAG 对"图形"的下限 3.0 都够不着——它一直在图上，只是一条
#:   细线糊在白色里，看着"就是有点淡"，不报错。压暗到 `#b86808`（色相
#:   32.4° → 32.7°，几乎没动；对比度 **4.18**）。
#:   `tests/test_report_figures.py` 现在对这五条**一起**钉了 ≥ 4.0 的下限。
MA_COLORS = {5: "#1f6fb4", 10: "#b86808", 20: "#6a3d9a",
             30: "#2e7d32", 60: "#455a64"}

#: 布林线三条轨的配色。键和 `ui.market.bollinger_bands` 的键**是同一组**。
#:
#: ★ **上轨和下轨同一个颜色**，是有意的：两条轨加中间那条带子是一个东西
#:   （布林"带"），给它俩各配一支色，图上没有多出任何信息——哪条在上哪条在下
#:   是**位置**说的。★ 于是这张表其实只有**两支**颜色，也就少了一个要挑的色。
#:
#: ★ 中轨**故意** = `MA_COLORS[20]`：它就是 MA20（同一句 `rolling(20).mean()`），
#:   同一个东西在同一个页面上应该是同一个颜色——两套是二选一的，不会同时出现，
#:   换套之后"中间那条线"的颜色不变。★ 这条等式有测试钉着
#:   （`tests/test_ui_market.py`）：把 20 从 `MA_COLORS` 里换掉忘了这里，
#:   症状只是"布林线的中轨换了个颜色"，不报错。
#:
#: ★ 那支靛蓝 `#283593` 是**自己定的**，不是从东财抄的：本机拿不到东财那一页
#:   布林线的截图（`1.jpg` 那张是均线页），而它的 K 线页是深色底（实测
#:   `#080808`），深色底上的色号搬过来就是看不清（跌色那次踩过）。
#:   ★ 挑它只有一条硬约束：**别和蜡烛的红 / 青撞**——图例删了之后，看图上
#:   只剩"红涨青跌的蜡烛 + 这三条线"，而上下轨是要紧贴着蜡烛跑的。
#:   白底对比度 **10.39**，离下限 4.0 很远，`tests/test_report_figures.py`
#:   对这张表和 `MA_COLORS` 一起钉着。
BOLL_COLORS: dict[str, str] = {"upper": "#283593", "mid": MA_COLORS[20],
                               "lower": "#283593"}

#: 涨跌停类标记一律用近黑，靠**记号形状**互相区分，不跟红绿蜡烛抢颜色语义。
_MARK_DARK = "#111111"
_MARK_MUTED = "#8a8a8a"

#: 0 根 bar 时画在图中央的那句话。
KLINE_EMPTY_NOTE = "这个区间内没有任何行情（整段停牌，或标的尚未上市）。"


@dataclass(frozen=True)
class MarkStyle:
    """一类标记的画法。

    ★ `key` 必须与 `quant.ui.browse.BrowseData.marks_for_chart()` 的键
    **逐字相同**（`tests/test_report_figures.py` 有一条跨模块的键对齐测试）。
    拼错一个字母的后果是那类标记**静默消失**：画布外、图例里都没有，而两边
    都不报错——正是本页最该防的那种失败。

    `lane` 是**轴分数**，配 `get_xaxis_transform()` 用（x 走数据坐标、y 走
    轴分数）。这样价格量纲怎么变都不会把标记挤出画布，而且五类标记各占一条
    横泳道——同一天既是一字板又是零成交时，两个标记不会互相盖住。
    """

    key: str
    label: str
    panel: str                 # "price" | "volume"
    lane: float
    marker: str
    filled: bool
    size: float
    color: str


#: 顺序 = 图例顺序。价格面板的四条泳道都在**底部**（蜡烛下方），互不遮挡。
MARK_STYLES: tuple[MarkStyle, ...] = (
    MarkStyle("suspended", "停牌", "price", 0.020, "|", True, 9.0, _MARK_MUTED),
    MarkStyle("at_limit", "开盘贴板", "price", 0.070, "o", False, 4.5, _MARK_DARK),
    MarkStyle("one_word_locked", "一字板·拒单", "price", 0.115, "v", True, 5.5, _MARK_DARK),
    MarkStyle("one_word_open", "一字板·可成交", "price", 0.160, "v", False, 5.5, _MARK_DARK),
    MarkStyle("zero_volume", "零成交", "volume", 0.600, "x", True, 4.5, _MARK_MUTED),
)

_MARK_BY_KEY: dict[str, MarkStyle] = {style.key: style for style in MARK_STYLES}

#: 价格面板底部留给标记泳道的高度（占价格区间的比例）。
#: 不给足的话蜡烛会压到泳道上——而"标记和蜡烛叠在一起"正是让标记变成噪声的
#: 那种小事。0.30 是实测值：最低的一根蜡烛离最上面那条泳道还有 7% 的区间距离。
_MARK_BAND = 0.30


def kline_figure(
    *,
    dates: Sequence,
    x: Sequence[int],
    opens: Sequence[float],
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    volumes: Sequence[float],
    ma: Mapping[int, Sequence[float]] = {},
    marks: Mapping[str, Sequence[int]] = {},
    mark_labels: Mapping[str, str] = {},
    title: str | None = None,
    empty_note: str | None = None,
) -> Figure:
    """K 线 + 成交量副图 + 均线 + 标记。**x 轴是交易日的位置轴。**

    ## 为什么是位置轴，不是日期轴

    日期轴上每个周末与节假日都留一段空白，于是**停牌和周末长得一模一样**，
    标记立刻退化成噪声。位置轴上格子 = 交易日，周末根本不占位置，停牌留下的
    空档是一眼可见的空白。所以 `dates` 是**每个格子的日期**（长度 = 格子数），
    而 `x` 是"这根 bar 落在第几个格子上"。

    ## 参数

    * `dates` —— `datetime64` 数组，每个格子一个，**必须严格递增**。
    * `x` / `opens` / `highs` / `lows` / `closes` / `volumes` —— 等长；停牌日
      **根本没有元素**（不是 NaN 行）。
    * `ma` —— 窗口 → 与 `x` 等长的数组。NaN 处线**自然断开**（matplotlib 的
      默认行为，这里不额外处理）。注意数据浏览页的均线**不会**在停牌处断开
      ——它是按有行情的 bar 算的，跨缺口直接连过去（见 `BrowseData.ma`）。
    * `marks` —— 类别 → **格子下标**。键必须是 `MARK_STYLES` 里的 `key`；
      未知的键和越界的下标都**直接抛**，因为它们唯一的下场是"静默不画"。
    * `mark_labels` —— 类别 → **图例上换一个说法**。只改文字，不改画法。
      `MARK_STYLES` 的 `label` 是**合成数据**的口径（「停牌」是"日历减
      frame"推出来的）；真实行情里同一类缺口未必是停牌，把图例说死就是
      在替数据下结论。数据源比这里更清楚该怎么说，所以由调用方传。

    ★ **不画涨跌停价位线。** 那需要前收盘价，而前收盘是分析的输入、不是画图的
    输入；把它塞进来等于在这里重算一遍判定。涨跌停的事实由标记表达。

    ★ 空数据（0 根 bar）**不崩**：不调 `set_xlim` / `set_ylim`
    （`set_xlim(-0.5, -0.5)` 会 `UserWarning: identical low and high xlims`，
    而 `set_ylim(nan, nan)` 直接 `ValueError: Axis limits cannot be NaN or
    Inf`），改在图中央写一句 `empty_note`。
    """
    _ensure_style()

    slots = np.asarray(dates)
    bar_x = np.asarray(x, dtype=float)
    o = np.asarray(opens, dtype=float)
    h = np.asarray(highs, dtype=float)
    low = np.asarray(lows, dtype=float)
    c = np.asarray(closes, dtype=float)
    v = np.asarray(volumes, dtype=float)
    n_bars = len(bar_x)

    _check_lengths(bar_x, {"opens": o, "highs": h, "lows": low,
                           "closes": c, "volumes": v})
    _check_positions("bar", bar_x, len(slots))
    for window, values in ma.items():
        _check_lengths(bar_x, {f"ma[{window}]": np.asarray(values)})

    fig = Figure(figsize=(9, 5.4), dpi=110)
    # ★ 用 `fig.subplots(2, 1, sharex=True, height_ratios=...)`，**不要**用
    #   `add_subplot(211)` + `add_subplot(212, sharex=...)` 拼：本机实测前者
    #   给上面那根轴的刻度标签列表是**空的**（`ax.get_xticklabels() == []`，
    #   与是否 draw 无关），后者两根轴**都印日期**（`[True]*10`）。
    #   所以也不需要 `ax.tick_params(labelbottom=False)`——上面那根压根没有
    #   标签艺术家，加了只是一行看着像有用的死代码。
    ax, axv = fig.subplots(2, 1, sharex=True, height_ratios=(3, 1))

    ax.set_ylabel("价格")
    axv.set_ylabel("成交量")
    _month_ticks(axv, slots)

    # ★ 位置轴的范围必须写死成"格子 0 ~ 格子 n-1"，**不能留给自动缩放**：
    #   自动缩放会带上默认边距，实测 260 个格子得到 `(-13.3, 272.3)`——最左
    #   最右两根蜡烛凭空缩进画布内侧，而"缩进"看着就像数据在两端缺失。
    #   `n_slots == 0` 时**不设**：`set_xlim(-0.5, -0.5)` 会
    #   `UserWarning: identical low and high xlims ... singular`（实测）。
    #   设完之后再画东西也不会被改回去（`set_xlim` 关掉了 x 的自动缩放）。
    if len(slots):
        ax.set_xlim(-0.5, len(slots) - 0.5)

    if n_bars:
        _draw_candles(ax, bar_x, o, h, low, c)
        _draw_volume(axv, bar_x, v, up=c >= o)
        _draw_ma(ax, bar_x, ma)
        _draw_marks(ax, axv, marks, len(slots), mark_labels)
        _fit_price_lim(ax, h, low)
        volume_bounds = _span(v)
        axv.set_ylim(0.0, volume_bounds[1] * 1.1 if volume_bounds and volume_bounds[1] > 0 else 1.0)
    else:
        ax.text(0.5, 0.5, empty_note or KLINE_EMPTY_NOTE,
                transform=ax.transAxes, ha="center", va="center",
                fontsize=10, color="#666666")
        axv.set_ylim(0.0, 1.0)

    _legend(ax, axv)
    ax.set_title(title or "行情", fontsize=11)
    return fig


def _check_lengths(bar_x: np.ndarray, series: Mapping[str, np.ndarray]) -> None:
    """所有序列必须与 `x` 等长——不等长的话 `bar()` 会自己广播或报一句
    看不出根因的话。"""
    for name, values in series.items():
        if len(values) != len(bar_x):
            raise ValueError(f"{name} 有 {len(values)} 个值，x 有 {len(bar_x)} 个")


def _check_positions(what: str, positions: np.ndarray, n_slots: int) -> None:
    """位置必须落在格子里。越界唯一的下场是**画出画布外、静默不可见**。"""
    if not len(positions):
        return
    low, high = float(np.min(positions)), float(np.max(positions))
    if low < 0 or high > n_slots - 1:
        raise ValueError(
            f"{what} 的位置落在格子之外（{low}~{high}，格子是 0~{n_slots - 1}）"
        )


def _span(values: np.ndarray) -> tuple[float, float] | None:
    """有限值的 `(min, max)`；一个都没有时返回 None。

    ★ 不用 `np.nanmin` / `np.nanmax`：全 NaN 输入会让它们抛
    `ValueError: zero-size array to reduction operation`，而空列表更早一步
    就崩。停牌一整段的窗口会**真的**走到这里。
    """
    finite = np.asarray(values, dtype=float).ravel()
    finite = finite[np.isfinite(finite)]
    if not finite.size:
        return None
    return float(finite.min()), float(finite.max())


def _month_ticks(axv, slots: np.ndarray) -> None:
    """给下面那根轴配月份刻度。

    ★ 配置写在 `axv` 上、不写在 `ax` 上：`sharex` 之下两根轴共享 locator，
    但标签**只落在下面那根**（实测上面那根的标签列表是空的）。在 `ax` 上配
    日期标签会"看不见标签"而两边都不报错。
    """
    n_slots = len(slots)
    if n_slots == 0:
        return
    # 用相邻比较，**不要**写 `np.diff(slots) > np.timedelta64(0)`：后者在
    # NumPy 2 上是 `DeprecationWarning: The 'generic' unit for NumPy timedelta
    # is deprecated`（裸整数的 `timedelta64` 没有具体单位），实测会响。
    if n_slots > 1 and not bool((slots[1:] > slots[:-1]).all()):
        raise ValueError("dates 必须严格递增，否则月份刻度会错位")
    count = min(10, n_slots)
    positions = np.unique(np.linspace(0, n_slots - 1, count).round().astype(int))
    axv.set_xticks(
        positions,
        labels=[np.datetime_as_string(slots[p], unit="M") for p in positions],
    )


def _draw_candles(ax, bar_x, o, h, low, c) -> None:
    """蜡烛 = 实体（`bar`）+ 影线（`vlines`），按涨跌分两组上色。

    ★ **不做** `open == close` 的特殊分支：高度 0 的矩形配上 `linewidth=0.6`
    的边就是一条横线（实测无告警），正好是十字星该有的样子。一字板更极端
    （四价相同），影线长度 0 自然看不见，只剩那条横线。
    """
    up = c >= o
    for mask, color in ((up, UP_COLOR), (~up, DOWN_COLOR)):
        if not mask.any():
            continue
        ax.bar(bar_x[mask], np.abs(c[mask] - o[mask]),
               bottom=np.minimum(o[mask], c[mask]),
               width=0.7, color=color, edgecolor=color, linewidth=0.6, zorder=3)
    ax.vlines(bar_x, low, h, linewidth=0.8,
              colors=np.where(up, UP_COLOR, DOWN_COLOR), zorder=3)


def _draw_volume(axv, bar_x, v, *, up: np.ndarray) -> None:
    for mask, color in ((up, UP_COLOR), (~up, DOWN_COLOR)):
        if not mask.any():
            continue
        axv.bar(bar_x[mask], v[mask], width=0.7, color=color,
                alpha=0.55, zorder=3)


def _draw_ma(ax, bar_x, ma: Mapping[int, Sequence[float]]) -> None:
    """均线。NaN 处的线**自然断开**——"这段没有数据"因此同时体现在蜡烛和均线上。"""
    for window in sorted(ma):
        ax.plot(bar_x, np.asarray(ma[window], dtype=float), lw=1.0,
                color=MA_COLORS.get(int(window), _MUTED),
                label=f"MA{window}", zorder=4)


def _draw_marks(
    ax, axv,
    marks: Mapping[str, Sequence[int]],
    n_slots: int,
    labels: Mapping[str, str] = {},
) -> None:
    unknown = sorted(set(marks) - set(_MARK_BY_KEY))
    if unknown:
        raise ValueError(
            f"未知的标记类别 {unknown}，可选：{sorted(_MARK_BY_KEY)}"
        )
    # ★ 图例文字按 `labels` 覆盖，但**类别键本身**不跟着改：`marks` 的键是
    #   `MARK_STYLES` 的定义，改它等于让同一天的标记有两种叫法。
    unknown_labels = sorted(set(labels) - set(_MARK_BY_KEY))
    if unknown_labels:
        raise ValueError(
            f"未知的标记类别 {unknown_labels}，可选：{sorted(_MARK_BY_KEY)}"
        )

    for style in MARK_STYLES:
        positions = np.asarray(marks.get(style.key, ()), dtype=float)
        if not positions.size:
            continue
        _check_positions(f"标记 {style.key!r}", positions, n_slots)
        target = ax if style.panel == "price" else axv
        target.plot(
            positions, np.full(positions.shape, style.lane),
            # x 用数据坐标、y 用轴分数：价格量纲怎么变都挤不掉标记。
            transform=target.get_xaxis_transform(),
            marker=style.marker, ls="none", ms=style.size,
            mfc=style.color if style.filled else "none",
            mec=style.color, label=labels.get(style.key, style.label), zorder=6,
        )


def _fit_price_lim(ax, h, low) -> None:
    """纵轴留出底部泳道的位置。

    高 == 低时**不设**——那会把上下界设成同一个数，matplotlib 自己会拒绝
    （`Axis limits cannot be NaN or Inf` 的近亲），而自动缩放本来就够用。
    """
    bounds = _span(np.concatenate([h, low]))
    if bounds is None or bounds[1] <= bounds[0]:
        return
    bottom, top = bounds
    span = top - bottom
    ax.set_ylim(bottom - _MARK_BAND * span, top + 0.04 * span)


def _legend(ax, axv) -> None:
    """一张合并图例。

    成交量面板上那条"零成交"的线也要进图例——只给它自己画一个小图例的话，
    同一个页面会出现两个图例，读者得先判断哪个管哪块。
    """
    lines = [line for target in (ax, axv) for line in target.get_lines()
             if not line.get_label().startswith("_")]
    if not lines:
        return
    ax.legend(handles=lines, labels=[line.get_label() for line in lines],
              loc="upper left", fontsize=7.5, ncols=3, framealpha=0.92)


# ------------------------------------------------------------------ 参数扫描

#: 格子里写数字的格数上限。再多就糊成一团，反而看不出形状——而热力图的价值
#: 就在形状。**这个阈值由测试钉住**（`test_report_figures.py`）。
MAX_ANNOTATED_CELLS = 36

#: 算不出来的格子（失败/缺指标）的颜色。
#:
#: ★ 用**灰色 + 斜线底纹**而不是"填 0"或"留白"：留白和背景分不开，填 0 会让
#: 它在「最大回撤」这种指标上看起来是最好的一格。"算不出来"和"很差"是两件
#: 完全不同的事，图上必须先分开。
_BAD_COLOR = "#d9d9d9"


def heatmap_figure(
    grid: np.ndarray,
    *,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    metric_label: str,
    kind: str = "num",
    higher_is_better: bool = True,
    row_axis_label: str = "",
    col_axis_label: str = "",
    best: tuple[int, int] | None = None,
    title: str | None = None,
) -> Figure:
    """参数网格的指标热力图。

    ## 为什么收的是裸数组，不是 `SweepResult`

    `SweepResult` 住在 `quant.ui.sweep`，而 `quant.ui` 是**上层**（`views.py`
    本来就 import 本模块）。在这里 import 它是分层倒置——正是当初不建
    `quant/optimizer/` 的同一个理由。所以这个函数只认"一个二维数组 + 两排
    刻度标签"，`SweepResult → 这些参数`的适配留在 `views.py`。

    附带的好处：它可以用纯 numpy 测，不用造一整个扫描结果。

    ## 参数

    * `grid` —— 形状 `(行, 列)`，**算不出来的位置必须是 `NaN`**（不是 0）。
    * `kind` —— `tables.format_value` 的格式种类，格内数字与 colorbar 共用。
    * `higher_is_better` —— 决定**颜色方向**。反过来时不改数据、只反色图，
      并在 colorbar 标签上写明方向，免得读者按默认方向误读。

    ## 不做什么

    * **不按指标排序**，行列顺序就是调用方给的顺序。
    * 不给最佳格写"最优参数"这类措辞——只画一个方框。
    """
    _ensure_style()
    fig, ax = _empty(figsize=(6.5, 4.6))

    rows, cols = grid.shape
    if grid.size == 0:
        ax.set_axis_off()
        ax.set_title(title or metric_label, fontsize=11)
        return fig

    finite = grid[np.isfinite(grid)]
    # 一张全是 NaN 的图（比如所有格子都挂了）会让 `imshow` 自己定不出色阶，
    # 顺手把 vmin/vmax 写死成对称区间，图还是画得出来。图下面会有一行说明。
    vmin = float(finite.min()) if finite.size else -1.0
    vmax = float(finite.max()) if finite.size else 1.0
    if vmin == vmax:                       # 所有格子数值相同 —— imshow 会挤成一点
        vmin, vmax = vmin - 1.0, vmax + 1.0

    # ★ `reversed()` 在前、`with_extremes()` 在后，而且两者都返回**新**对象。
    # 直接在 `colormaps.get_cmap(...)` 上 `set_bad` 会改到**全局**色图——
    # 这次画完，同一个进程里后面所有用 viridis 的图都跟着变。
    cmap = colormaps.get_cmap("viridis")
    if not higher_is_better:
        cmap = cmap.reversed()
    cmap = cmap.with_extremes(bad=_BAD_COLOR)

    image = ax.imshow(grid, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax,
                      interpolation="nearest")

    # ★ 合并形式：`set_xticks(位置, labels=...)`。拆开的两种坏法见模块文档
    # （数量不等 = 直接 ValueError；没先 set_ticks = 静默错标）。
    ax.set_xticks(range(cols), labels=[str(label) for label in col_labels])
    ax.set_yticks(range(rows), labels=[str(label) for label in row_labels])

    # 时间轴的 `_style_axis` 在这里**不能**用：它配的是 `AutoDateLocator`，
    # 会把上面这两排分类刻度覆盖掉。
    if col_axis_label:
        ax.set_xlabel(col_axis_label)
    if row_axis_label:
        ax.set_ylabel(row_axis_label)

    if rows * cols <= MAX_ANNOTATED_CELLS:
        _annotate_cells(ax, grid, cmap=cmap, vmin=vmin, vmax=vmax, kind=kind)

    if best is not None:
        row, col = best
        if 0 <= row < rows and 0 <= col < cols:
            _mark_cell(ax, row, col)

    direction = "越大越好" if higher_is_better else "越小越好"
    bar = fig.colorbar(image, ax=ax)
    bar.set_label(f"{metric_label}（{direction}）", fontsize=9)
    bar.ax.tick_params(labelsize=8)

    ax.set_title(title or metric_label, fontsize=11)
    fig.tight_layout()
    return fig


def _annotate_cells(ax, grid: np.ndarray, *, cmap, vmin: float, vmax: float,
                    kind: str) -> None:
    """在每个格子里写上数值。

    文字颜色按格子**显示出来的**亮度选黑或白（不是按数值大小）——反色后的
    色图会让"数值大 = 颜色深"这个直觉反过来，按数值挑颜色会出现深底黑字。
    """
    span = vmax - vmin
    for row in range(grid.shape[0]):
        for col in range(grid.shape[1]):
            value = grid[row, col]
            if not np.isfinite(value):
                continue
            red, green, blue, _alpha = cmap((float(value) - vmin) / span)
            luminance = 0.299 * red + 0.587 * green + 0.114 * blue
            ax.text(
                col, row, format_value(float(value), kind),
                ha="center", va="center", fontsize=8,
                color="#111111" if luminance > 0.5 else "#ffffff",
            )


def _mark_cell(ax, row: int, col: int) -> None:
    """给一格画个方框。

    画两层：外圈深色、内圈浅色。单画一层的话，深色格上的深色框、浅色格上的
    浅色框都会看不见——而"框不见了"和"没有最佳格"在界面上长得一样。
    """
    for linewidth, color in ((3.4, "#111111"), (1.4, "#ffffff")):
        ax.add_patch(Rectangle(
            (col - 0.5, row - 0.5), 1, 1,
            fill=False, edgecolor=color, linewidth=linewidth, zorder=5,
        ))
