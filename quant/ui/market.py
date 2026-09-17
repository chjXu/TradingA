"""行情页：四个区域，每个区域一只标的的 K 线。

**不 import streamlit**——和 `browse.py` / `runner.py` 同一条铁律，所以这里
能被单测：谁负责取数、取多长的区间、取不到时说什么，都在这个文件里，
`app._market_page()` 只负责摆位置。

## 这一页和「数据浏览」不是一回事

数据浏览（`browse.py`）问的是"**这份行情本身有没有毛病**"：缺口、涨跌停一字板、
零成交，都要标在图上。行情页问的是"**它长什么样**"——四张干净的 K 线并排看。
所以这里**一个标记都不画**，也不给 `kline_figure` 传 `marks`。

两者都用同一条取数路径（`runner.real_cache()` → 落盘缓存 → 腾讯/新浪回退），
口径也一致：`presets.MARKET_FQT`（0，不复权）。

★ **均线也是从浏览页挪过来的**：窗口用 `browse.MA_WINDOWS`（同一张表），算法
是同一个 `close.rolling(w).mean()`，配色用 `report.figures.MA_COLORS`（同一张
表）。不另立一份的理由和红涨绿跌那两个色号一样——同一根 MA5 在两个页面得是
同一个颜色、同一条线，不然用户来回看会以为有一张画错了。
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ..data.base import DataSource
from ..exceptions import QuantError
from .browse import MA_WINDOWS
from .presets import MARKET_FQT, MarketPanel

__all__ = [
    "DEFAULT_LOOKBACK_YEARS",
    "DEFAULT_VIEW_MONTHS",
    "MA_WINDOWS",
    "PanelView",
    "build",
    "moving_averages",
    "short_note",
    "view_window",
    "window",
]

#: 默认往回取多少**年**（页面上那个「取数区间」下拉的默认档）。
#:
#: ★ 这是**取多少**，不是**先看多少**——后者是 `DEFAULT_VIEW_MONTHS`。
#:   两个值分工不同，别合并：只取三个月的话，图上"缩小"就没有东西可缩。
#:
#: ★ 以前这里是写死的 365 **天**，页面的 docstring 里写着"要调再把它提出来"
#:   ——现在提出来了（`presets.MARKET_RANGES` + `keys.MARKET_RANGE`），单位也
#:   跟着从"天"变成"年"，理由见 `window`。
DEFAULT_LOOKBACK_YEARS = 1

#: 每个区域**打开时先显示**多久（月）。图上可以缩放 / 拖动，这一段只是初始视野。
DEFAULT_VIEW_MONTHS = 3


def window(as_of, years: int = DEFAULT_LOOKBACK_YEARS) -> tuple[pd.Timestamp, pd.Timestamp]:
    """`as_of` → `(起始, 结束)`，两个都是归一化到零点的 `Timestamp`。

    ★ 按**自然日**往回推，不按"250 个交易日"：后者要一份交易日历，而日历
    得先知道区间才能算休市——这一页只是看形状，多推的那几天由通道自己裁掉
    （`_clamp_range`）。反过来，少给了才是问题：少一段就是图上少一截，
    而且不会报错。

    ★ 用 `DateOffset(years=n)` 而不是 `n * 365` 天：页面上写着「3 年」，而 3 年
    不是一个固定天数（闰年多一天），写成 1095 天就是一句和事实对不上、而且
    **偏少**的话——和 `view_window` 那条（三个月不写成 90 天）同一个理由。
    实测差别：`window("2024-03-01")` 是 2023-03-01（DateOffset）不是
    2023-03-02（往回 365 天）——**多给一天**，方向是安全的。

    ★ `years` 由调用方给（页面上那个下拉），`end` 也由调用方给
    （`data.calendar.latest_closed_session()`），不在这里取"今天"：那样这个
    函数就没法测了——它会随运行日期变。
    """
    end = pd.Timestamp(as_of).normalize()
    return end - pd.DateOffset(years=years), end


def view_window(frame) -> tuple[pd.Timestamp, pd.Timestamp]:
    """一帧 K 线 → 图上**打开时**显示的那一段 `(起始, 结束)`。

    ★ 用 `DateOffset(months=...)` 而不是"90 天"：页面上写着"最近 3 个月"，
      而三个月不是一个固定天数（7 月 31 天、2 月 28 天），写成 90 天就是一句
      和事实对不上的话——这种偏差没人会去核，但它是错的。

    ★ 起点**夹在数据自己的第一根上**：刚上市的标的只有几周行情，不夹的话
      图左边会空出一大块，看着像"这段时间没行情"（`build` 专门为空 frame
      写了一句，为的就是不让"没有"和"没取到"长得一样）。

    ★ 空 frame **抛**：这里没有"默认区间"可言。调用方（`views._market_chart`）
      只在 `view.ok` 时才进来，所以这条只在有人接线接错时响——那正该响。
    """
    if frame is None or len(frame) == 0:
        raise ValueError("空 frame 没有默认区间——调用方只该在 ok 时才画图")

    first = pd.Timestamp(frame.index[0]).normalize()
    last = pd.Timestamp(frame.index[-1]).normalize()
    return max(last - pd.DateOffset(months=DEFAULT_VIEW_MONTHS), first), last


def moving_averages(frame, windows: tuple[int, ...] = MA_WINDOWS) -> dict[int, pd.Series]:
    """收盘价的 N 根均线：`窗口 → 与 frame 等长的 Series`。

    ★ 窗口表是 `browse.MA_WINDOWS`（**同一张**），算法也是同一句
      `close.rolling(w).mean()`——两张 K 线上同一个窗口必须是同一条线。

    ★ **在取回的那一整帧上算，不是在图上显示的那一段上算。** 这是"预热"在这条
      路上的做法：浏览页是显式接一段前缀再切回来（`browse.py` 那段注释），这里
      因为"取一年、只看三个月"，前缀天然就在 frame 里——所以视野第一根上的
      MA20 是有值的。反过来，在 `view_window` 切出来的那一段上算，视野开头
      会有 `w-1` 个空点，图上表现为"均线从中间才开始"——**不报错**，看着还像
      是那只标的的均线本来就该从那儿开始。

    ★ 数的是**有行情的 bar 数**（`rolling` 跳不过缺口，因为缺口不在 frame 里），
      与浏览页和策略同一个口径；停牌处均线**直接连过去**不断开，所以"那段没有
      行情"只能由蜡烛的缺失来表达，别指望均线断开来提示（`browse.BrowseData.ma`
      那条注释里有实测）。
    """
    close = frame["close"]
    return {window: close.rolling(window).mean() for window in windows}


#: 第一根比区间起点晚多少**自然日**以上才值得说一句。
#:
#: ★ 15 天是给**长假**留的余量：起点落在周六 / 春节 / 国庆时，第一根晚几天
#:   是正常的，那不是"少了一截"。实测最长的长假（春节连休）也在 10 天以内。
_FIRST_BAR_GRACE = 15


def short_note(frame, start) -> str | None:
    """图**左边少的那一截**：第一根比区间起点晚得离谱时，用一句话说明白。

    ★ 为什么必须有这条：区间成了控件之后，"选 3 年"对**美股指数**那一格是
      够不着的——`usfqkline/get` 只认根数、上限 640 根 ≈ 2.5 年（`web_source.py`
      顶部那张表）。通道给的比要的短时**不抛异常**，于是图上会静静地短一截，
      而"少一段不报错"正是这一页最不能接受的那种失败。

    ★ 措辞**不说成因**。判据只有"frame 的第一根比要我取的第一天晚"，而成因
      至少三种：通道只能给这么久 / 这只标的上市晚 / 那一段真的没有行情。
      从 frame 上分不出来——和浏览页那条「数据缺口（成因未知）」同一个道理，
      不许把猜测写成事实。

    ★ 也不说成"通道截断了"：那是我知道得比我说的多。`HttpQuoteSource` 自己
      会写一句更准确的（"…通道只能取到 X 及之后"），但那条 note 只在**真的
      联网那次**才有，落盘缓存命中时读到的会是上一格留下的旧话——写错格子
      比不写更糟，所以这里只用**取回来的 frame** 做判据。
    """
    if frame is None or len(frame) == 0:
        return None
    first = pd.Timestamp(frame.index[0]).normalize()
    first_start = pd.Timestamp(start).normalize()
    late = (first - first_start).days
    if late <= _FIRST_BAR_GRACE:
        return None
    return (f"图上的第一根是 {first:%Y-%m-%d}，比这段区间的起点"
            f"（{first_start:%Y-%m-%d}）晚了 {late} 天——前面那一段是空的。")


@dataclass(frozen=True)
class PanelView:
    """一个区域要画的东西——或者画不出来的原因。**两者必有其一。**"""

    panel: MarketPanel
    code: str
    name: str
    #: 取到的 K 线。失败时是 `None`。
    frame: pd.DataFrame | None
    #: 一句话说明为什么没画出来。成功时是 `None`。
    error: str | None
    #: **这一次取数**要补的一句话，比如"图上第一根比区间起点晚了两百天"
    #: （`short_note`）。成功、且没什么要说的时是 `None`。
    #:
    #: ★ 和 `MarketPanel.note` 不是一回事，别合并：那个是**这个区域固有的**
    #:   说明（"日韩那一格画的是代理基金"，换成别的标的也照样成立），这个是
    #:   **这一只、这一段**的结果——标的一换就该消失。
    note: str | None = None

    @property
    def ok(self) -> bool:
        return self.frame is not None


def build(source: DataSource, panel: MarketPanel, code: str, start, end) -> PanelView:
    """取一个区域的那只标的。

    ★ **不抛异常**：四个区域是并排画的，其中一个取不到不该把另外三个也带走。
    这一点和 `browse.build_browse`（抛出去、由调用方接住）**故意不一样**——
    区别在后果：浏览页只画一只，取不到就没有第二件事可做，异常往上走反而
    简单；这里还有三张图要画。

    接住的**只有 `QuantError` / `ValueError`**（通道不可用、复权口径取不到、
    区间不合法……），和 `app._browse_page` 那张名单一致。其余异常**照旧往外
    抛**——那是框架 bug，需要完整调用栈。宽 catch 在这里的代价是：`get_bars`
    里真出了 bug，屏幕上会写"取不到"，而那句是把**代码错误**说成了**数据
    问题**（`docs/semantics.md` 那条"不许把猜测写成事实"）。
    """
    name = dict(panel.choices).get(code, code)
    try:
        frame = source.get_bars(code, start, end, fqt=MARKET_FQT)
    except (QuantError, ValueError) as exc:
        return PanelView(panel, code, name, None, _say(exc, code, start, end))

    if frame is None or len(frame) == 0:
        # 通道没抛但给了空表：**不能说成"取到了"**——那样图上是一片空白，
        # 而空白和"这只标的歇了半年"在屏幕上是同一个样子。
        return PanelView(panel, code, name, None,
                         f"{code} 在 {start:%Y-%m-%d}~{end:%Y-%m-%d} 一根 K 线都没有。")

    return PanelView(panel, code, name, frame, None, short_note(frame, start))


def _say(exc: Exception, code: str, start, end) -> str:
    """异常 → 页面上那一句话。

    ★ 通道的措辞**原样透传**：它已经分清了"没数据"和"有行情但没有复权序列"
    （见 `web_source._empty`），在这里重写一遍就是把那个区分又抹平。
    只有异常**自己一个字都没说**时才补一句——那种情况下不给一句话，屏幕上
    就是一个空框。
    """
    text = str(exc).strip()
    if text:
        return text
    return f"{code} 在 {start:%Y-%m-%d}~{end:%Y-%m-%d} 取不到（{type(exc).__name__}）。"
