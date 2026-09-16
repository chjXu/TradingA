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
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ..data.base import DataSource
from ..exceptions import QuantError
from .presets import MARKET_FQT, MarketPanel

__all__ = [
    "DEFAULT_VIEW_MONTHS",
    "LOOKBACK_DAYS",
    "PanelView",
    "build",
    "view_window",
    "window",
]

#: 每个区域往回看多久（自然日）。
#:
#: ★ **刻意没做成控件**：这一页第一版只回答"长什么样"，而"区间"一旦成了
#:   控件就要处理"上次选的区间"这种状态、要跟四个区域各自的下拉分别配对，
#:   还得决定改区间要不要重取（要）。固定一年是这里最省事又不难看的选择，
#:   要调再把它提出来。
#:
#: ★ 这是**取多少**，不是**先看多少**——后者是 `DEFAULT_VIEW_MONTHS`。
#:   两个值分工不同，别合并：只取三个月的话，图上"缩小"就没有东西可缩。
LOOKBACK_DAYS = 365

#: 每个区域**打开时先显示**多久（月）。图上可以缩放 / 拖动，这一段只是初始视野。
DEFAULT_VIEW_MONTHS = 3


def window(as_of) -> tuple[pd.Timestamp, pd.Timestamp]:
    """`as_of` → `(起始, 结束)`，两个都是归一化到零点的 `Timestamp`。

    ★ 按**自然日**往回推，不按"250 个交易日"：后者要一份交易日历，而日历
    得先知道区间才能算休市——这一页只是看形状，多推的那几天由通道自己裁掉
    （`_clamp_range`）。反过来，少给了才是问题：少一段就是图上少一截，
    而且不会报错。

    ★ `end` 由调用方给（`data.calendar.latest_closed_session()`），不在这里
    取"今天"：那样这个函数就没法测了——它会随运行日期变。
    """
    end = pd.Timestamp(as_of).normalize()
    return end - pd.Timedelta(days=LOOKBACK_DAYS), end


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

    return PanelView(panel, code, name, frame, None)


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
