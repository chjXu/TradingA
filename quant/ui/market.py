"""行情页：四个区域，每个区域一只标的的 K 线。

**不 import streamlit**——和 `browse.py` / `runner.py` 同一条铁律，所以这里
能被单测：谁负责取数、取多长的区间、取不到时说什么，都在这个文件里，
`app._market_page()` 只负责摆位置。

## 这一页和「数据浏览」不是一回事

数据浏览（`browse.py`）问的是"**这份行情本身有没有毛病**"：缺口、涨跌停一字板、
零成交，都要标在图上。行情页问的是"**它长什么样**"——四张干净的 K 线并排看。
所以这里**一个标记都不画**，也不给 `kline_figure` 传 `marks`。

两者都用同一条取数路径（`runner.real_cache()` → 落盘缓存 → 腾讯/新浪回退），
但**复权口径不同**：行情页按 `presets.MARKET_FQTS` **逐只自动挑**（前复权优先，
该标的没有复权序列才退不复权，见那个常量的 ★）；回测那条路钉死 `fqt=1`
（`runner.build_source()`），浏览页走的是回测那套配置。

★ **均线也是从浏览页挪过来的**：窗口用 `browse.MA_WINDOWS`（同一张表），算法
是同一个 `close.rolling(w).mean()`，配色用 `report.figures.MA_COLORS`（同一张
表）。不另立一份的理由和红涨绿跌那两个色号一样——同一根 MA5 在两个页面得是
同一个颜色、同一条线，不然用户来回看会以为有一张画错了。

★ **成交量那三条均线是个例外，窗口表是这里自己的一张**
（`VOLUME_MA_WINDOWS`，`frame["volume"]` 上的 rolling）：价均线的窗口表是从
浏览页共用的，量的这张不是——浏览页没有量均线，而且"改价均线时量均线跟着
默默地变"是个不会报错的坑。配色仍然共用 `MA_COLORS`（同窗口同色，**故意**的：
图例和量均线读数行都删掉之后，这是那三条线唯一的身份）。

## 周期（日 / 周 / 月 / 年）

★ **四种周期都是同一份日线在本地合并出来的**（`resample`），不是去调通道的
周 / 月线接口——那几条端点在这台机器上从没实测过（"不写没验证的代码"），
而本地合并还白送一个年线：没有任何通道提供它。

★ 于是取数路径只有一条，**缓存也只有一份**：`get_bars` 永远按日线取，换周期
不产生新的缓存条目，只是把同一份日线换个方式合并。

★ 界面上的「周期」**每格一个，就在那张图自己的框里**（`widgets.market_period`），
"取多少历史"由周期自己决定（`MarketPeriod.lookback_years`）——图上能看多少根
才是用户关心的，"取多少根日线"是实现细节，不该再要用户调第二个互相牵扯的下拉。
所以四格可以各自是不同周期，窗口也就只能**每格各算各的**（`app._market_page`）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

from ..data.base import DataSource
from ..exceptions import QuantError
from .browse import MA_WINDOWS
from .presets import (MARKET_FQTS, MARKET_PERIODS, MARKET_PERIOD_DEFAULT,
                      OVERLAY_BOLL, OVERLAY_DEFAULT, MarketPanel, MarketPeriod)

__all__ = [
    "BOLL_K",
    "BOLL_LABELS",
    "BOLL_WINDOW",
    "LinePoint",
    "MA_WINDOWS",
    "PanelView",
    "Quote",
    "VOLUME_MA_WINDOWS",
    "boll_readout",
    "bollinger_bands",
    "build",
    "last_quote",
    "ma_readout",
    "moving_averages",
    "overlay_readout",
    "period_of",
    "resample",
    "short_note",
    "view_indices",
    "view_window",
    "volume_ma_readout",
    "volume_moving_averages",
    "window",
]

#: **成交量**那几条均线的窗口。和 `MA_WINDOWS`（收盘价那几条）**是两张表**。
#:
#: ★ 为什么不写 `MA_WINDOWS[:3]`：那样看着省事，但改价均线的时候量均线会
#:   跟着**默默地**变——图上只表现为"那三条线的样子不太一样"，不报错。
#:
#: ★ 取 5/10/20，和东方财富那一页的量均线（三条）一个量级。★ 上限**必须
#:   `<= max(MA_WINDOWS)`**：`presets.MARKET_PERIODS` 的 `lookback_years` 是
#:   按"默认视野 + **最长那根均线**的预热"定的（月线那一档是 11 年 = 132 根，
#:   刚好够 63 + 60）。量均线要是比 60 还长，月线当场不够，而图上只表现为
#:   "量均线开头空一截"。有一条测试钉着这个大小关系。
VOLUME_MA_WINDOWS: tuple[int, ...] = (5, 10, 20)

#: 布林线的参数：中轨 = `window` 根收盘价的均值，上下轨 = 中轨 ± `k` 个标准差。
#:
#: ★ 20 / 2.0 是**东方财富那一页的缺省**（BOLL(20,2)），也是 A 股的主流约定。
#: ★ `window` **必须 `<= max(MA_WINDOWS)`**，理由和 `VOLUME_MA_WINDOWS` 那条
#:   一模一样（`lookback_years` 的预热是按最长那根均线定的）；20 ≤ 60，够。
#:   ★ 而且布林线的窗口**自带一条额外要求**：它要算标准差，`window` 根里少于
#:   两根时 pandas 给的是 NaN——所以它比均线**更**需要预热，不是更少。
BOLL_WINDOW: int = 20
BOLL_K: float = 2.0

#: 布林线三条线的名字：上轨 / 中轨 / 下轨。
#:
#: ★ 键和 `bollinger_bands` 的键**必须是同一组**：`views` 拿这个键去
#:   `BOLL_COLORS` 下标取色（和 `MA_COLORS[w]` 同一个写法），缺一个就是当场
#:   `KeyError`——加了一条轨却没决定颜色，正该响。
BOLL_LABELS: dict[str, str] = {"upper": "上轨", "mid": "中轨", "lower": "下轨"}


def period_of(label: str) -> MarketPeriod:
    """界面标签 → `MarketPeriod`。默认周期也是这么来的。

    ★ 找不到就**抛**，不回退到日线：错配的周期会画出一张**频率不对**的图，
      而图上没有任何东西说明它不对——横轴还是那根横轴，蜡烛还是那么几根，
      看着完全正常。这一页里所有"看着正常但其实错了"的失败都当异常处理。
    """
    for period in MARKET_PERIODS:
        if period.label == label:
            return period
    raise ValueError(f"没有这个周期：{label!r}")


#: 默认那个周期（下拉的第一档）。★ 从 `MARKET_PERIOD_DEFAULT` 查出来，
#: 不是 `MARKET_PERIODS[0]` ——"第一档"和"默认档"是两件事，虽然现在重合。
DEFAULT_PERIOD = period_of(MARKET_PERIOD_DEFAULT)


def window(as_of, period: MarketPeriod = DEFAULT_PERIOD) -> tuple[pd.Timestamp, pd.Timestamp]:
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

    ★ **取多长由周期决定，不由用户另外选**（`period.lookback_years`）：图上
      能看多少根是用户真正关心的，而"取多少根日线"只是它的实现细节——
      要用户同时调两个互相牵扯的下拉，是把这个细节推给了用户。
      ★ 取回来的**永远是日线**（`build` 里那句 `get_bars` 不传 freq），合并
      发生在本地（`resample`）；所以同一个标的在不同周期下命中**同一份缓存**。

    ★ `end` 由调用方给（`data.calendar.latest_closed_session()`），不在这里取
    "今天"：那样这个函数就没法测了——它会随运行日期变。
    """
    end = pd.Timestamp(as_of).normalize()
    return end - pd.DateOffset(years=period.lookback_years), end


#: 合并 K 线用的聚合：开=第一根、高=最高、低=最低、收=最后一根、量=求和。
_BAR_AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}


def resample(frame: pd.DataFrame, period: MarketPeriod = DEFAULT_PERIOD) -> pd.DataFrame:
    """日线 → 该周期的 K 线（`period.rule` 是 pandas 的重采样规则）。

    ★ 日线那一档 `rule is None`，**原样返回**（不是"按日重采样一遍"——那会
      多走一趟、还会把 index 的 freq 属性改掉）。

    ★ **空 bin 必须扔掉，而且判据只能是 `close`**：`sum()` 对"这一段一根
      K 线都没有"的 bin 返回的是 **0.0 而不是 NaN**（pandas 的 `min_count`
      缺省是 0），所以 `dropna(how="all")` 会看着 volume 非空、把这一行留下
      ——图上于是多出一根开高低收全是 NaN、成交量 0 的**幽灵蜡烛**。春节
      整周休市就会这样，而幽灵蜡烛看起来就是一根"跌到底"的蜡烛。
      ★ 判 `close` 是安全的：它和 open / high / low 来自同一批行，一起是 NaN
      一起有值。

    ★ 最后一根**故意不剔除**：本周 / 本月 / 今年还没走完，那根 K 线的收盘价
      就是最新价、成交量是"至今为止"的和。剔掉它 = 图上看不到今天，那比
      "最后一根的量看着小"糟得多。

    ★ 横轴的刻度**不用 pandas 给的 bin 标签，改成"这一格里最后一根真实行情
      的那天"**。两者在完整的周期上一样，但**最后一格不一样**：`W-FRI` /
      `ME` / `YE` 的标签是这一段区间的**末尾**，而当前这一周 / 月 / 年还没走完
      ——那一格的标签会落在**未来**（今天是周三，标签是这周五），图上于是
      出现一根画在"今天右边"的蜡烛，横轴也白白多出一截。取最后一根真实
      行情的日期就没有这个问题，而且"这一根是到哪天的"本来就是读 K 线时
      要知道的事。
    """
    if period.rule is None:
        return frame
    bars = frame.resample(period.rule).agg(_BAR_AGG)
    last_day = frame.index.to_series().resample(period.rule).last()
    bars.index = last_day.reindex(bars.index)
    return bars.dropna(subset=["close"])


def view_window(frame, period: MarketPeriod = DEFAULT_PERIOD) -> tuple[pd.Timestamp, pd.Timestamp]:
    """一帧 K 线 → 图上**打开时**显示的那一段 `(起始, 结束)`。

    ★ 用 `DateOffset(months=...)` 而不是"90 天"：页面上写着"最近 3 个月"，
      而三个月不是一个固定天数（7 月 31 天、2 月 28 天），写成 90 天就是一句
      和事实对不上的话——这种偏差没人会去核，但它是错的。

    ★ 长度跟着周期走（`period.view_months`），所以四种周期打开时的**密度**
      是接近的（都约 60 根）。★ 年线那一档故意长到超过任何通道能给的长度，
      于是它落到下面那条夹取上、变成"全部画出来"——不需要为它写特例。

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
    return max(last - pd.DateOffset(months=period.view_months), first), last


def view_indices(frame, period: MarketPeriod = DEFAULT_PERIOD) -> tuple[int, int]:
    """一帧 K 线 → 默认视野那两个端点在**分类轴上的序号**（含首含尾）。

    ★ **为什么不能直接把 `view_window` 的两个日期交给 plotly**：这一页的横轴
      是 `type="category"`（等距分类轴，理由见 `views._market_chart` 的
      docstring），而 plotly 的分类轴上 `range` 收的是**序号**不是日期——
      "每个类别按它出现的先后从 0 开始编号"。交日期进去不会报错，只会
      夹出一个别的区间。

    ★ `searchsorted` 正好把 `view_window` 那条**夹取**（起点不早于第一根）
      一并接住了：起点早于第一根时它返回 0。最后一个端点直接取 `len - 1`
      ——`view_window` 的终点本来就是最后一根。

    ★ 起点落在两个 bar **中间**时取的是它**右边**那根（下一根）：视野因此
      可能比"三个月"短几天。写死"从第几根开始"不行——那会随节假日变。
    """
    start, _ = view_window(frame, period)
    return int(frame.index.searchsorted(start)), len(frame) - 1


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


def volume_moving_averages(frame,
                           windows: tuple[int, ...] = VOLUME_MA_WINDOWS) -> dict[int, pd.Series]:
    """成交量的 N 根均线：`窗口 → 与 frame 等长的 Series`。

    ★ 和 `moving_averages` 只差一列（`volume` 而不是 `close`），别的那几条
      **一条不改地照搬**：同样在**取回的那一整帧**上算（视野第一根上就有值），
      同样数**有行情的 bar 数**，同样画在**取回来的整段**上。理由见那边。

    ★ **不做任何单位换算**：frame 里的成交量是**股**（`web_source` 把腾讯的
      「手」乘 100、新浪那条本来就是股），于是画到轴上的数、读出来的数、
      数据源给的数是同一个量纲——在中间换一次单位，屏幕上看不出区别，
      只有读数行会静静地差 100 倍。
    """
    volume = frame["volume"]
    return {window: volume.rolling(window).mean() for window in windows}


def bollinger_bands(frame, window: int = BOLL_WINDOW,
                    k: float = BOLL_K) -> dict[str, pd.Series]:
    """布林线：`{"upper"/"mid"/"lower": 与 frame 等长的 Series}`。

    ★ **中轨就是 MA20**——同一句 `close.rolling(window).mean()`，不是"另算
      一遍中轨"。所以均线 / 布林线二选一时，中轨和均线那一套里的 MA20 是
      **同一条线**（有测试钉着这条等式），配色也跟着同色（`BOLL_COLORS["mid"]`）。

    ★ 上下轨 = 中轨 ± `k` 个标准差，标准差取 **pandas 的缺省**（`ddof=1`，
      **样本**标准差）。★ 这是个**选定的口径，不是实测**：本机的东财行情域名
      被 RST（`README` 的「数据从哪来」那条），没法和东财的数字对一遍——
      所以别在别处写成"和东财一致"。`ddof=0` 那半边（总体标准差）在细样本上
      差得出来，有测试拿一组能手算的数钉着这一边。

    ★ 和 `moving_averages` 只差在"多了个标准差"，别的那几条**一条不改地照搬**：
      在**取回的那一整帧**上算（视野第一根上就有值）、数**有行情的 bar 数**、
      画在**取回来的整段**上。理由见那边。
    ★ 不足 `window` 根时三条轨都是 NaN（写「—」，见 `boll_readout`）。
      ★ 三条轨道**都从同一句 `mid` 派生**，不是各自 rolling 一遍：三条线各算
      各的，哪天改动一条（比如只用上轨的窗口），三条轨道就会**对不齐**——
      图上表现为"带子宽窄有点怪"，不报错。
    """
    close = frame["close"]
    mid = close.rolling(window).mean()
    spread = close.rolling(window).std() * k        # ddof=1 是 pandas 的缺省
    return {"upper": mid + spread, "mid": mid, "lower": mid - spread}


#: 缺那个数时页面上写什么。★ 用「—」而不是空白或 `0`：空白看着像"这一格没渲染
#: 出来"，而 `0` 是一句**假话**——停牌那天不是"涨跌 0%"。
_MISSING = "—"


def _price(value) -> str:
    """价格 → 页面上的字（`None` / NaN / inf 一律「—」）。

    ★ 小数位**按量级分两档**：指数三千多，三位小数只是噪声；而 ETF 挂在 1.2 元，
      一律两位会把真实波动四舍五入掉（1.234 → 1.23，那已经是 0.3% 了）。
    """
    if value is None:
        return _MISSING
    try:
        number = float(value)
    except (TypeError, ValueError):
        return _MISSING
    if not math.isfinite(number):
        return _MISSING
    return f"{number:,.3f}" if abs(number) < 10 else f"{number:,.2f}"


def _volume(value) -> str:
    """成交量 → 页面上的字（`None` / NaN / inf 一律「—」）。

    ★ 和 `volume_ma_readout` 一样：**页面上暂时没有调用方**（用户 2026-09-18
      删了量均线那行读数），留着是因为下面这两条判据不会因为页面不摆它
      就不成立。

    ★ 单位是**股**，所以写「亿股 / 万股」，不照抄东方财富那个光秃秃的「亿」：
      东财那一页的成交量数字是**手**，同样一句「4.53亿」在两边差 100 倍，
      而这个页面别处没有第二个成交量可以对照——写错没人发现得了。

    ★ 分**亿 / 万**两档，不是一律两位小数：小盘股一天几万手 = 几百万股，
      按亿写出来是 `0.00亿`，看着像"没有量"。
    """
    number = _number(value)
    if number is None:
        return _MISSING
    if abs(number) >= 1e8:
        return f"{number / 1e8:,.2f}亿股"
    if abs(number) >= 1e4:
        return f"{number / 1e4:,.0f}万股"
    return f"{number:,.0f}股"


def _number(value) -> float | None:
    """`None` / NaN / inf → `None`，其余转 `float`。"""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


@dataclass(frozen=True)
class Quote:
    """K 线**最后一根**的读数。

    ★ **2026-09-18 起页面上没有它了**：用户点名把那一行报价（最新价 /
      涨跌幅 / 开 高 低）删掉，`views.render_market_quote` 也跟着删了。
      **这一层留着**，因为它是"口径"这件事唯一的载体（下面两条 ★），而且
      有单测钉着；哪天要挂回去，照 `render_market_readout` 的样子再写十几行就行。
      ★ 所以：**这个类现在没有调用方**。别因为"没人用"就把它当死代码清掉
      ——清了这段知识就只剩 `CLAUDE.md` 里的一段话了。

    ★ **喂进来的是已经合并好的 frame**（`build` 的产出），所以口径跟着周期走：
      日线上「开 / 高 / 低」是**今天**的，周线上是**本周**的、涨跌幅是
      **本周 vs 上周**。页面上因此**只写「开 / 高 / 低」**，一个字都不提"今日"
      ——那句话在周线、月线上是假的，而它看着完全正常。

    ★ 数字长什么样**在这一个地方定**（`price_text` 等三个属性），画的那一层
      不拼字符串：两处各拼一份的话，同一个价格在两个地方会是两种写法。
    """

    #: ★ 是 `None` 而不是 `NaN`：通道给了行、但这一格的收盘是空的（脏数据）
    #:   时，页面上该是「—」，而不是一个算出来的 `nan`。
    close: float | None
    #: 当根 vs 上一根。★ **只有一根 bar 时是 `None`，不是 `0.0`**：屏幕上
    #: "没有上一根可以比"和"今天平盘"必须长得不一样（前者是「—」）。
    change: float | None
    open: float | None
    high: float | None
    low: float | None

    @property
    def direction(self) -> int | None:
        """`+1` 涨 / `0` 平 / `-1` 跌 / `None` 没有上一根。**颜色由它决定。**

        ★ 单独立一个属性、不叫调用方自己拿 `change` 去比：`change` 是 NaN 或
          恰好是 `-1e-18` 时，`change > 0` 那类判断会悄悄给出"跌"——而它是平的。
        """
        if self.change is None or not math.isfinite(self.change):
            return None
        if round(self.change, 6) == 0:
            return 0
        return 1 if self.change > 0 else -1

    @property
    def price_text(self) -> str:
        return _price(self.close)

    @property
    def change_text(self) -> str:
        """★ 平盘**不带符号**：`+0.00%` 读起来是涨，而它没有方向。"""
        if self.direction is None:
            return _MISSING
        if self.direction == 0:
            return "0.00%"
        return f"{self.change:+.2%}"

    @property
    def ohl_text(self) -> str:
        return (f"开 {_price(self.open)}　高 {_price(self.high)}"
                f"　低 {_price(self.low)}")


def last_quote(frame) -> Quote | None:
    """一帧 K 线 → 最后一根的读数。空 frame → `None`。

    ★ 和 `Quote` 一样：**页面上暂时没有调用方**（2026-09-18 用户删掉了那行
      报价），留着是因为下面是几条踩过才知道的判据。

    ★ 涨跌幅的分母是**上一根**的收盘价，所以「只有一根」时它不存在（`None`）。
      不要退化成 `0.0`——那是把"没有"说成了"平盘"。

    ★ 上一根的收盘价是 `0` 时也返回 `None`：除以 0 会得到 `inf`，而
      `f"{inf:+.2%}"` 打印出来是 `+inf%`，一个看着像数字的东西。
    """
    if frame is None or len(frame) == 0:
        return None

    close = _number(frame["close"].iloc[-1])
    change = None
    if close is not None and len(frame) > 1:
        prev = _number(frame["close"].iloc[-2])
        if prev:                       # 0 和 None 都落到这里
            change = close / prev - 1
    last = frame.iloc[-1]
    return Quote(close, change, _number(last["open"]), _number(last["high"]),
                 _number(last["low"]))


@dataclass(frozen=True)
class LinePoint:
    """**叠在 K 线上的一条线**在最后一根上的读数。

    ★ 2026-09-18 从 `(窗口, 文本)` 那个二元组改成这个小类，是因为多了一列
      **方向**——三元组 `(5, "3,880.12", -1)` 读的人得自己记住第三个是什么，
      而 `point.direction` 自己会说话。
    ★ 同一天（布林线加进来的时候）从 `MaPoint` 改名、并把 `window` 换成 `key`：
      这个类现在同时装**均线**和**布林线**。给布林线硬塞一个 `window=20` 的
      假窗口是能编译的，但读的人会以为三条轨道各有各的窗口——名字装不下
      东西的时候要改名字，不是往里面塞一个假值。
    """

    #: 这条线的**身份**。同时也是去配色表里下标取色的键：均线是窗口
    #: （`MA_COLORS[key]`），布林线是 `"upper" / "mid" / "lower"`
    #: （`BOLL_COLORS[key]`）。两张色表用同一套键名，正是为了让 `views`
    #: 那一句 `colors[point.key]` 两边通用。
    key: int | str
    #: 页面上印在数值前面的名字（`MA5` / `上轨`）。
    label: str
    #: 值本身，已经过 `_price`（`None` → 「—」）。
    text: str
    #: `+1` 抬头 / `0` 走平 / `-1` 低头 / `None` **只有一根**（没得比）。
    #: 和 `Quote.direction` 同一套取值——两处都是"当根 vs 上一根"。
    direction: int | None

    @property
    def arrow(self) -> str:
        """`↑` / `↓` / **空串**。

        ★ 走平和"没得比"都**不给箭头**，也不给 `→`：`→` 是一句"它在走平"的
          读数，而均线天天在动，真正走平的那一天只是四舍五入看不出来。
          东方财富那一页是 `MA5:3880.98↓`，箭头和数值同一个颜色——
          颜色由 `views.render_market_readout` 一并带上，这里只给字符。
        """
        return {1: "↑", -1: "↓"}.get(self.direction, "")


def ma_readout(frame) -> tuple[LinePoint, ...]:
    """一帧 K 线 → 最后一根上各条均线的读数：`LinePoint` 的元组。

    ★ 文本**用 `_price` 同一个格式化**（成交量那一行走的是 `_volume`，见
      `volume_ma_readout`）：价格在页面上只有这一处印，所以小数位这件事
      只有一个决定点，改 `_price` 就是改全部。

    ★ 窗口比 frame 还长时那根均线是 NaN（年线上常见：取 20 年、最长那根要 60 根，
      但美股那一格只能取到 2.5 年）→ 写「—」。**不写 `0.00`**：那是把"算不出来"
      说成了一个价格。

    ★ 值取的是**最后一根**（都是"最新"）。这一页没有十字光标，跟着鼠标走的
      那种读数是另一件事（README 的「还没做」里记着）。

    ★ 方向比的是**最后两根**（`iloc[-1]` vs `iloc[-2]`），所以"只有一根"时是
      `None` 而不是 `0`——`0` 会在页面上印成一个"走平"的读数，而那一天根本
      没有上一根可以比。
    """
    series = moving_averages(frame)
    return _points(series, _price, {window: f"MA{window}" for window in series})


def boll_readout(frame) -> tuple[LinePoint, ...]:
    """一帧 K 线 → 最后一根上布林线三条轨的读数（上轨 / 中轨 / 下轨）。

    ★ 和 `ma_readout` 共用 `_points`，**只有两处不同**：喂进去的是
      `bollinger_bands`，名字来自 `BOLL_LABELS`。方向、「—」、顺序三条判据
      一模一样，所以不抄第二份。

    ★ 三条轨**一条都不能漏**，而且顺序就是 `bollinger_bands` 那个 dict 的顺序
      （上 → 中 → 下）：图例删了之后，这一行是它们**唯一**的名字（和均线那条
      同一个处境）。
    ★ 中轨的数值和均线那一套里的 MA20 **必然相等**（同一个 `rolling(20).mean()`）
      ——两套是二选一的，页面上不会同时出现，所以这不是重复显示。
    """
    return _points(bollinger_bands(frame), _price, BOLL_LABELS)


def overlay_readout(frame, overlay: str = OVERLAY_DEFAULT) -> tuple[LinePoint, ...]:
    """按这一格叠的是哪一套，给对应那组读数——**均线 / 布林线二选一**。

    ★ 二选一是用户 2026-09-18 点名的（照东财 K 线页那个「均线 ▾」下拉）：
      布林线三条轨加五条均线一起画，一格里是十一条线——图上只表现为"看不清"，
      不报错。★ 图和读数**必须看同一个 `overlay`**：一个说均线、一个说布林线
      的话，读数里那一行数字和图上的线**对不上**，而两边各自都挺正常。
    """
    return boll_readout(frame) if overlay == OVERLAY_BOLL else ma_readout(frame)


def volume_ma_readout(frame) -> tuple[LinePoint, ...]:
    """一帧 K 线 → 最后一根上**成交量**那几条均线的读数。

    ★ **页面上没有调用方**（2026-09-18 用户把那一行读数删了，和报价行同一轮：
      `views.render_market_volume_ma` 跟着删、`_CSS` 里 `.q-vma` 跟着删）。
      **这一层留着**，理由和 `Quote` 那条一样：量纲这件事（**股**，不是手）
      只剩这里和 `_volume` 记着，而且有单测钉着。别当死代码清掉——
      清了之后"亿股 / 万股"就只剩一句注释了。图上那三条线**还在**。

    ★ 和 `ma_readout` 共用 `_points`，**只有两处不同**：喂进去的是
      `volume_moving_averages`，格式化用的是 `_volume`（亿股 / 万股）。
      方向那条判据（比最后两根）、「—」那条（窗口比 frame 长时是 NaN）、
      "只有一根时不给方向"——三条一模一样，所以不抄第二份。

    ★ 图上那三条量均线和这一行是**同一张窗口表**（`VOLUME_MA_WINDOWS`）：
      三条线一条都不能漏，漏掉的那条在页面上就没有名字了（图例已经删了）。
    """
    series = volume_moving_averages(frame)
    return _points(series, _volume, {window: f"MA{window}" for window in series})


def _points(series_by_key, formatter, labels) -> tuple[LinePoint, ...]:
    """`{身份: Series}` + 一个格式化函数 + 一张名字表 → 最后一根上的读数。

    ★ 三层读数（价格均线 / 布林线 / 成交量均线）共用这一段：**判据**是同一套
      （见 `ma_readout` 的 docstring），差的只是喂进来的序列、怎么印、叫什么。

    ★ 名字**由调用方给**，不是这里拼：均线的 `f"MA{w}"` 和布林线的
      `BOLL_LABELS` 是两种形状的东西，在这里写 `if isinstance(key, int)` 就把
      两个概念又混回一个函数里了。
    ★ 顺序**就是 `series_by_key` 的顺序**（dict 保序）：色表、名字、这一行
      三处的次序是同一份，错开的话 `MA30` 那格会印成 MA60 的值，
      而两串数字长得一样像。
    """
    points = []
    for key, series in series_by_key.items():
        last = _number(series.iloc[-1]) if len(series) else None
        previous = _number(series.iloc[-2]) if len(series) > 1 else None
        direction = None
        if last is not None and previous is not None:
            gap = last - previous
            # ★ 和 `Quote.direction` 同一个写法：先四舍五入到 6 位再判平。
            #   均线是浮点加出来的均值，两根"相等"的值直接 `==` 未必相等。
            direction = 0 if round(gap, 6) == 0 else (1 if gap > 0 else -1)
        points.append(LinePoint(key, labels[key], formatter(last), direction))
    return tuple(points)


#: 第一根比区间起点晚多少**自然日**以上才值得说一句。
#:
#: ★ 15 天是给**长假**留的余量：起点落在周六 / 春节 / 国庆时，第一根晚几天
#:   是正常的，那不是"少了一截"。实测最长的长假（春节连休）也在 10 天以内。
_FIRST_BAR_GRACE = 15


def short_note(frame, start) -> str | None:
    """图**左边少的那一截**：第一根比区间起点晚得离谱时，用一句话说明白。

    ★ 为什么必须有这条：周期决定取多久之后，**年线**（往回取 20 年）对
      **美股指数**那一格是够不着的——`usfqkline/get` 只认根数、上限 640 根
      ≈ 2.5 年（`web_source.py` 顶部那张表）。通道给的比要的短时**不抛异常**，
      于是图上会静静地短一截，而"少一段不报错"正是这一页最不能接受的那种失败。

    ★ 判的是**日线**：调用方（`build`）要在合并成周 / 月 / 年线**之前**调它。
      合并之后 frame 的第一根是"这一段区间的末尾"（周末 / 月末 / 年末），拿它
      和起点比会平白多出几十天——年线上会冒出一句"前面那一段是空的"，而前面
      一根都不缺。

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
    #: 这张图是哪个周期。★ **必须带着**：`views._market_chart` 要用它算默认
    #:   视野（`view_window` 的长度跟着周期走），而画图那一层不该再去猜
    #:   "这帧数据是日线还是年线"——重采样之后从 frame 上是看不出来的。
    period: MarketPeriod
    #: K 线那一格叠的是哪一套：`presets.OVERLAY_MA`（均线）或 `OVERLAY_BOLL`
    #:   （布林线）。★ 存的是**界面上那个标签**本身（和 `period` 那条同一条
    #:   规矩：`session_state` 里就是它）。★ 图和读数**都**看这一个值——
    #:   只有一边跟着变的话，读数里那行数字和图上的线对不上，而两边各自
    #:   看着都正常（`market.overlay_readout` 那条 ★ 里写着）。
    overlay: str
    #: 取到的 K 线（**已经合并成 `period` 那个周期**）。失败时是 `None`。
    frame: pd.DataFrame | None
    #: 一句话说明为什么没画出来。成功时是 `None`。
    error: str | None
    #: **这一次取数**要补的一句话，比如"图上第一根比区间起点晚了两百天"
    #: （`short_note`）。成功、且没什么要说的时是 `None`。
    #:
    #: ★ 和 `MarketPanel.note` 不是一回事，别合并：那个是**这个区域固有的**
    #:   说明（换成别的标的也照样成立，只是现在四个区域都不带，见那里），这个是
    #:   **这一只、这一段**的结果——标的一换就该消失。
    note: str | None = None
    #: 这一帧是**哪个复权口径**（`presets.MARKET_FQTS` 里的值：1 前复权 / 0 不复权）。
    #:
    #: ★ 这一页是**逐只**挑口径的（`_fetch`），同屏四格可能不一样，所以"这一帧
    #:   是哪一个"得跟着帧一起带着——印不印是另一回事。
    #: ★ 页面上**不逐格印**（2026-09-18 用户点名不要那一行）：口径只在页头
    #:   `views.MARKET_CALIBER` 那一句里讲。别"顺手"加回去。
    #: ★ 取不到数时是 `None`：没有帧就没有"这一帧是什么口径"这回事。
    fqt: int | None = None

    @property
    def ok(self) -> bool:
        return self.frame is not None


def _fetch(source: DataSource, code: str, start, end
           ) -> tuple[pd.DataFrame | None, int | None]:
    """按 `presets.MARKET_FQTS` 的顺序取 `[start, end]` 的日线。

    → `(frame, 实际用的那个口径)`。**第一份非空的算数**：通道对"这只标的没有
      复权序列"是**抛异常**（`web_source._empty` 那条），所以退到下一档就是
      再取一次。

    ★ 全都没取到时**抛最后一个口径上的异常**，不是第一个：对 `sh513520` 这种
      "没有前复权"的标的，第一个异常会说"改用不复权口径能取到"——而那句话在
      不复权也取不到的时候就是假的。最后一个才对应"实在没有"。
    ★ 通道**没抛、只是给了空表**时返回 `(None, None)`：那不是异常，是"这段
      区间一根都没有"，那句话由 `build` 自己写（措辞不一样）。
    ★ 不传 `freq`：**永远按日线取，合并放在本地**（`resample`）。通道那些
      周 / 月线端点在这台机器上从没实测过，而缓存本来就是按 freq 分区的
      ——在这里传 freq 会让同一个标的的日线和周线落成两份缓存。
    """
    last: Exception | None = None
    for fqt in MARKET_FQTS:
        try:
            frame = source.get_bars(code, start, end, fqt=fqt)
        except (QuantError, ValueError) as exc:
            last = exc
            continue
        if frame is not None and len(frame):
            return frame, fqt
        last = None
    if last is not None:
        raise last
    return None, None


def build(source: DataSource, panel: MarketPanel, code: str, start, end,
          period: MarketPeriod = DEFAULT_PERIOD,
          overlay: str = OVERLAY_DEFAULT) -> PanelView:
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

    ★ `period` 和 `overlay` **都只是"怎么看"**，不影响取数（取回来的永远是
      日线，合并与叠线都在本地），所以它们两个都原样搬进 `PanelView` 就完事——
      画图那一层拿得到，不必自己去猜这帧数据被怎么看过。

    ★ **复权口径不是"怎么看"，是取数的一部分**（2026-09-18 起）：`_fetch` 按
      `presets.MARKET_FQTS` 逐档试，取到的那一档跟着 frame 一起放进
      `PanelView.fqt`，由页面印出来。★ 别把它挪进"怎么看"那一类（比如当成
      参数收进来、或者干脆不记）：同一屏四格可以各是各的口径，而**图上分不
      出来**——除权日那根跳空和一根真跌长得一模一样。
    """
    name = dict(panel.choices).get(code, code)
    try:
        frame, fqt = _fetch(source, code, start, end)
    except (QuantError, ValueError) as exc:
        return PanelView(panel, code, name, period, overlay,
                         frame=None, error=_say(exc, code, start, end))

    if frame is None or len(frame) == 0:
        # 通道没抛但给了空表：**不能说成"取到了"**——那样图上是一片空白，
        # 而空白和"这只标的歇了半年"在屏幕上是同一个样子。
        return PanelView(panel, code, name, period, overlay, frame=None,
                         error=f"{code} 在 {start:%Y-%m-%d}~{end:%Y-%m-%d} 一根 K 线都没有。")

    # ★ 这句话判的是**日线**，必须赶在合并**之前**算：合并之后第一根的时间戳
    #   是"这段区间的末尾"（周末 / 月末 / 年末），拿它和起点比会凭空多出几十天
    #   ——年线上更是会平白冒出一句"前面那一段是空的"，而前面其实一根不缺。
    note = short_note(frame, start)
    return PanelView(panel, code, name, period, overlay,
                     frame=resample(frame, period), error=None, note=note, fqt=fqt)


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
