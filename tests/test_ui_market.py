"""行情页取数层。**全部不依赖 streamlit。**

真正的保证在这里，不在 `test_ui_app.py`（那个文件模块级 `importorskip`，装不上
streamlit 时整份跳过）。

## 这个文件防的是什么

行情页有四格，而**四格同时画出来**这件事本身就是风险来源：一格出事不能带走
另外三格。所以这里成对地钉住"接住"和"不接住"的边界：

* 通道说不清（`NoDataError` / `DataSourceUnavailable` / 区间不合法）→ 变成
  一句话，另外三格照画；
* **框架自己的 bug**（`RuntimeError` 之类）→ 照旧往外抛。宽 catch 的代价是
  把**代码错误**说成**数据问题**（`docs/semantics.md`："不许把猜测写成事实"），
  这条断言就是那条规矩在本页的落点。

## 数据从哪来

`_FakeSource` 是**内存里的假通道**，按代码给不同的 frame。它只实现
`get_bars` 一个方法——`market.build` 要的就是这一个，多实现一分就是在测
没写的东西。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant.data.sources.web_source import is_quote_code
from quant.exceptions import DataError, NoDataError
from quant.ui import market
from quant.ui.presets import MARKET_FQT, MARKET_PANELS, MarketPanel

#: 最新一个"已收盘交易日"。**写死**，不取 `latest_closed_session()`——那会让
#: 断言随运行日期变（跨一次长假就红一次，而且是假红）。
AS_OF = "2026-09-16"


def _frame(n: int = 30, start: str = "2026-08-01",
           *, end: str | None = None) -> pd.DataFrame:
    """`n` 根日线。给了 `end` 就从末尾往前数——"最后一根落在某一天"这类
    断言（默认视野是从最后一根往回推的）需要它，而只给 `start` 是数不准的：
    中间夹着多少休市日得自己算。"""
    index = (pd.bdate_range(end=end, periods=n) if end is not None
             else pd.bdate_range(start, periods=n))
    close = np.linspace(100.0, 130.0, n)
    return pd.DataFrame(
        {"open": close, "high": close + 1.0, "low": close - 1.0,
         "close": close + 0.5, "volume": np.full(n, 1e6)},
        index=index,
    )


class _FakeSource:
    """只认 `get_bars` 的假通道。记录每次请求，供"问的是哪个口径"用。"""

    name = "fake"

    def __init__(self, frames: dict[str, pd.DataFrame] | None = None,
                 boom: Exception | None = None) -> None:
        self.frames = frames if frames is not None else {}
        self.boom = boom
        self.calls: list[tuple[str, int]] = []

    def get_bars(self, code, start=None, end=None, freq="d", fqt=1):
        self.calls.append((code, int(fqt)))
        if self.boom is not None:
            raise self.boom
        if code not in self.frames:
            raise NoDataError(f"通道在 {start}~{end} 没有 {code} 的行情")
        return self.frames[code]


def _panel(title: str) -> MarketPanel:
    return next(p for p in MARKET_PANELS if p.title == title)


# --------------------------------------------------------------------------- 区间

class TestTheWindow:
    def test_it_is_a_year_ending_at_as_of(self):
        start, end = market.window(AS_OF)
        assert end == pd.Timestamp(AS_OF)
        assert (end - start).days == market.LOOKBACK_DAYS == 365

    def test_the_end_is_the_as_of_it_was_given_not_today(self):
        """★ `as_of` 是**参数**，不是"今天"。

        取"今天"的话这个函数就没法测了：断言会随运行日期变。而且调用方传的是
        `latest_closed_session()`——最近一个**已收盘**的交易日，周末和长假里
        它不等于今天，也不该等于。
        """
        start, end = market.window("2024-01-05")
        assert end == pd.Timestamp("2024-01-05")
        # 往回 365 个**自然日**。跨过 2024-02-29 的那一档会落在一个看着
        # "差一天"的日子上——不是笔误，是闰年。
        assert start == pd.Timestamp("2023-01-05")
        assert market.window("2024-03-01")[0] == pd.Timestamp("2023-03-02")

    def test_it_gives_more_than_a_trading_year(self):
        """★ 按**自然日**推 365 天，所以比 250 个交易日**多**。

        少给才是问题：少一段就是图上少一截，而且不会报错。多出来的由通道
        自己裁（`_clamp_range`）。
        """
        start, end = market.window(AS_OF)
        assert (end - start).days == 365 > 250


class TestTheDefaultView:
    """打开时先显示哪一段。**取一年，先看三个月**——这是两件事，别合并。"""

    def test_it_shows_the_last_three_months(self):
        frame = _frame(n=200, start="2026-01-02")
        start, end = market.view_window(frame)
        assert end == pd.Timestamp(frame.index[-1])
        assert start == end - pd.DateOffset(months=3)
        assert (end - start).days < market.LOOKBACK_DAYS, \
            "默认视野必须比取到的区间窄，否则「缩放」没有东西可缩"

    def test_it_counts_months_on_the_calendar_not_in_days(self):
        """★ 三个月**不是一个固定天数**。

        页面上写着"最近 3 个月"，所以 5 月 31 日往回三个月该落在 2 月 29 日
        （闰年）或 2 月 28 日，而**不是**"减 90 天"得来的 3 月 2 日。差这两天
        没人会去核，但它是一句和事实对不上的话——和 `window()` 那条"按自然日
        推 365 天"是同一类偏差，只是方向相反。
        """
        cal = _frame(n=200, end="2024-05-31")
        start, _ = market.view_window(cal)
        assert start == pd.Timestamp("2024-02-29")
        assert start != pd.Timestamp("2024-05-31") - pd.Timedelta(days=90)

        # 非闰年同月同日：2 月只有 28 天，`DateOffset` 会夹到月末。
        plain = _frame(n=200, end="2023-05-31")
        assert market.view_window(plain)[0] == pd.Timestamp("2023-02-28")

    def test_a_short_history_starts_at_its_own_first_bar(self):
        """★ 起点**夹在数据的第一根上**。

        刚上市的标的只有两周行情，不夹的话图左边空出一大块——而图上没有
        任何东西能区分"这段时间没行情"和"这段时间没取到"。
        """
        frame = _frame(n=10, start="2026-09-01")
        start, end = market.view_window(frame)
        assert start == pd.Timestamp(frame.index[0]) > \
            end - pd.DateOffset(months=3)

    def test_an_empty_frame_is_not_a_view(self):
        """★ 空 frame 抛，不给一个"空的默认区间"——那会画出一张空白图，

        而空白图和"这只标的歇了三个月"在屏幕上是同一个样子（`build` 为空
        frame 专门写一句话，就是为这个）。
        """
        with pytest.raises(ValueError):
            market.view_window(_frame(n=0))
        with pytest.raises(ValueError):
            market.view_window(None)


# --------------------------------------------------------------------------- 四格

class TestThePanels:
    def test_there_are_four_of_them(self):
        assert [p.title for p in MARKET_PANELS] == ["国内指数", "美股指数", "日韩指数", "ETF"]

    def test_every_choice_is_a_code_the_channel_accepts(self):
        """★ 下拉里的代码必须**过得了取数那一关**。

        真实通道只认代码，而 `is_quote_code` 就是那条判据的**唯一**出处
        （它自己不重抄前缀表，见 `web_source`）。这里选错一个代码，页面上
        就是那一格永远报错——而四个区域里最贵的那种错。
        """
        for panel in MARKET_PANELS:
            for code, name in panel.choices:
                assert is_quote_code(code), f"{panel.title} 里的 {code}（{name}）取不到"

    def test_every_choice_has_a_name(self):
        """只有代码没人认得出（`sh513880` 是什么？）。"""
        for panel in MARKET_PANELS:
            for code, name in panel.choices:
                assert name.strip(), f"{code} 没有名字"
                assert name != code, f"{code} 的名字就是代码本身"

    def test_the_index_panels_spell_out_the_market_prefix(self):
        """★ 指数**必须显式带前缀**，这是 `_secid` 的 docstring 里那条歧义。

        `000001` 既是深市股票（平安银行）也是沪市指数（上证指数），裸着写
        会被读成股票——画出来是一根像模像样的蜡烛，**而且不报错**。所以
        区域 1 里的每一个代码都得是 `sh`/`sz` 开头的六位数字。
        """
        for code, _ in _panel("国内指数").choices:
            assert code[:2] in ("sh", "sz"), code
            assert len(code) == 8 and code[2:].isdigit(), code

    def test_the_us_panel_is_all_us_codes(self):
        """★ 美股走的是**另一条通道**（`TencentUsTransport`），判据就是 `us` 前缀。

        少一个 `us` 前缀，这个代码会掉进 A 股那条路——而那条对六位数字以外的
        形态直接 `DataError`。
        """
        for code, _ in _panel("美股指数").choices:
            assert code.startswith("us"), code

    def test_the_korea_japan_panel_says_it_is_a_proxy(self):
        """★ 日经和韩国的指数**没有 K 线通道**（实测：腾讯不认 jp/kr 前缀，
        新浪的全球 K 线服务已下线）。那一格画的是 A 股上市的跟踪基金。

        这条断言守的是**页面上的实话**：代理就是代理，不能让用户以为自己在看
        日经指数。哪天通道变了、真能取到指数了，这条会转红——那时该改的是
        这一格的内容和这句话，而不是把它删掉。
        """
        note = _panel("日韩指数").note
        assert note, "日韩那一格必须说明它画的是什么"
        assert "代理" in note
        assert "没有 K 线通道" in note

    def test_the_other_panels_do_not_carry_a_note(self):
        """通用的话走页级的 `views.MARKET_CALIBER`，别在每个区域里各说一遍。"""
        for panel in MARKET_PANELS:
            if panel.title != "日韩指数":
                assert panel.note is None, f"{panel.title} 挂了一条区域专用的说明"


# --------------------------------------------------------------------------- 取数

class TestBuild:
    def test_it_asks_for_the_unadjusted_series(self):
        """★ 全场 `fqt=0`。理由在 `presets.MARKET_FQT` 的注释里：指数没有复权
        序列，而一批常见的场内基金（`sh513520` / `sh159915` 这些）也没有。
        按区域分开设会让"下拉里一半选项点下去报错"。

        这条断言是给那个常量的：改了 `MARKET_FQT` 而这里没跟着变，图上就会
        静默换成另一个口径。
        """
        source = _FakeSource({"sh000001": _frame()})
        market.build(source, _panel("国内指数"), "sh000001", *_window())
        assert source.calls == [("sh000001", MARKET_FQT)]
        assert MARKET_FQT == 0

    def test_it_carries_the_name_from_the_table(self):
        """名字来自 `presets` 那份表（**通道返回的真名**），不在这里编。"""
        source = _FakeSource({"sh000001": _frame()})
        view = market.build(source, _panel("国内指数"), "sh000001", *_window())
        assert view.ok and view.name == "上证指数"

    def test_a_code_not_in_the_table_falls_back_to_the_code_itself(self):
        """表里没有就只给代码——**宁缺毋滥**，不编一个名字出来（同 `views._titled`）。"""
        source = _FakeSource({"sh000001": _frame()})
        view = market.build(source, _panel("国内指数"), "sh000001", *_window())
        assert view.ok

        odd = market.build(source, _panel("国内指数"), "sh999999", *_window())
        assert odd.name == "sh999999"

    def test_a_missing_code_becomes_a_sentence_not_an_exception(self):
        """★ 四格并排画，一格取不到不该把另外三格带走。"""
        source = _FakeSource({})
        view = market.build(source, _panel("国内指数"), "sh000001", *_window())
        assert not view.ok
        assert "sh000001" in view.error

    def test_the_channels_own_wording_is_passed_through(self):
        """★ 通道已经分清了"没数据"和"有行情但没有复权序列"（`_empty`）。

        这里重写一遍就是把那个区分又抹平——用户看到的两句话会一模一样，
        而他该做的下一步完全不同（换口径 vs 查代码）。
        """
        source = _FakeSource(boom=NoDataError(
            "腾讯通道**有** sh513520 的行情，但**没有它的前复权序列**"))
        view = market.build(source, _panel("日韩指数"), "sh513520", *_window())
        assert not view.ok
        assert view.error == "腾讯通道**有** sh513520 的行情，但**没有它的前复权序列**"

    def test_an_unavailable_channel_becomes_a_sentence_too(self):
        source = _FakeSource(boom=DataError("请求被重置"))
        assert not market.build(source, _panel("ETF"), "sh510300", *_window()).ok

    def test_an_empty_frame_is_not_a_success(self):
        """★ 通道没抛但给了空表，**不能说成"取到了"**。

        那样图上是一片空白，而空白和"这只标的歇了半年"在屏幕上是同一个样子。
        """
        source = _FakeSource({"sh000001": _frame(n=0)})
        view = market.build(source, _panel("国内指数"), "sh000001", *_window())
        assert not view.ok
        assert "一根 K 线都没有" in view.error

    def test_a_framework_bug_is_not_swallowed(self):
        """★ 这条是上面那几条的**反面**，缺了它宽 catch 也能全绿。

        `build` 只接 `QuantError` / `ValueError`（和 `app._browse_page` 同一张
        名单）。别的异常往外抛——那是框架 bug，需要完整调用栈。吞掉的话屏幕上
        写的是"取不到"，而那句把**代码错误**说成了**数据问题**。
        """
        source = _FakeSource(boom=RuntimeError("get_bars 里有个 bug"))
        with pytest.raises(RuntimeError, match="bug"):
            market.build(source, _panel("国内指数"), "sh000001", *_window())

    def test_it_does_not_go_near_the_network_itself(self):
        """取数**只经过传进来的 source**——这一页不自己 new 一个通道。

        另开一条路的话，"界面上看到的行情"和"回测真正用的行情"会是两份东西，
        而它们只会在某天悄悄分叉。
        """
        source = _FakeSource({"sh000001": _frame()})
        market.build(source, _panel("国内指数"), "sh000001", *_window())
        assert len(source.calls) == 1


def _window():
    return market.window(AS_OF)
