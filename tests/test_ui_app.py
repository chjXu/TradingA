"""界面冒烟测试。

## 这个文件**不提供任何保证**，要知道这件事

`importorskip("streamlit")` 是模块级的：streamlit 装不上时整个文件
永远绿着跳过。真正的保证在 `tests/test_ui_runner.py`（不依赖 streamlit）
和 `tests/test_ui_schema.py`。

## 现在测什么

侧栏只剩**一级导航**（行情 / 交易 / 工具 / 量化），主区写一句占位——
所以这里测的就是这两件事：四个按钮在不在、点了高亮跟不跟得上、主区说的是
不是选中那一格。

★ 「配置 → 运行 → 看结果」那条端到端路径（71 条里的 60 多条：指标卡、
失败渲染、扫描载入、浏览页、名字翻译……）**随配置面板一起摘下来了**。
摘的不是能力，是"渲染出来"这一步——面板挂回去时把它们一起
`git checkout 0857091 -- tests/test_ui_app.py` 取回。

## 两个坑

* **`AppTest.from_file` 默认 3 秒超时**。一次真实回测要几秒到几十秒，
  超时抛的是 `TimeoutError`，看起来和"app 崩了"一模一样。所以显式传
  `default_timeout`。
* **每次 `at.run()` 都是完整重跑脚本**。
"""

from __future__ import annotations

import base64
import inspect
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

st = pytest.importorskip("streamlit", reason="UI 是可选依赖，见 requirements-ui.txt")
from streamlit.proto.LabelVisibility_pb2 import LabelVisibility   # noqa: E402
from streamlit.testing.v1 import AppTest   # noqa: E402

import quant.ui.runner as runner            # noqa: E402
from quant.ui import app                    # noqa: E402
from quant.exceptions import NoDataError    # noqa: E402
from quant.report.figures import (      # noqa: E402
    BOLL_COLORS,
    DOWN_COLOR,
    MA_COLORS,
    UP_COLOR,
)
from quant.ui import keys, market, views, widgets   # noqa: E402
from quant.ui.market import MA_WINDOWS, VOLUME_MA_WINDOWS   # noqa: E402
from quant.ui.presets import (              # noqa: E402
    MARKET_FQTS,
    MARKET_PANELS,
    MARKET_PERIOD_DEFAULT,
    MARKET_PERIODS,
    NAV_DEFAULT,
    NAV_SECTIONS,
    OVERLAY_BOLL,
    OVERLAY_DEFAULT,
    OVERLAYS,
)

APP = str(Path(__file__).resolve().parent.parent / "quant" / "ui" / "app.py")

#: 一次真实回测远超默认的 3 秒。
TIMEOUT = 180


def _app() -> AppTest:
    return AppTest.from_file(APP, default_timeout=TIMEOUT)


def _plain_array(payload):
    """plotly 序列化出来的数组 → `numpy` 数组。

    ★ **短的走列表，长的走 base64 块**：200 个点的 `y` 在 `proto.spec` 里是
      `{"dtype": "float64", "bdata": "..."}`，直接 `payload[-1]` 会 `KeyError`。
      那个错的**长相**很像"数据丢了"（键都没有），其实一个点都没少——踩过一次，
      所以这里统一转一道。
    """
    if isinstance(payload, dict) and "bdata" in payload:
        return np.frombuffer(base64.b64decode(payload["bdata"]),
                             dtype=payload["dtype"])
    return np.asarray(payload, dtype=float)


def _nav_button(at: AppTest, section: str):
    """按 key 取一级导航里某一格的按钮。

    绝不用 `at.button[0]`：按钮的下标会随渲染分支变化，而按下标取会取到
    别的控件——测试于是在测一件别的事，而且**不会报错**。
    """
    wanted = keys.nav_key(section)
    matches = [b for b in at.button if b.key == wanted]
    assert len(matches) == 1, \
        f"「{section}」应当恰好有一个按钮，实际 {[b.key for b in at.button]}"
    return matches[0]


# --------------------------------------------------------------------------- 离线

class _FakeSource:
    """**假的行情通道**。只实现 `get_bars` —— 行情页要的就是这一个。"""

    name = "fake"

    def __init__(self, broken: set[str] | None = None) -> None:
        self.broken = broken or set()
        self.calls: list[tuple[str, int]] = []
        #: 每次请求的**区间**。`calls` 只记代码与口径（"谁被问了"、"切换后有没有
        #: 重取"读的是它），这一条是给"换了下拉真的换了取数窗口"用的。
        self.windows: list[tuple[str, object, object]] = []

    def get_bars(self, code, start=None, end=None, freq="d", fqt=1):
        self.calls.append((code, int(fqt)))
        self.windows.append((code, start, end))
        if code in self.broken:
            raise NoDataError(f"没有 {code} 的行情")
        # ★ 长度**必须超过默认视野**（三个月）：行情页打开时只显示最后一截，
        #   而"最后一截"要落在数据**里面**，不然夹取那条（`market.view_window`）
        #   会把起点拉回第一根，于是"默认三个月"这件事就测不出来了。
        index = pd.bdate_range(end="2026-09-16", periods=200)
        # ★ 涨跌**都要有**：成交量那排柱子的颜色按当根 K 线的方向取，若开收
        #   恒等（或只涨不跌），"按方向着色"这件事就测不出来。
        step = np.arange(len(index))
        base = np.linspace(100.0, 120.0, len(index))
        close = base + 2.0 * np.sin(step)
        open_ = base + 2.0 * np.sin(step - 1.0)
        return pd.DataFrame(
            {"open": open_,
             "high": np.maximum(open_, close) + 1.0,
             "low": np.minimum(open_, close) - 1.0,
             "close": close, "volume": np.full(len(index), 1e6)},
            index=index,
        )


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """把行情页的取数换成假的。

    ★ **autouse**：一个"点开行情"的用例没写这个参数就发得出网，而联网测试在
    这台机器上的失败方式是**超时**——看起来跟"页面崩了"一模一样。默认离线，
    要用假通道就按名字把它要进来（`test_ui_browse.py` 是同一个做法）。

    ★ 注入点是 `runner.real_cache()`——它本来就是全仓库**唯一**构造数据源的
    函数（`build_source` 也走它），所以这里不需要为测试开任何后门。
    """
    source = _FakeSource()
    monkeypatch.setattr(runner, "real_cache", lambda: source)
    return source


class TestStartup:

    def test_the_app_starts_without_raising(self):
        at = _app().run()
        assert not at.exception, [str(e) for e in at.exception]

    def test_the_sidebar_has_nothing_but_the_four_buttons(self):
        """★ 侧栏现在**只有**那四个按钮。

        配置面板（模式 / 标的 / 策略 / 区间 / 基准 / 运行）是**故意**摘下来
        的，不是忘了渲染——所以这条断言是"删干净了"的守卫：面板哪天挂回来，
        它会转红，提醒你把它改成"该在的都在"。
        """
        at = _app().run()
        assert [b.key for b in at.sidebar.button] == \
            [keys.nav_key(s) for s in NAV_SECTIONS]

        for kind in (at.radio, at.selectbox, at.text_input, at.number_input,
                     at.date_input, at.multiselect):
            assert not kind, f"配置控件应当都摘掉了，还剩 {kind}"

    def test_the_main_area_names_the_current_section(self):
        """主区必须点出**是哪一格**没内容——不然分不清"还没做"和"坏了"。

        ★ 读 `at.main.title` 而不是 `at.title`：侧栏自己也有一个
        `st.title("量化回测")`，`at.title` 会把两个都收进来。
        """
        at = _app().run()
        assert [t.value for t in at.main.title] == [NAV_DEFAULT]
        assert any(NAV_DEFAULT in info.value for info in at.main.info), \
            [info.value for info in at.main.info]


class TestTheFirstLevelNav:
    """一级导航：行情 / 交易 / 工具 / 量化。

    ★ 这一层**现在只是壳**：点它只换高亮和主区那一句占位，没有真的内容。
    所以"点了别的分区不该改变别的东西"是被测的行为，不是"还没写的测试"。
    """

    def test_the_four_sections_are_there_in_one_column_with_icons(self):
        at = _app().run()
        nav = [_nav_button(at, section) for section in NAV_SECTIONS]
        assert [b.label for b in nav] == list(NAV_SECTIONS)

        # ★ 「一列」这件事只能这样断言：元素树是按**父块**铺开的，两列时
        #   顺序会变成 行情 / 工具 / 交易 / 量化（左列两个在前）。所以
        #   "顺序 == 声明顺序"就等于"没有分列"。
        assert [b.key for b in at.sidebar.button] == \
            [keys.nav_key(s) for s in NAV_SECTIONS]

        # ★ AppTest 的 `Button` 元素只暴露 label / help / value——图标和 primary
        #   都在 proto 上，所以这里读 `proto`。
        assert all(b.proto.icon.startswith(":material/") for b in nav)
        assert len({b.proto.icon for b in nav}) == len(NAV_SECTIONS), \
            "四个分区各自一个图标，不能有两个共用一个"
        assert all(b.help for b in nav), "每个分区都要有一句说明"

    def test_the_default_section_is_quant(self):
        """默认停在「量化」——默认项该指向应用自己的用途，不是列表的第一项。"""
        at = _app().run()
        assert NAV_DEFAULT == "量化"
        assert at.session_state[keys.NAV] == NAV_DEFAULT
        assert _nav_button(at, "量化").proto.type == "primary"
        others = {_nav_button(at, s).proto.type for s in NAV_SECTIONS if s != "量化"}
        assert others == {"secondary"}, f"只有选中的那个是蓝底，实际 {others}"

    def test_clicking_a_section_moves_the_highlight(self):
        at = _app().run()
        _nav_button(at, "行情").click().run()

        assert not at.exception, [str(e) for e in at.exception]
        assert at.session_state[keys.NAV] == "行情"
        assert _nav_button(at, "行情").proto.type == "primary"
        assert _nav_button(at, "量化").proto.type == "secondary"

    def test_clicking_a_section_moves_the_main_area_too(self):
        """高亮和主区**必须一起走**：只有一个动了就是接线断了。"""
        at = _app().run()
        _nav_button(at, "工具").click().run()
        assert [t.value for t in at.main.title] == ["工具"]
        assert widgets.nav_blurb("工具") in [i.value for i in at.main.info][0]

    def test_the_highlight_survives_the_next_run(self):
        """★ 高亮必须**跨轮**活着——这正是选中态要存进 `session_state` 而不是
        用 `st.button` 返回值的原因：按钮的返回值下一轮就是 False。
        """
        at = _app().run()
        _nav_button(at, "工具").click().run()
        at.run()                      # 再跑一轮，中间没有任何点击
        assert _nav_button(at, "工具").proto.type == "primary"
        assert [t.value for t in at.main.title] == ["工具"]

    def test_every_section_has_a_line_in_the_widget_table(self):
        """`presets.NAV_SECTIONS` 和 `widgets._NAV_STYLE` 必须一一对应。

        只加一边会在渲染时 `KeyError`——响的，不是静默的，但那已经是一屏
        traceback 了；在这里挡下更省事。
        """
        assert set(widgets._NAV_STYLE) == set(NAV_SECTIONS)


class TestNoDeprecationNoise:
    """★ Streamlit 的废弃告警**只往 stderr 打**，界面上看不见、测试也不红。

    实测：`use_container_width=True` 在 1.63 上仍然能用，但每次渲染都吐一条
    "will be removed after 2025-12-31"——而今天是 2026-09，早就过期了。
    十几条告警把真正的报错淹在中间，等于把 stderr 变成不可读的。

    这条测试把它变成可见的：渲染 + 点一次导航，断言没往 stderr 写废弃告警。
    """

    def test_a_full_render_writes_no_deprecation_warning(self, capsys):
        at = _app().run()
        _nav_button(at, "行情").click().run()
        assert not at.exception

        stderr = capsys.readouterr().err
        # `missing ScriptRunContext` 是 AppTest 在裸模式下必然出现的噪声，
        # 与我们自己的用法无关，剔掉。
        lines = [line for line in stderr.splitlines()
                 if "deprecat" in line.lower()
                 and "ScriptRunContext" not in line]
        assert not lines, "\n".join(lines)


class TestTheMarketPage:
    """行情：四个区域各一张 K 线，每格一个选标的的下拉。

    ★ 深的那一层（区间怎么算、取不到时说什么、哪些异常不该被吞）在
    `tests/test_ui_market.py`——那个文件不依赖 streamlit。这里只测
    "接上线了没有"。
    """

    def test_it_draws_one_chart_per_panel(self, offline):
        at = _app().run()
        _nav_button(at, "行情").click().run()

        assert not at.exception, [str(e) for e in at.exception]
        assert [t.value for t in at.main.title] == ["行情"]
        assert len(at.get("plotly_chart")) == len(MARKET_PANELS) == 4
        assert not at.main.image, \
            "这一页要的是可缩放的图，静态 PNG（`st.pyplot`）不该再出现"

    def test_the_chart_is_a_candlestick_that_can_zoom_and_move(self, offline):
        """★ 缩放 / 拖动**写在图本身上**，不是写在"以后要支持"的注释里。

        三样东西一起钉：①滚轮缩放（plotly **默认是关的**，不显式打开就没有）；
        ②拖动是**移动**而不是框选（`dragmode="pan"`，plotly 出厂是
        `zoom`）；③画的是 `candlestick`，不是折线。

        ★ 红涨绿跌也在这里钉。plotly 的出厂配色是**绿涨红跌**，与 A 股
        惯例相反——只改一半（比如只给 `line.color`）会让另一半保持出厂色，
        那种图看着很正常，但每根蜡烛都在说反话。
        """
        at = _app().run()
        _nav_button(at, "行情").click().run()

        for chart in at.get("plotly_chart"):
            spec = json.loads(chart.proto.spec)
            layout = spec["layout"]
            candle = spec["data"][0]

            assert candle["type"] == "candlestick"
            assert candle["increasing"]["line"]["color"] == UP_COLOR
            assert candle["decreasing"]["line"]["color"] == DOWN_COLOR
            assert layout["dragmode"] == "pan"
            assert json.loads(chart.proto.config)["scrollZoom"] is True

    def test_the_volume_is_under_the_candles_and_the_slider_is_gone(self, offline):
        """★ K 线下面那一块是**成交量**，不是那条能拖的 rangeslider。

        两件事一起钉，因为它们是同一块地方：柱子必须在，滑块必须不在。
        只钉其中一个的话，"把 rangeslider 打开"会让两者同时成立——
        图看着正常，只是成交量被挤掉了。

        ★ 柱子的颜色按当根 K 线的方向（收 ≥ 开用涨色），和上面的蜡烛同一个
        判据：成交量只有大小没有方向，一排灰柱子读不出"放量上涨还是放量下跌"。

        ★ 滑块那条断言**必须钉显式的 `False`**，不能只钉"不是 True"：
        plotly 前端**自己**会给蜡烛图要一条 rangeslider（plotly.js 里
        `_requestRangeslider[xaxis] = true`，就在 candlestick / ohlc 的
        defaults 里），所以 `layout` 里**不写**它，前端照样画一条出来。
        老写法 `not layout["xaxis"].get("rangeslider", {}).get("visible", False)`
        在"我们一个字都没写"时是**通过**的——它测的是一个假的东西。
        """
        at = _app().run()
        _nav_button(at, "行情").click().run()

        for chart in at.get("plotly_chart"):
            spec = json.loads(chart.proto.spec)
            layout = spec["layout"]
            traces = spec["data"]

            assert traces[0]["type"] == "candlestick", "第一格是 K 线"

            # ★ 桩子在第几根**不能数死**：蜡烛 1 根 + 价格均线 `MA_WINDOWS`
            #   根，后面才是成交量（柱子 + 量均线）。写死下标的话，下次动
            #   任一张窗口表都会让这条测试指着别人——而它看着还是通过的。
            volume = traces[1 + len(MA_WINDOWS)]
            assert volume["type"] == "bar", "K 线下面那一格该是成交量"

            assert volume["y"], "成交量那一格不能是空的"
            assert set(volume["marker"]["color"]) <= {UP_COLOR, DOWN_COLOR}
            # 涨跌都出现过才算真的按方向着色（全是一个颜色的话，
            # `set(...) <= {...}` 照样成立）。
            assert set(volume["marker"]["color"]) == {UP_COLOR, DOWN_COLOR}

            for axis in ("xaxis", "xaxis2"):
                assert layout[axis]["rangeslider"]["visible"] is False, \
                    f"{axis} 没把 rangeslider 显式关掉——前端会给蜡烛图自己配一条"
            # 两块共用一条横轴：下面那格跟着上面那格一起缩放 / 平移。
            assert traces[0]["xaxis"] == "x"
            assert volume["xaxis"] == "x2"
            # ★ 成交量那格的 y **不给缩放**：滚轮缩放时两条轴会一起被拉，
            #   成交量被拉成一条直线之后就没法看了。
            assert layout["yaxis2"]["fixedrange"] is True
            # ★ 悬停**不弹汇总框**。`hovermode="x unified"` 会把当天的开高低收
            #   + 成交量列成一块浮层，而浮层贴在**被悬停那一格的顶部**——鼠标
            #   扫到成交量上时，它正好压在成交量上面。所以这里要的是"没有"：
            #   值必须是 `False`，不是 `"x unified"`（也不是缺省值 `"closest"`
            #   ——那照样弹，只是弹得小一点）。
            assert layout["hovermode"] is False

    def test_the_moving_averages_ride_along_in_the_candle_pane(self, offline):
        """★ 均线叠在 **K 线那格**，是 `scatter`，颜色和浏览页**同一张表**。

        四条一起钉：在不在、在哪一格、叫什么（图例里的 `MA5`）、什么颜色。
        颜色那一条不是形式主义——两张 K 线各画一套色号的话，同一个窗口
        在浏览页一个蓝、行情页一个绿，用户来回看会以为有一张画错了。
        """
        at = _app().run()
        _nav_button(at, "行情").click().run()

        for chart in at.get("plotly_chart"):
            traces = json.loads(chart.proto.spec)["data"]
            # 第一根是蜡烛，紧跟着的 `len(MA_WINDOWS)` 根是价格均线，
            # 再往后是成交量那一块（柱子 + 量均线）——所以**不能**写 `[1:-1]`。
            mas = traces[1:1 + len(MA_WINDOWS)]
            assert [t["type"] for t in mas] == ["scatter"] * len(MA_WINDOWS)
            assert [t["name"] for t in mas] == [f"MA{w}" for w in MA_WINDOWS]
            assert [t["line"]["color"] for t in mas] == \
                [MA_COLORS[w] for w in MA_WINDOWS]
            assert all(t["xaxis"] == "x" for t in mas), "均线画到成交量那格去了"
            # ★ 均线和蜡烛**一样长**——算的是**取回的那一整帧**，不是图上显示的
            #   那三个月。★ 这一条是"算错了那一段"在图上唯一的探测器：在视野
            #   那一段上算的话，均线会**短一截**、而且从视野开头再空 19 个点，
            #   图上表现为"均线从中间才开始"，**不报错**，看着还像是那只标的
            #   本来就该从那儿开始。
            # ★ 蜡烛那根用的是 `close`，**不是** `y`（`go.Candlestick` 是四个
            #   独立字段），所以这里读的是 `close`。
            candle = _plain_array(traces[0]["close"])
            assert all(len(_plain_array(t["y"])) == len(candle) for t in mas), \
                "均线不是在取回的那一整帧上算的"
            # ★ 空点**恰好**是预热的那 `w-1` 个：预热只从**取回帧的第一根**
            #   数起（`tests/test_ui_market.py::TestTheMovingAverages` 钉的是
            #   函数本身，这一条钉的是调用它的地方）。
            assert [int(np.isnan(_plain_array(t["y"])).sum()) for t in mas] == \
                [w - 1 for w in MA_WINDOWS]

    def test_the_volume_moving_averages_ride_in_the_volume_pane(self, offline):
        """★ 量均线叠在**成交量那格**（不是 K 线那格），且排在柱子**后面**。

        ★ 顺序这条不是排版癖好：同一格里**后面的 trace 画在上面**，量均线排到
          柱子前面就是整条线被柱子盖住——数据全对，图上什么都看不见，而
          "看不见"和"还没画"在屏幕上分不出来。
        ★ 颜色引的还是 `MA_COLORS`，**和价格那几条同窗口的线同色**——这是
          故意的，和东财不一样（那一页价、量各一套色号）。★ 而且这条现在是
          那三条线**唯一的身份**：图例删了、量均线那行读数也删了（都是
          用户 2026-09-18 点名），认得出"哪条是 MA5"就靠它和价格那格的 MA5
          同色——所以下面那条颜色断言不是形式主义，它钉的是**这些线还认不认得出来**。
        ★ 空点**恰好**是 `w-1` 个：和价格均线一样在**取回的整帧**上算，
          不是只算图上那一段（算错了的话均线会短一截、且从视野开头再空
          `w-1` 个点，图上看着像"这只标的的量均线本来就该从那儿开始"）。
        """
        at = _app().run()
        _nav_button(at, "行情").click().run()

        for chart in at.get("plotly_chart"):
            traces = json.loads(chart.proto.spec)["data"]
            bar_at = 1 + len(MA_WINDOWS)
            assert traces[bar_at]["type"] == "bar", "成交量柱子不在该在的位置"
            vmas = traces[bar_at + 1:]
            assert [t["type"] for t in vmas] == ["scatter"] * len(VOLUME_MA_WINDOWS)
            assert [t["name"] for t in vmas] == \
                [f"量MA{w}" for w in VOLUME_MA_WINDOWS]
            assert [t["line"]["color"] for t in vmas] == \
                [MA_COLORS[w] for w in VOLUME_MA_WINDOWS]
            assert all(t["xaxis"] == "x2" for t in vmas), "量均线画到 K 线那格去了"
            bars = _plain_array(traces[bar_at]["y"])
            assert all(len(_plain_array(t["y"])) == len(bars) for t in vmas), \
                "量均线不是在取回的那一整帧上算的"
            assert [int(np.isnan(_plain_array(t["y"])).sum()) for t in vmas] == \
                [w - 1 for w in VOLUME_MA_WINDOWS]

    def test_the_volume_ma_readout_row_is_gone(self, offline):
        """★ 图上方**只有价格均线那一行**：量均线那行读数删掉了。

        用户 2026-09-18 看着页面点名的（"成交量 MA5 … MA10 … MA20 … 删除"），
        和报价行同一轮。★ **删的是页面上那一行**，不是 `market.volume_ma_readout`
        / `_volume`——那一套**留着、仍有单测**（`tests/test_ui_market.py::
        TestTheVolumeMa`），是"这个数是什么量纲"的载体（见那个函数的 ★）。
        **图上那三条量均线照旧**，这一条不碰它们。

        ★ 探针和报价行那条同一个套路：`q-vma` 那个 class 万一被挂回来、
          以及那几段文案本身（只钉 class 的话，换个类名就绕过去了）。
          `_CSS` 也要一起掐掉——那一行的 **`.q-vma` 规则连同注释一起删了**，
          而注释里正写着「成交量均线」这几个字（屏幕上一个字都不显示）。
        """
        at = _app().run()
        _nav_button(at, "行情").click().run()

        assert not self._readouts(at, "q-vma"), "量均线读数行又被挂回来了"
        visible = [re.sub(r"<style>.*?</style>", "", str(m.value), flags=re.S)
                   for m in at.get("markdown")]
        assert "成交量" not in " ".join(visible), \
            "页面上冒出了「成交量」——那一行读数又回来了？"

    def test_the_volume_lines_are_still_there_without_their_readout(self, offline):
        """★ 删掉读数行**没有**把图上的量均线一起删掉。

        ★ 这两件事在页面上是分开的（一行 markdown vs 三条 trace），但改的
          时候很容易一起端掉——而"三条线没了"和"三条线被柱子盖住了"在屏幕上
          长得一样，都是看不见。所以删完读数行要有人钉一下线还在。
        """
        at = _app().run()
        _nav_button(at, "行情").click().run()

        for chart in at.get("plotly_chart"):
            traces = json.loads(chart.proto.spec)["data"]
            vmas = traces[2 + len(MA_WINDOWS):]
            assert [t["name"] for t in vmas] == \
                [f"量MA{w}" for w in VOLUME_MA_WINDOWS]

    def test_every_trace_shares_one_x(self, offline):
        """★ 五条 trace（蜡烛 / 三条均线 / 成交量）必须**共用同一个 x**。

        分类轴的类别表是按"出现的先后"收集的：其中一条换了写法（时间戳
        换成字符串、或者各自拿自己的 index），前端就编出**两份**类别表，
        两条线在图上**错位**——不报错，只是均线整体挪了半根，看着像是那只
        标的的均线本来就算得偏。
        """
        at = _app().run()
        _nav_button(at, "行情").click().run()

        for chart in at.get("plotly_chart"):
            traces = json.loads(chart.proto.spec)["data"]
            assert len(traces) == 2 + len(MA_WINDOWS) + len(VOLUME_MA_WINDOWS)
            candle_x = traces[0]["x"]
            assert candle_x, "蜡烛没有 x"
            for trace in traces[1:]:
                assert trace["x"] == candle_x, f"{trace['name']} 的 x 和别人不一样"

    def test_every_box_has_its_own_period_control(self, offline):
        """★ 「周期」在**每个框里面**，四格各有各的。

        这是用户点名要的位置：周期是"这张图"的属性，和"这张图画的是哪只标的"
        是同一层的东西；摆在页头会让人以为它只作用于某一张图。

        ★ 四个是同轮渲染的**四个**控件，所以 key 必须含区域名
          （`keys.period_key`）——共用一个 key 直接白屏，而含下标会在增删区域
          时把选择静默挪到别的那一格头上。
        ★ 标签**收起来**：框里紧挨着上面的标的下拉，两个都摊开就是四行控件挤
          一格；但也不能删掉 label，那样读屏软件念不出来。
        """
        at = _app().run()
        _nav_button(at, "行情").click().run()

        boxes = [r for r in at.radio if r.key.startswith(keys.MARKET_PERIOD + "_")]
        assert len(boxes) == len(MARKET_PANELS) == 4, "每格该有一个周期控件"
        for panel, box in zip(MARKET_PANELS, boxes):
            assert box.key == keys.period_key(panel.title)
            assert box.value == MARKET_PERIOD_DEFAULT
            assert list(box.options) == [p.label for p in MARKET_PERIODS]
            assert box.proto.label_visibility.value == LabelVisibility.COLLAPSED
        assert not [s for s in at.selectbox if "周期" in str(s.label)], \
            "周期不该是页级的那个下拉了"

    def test_the_boxes_are_inside_the_wireframe_not_above_it(self, offline):
        """★ 周期控件**落在框里**（那个带边框的列），不是在页头。

        这条是上面那条的**位置**版本——上面只证明"有四个"，四个都摆在页头
        也能满足它。这里读元素树：控件要么在带边框的列里，要么不在。
        """
        at = _app().run()
        _nav_button(at, "行情").click().run()

        def keys_under(node):
            """`node` 底下**所有层**带 key 的控件。★ 必须递归：那三个控件现在在
            框里面**还套着一层**（`widgets.market_controls` 把它们并排成一行，
            用的是内层 `st.columns`），只看直接子节点就会漏掉它们
            ——而那正好是这条测试要防的"控件搬到页头去了"的**假红**。"""
            found: set[str] = set()
            # ★ 叶子节点（`st.markdown` 那些）**没有** `children` 属性，取它会
            #   掉到 `__getattr__` 里再抛 `AttributeError`——所以要用 `getattr`
            #   兜一下，不能直接 `.children`。
            for child in (getattr(node, "children", None) or {}).values():
                key = getattr(child, "key", None)
                if key:
                    found.add(key)
                found |= keys_under(child)
            return found

        inside = set().union(*[keys_under(c) for c in at.get("column")
                               if c.proto.show_border])
        for panel in MARKET_PANELS:
            assert keys.period_key(panel.title) in inside, \
                f"「{panel.title}」的周期控件不在框里"

    def test_every_box_has_its_own_overlay_control(self, offline):
        """★ 「均线 / 布林线」在**每个框里面**，四格各有各的，和「周期」并排。

        ★ 二选一的**下拉**，不是复选框也不是横排 radio：两套一起画就是十一条线
          挤在一格里；而形状是用户 2026-09-18 第二次点名要的——东财 K 线页那一格
          本来就是「均线 ▾」一个按钮，点开再选，所以这边就是 `selectbox`。
        ★ **`radio` 里一个都不该有**：形状改回横排的话这条当场红——那正是要防的
          "看着改好了一个字，其实没改"（`at.selectbox` 里找不到时下面这条会红）。
        ★ key 含**区域名**（`keys.overlay_key`）——和 `period_key` 同一条规矩：
          四格是同轮渲染的四个控件，共用一个 key 直接白屏。
        """
        at = _app().run()
        _nav_button(at, "行情").click().run()

        boxes = [s for s in at.selectbox
                 if s.key.startswith(keys.MARKET_OVERLAY + "_")]
        assert len(boxes) == len(MARKET_PANELS) == 4, "每格该有一个叠线控件"
        assert not [r for r in at.radio
                    if r.key.startswith(keys.MARKET_OVERLAY + "_")], \
            "叠线退回横排 radio 了——用户要的是东财那个下拉"
        for panel, box in zip(MARKET_PANELS, boxes):
            assert box.key == keys.overlay_key(panel.title)
            assert box.value == OVERLAY_DEFAULT
            assert list(box.options) == list(OVERLAYS)
            assert box.proto.label_visibility.value == LabelVisibility.COLLAPSED
        # ★ 收标签是"框里挤"，删标签是"读屏软件念不出来"——两回事，见
        #   `widgets.market_overlay`。这里顺带钉住 name 还在。
        assert boxes[0].label == "叠线"

    def test_choosing_bollinger_redraws_only_that_box(self, offline):
        """★ 把**某一格**切成布林线：那一格换成三条轨，另三格照旧是五条均线。

        断的是三件事，缺一件都可能是"看着切了其实没切"：
        ①那一格图上多了三条 `BOLL-*` 的 trace、五条均线**一条都不剩**；
        ②那一行读数换成了「上轨 / 中轨 / 下轨」，颜色走 `BOLL_COLORS`；
        ③**另外三格**一动没动（图上还是五条均线、读数还是 MA5…）。

        ★ ③ 是真正的反面：叠线要是被提到了循环外面（四格共用一个选择），
          改一格会把四格一起换掉——图上看只是"都变了"，不报错。

        ★ 图上的 trace 名和读数那行**一起**断：只改一半（图换了读数没换）的话，
          读数里那串数字和图上的线**对不上**，而两边各自看着都正常。
        """
        at = _app().run()
        _nav_button(at, "行情").click().run()

        panel = next(p for p in MARKET_PANELS if p.title == "美股指数")
        at.selectbox(key=keys.overlay_key(panel.title)).set_value(OVERLAY_BOLL).run()

        charts = {p.title: json.loads(c.proto.spec)
                  for p, c in zip(MARKET_PANELS, at.get("plotly_chart"))}
        switched = charts[panel.title]
        names = [t.get("name") for t in switched["data"]]
        assert names[1:4] == ["BOLL-upper", "BOLL-mid", "BOLL-lower"], \
            f"切了布林线，蜡烛后面那三条却是 {names[1:4]}"
        assert not [n for n in names if str(n).startswith("MA")], \
            "布林线和均线一起画了——二选一的意义就是这个"
        # 成交量那三条量均线**照旧**：叠线管的是价格那格，和它无关。
        # ★ 下标跟着换：布林线是三条、均线是五条，柱子从第 6 位挪到第 4 位。
        assert names[4] == "成交量", f"蜡烛后面该轮到成交量柱子，却是 {names[4]!r}"
        assert names[5:] == [f"量MA{w}" for w in VOLUME_MA_WINDOWS], \
            f"量均线被带走了：{names[5:]}"
        for trace in switched["data"]:
            if str(trace["name"]).startswith("BOLL-"):
                assert trace["line"]["color"] == BOLL_COLORS[trace["name"][5:]], \
                    f"{trace['name']} 的颜色不是 BOLL_COLORS 里的"
                assert trace.get("showlegend", True) is False, \
                    "新 trace 会把图例整个带回来"

        # 另三格：还是五条均线、一行 MA 读数。
        for other in MARKET_PANELS:
            if other.title == panel.title:
                continue
            assert [t.get("name") for t in charts[other.title]["data"]][1:6] == \
                [f"MA{w}" for w in MA_WINDOWS], f"「{other.title}」被连坐了"

        rows = dict(zip([p.title for p in MARKET_PANELS],
                        self._readouts(at, "q-lines")))
        assert len(rows) == 4
        points = market.boll_readout(offline.get_bars(panel.choices[0][0]))
        for point in points:
            assert (f'color:{BOLL_COLORS[point.key]}">'
                    f"{point.label} {point.text}{point.arrow}") in rows[panel.title], \
                f"布林线的「{point.label}」没印出来或者颜色不对"
        for other in MARKET_PANELS:
            if other.title != panel.title:
                assert "上轨" not in rows[other.title], \
                    f"「{other.title}」那行读数被连坐了"

    def test_the_overlay_choice_does_not_change_what_is_fetched(self, offline):
        """★ 叠什么**不影响取数**：切到布林线，四格问出去的区间一个字都不变。

        「怎么看」和「取多少」是两回事（`market.build` 的 ★）：布林线要的预热
        和 MA20 一样长，凑巧不用改 `lookback_years`——但那是**凑巧**，不是这条
        断言想说的。它想说的是"别为了叠线去动取数"。
        """
        at = _app().run()
        _nav_button(at, "行情").click().run()
        before = list(offline.windows)

        at.selectbox(key=keys.overlay_key(MARKET_PANELS[0].title)) \
            .set_value(OVERLAY_BOLL).run()

        assert {(c, s, e) for c, s, e in offline.windows} == set(before), \
            "叠线不该改变取数窗口"

    def test_switching_one_box_period_asks_that_box_for_a_longer_window(self, offline):
        """★ 换**某一格**的周期，只有那一格改问更长的区间，另三格照旧。

        断的是"问出去的起点变了"，不是"图上多了一截"：后者要真数据，而真
        数据里"多了一截"和"那只标的就这么多"从图上分不出来。

        ★ 这条真正的用处在**反面**：周期要是被提到了循环外面（四格共用一个
          周期），四格会一起改问 5 年——那是这个控件从页头搬进框里之后最容易
          犯的错，而图上看只是"都变长了"，不报错。
        ★ 顺序也是个坑：控件必须在 `market.window()` **之前**渲染
          （`app._market_page`），否则改完要等下一轮才生效——现象是"点了没反应"。
        """
        at = _app().run()
        _nav_button(at, "行情").click().run()

        first = {(code, start, end) for code, start, end in offline.windows}
        assert len(first) == len(MARKET_PANELS), "开场四格各取各的"
        before = {code: start for code, start, _ in first}

        seen = len(offline.windows)
        panel = next(p for p in MARKET_PANELS if p.title == "美股指数")
        box = next(r for r in at.radio if r.key == keys.period_key(panel.title))
        box.set_value("周K").run()

        asked = [(code, start, end) for code, start, end in offline.windows[seen:]]
        assert asked, "换了周期之后一次数都没取——窗口算在控件前面了？"
        # 美股那一格问 5 年，另外三格还是 1 年。
        us = next(c for c in before if c.startswith("us"))
        weekly, daily = market.period_of("周K"), market.period_of("日K")
        assert {c for c, _, _ in asked} == set(before), "四格都该还在取数"
        for code, start, end in asked:
            period = weekly if code == us else daily
            assert start == pd.Timestamp(end) - pd.DateOffset(years=period.lookback_years), \
                f"{code} 问的窗口不对——周期被提到循环外面了？"
        # 周线比日线取得久，所以那一格的起点比原来**早**。
        switched = next(start for code, start, _ in asked if code == us)
        assert pd.Timestamp(before[us]) > pd.Timestamp(switched), "起点该往前挪"

    def test_switching_the_period_merges_the_bars_on_screen(self, offline):
        """★ 换成周线之后，图上真的**变成周线**了。

        两条一起钉：蜡烛少了一大截（合并生效），而且**均线跟着重算**（窗口数
        的是"根数"，所以周线上的 MA5 是 5 周）。只钉"变短了"是不够的——把
        蜡烛砍掉一半但不重算均线，图上看着也"变了"，但那根 MA5 是骗人的。
        """
        at = _app().run()
        _nav_button(at, "行情").click().run()

        def bars_and_ma(index):
            chart = at.get("plotly_chart")[index]
            traces = json.loads(chart.proto.spec)["data"]
            return (len(_plain_array(traces[0]["close"])),
                    [len(_plain_array(t["y"]))
                     for t in traces[1:1 + len(MA_WINDOWS)]])

        daily_bars, daily_ma = bars_and_ma(0)

        box = next(r for r in at.radio if r.key.startswith(keys.MARKET_PERIOD + "_"))
        box.set_value("周K").run()

        weekly_bars, weekly_ma = bars_and_ma(0)
        assert weekly_bars < daily_bars, "换成周线之后蜡烛没有变少"
        assert weekly_ma == [weekly_bars] * len(MA_WINDOWS), \
            "均线和蜡烛不一样长——均线是在日线上算的？"
        # 日线 200 根 → 周线约 40 根（假数据是 200 个交易日）。
        assert 30 <= weekly_bars <= 45, f"周线该是 40 来根，实际 {weekly_bars}"
        # ★ 只动了第一格：另外三格还是日线那 200 根。
        for index in (1, 2, 3):
            assert bars_and_ma(index)[0] == daily_bars, f"第 {index + 1} 格跟着变了"

    def test_the_chart_opens_on_the_last_three_months(self, offline):
        """默认视野：最近三个月（分类轴上是**序号**）。

        ★ 断言的是"屏幕上第一根"落在哪一天，不是写死两个序号：序号会随
        假数据源的构造变，而"打开时第一根是三个月前那一根"才是这条想说的事。
        也**不**断言"三个月以内的数据一个字都不画"——那是 plotly 的事。
        """
        at = _app().run()
        _nav_button(at, "行情").click().run()

        for chart in at.get("plotly_chart"):
            spec = json.loads(chart.proto.spec)
            layout = spec["layout"]
            # ★ 两块共用横轴之后，**被跟随的是下面那条**：`shared_xaxes=True`
            #   把 `matches` 挂在上面那条上（`xaxis.matches == "x2"`），写在
            #   上面那条的 `range` 会被它覆盖——不报错，只是一打开就是一年。
            #   所以"默认视野"这条断言必须对着**下面**那条，并且钉住匹配方向。
            assert layout["xaxis"]["matches"] == "x2"
            assert layout["xaxis2"]["type"] == "category", "横轴不是等距分类轴"
            xs = spec["data"][0]["x"]
            # ★ x 是 `%Y%m%d` 字符串，不是时间戳：分类轴的刻度标签就是类别名
            #   本身，传时间戳的话标签会是 `2026-09-16T00:00:00.000000000`。
            #   ★ 长度按 `views._MARKET_DATE_FORMAT` 算，不写死 8：写死的话
            #   改格式时这条会红，而它想说的其实是"不是时间戳"。
            width = len(pd.Timestamp("2026-09-17").strftime(views._MARKET_DATE_FORMAT))
            assert all(isinstance(v, str) and len(v) == width for v in xs), xs[:2]
            # ★ 日期**不带分隔符**（`20260917`，东方财富那一页的写法）：四个
            #   日期并排在半屏宽的一格里，那两条横占的地方是从 K 线上抠出来的。
            #   时间戳那串 `2026-09-16T00:00:00.000000000` 也含 `-`，所以这条
            #   同时也是"不是时间戳"的第二个探针。
            assert "-" not in xs[0], xs[0]
            start, end = layout["xaxis2"]["range"]
            # 序号是整数，而且末根就是**最后一根**（默认视野一直看到今天）
            assert (start, end) == (int(start), int(end))
            assert end == len(xs) - 1
            # 屏幕上第一根 ≈ 三个月前那一根（±一周，看节假日落在哪）
            visible = pd.to_datetime(xs[start], format=views._MARKET_DATE_FORMAT)
            assert abs((pd.Timestamp(xs[end]) - visible).days
                       - 92) < 10, f"默认视野第一根是 {visible:%Y-%m-%d}"

    def _readouts(self, at, css_class: str) -> list[str]:
        """页面上那行读数（`views.render_market_readout` 画的）。

        ★ 类名是 **`q-lines`**：原来是 `q-ma`，2026-09-18 加布林线那行改名了
          ——选布林线时这一行装的是「上轨 / 中轨 / 下轨」，叫 `q-ma` 就不对了
          （同 `LinePoint` 由 `MaPoint` 改名那条）。

        ★ `q-quote`（报价行：最新价 / 涨跌幅 / 开 高 低）**2026-09-18 删了**，
          所以这里只剩均线 / 布林线读数。报价那一套（`market.Quote` /
          `last_quote`）**留着、仍有单测**，见那个类的 ★ 记号。
        """
        return [str(m.value) for m in at.get("markdown")
                if f'class="{css_class}"' in str(m.value)]

    def test_the_quote_row_is_gone(self, offline):
        """★ 图上方**只剩均线读数那一行**：报价行（最新价 / 涨跌幅 / 开 高 低）没了。

        用户 2026-09-18 点名让删的（"3,875.60 / -0.41% / 开 … 删除"）。
        ★ 删掉的是**页面上那一行**，不是 `market.Quote` / `last_quote`——那两个
          还在、还有单测，是"口径跟着周期走"那条知识的载体（见 `Quote` 的 ★）。

        ★ 探针**两个都钉**：那个 `q-quote` 的 class（万一被挂回来）、
          以及那几句文案本身（只钉 class 的话，把整段 HTML 换个类名就绕过去了）。

        ★ 文案那条**要先掐掉 `_CSS`**：`app.py` 注入的那个 `<style>` 块是
          一个 markdown 元素，而它里面的**注释**正好写着"报价行：价格 /
          涨跌幅 / 开 高 低（2026-09-18 删了）"——那是给人看的说明，
          屏幕上一个字都不显示。不掐掉的话，探针量的就不是页面，而是
          注释写没写那几个词（第一次跑就是这么红的）。
        """
        at = _app().run()
        _nav_button(at, "行情").click().run()

        assert not self._readouts(at, "q-quote"), "报价行又被挂回来了"
        visible = [re.sub(r"<style>.*?</style>", "", str(m.value), flags=re.S)
                   for m in at.get("markdown")]
        text = " ".join(visible)
        for absent in ("涨跌幅", "换手", "成交额", "涨跌家数", "净流入"):
            assert absent not in text, f"页面上冒出了「{absent}」"

    def test_the_charts_have_no_legend(self, offline):
        """★ 图右边那列图例（`—— MA5` / `—— MA10` …）删掉了——用户 2026-09-18 点名要的。

        plotly 默认把它贴在图的**右边**，从半屏宽的一格里竖着抠走一条。
        「哪条是哪条」现在只说在图上方那行读数里（`render_market_readout`）——
        那是**唯一**一处。

        ★ **两条锁都要钉**：每条 trace 上的 `showlegend`（将来新加的 trace
          默认是 `True`，会把它整个带回来）和 layout 上的总开关（trace 越不过
          它）。只钉一条就是个"看着改好了其实没改"（和 rangeslider 那条同一个道理）。

        ★ 2026-09-18 加布林线时**顺手扩到这里**：布林线那三条是新 trace，
          "默认 `True`"说的正是它们——切一格过去，图例就整个回来了。
          所以下面也把叠线切一遍再断。
        """
        at = _app().run()
        _nav_button(at, "行情").click().run()
        at.selectbox(key=keys.overlay_key(MARKET_PANELS[0].title)) \
            .set_value(OVERLAY_BOLL).run()

        charts = at.get("plotly_chart")
        assert len(charts) == len(MARKET_PANELS)
        for chart in charts:
            spec = json.loads(chart.proto.spec)
            assert spec["layout"].get("showlegend") is False, "总开关没关"
            for trace in spec["data"]:
                assert trace.get("showlegend", True) is False, \
                    f"trace {trace.get('name')!r} 会把图例带回来"

    def test_every_box_shows_the_ma_readout_in_the_chart_colours(self, offline):
        """★ 均线读数用 `MA_COLORS`——和图上那五条线**同一张表**。

        两处各写一份色号的话，同一个 MA5 在图例里一个蓝、在读数里另一个蓝，
        用户来回看会以为有一张画错了（和 `UP_COLOR` 那条同一个理由）。
        """
        at = _app().run()
        _nav_button(at, "行情").click().run()

        rows = self._readouts(at, "q-lines")
        assert len(rows) == len(MARKET_PANELS) == 4, "每格该有一行均线读数"

        readout = market.ma_readout(
            offline.get_bars(MARKET_PANELS[0].choices[0][0]))
        for row in rows:
            for point in readout:
                assert (f'color:{MA_COLORS[point.key]}">'
                        f"{point.label} {point.text}{point.arrow}") in row, \
                    f"{point.label} 的读数或颜色不对"

    def test_the_ma_readout_shows_the_direction_arrow(self, offline):
        """★ 每条均线后面那个 `↑` / `↓`——和东方财富那一页一样。

        ★ 这条**只证"箭头到了页面上"**：往哪边指的判据在
          `tests/test_ui_market.py::TestTheMaDirection` 里，那边的手工数据
          上是什么斜率自己说了算。这里拿假源（一条带正弦的上升线）反过来
          断言方向的话，红绿取决于正弦落在哪个相位——那种测试下次会自己
          失效，而失效的样子是"看着挺对，其实什么都没验"。
        """
        at = _app().run()
        _nav_button(at, "行情").click().run()

        readout = market.ma_readout(
            offline.get_bars(MARKET_PANELS[0].choices[0][0]))
        assert any(p.arrow for p in readout), \
            "这帧假数据里没有一条均线在动——那箭头这件事就没法验了"
        for row in self._readouts(at, "q-lines"):
            for point in readout:
                assert f"{point.label} {point.text}{point.arrow}" in row, \
                    f"{point.label} 的箭头没画出来"

    def test_the_price_scale_is_inside_and_only_four_dates_below(self, offline):
        """★ 价格刻度画进图里、底部只要 4 个日期——都照东财那一页。

        ★ 刻度搬进图里之后左边那 38px 就还给蜡烛了，所以 `margin.l` 必须跟着
        变小：只改 `ticklabelposition` 的话左边会**白留一条**，不报错，只是
        四格并排时白白窄一截。
        """
        at = _app().run()
        _nav_button(at, "行情").click().run()

        for chart in at.get("plotly_chart"):
            layout = json.loads(chart.proto.spec)["layout"]
            assert layout["yaxis"]["ticklabelposition"] == "inside"
            assert layout["yaxis2"]["ticklabelposition"] == "inside"
            assert layout["xaxis2"]["nticks"] == 4, "底下的日期标签该只要 4 个"
            assert layout["margin"]["l"] <= 10, \
                "刻度搬进图里了，左边还留着那条空白"

    def test_the_overlay_row_pins_the_dropdown_to_a_fixed_width(self):
        """★ 叠线那一行的**左格**钉在 `widgets._OVERLAY_SELECT_WIDTH` 上。

        ★ 为什么要钉：这一格是"比例摆不下 → 换死像素"那次改动的落点
          （用户 2026-09-18："我这个UI的分辨率是不是没有自适应"，先前的
          `(1, 5)` 在 1440px 窗口下把「布林线」截成「布…」，而**截断不报错**）。
        ★ 而它靠的是**两个字符串碰头**：`app._CSS` 拿
          `st-key-<keys.MARKET_OVERLAY_ROW>` 这个类名找那一行。改 key 不改
          CSS、或者改 CSS 的像素数不改 `_OVERLAY_SELECT_WIDTH`，这条样式就
          **静默失效**——页面上只表现为"叠线那格又跟着窗口变宽变窄了"，
          窄下去还是截断。所以这里把三段拼在一处断言。
        """
        rule = re.search(
            r'\[class\*="st-key-([^"]+)"\][^{]*\{([^}]*)\}', app._CSS)
        assert rule, "`app._CSS` 里那条给叠线那行钉宽度的规则没了"
        # ★ 比的是**前缀**：真正的 key 是 `<前缀>_<区域名>`，而 CSS 那边
        #   要的正是"四个区域都算"（`class*=` 是包含匹配，`_` 收尾把
        #   `q_market_overlay_row` 和旧的那个 `q_market_overlay` 分开）。
        assert rule.group(1).startswith(f"{keys.MARKET_OVERLAY_ROW}_"), (
            f"样式表找的类名是 st-key-{rule.group(1)}，而 "
            f"`keys.MARKET_OVERLAY_ROW` 是 {keys.MARKET_OVERLAY_ROW}"
            f"——两边写岔了，这条样式就静默失效")
        assert f"{widgets._OVERLAY_SELECT_WIDTH}px" in rule.group(2), (
            f"CSS 里没有 {widgets._OVERLAY_SELECT_WIDTH}px：格子会和控件"
            f"（`market_overlay` 的 `width=`）不是一个宽度")

    def test_the_chart_height_follows_the_window(self, offline):
        """★ 图高**跟着窗口高矮**走（2026-09-18），不是画死在图里。

        ★ 为什么要钉：这件事**坏掉不报错**。`layout.height` 或
          `st.plotly_chart(height=<整数>)` 随便哪一个回来，图就在大屏上
          永远那么矮——页面看着完全正常，只是不再自适应。所以两头都要钉：
          **图里**不许有 `height`（服务端不知道窗口多高，写进去就是死数），
          **样式表**里那条规则必须用 `50vh` 算并且地板等于
          `views._MARKET_CHART_HEIGHT`（那个常量只剩"地板"这一个身份，
          两边写岔了就是"小窗口比原来还矮"或者"大窗口长不起来"）。
        """
        at = _app().run()
        _nav_button(at, "行情").click().run()

        for chart in at.get("plotly_chart"):
            layout = json.loads(chart.proto.spec)["layout"]
            assert "height" not in layout, \
                "layout.height 是死像素——写上去这一页就不再跟着窗口高了"

        rule = re.search(
            r'\[data-testid="stMain"\]\s*\[data-testid="stPlotlyChart"\]\s*\{([^}]*)\}',
            app._CSS)
        assert rule, "`app._CSS` 里那条图高规则没了"
        body = rule.group(1)
        assert "50vh" in body, "图高要按视口高算（一屏两排），不能是死数"
        assert f"clamp({views._MARKET_CHART_HEIGHT}px," in body, (
            f"CSS 的地板和 `views._MARKET_CHART_HEIGHT`"
            f"（{views._MARKET_CHART_HEIGHT}）对不上——两处要一起改")

    def test_the_controls_are_stacked_in_the_eastmoney_order(self, offline):
        """★ 框里三行，**顺序**就是东财那一页的顺序（用户 2026-09-18 点名"跟
        东财一样，将日周月年K线重新布局"）：

            ①整行的一排周期标签（日K / 周K / 月K / 年K）
            ②整行的选标的下拉
            ③「均线 ▾」+ 它右边那行读数

        ★ 这条钉的正是**顺序和"谁在里面"**：周期挪到下拉下面、或者叠线又跑回
          第二行，图上看着都"还是个能用的页面"，只有这里会红。
        ★ 读元素树：框里依次是 `Radio`（周期）、`Selectbox`（标的）、一个
          `Block`——那个 Block 是③那一行的 `st.columns`，**两**格：左边装叠线
          那个下拉、右边装读数。读数不是控件（没有 key），所以右边那格按
          "里面有没有 `.q-lines`"认。
        ★ ③ **外面还套着一层容器**（2026-09-18 起，`keys.overlay_row_key`）：
          它的唯一用处是给 `app._CSS` 一个类名，好把那一行的**左格**钉在
          96px 上（`st.columns` 的 spec 只收比例，比例在窄窗口下会把「布林线」
          截成「布…」）。所以那两格是**递归**找出来的——多一层少一层都不该让
          这条红，它钉的是"谁在哪一行、谁在哪一边"。★ 那层容器本身按
          `controls[2].key` 认（它的节点类型是 `flex_container`，`keys_under`
          只看**子节点**，量不到它自己）。
        ★ ①②**不是** `st.columns` 摆的（各占整行），所以框的直接子节点里
          看不到 Column——③ 底下才有一个。别按"有几个 Column"写。
        ★ 只看**前三个**子节点：框里还有图和说明（`plotly_chart` 在 `AppTest`
          里是 `UnknownElement`、说明是 `Caption`），它们排在控件后面——"控件
          在图上面"这件事就由这个顺序保证，不用另外断言。
        """
        at = _app().run()
        _nav_button(at, "行情").click().run()

        def keys_under(node):
            found = set()
            for child in (getattr(node, "children", None) or {}).values():
                key = getattr(child, "key", None)
                if key:
                    found.add(key)
                found |= keys_under(child)
            return found

        def columns_under(node):
            """`node` 底下**所有层**的列（同上，③外面那层容器要穿过去）。"""
            found = []
            for child in (getattr(node, "children", None) or {}).values():
                if type(child).__name__ == "Column":
                    found.append(child)
                found += columns_under(child)
            return found

        def has_readout(node):
            for child in (getattr(node, "children", None) or {}).values():
                if 'class="q-lines"' in str(getattr(child, "value", "")):
                    return True
                if has_readout(child):
                    return True
            return False

        boxes = [c for c in at.get("column") if c.proto.show_border]
        assert len(boxes) == len(MARKET_PANELS)
        for box, panel in zip(boxes, MARKET_PANELS):
            controls = list(box.children.values())[:3]
            kinds = [type(ch).__name__ for ch in controls]
            assert kinds == ["Radio", "Selectbox", "Block"], \
                f"「{panel.title}」框里的控件不是那三行：{kinds}"
            assert controls[0].key == keys.period_key(panel.title), \
                "第一行该是周期那一排标签"
            assert controls[1].key == keys.market_key(panel.title), \
                "第二行该是选标的的下拉"

            assert controls[2].key == keys.overlay_row_key(panel.title), \
                "③外面那层容器不见了——`app._CSS` 就靠它的类名给左格钉 96px"
            inner = columns_under(controls[2])
            assert len(inner) == 2, "第三行该是「叠线 + 读数」两格"
            assert keys.overlay_key(panel.title) in keys_under(inner[0]), \
                "叠线在下拉那一行的左边那格"
            assert has_readout(inner[1]), "读数该在叠线右边那格"
            assert not has_readout(inner[0]), "读数不该和叠线挤在同一格里"

    def test_every_panel_has_its_own_selectbox(self, offline):
        """★ 四格各一个**选标的**的下拉。

        所以这里按前缀过滤，不是列表全等：全等的话，页面上任何地方多一个
        selectbox 都会让这条红，而它想说的只是"四格各有一个、各自停在自己
        列表的第一项"。★ 周期那一排是 `radio`；叠线那个**也是** `selectbox`
        （2026-09-18 照东财改成下拉的），所以「页面上只有四个 selectbox」
        这句话早就不成立了——前缀过滤正是为了这个。
        """
        at = _app().run()
        _nav_button(at, "行情").click().run()

        panel_boxes = [s for s in at.selectbox
                       if s.key.startswith(keys.MARKET_SELECT + "_")]
        assert [s.key for s in panel_boxes] == \
            [keys.market_key(p.title) for p in MARKET_PANELS]
        # 每格默认停在自己列表的第一项。
        assert [s.value for s in panel_boxes] == \
            [p.choices[0][0] for p in MARKET_PANELS]

    def test_every_panel_sits_in_its_own_bordered_box(self, offline):
        """★ 四个区域**各有一个可见的框**，不是靠空白分开的。

        四张图并排、每格还有自己的下拉，没有框就分不清哪张图归哪个下拉。
        框是 `st.columns(border=True)` 画的，所以断言落在列的 `show_border`
        上——不是"页面上有 <div>"那种看不见的断言。
        """
        at = _app().run()
        _nav_button(at, "行情").click().run()

        columns = at.get("column")
        boxes = [c for c in columns if c.proto.show_border]
        assert len(boxes) == len(MARKET_PANELS) == 4

    def test_the_title_is_above_the_box_not_inside_it(self, offline):
        """★ 标题在**框上方**：它落在上面那一行**不带边框**的列里。

        两行同宽是这件事的全部实现方式，所以这里连"带标题的列 = 四个框"一起钉：
        哪一行的列数改了，标题就会错到别的框头上。
        ★ 按"这列里有没有标题"挑，而不是按"带不带边框"：周期那一排控件在
        **框里面**，页头没有第三种行了，但"无边框 = 标题行"这句话本来就不是
        这条测试想说的东西。
        """
        at = _app().run()
        _nav_button(at, "行情").click().run()

        columns = at.get("column")
        boxes = [c for c in columns if c.proto.show_border]
        tops = [c for c in columns if not c.proto.show_border]
        assert len(boxes) == len(MARKET_PANELS) == 4

        def headings(column):
            return [child.value for child in column.children.values()
                    if type(child).__name__ == "Markdown"
                    and str(child.value).startswith("#### ")]

        # ★ 不带边框的列**远不止四列**：每个框里还有一行「叠线 + 读数」也是
        #   无边框列（`widgets.market_overlay_row` 的 `st.columns`，2 个 × 4 个
        #   框 = 八列）。所以这里数的是**带标题的那些列**——"所有无边框列都恰好
        #   一个标题"这句话本来就不成立，也从来不是这条测试想说的东西。
        titled = [c for c in tops if headings(c)]
        assert len(titled) == len(MARKET_PANELS), "每个框上方恰好一个标题列"
        assert [len(headings(c)) for c in titled] == [1] * 4
        assert sum(len(headings(c)) for c in boxes) == 0, \
            "标题不该在框里——用户要的就是它在框外面"

    def test_the_selectbox_label_is_not_shown(self, offline):
        """★ 四个**区域**下拉上面不再印「看哪只」。

        标签是 `collapsed` 而不是删掉：删了就只剩一个读屏软件念不出来的
        控件。所以这条断言的是**看不见**，不是"没有 label"。

        ★ 周期那一排**相反**：它在框里紧挨着这个下拉，摊开标签就是四行控件
          挤一格——所以这条断言只看 `selectbox`，周期是 `radio`（见
          `widgets.market_period`）。★ 叠线那个下拉（2026-09-18 加的）也是
          `collapsed`，所以下面按**区域名前缀**过滤，不是"所有 selectbox"。
        """
        at = _app().run()
        _nav_button(at, "行情").click().run()

        panel_boxes = [s for s in at.selectbox
                       if s.key.startswith(keys.MARKET_SELECT + "_")]
        assert len(panel_boxes) == len(MARKET_PANELS)
        assert all(s.label for s in panel_boxes), "label 还该在（无障碍要念它）"
        # ★ `label_visibility` 在 proto 上是个**枚举包壳**（不是裸 int），
        #   拿它跟 `LabelVisibility.COLLAPSED` 直接比会**永远不相等**——
        #   这是个"断言写错了但看着挺对"的坑，取 `.value`。
        assert [s.proto.label_visibility.value for s in panel_boxes] == \
            [LabelVisibility.COLLAPSED] * len(MARKET_PANELS)

    def test_every_panel_is_titled_on_the_page(self, offline):
        """★ 四张图并排，标题是唯一能分清"这张是哪一格"的东西。"""
        at = _app().run()
        _nav_button(at, "行情").click().run()

        headings = [m.value for m in at.main.markdown]
        for panel in MARKET_PANELS:
            assert f"#### {panel.title}" in headings, headings

    def test_it_never_reaches_the_network(self, offline):
        """★ 这一页取数只经过 `runner.real_cache()`，而它被换掉了。

        请求次数与口径一起钉：**四次、每格都先要 `MARKET_FQTS[0]`**。取多了
        （比如每格取两遍）在这里就看得见，改口径也在这里响。

        ★ 假通道对每一档都给数据，所以这里**恰好四次**——退档那条路走不到
        （它是 `test_ui_market.py::TestBuild` 里单独一条）。
        """
        at = _app().run()
        _nav_button(at, "行情").click().run()

        assert offline.calls == [(p.choices[0][0], MARKET_FQTS[0]) for p in MARKET_PANELS]
        assert MARKET_FQTS[0] == 1

    def test_the_caliber_is_written_on_the_page(self, offline):
        """★ 口径必须写在页面上，不能默认用户知道。

        ★ 只在**页头那一句**里（`views.MARKET_CALIBER`），格子里**不逐格标注**
        ——2026-09-18 用户点名不要那一行。所以这句必须把**两档的后果**都说到：
        前复权填平了跳空，退到不复权的那一格跳空是分红 / 送股。
        """
        at = _app().run()
        _nav_button(at, "行情").click().run()

        captions = " ".join(c.value for c in at.main.caption)
        assert "前复权" in captions and "不复权" in captions
        assert "分红" in captions, "退档那一格的跳空没人解释"

    def test_the_caliber_is_not_repeated_under_every_chart(self, offline):
        """★ 口径**不逐格印**（用户 2026-09-18 点名不要）。

        页头已经讲了，每一格下面再说一遍就是四行重复的字，占的是 K 线的高度。
        """
        at = _app().run()
        _nav_button(at, "行情").click().run()

        assert not any("本格口径" in c.value for c in at.main.caption)

    def test_it_does_not_explain_the_korea_japan_panel_on_the_page(self, offline):
        """★ 「日韩指数那一格画的是代理基金」这句话**2026-09-18 从页面上删了**。

        用户看着页面点名的。★ 删的只是那段字：四个代码里 `sh513310` 仍然
        **不是**指数基金（中韩半导体主题），事实记在 `presets.MARKET_PANELS`
        上面的 ★ 里——这条测试就是防止它被"顺手"加回来。
        """
        at = _app().run()
        _nav_button(at, "行情").click().run()

        captions = " ".join(c.value for c in at.main.caption)
        assert "代理" not in captions
        assert "日经、韩国" not in captions

    def test_one_broken_panel_leaves_the_other_three_alone(self, offline):
        """★ 四格是四次独立取数，不是一句 try 包住一整排。"""
        broken = MARKET_PANELS[2].choices[0][0]
        offline.broken = {broken}

        at = _app().run()
        _nav_button(at, "行情").click().run()

        assert not at.exception, [str(e) for e in at.exception]
        assert len(at.get("plotly_chart")) == len(MARKET_PANELS) - 1
        errors = [e.value for e in at.main.error]
        assert len(errors) == 1 and broken in errors[0]

    def test_switching_a_selectbox_redraws_that_panel(self, offline):
        """换标的要**当轮**换图，不是下一轮。

        ★ 断言的是**整轮请求**（第二轮的四次），不是"最后一次"：`
        `calls[-1]` 拿到的是第 4 格，跟这次交互没关系——那种写法在"换了一格、
        别的一格顺手多发一次"时照样绿。
        """
        at = _app().run()
        _nav_button(at, "行情").click().run()

        staged = [p.choices[0][0] for p in MARKET_PANELS]
        assert offline.calls == [(c, MARKET_FQTS[0]) for c in staged]

        panel = MARKET_PANELS[0]
        second = panel.choices[1][0]
        box = [s for s in at.selectbox if s.key == keys.market_key(panel.title)][0]
        box.select(second).run()

        assert offline.calls[4:] == \
            [(c, MARKET_FQTS[0]) for c in [second, *staged[1:]]], \
            "只有被换的那一格该改口径，另外三格照旧"
        assert len(at.get("plotly_chart")) == len(MARKET_PANELS)

    def test_the_other_three_sections_are_still_placeholders(self, offline):
        """★ 只该开「行情」一区。另外三格挂回来之前必须还是占位——
        这条会在有人顺手接线时转红，提醒他那是另一个改动。
        """
        for section in ("交易", "工具", "量化"):
            at = _app().run()
            _nav_button(at, section).click().run()

            assert not at.exception, [str(e) for e in at.exception]
            assert [t.value for t in at.main.title] == [section]
            assert not at.get("plotly_chart"), f"「{section}」还没接内容，不该有图"
            assert not at.get("column"), f"「{section}」还没接内容，不该有框"
            assert not at.selectbox, f"「{section}」还没接内容，不该有下拉"


def test_the_widget_api_the_nav_uses_still_exists():
    """★ 防的是"升级 streamlit 之后 `st.button` 少了参数"这类事。

    导航用到的 `icon=` 与 `width="stretch"` 都是比较新的参数：老版本上是
    `use_container_width=`，而那个已经进了废弃名单。签名变了要在这里就发现，
    而不是等用户点开看见一屏 `TypeError`。
    """
    params = inspect.signature(st.button).parameters
    assert "icon" in params
    assert "width" in params
