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

import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

st = pytest.importorskip("streamlit", reason="UI 是可选依赖，见 requirements-ui.txt")
from streamlit.proto.LabelVisibility_pb2 import LabelVisibility   # noqa: E402
from streamlit.testing.v1 import AppTest   # noqa: E402

import quant.ui.runner as runner            # noqa: E402
from quant.exceptions import NoDataError    # noqa: E402
from quant.report.figures import DOWN_COLOR, UP_COLOR   # noqa: E402
from quant.ui import keys, widgets          # noqa: E402
from quant.ui.presets import (              # noqa: E402
    MARKET_FQT,
    MARKET_PANELS,
    NAV_DEFAULT,
    NAV_SECTIONS,
)

APP = str(Path(__file__).resolve().parent.parent / "quant" / "ui" / "app.py")

#: 一次真实回测远超默认的 3 秒。
TIMEOUT = 180


def _app() -> AppTest:
    return AppTest.from_file(APP, default_timeout=TIMEOUT)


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

    def get_bars(self, code, start=None, end=None, freq="d", fqt=1):
        self.calls.append((code, int(fqt)))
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
        """
        at = _app().run()
        _nav_button(at, "行情").click().run()

        for chart in at.get("plotly_chart"):
            spec = json.loads(chart.proto.spec)
            layout = spec["layout"]
            traces = spec["data"]

            assert [t["type"] for t in traces] == ["candlestick", "bar"], \
                "第一格是 K 线，第二格是成交量"

            volume = traces[1]
            assert volume["y"], "成交量那一格不能是空的"
            assert set(volume["marker"]["color"]) <= {UP_COLOR, DOWN_COLOR}
            # 涨跌都出现过才算真的按方向着色（全是一个颜色的话，
            # `set(...) <= {...}` 照样成立）。
            assert set(volume["marker"]["color"]) == {UP_COLOR, DOWN_COLOR}

            assert not layout["xaxis"].get("rangeslider", {}).get("visible", False)
            # 两块共用一条横轴：下面那格跟着上面那格一起缩放 / 平移。
            assert traces[0]["xaxis"] == "x"
            assert traces[1]["xaxis"] == "x2"
            # ★ 成交量那格的 y **不给缩放**：滚轮缩放时两条轴会一起被拉，
            #   成交量被拉成一条直线之后就没法看了。
            assert layout["yaxis2"]["fixedrange"] is True
            # ★ 悬停**不弹汇总框**。`hovermode="x unified"` 会把当天的开高低收
            #   + 成交量列成一块浮层，而浮层贴在**被悬停那一格的顶部**——鼠标
            #   扫到成交量上时，它正好压在成交量上面。所以这里要的是"没有"：
            #   值必须是 `False`，不是 `"x unified"`（也不是缺省值 `"closest"`
            #   ——那照样弹，只是弹得小一点）。
            assert layout["hovermode"] is False

    def test_the_chart_opens_on_the_last_three_months(self, offline):
        """默认视野：最近三个月。

        ★ 断言"起止相差三个月"而不是写死两个日期：写死就变成了在测假数据
        源的构造，而"最后一根落在哪天"会随 `_FakeSource` 变。
        也**不**断言"三个月以内的数据一个字都不画"——那是 plotly 的事。
        """
        at = _app().run()
        _nav_button(at, "行情").click().run()

        for chart in at.get("plotly_chart"):
            layout = json.loads(chart.proto.spec)["layout"]
            # ★ 两块共用横轴之后，**被跟随的是下面那条**：`shared_xaxes=True`
            #   把 `matches` 挂在上面那条上（`xaxis.matches == "x2"`），写在
            #   上面那条的 `range` 会被它覆盖——不报错，只是一打开就是一年。
            #   所以"默认视野"这条断言必须对着**下面**那条，并且钉住匹配方向。
            assert layout["xaxis"]["matches"] == "x2"
            start, end = (pd.Timestamp(v) for v in layout["xaxis2"]["range"])
            assert end - pd.DateOffset(months=3) == start
            assert (end - start).days < 120, "默认视野不该接近一年"

    def test_every_panel_has_its_own_selectbox(self, offline):
        at = _app().run()
        _nav_button(at, "行情").click().run()

        assert [s.key for s in at.selectbox] == \
            [keys.market_key(p.title) for p in MARKET_PANELS]
        # 每格默认停在自己列表的第一项。
        assert [s.value for s in at.selectbox] == \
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

        两行同宽是这件事的全部实现方式，所以这里连"两行列数相等"一起钉：
        哪一行的列数改了，标题就会错到别的框头上。
        """
        at = _app().run()
        _nav_button(at, "行情").click().run()

        columns = at.get("column")
        boxes = [c for c in columns if c.proto.show_border]
        tops = [c for c in columns if not c.proto.show_border]
        assert len(boxes) == len(tops) == len(MARKET_PANELS) == 4

        def headings(column):
            return [child.value for child in column.children.values()
                    if type(child).__name__ == "Markdown"
                    and str(child.value).startswith("#### ")]

        assert [len(headings(c)) for c in tops] == [1] * 4
        assert sum(len(headings(c)) for c in boxes) == 0, \
            "标题不该在框里——用户要的就是它在框外面"

    def test_the_selectbox_label_is_not_shown(self, offline):
        """★ 下拉上面不再印「看哪只」。

        标签是 `collapsed` 而不是删掉：删了就只剩一个读屏软件念不出来的
        控件。所以这条断言的是**看不见**，不是"没有 label"。
        """
        at = _app().run()
        _nav_button(at, "行情").click().run()

        assert len(at.selectbox) == len(MARKET_PANELS)
        assert all(s.label for s in at.selectbox), "label 还该在（无障碍要念它）"
        # ★ `label_visibility` 在 proto 上是个**枚举包壳**（不是裸 int），
        #   拿它跟 `LabelVisibility.COLLAPSED` 直接比会**永远不相等**——
        #   这是个"断言写错了但看着挺对"的坑，取 `.value`。
        assert [s.proto.label_visibility.value for s in at.selectbox] == \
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

        请求次数与口径一起钉：**四次、全是 `MARKET_FQT`**。取多了（比如每格
        取两遍）在这里就看得见，改口径也在这里响。
        """
        at = _app().run()
        _nav_button(at, "行情").click().run()

        assert offline.calls == [(p.choices[0][0], MARKET_FQT) for p in MARKET_PANELS]
        assert MARKET_FQT == 0

    def test_the_caliber_is_written_on_the_page(self, offline):
        """★ 「不复权」这件事必须写在页面上，不能默认用户知道。

        这一页画的是不复权价，所以 ETF 与股票图上的除权日跳空是分红 / 送股，
        **不是行情**。不写出来的话，那根跳空会被当成真的跌。
        """
        at = _app().run()
        _nav_button(at, "行情").click().run()

        captions = " ".join(c.value for c in at.main.caption)
        assert "不复权" in captions
        assert "除权日跳空" in captions

    def test_it_says_what_the_korea_japan_panel_really_is(self, offline):
        """★ 日经 / 韩国**没有 K 线通道**，那一格画的是代理基金。

        这句实话必须在页面上——不然用户会以为自己在看日经指数。
        """
        at = _app().run()
        _nav_button(at, "行情").click().run()

        captions = " ".join(c.value for c in at.main.caption)
        assert "代理" in captions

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
        assert offline.calls == [(c, MARKET_FQT) for c in staged]

        panel = MARKET_PANELS[0]
        second = panel.choices[1][0]
        box = [s for s in at.selectbox if s.key == keys.market_key(panel.title)][0]
        box.select(second).run()

        assert offline.calls[4:] == \
            [(c, MARKET_FQT) for c in [second, *staged[1:]]], \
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
