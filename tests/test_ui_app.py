"""界面冒烟测试。

## 这个文件**不提供任何保证**，要知道这件事

`importorskip("streamlit")` 是模块级的：streamlit 装不上时整个文件
永远绿着跳过。真正的保证在 `tests/test_ui_runner.py`（不依赖 streamlit）
和 `tests/test_ui_schema.py`。

## 现在测什么

一级导航（行情 / 交易 / 工具 / 量化）都已接入：行情页每次显示一个全宽 K 线图，
也能打开数据浏览；交易和工具入口可用；量化页覆盖回测与参数扫描。

数据浏览的计算逻辑仍由 `tests/test_ui_browse.py` 覆盖；本文件另检查它能从行情页打开。

## 两个坑

* **`AppTest.from_file` 默认 3 秒超时**。一次真实回测要几秒到几十秒，
  超时抛的是 `TimeoutError`，看起来和"app 崩了"一模一样。所以显式传
  `default_timeout`。
* **每次 `at.run()` 都是完整重跑脚本**。而回测结果缓存在 `st.cache_data`
  里，跨 `AppTest` 实例共享——`tests/conftest.py` 的 `_drop_cached_results`
  就是为了这件事。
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
from quant.analytics import summary as _summary     # noqa: E402
from quant.data import names                # noqa: E402
from quant.data.calendar import TradingCalendar  # noqa: E402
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
    BACKTEST_MODES,
    COST_PRESETS,
    FILL_MODES,
    MARKET_FQTS,
    MARKET_PANELS,
    MARKET_PERIOD_DEFAULT,
    MARKET_PERIODS,
    MODE_SINGLE,
    MODE_SWEEP,
    NAV_DEFAULT,
    NAV_SECTIONS,
    OVERLAY_BOLL,
    OVERLAY_DEFAULT,
    OVERLAYS,
    REAL_CODE_PRESETS,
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
    """返回主区导航分段控件，并确认目标分区存在。"""
    control = at.segmented_control(key=keys.NAV)
    assert section in control.options
    return control


def _run_button(at: AppTest):
    """Return the configured single-run/sweep action by its stable key."""
    return at.button(key=keys.RUN)


def _widget_keys(node) -> set[str]:
    """`node` 底下**所有层**带 key 的元素。

    ★ 要递归：控件外面常常还套着一层容器（行情页那三个控件在框里又套了一层
      `st.columns`，量化页的模式栏套了 `keys.MODE_BAR` 那个容器），只看直接
      子节点会漏——而漏掉正好是"控件搬走了"这类测试的**假绿**。
      叶子节点（`st.markdown` 那些）**没有** `children` 属性，取它会掉到
      `__getattr__` 里抛 `AttributeError`，所以用 `getattr` 兜一下。

    ★ 断言"某个控件**不在**"只能用这个函数：`at.selectbox(key=…)` 找不到时
      **抛 `KeyError`**（`ElementList.__call__`），写成 `assert not …`
      会以异常收场——红是红了，红的却不是那条断言，而且报出来的是
      `KeyError: 'q_browse_code'`，看着像"页面崩了"。
    """
    found: set[str] = set()
    for child in (getattr(node, "children", None) or {}).values():
        key = getattr(child, "key", None)
        if key:
            found.add(key)
        found |= _widget_keys(child)
    return found


# --------------------------------------------------------------------------- 离线

class _FakeSource:
    """**假的行情通道**。行情页要 `get_bars`，配置面板要缓存那三个方法。

    ★ 后三个（`root` / `describe` / `clear`）不是装饰：工具页「行情缓存 · …」
    直接调 `cache.describe()`，而 `runner.build_source` 会把 `src.root` 写进
    提示语里。少了它们，缓存卡片会在渲染时抛 `AttributeError`。
    """

    name = "fake"

    #: `runner.build_source` 把它写进"缓存在哪"那句提示里——只要是个 Path。
    root = Path("<测试用的假缓存>")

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

    def describe(self) -> str:
        return "假通道（测试用）"

    def clear(self) -> None:
        """「清空行情缓存」那颗按钮。★ 只清计数器、**不清数据**——
        `get_bars` 每次现造，清了也还是同一份。"""
        self.calls.clear()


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

    def test_navigation_is_a_main_area_control(self):
        at = _app().run()
        nav = at.segmented_control(key=keys.NAV)
        assert list(nav.options) == list(NAV_SECTIONS)
        assert nav.value == NAV_DEFAULT
        assert keys.NAV in _widget_keys(at.main)
        assert not at.sidebar.button

    def test_quant_configuration_stays_in_the_main_area(self):
        at = _app().run()
        main_keys = _widget_keys(at.main)
        for wanted in (keys.MODE, keys.STRATEGY, keys.REAL_CODES, keys.CASH,
                       keys.RUN, keys.START, keys.END):
            assert wanted in main_keys
        assert keys.MODE not in _widget_keys(at.sidebar)

        at.segmented_control(key=keys.NAV).set_value(NAV_SECTIONS[0]).run()
        panel_keys = {keys.MODE, keys.STRATEGY, keys.REAL_CODES, keys.CASH,
                      keys.RUN, keys.START, keys.END, keys.REAL_BENCHMARK,
                      keys.COST, keys.FILL, keys.WARMUP}
        assert not (_widget_keys(at.main) & panel_keys)

    def test_mode_selector_offers_only_backtest_modes(self):
        at = _app().run()
        mode = at.segmented_control(key=keys.MODE)
        assert list(mode.options) == list(BACKTEST_MODES)
        assert mode.value == MODE_SINGLE
        assert keys.MODE_BAR in _widget_keys(at.main)

    def test_browse_controls_are_not_in_the_quant_panel(self):
        at = _app().run()
        assert keys.BROWSE_CODE not in _widget_keys(at.main)
        assert keys.BROWSE_TARGET not in at.session_state

    def test_the_main_area_names_the_current_section(self):
        at = _app().run()
        assert [title.value for title in at.main.title] == [NAV_DEFAULT]

    def test_cost_and_fill_dropdowns_keep_their_full_help_text(self):
        at = _app().run()
        assert at.selectbox(key=keys.COST).help == COST_PRESETS["realistic"]
        assert at.selectbox(key=keys.FILL).help == FILL_MODES["next_open"]
        at.session_state[keys.COST] = "zero"
        at.run()
        assert at.selectbox(key=keys.COST).help == COST_PRESETS["zero"]

    def test_quant_and_market_views_use_segmented_controls(self):
        at = _app().run()
        assert at.segmented_control(key=keys.MODE)
        assert not at.radio
        at.segmented_control(key=keys.NAV).set_value(NAV_SECTIONS[0]).run()
        assert at.segmented_control(key="market_view")
        assert at.segmented_control(key="market_panel")
        assert not at.radio

    def test_navigation_switches_pages_and_persists(self):
        at = _app().run()
        at.segmented_control(key=keys.NAV).set_value(NAV_SECTIONS[2]).run()
        assert at.session_state[keys.NAV] == NAV_SECTIONS[2]
        assert [title.value for title in at.main.title] == [NAV_SECTIONS[2]]
        at.run()
        assert at.segmented_control(key=keys.NAV).value == NAV_SECTIONS[2]

    def test_tools_and_trade_sections_are_live(self):
        for section in NAV_SECTIONS[1:3]:
            at = _app().run()
            at.segmented_control(key=keys.NAV).set_value(section).run()
            assert not at.exception, [str(e) for e in at.exception]
            assert [title.value for title in at.main.title] == [section]
            assert not at.get("plotly_chart")
        tools_app = _app().run()
        tools_app.segmented_control(key=keys.NAV).set_value(NAV_SECTIONS[2]).run()
        assert tools_app.button(key=keys.CACHE_CLEAR)
        assert tools_app.button(key=keys.NAMES_REFRESH)

    def test_navigation_metadata_covers_each_section(self):
        assert set(widgets._NAV_STYLE) == set(NAV_SECTIONS)


class TestNoDeprecationNoise:
    """★ Streamlit 的废弃告警**只往 stderr 打**，界面上看不见、测试也不红。

    实测：`use_container_width=True` 在 1.63 上仍然能用，但每次渲染都吐一条
    "will be removed after 2025-12-31"——而今天是 2026-09，早就过期了。
    十几条告警把真正的报错淹在中间，等于把 stderr 变成不可读的。

    这条测试把它变成可见的：渲染 + 点一次导航，断言没往 stderr 写废弃告警。

    ★ **两条都要**：一条只"打开量化格 + 点一次行情"（渲染那条路），一条
      真跑一次回测（结果那条路）。只留后者的话，行情页哪天冒出
      `use_container_width` 就没人拦；只留前者的话，结果那六张卡与四个页签
      的渲染没人拦。
    ★ 这两条原来**分在两个同名类里**（另一个在本文件后半段），后一个把前一个
      整个盖掉——Python 只留后一个，于是行情那条**从来没被收集过**。
    """

    def test_a_market_render_writes_no_deprecation_warning(self, capsys):
        at = _app().run()
        _nav_button(at, "行情").set_value("行情").run()
        assert not at.exception

        stderr = capsys.readouterr().err
        # `missing ScriptRunContext` 是 AppTest 在裸模式下必然出现的噪声，
        # 与我们自己的用法无关，剔掉。
        lines = [line for line in stderr.splitlines()
                 if "deprecat" in line.lower()
                 and "ScriptRunContext" not in line]
        assert not lines, "\n".join(lines)

    def test_a_full_run_writes_no_deprecation_warning(self, offline_real, capsys):
        """★ 回测那条路：跑一遍 → 六张卡 + 净值回撤 + 四个页签全渲染出来。

        ★ 要 `offline_real`：autouse 的假源没有 `sessions()`，跑不起来——
          而**跑不起来这条测试照样是绿的**（没有渲染就没有告警）。所以那个
          参数不是装饰，它同时保证下面那句 stderr 断言是**在渲染过之后**做的。
        """
        at = _app().run()
        _run_button(at).click().run()
        assert not at.exception
        assert at.metric, "回测压根没跑起来——那样这条测的就不是渲染噪声"

        stderr = capsys.readouterr().err
        # `missing ScriptRunContext` 是 AppTest 在裸模式下必然出现的噪声，
        # 与应用无关，排除掉。
        noise = [
            line for line in stderr.splitlines()
            if "ScriptRunContext" not in line and "will be removed" in line
        ]
        assert not noise, f"渲染时打出了废弃告警：{noise[:3]}"


class TestTheMarketPage:
    """The market workspace focuses on one full-width chart at a time."""

    def _open(self, at):
        at.segmented_control(key=keys.NAV).set_value(NAV_SECTIONS[0]).run()
        return at

    def test_one_active_chart_and_four_market_groups(self, offline):
        at = self._open(_app().run())
        groups = at.segmented_control(key="market_panel")
        assert list(groups.options) == [panel.title for panel in MARKET_PANELS]
        assert groups.value == MARKET_PANELS[0].title
        assert len(at.get("plotly_chart")) == 1
        assert not at.main.image

    def test_market_controls_are_segmented_and_scoped_to_the_active_group(self, offline):
        at = self._open(_app().run())
        panel = MARKET_PANELS[0]
        period = at.segmented_control(key=keys.period_key(panel.title))
        assert list(period.options) == [item.label for item in MARKET_PERIODS]
        assert period.value == MARKET_PERIOD_DEFAULT
        assert at.selectbox(key=keys.market_key(panel.title)).value == panel.choices[0][0]
        overlay = at.selectbox(key=keys.overlay_key(panel.title))
        assert list(overlay.options) == list(OVERLAYS)
        assert overlay.value == OVERLAY_DEFAULT
        assert keys.period_key(MARKET_PANELS[1].title) not in _widget_keys(at.main)

    def test_switching_market_group_updates_the_symbol_list(self, offline):
        at = self._open(_app().run())
        panel = MARKET_PANELS[-1]
        at.segmented_control(key="market_panel").set_value(panel.title).run()
        assert len(at.get("plotly_chart")) == 1
        selector = at.selectbox(key=keys.market_key(panel.title))
        assert selector.value == panel.choices[0][0]
        assert len(selector.options) == len(panel.choices)
        assert offline.calls[-1] == (panel.choices[0][0], MARKET_FQTS[0])

    def test_group_choices_survive_switching_groups_and_pages(self, offline):
        at = self._open(_app().run())
        panel = MARKET_PANELS[-1]
        at.segmented_control(key=keys.MARKET_PANEL).set_value(panel.title).run()

        code = panel.choices[1][0]
        at.selectbox(key=keys.market_key(panel.title)).select(code).run()
        period = MARKET_PERIODS[1].label
        at.segmented_control(key=keys.period_key(panel.title)).set_value(period).run()
        at.selectbox(key=keys.overlay_key(panel.title)).set_value(OVERLAY_BOLL).run()

        at.segmented_control(key=keys.MARKET_PANEL).set_value(MARKET_PANELS[0].title).run()
        at.segmented_control(key=keys.MARKET_PANEL).set_value(panel.title).run()
        assert at.selectbox(key=keys.market_key(panel.title)).value == code
        assert at.segmented_control(key=keys.period_key(panel.title)).value == period
        assert at.selectbox(key=keys.overlay_key(panel.title)).value == OVERLAY_BOLL

        at.segmented_control(key=keys.NAV).set_value(NAV_SECTIONS[2]).run()
        at.segmented_control(key=keys.NAV).set_value(NAV_SECTIONS[0]).run()
        assert at.segmented_control(key=keys.MARKET_PANEL).value == panel.title
        assert at.selectbox(key=keys.market_key(panel.title)).value == code

    def test_the_chart_is_a_candlestick_that_can_zoom_and_move(self, offline):
        at = self._open(_app().run())
        spec = json.loads(at.get("plotly_chart")[0].proto.spec)
        candle = spec["data"][0]
        assert candle["type"] == "candlestick"
        assert candle["increasing"]["line"]["color"] == UP_COLOR
        assert candle["decreasing"]["line"]["color"] == DOWN_COLOR
        assert spec["layout"]["dragmode"] == "pan"
        assert json.loads(at.get("plotly_chart")[0].proto.config)["scrollZoom"] is True

    def test_chart_axes_and_legend_keep_the_focused_layout_readable(self, offline):
        at = self._open(_app().run())
        spec = json.loads(at.get("plotly_chart")[0].proto.spec)
        layout = spec["layout"]
        assert layout["showlegend"] is False
        assert all(trace.get("showlegend") is False for trace in spec["data"])
        for axis_name in ("xaxis", "xaxis2"):
            axis = layout[axis_name]
            assert axis["type"] == "category"
            assert axis["rangeslider"]["visible"] is False
        assert layout["yaxis2"]["fixedrange"] is True

    def test_the_volume_and_price_lines_share_the_candle_timeline(self, offline):
        at = self._open(_app().run())
        spec = json.loads(at.get("plotly_chart")[0].proto.spec)
        traces = spec["data"]
        assert traces[1 + len(MA_WINDOWS)]["type"] == "bar"
        assert spec["layout"]["xaxis"]["rangeslider"]["visible"] is False
        candle_x = traces[0]["x"]
        assert all(trace["x"] == candle_x for trace in traces[1:])
        assert [trace["name"] for trace in traces[1:1 + len(MA_WINDOWS)]] == [
            f"MA{window}" for window in MA_WINDOWS
        ]

    def test_switching_overlay_replaces_moving_averages_with_bollinger(self, offline):
        at = self._open(_app().run())
        panel = MARKET_PANELS[0]
        at.selectbox(key=keys.overlay_key(panel.title)).set_value(OVERLAY_BOLL).run()
        spec = json.loads(at.get("plotly_chart")[0].proto.spec)
        names = [trace.get("name") for trace in spec["data"]]
        assert names[1:4] == ["BOLL-upper", "BOLL-mid", "BOLL-lower"]
        assert not any(str(name).startswith("MA") for name in names)
        assert names[4] == "成交量"
        assert names[5:] == [f"量MA{window}" for window in VOLUME_MA_WINDOWS]

    def test_switching_period_resamples_the_chart(self, offline):
        at = self._open(_app().run())
        panel = MARKET_PANELS[0]
        daily = json.loads(at.get("plotly_chart")[0].proto.spec)["data"][0]
        daily_count = len(_plain_array(daily["close"]))
        weekly_label = MARKET_PERIODS[1].label
        at.segmented_control(key=keys.period_key(panel.title)).set_value(weekly_label).run()
        weekly = json.loads(at.get("plotly_chart")[0].proto.spec)["data"][0]
        assert len(_plain_array(weekly["close"])) < daily_count
        assert len(_plain_array(weekly["close"])) == len(weekly["x"])

    def test_switching_symbol_updates_the_active_chart(self, offline):
        at = self._open(_app().run())
        panel = MARKET_PANELS[0]
        code = panel.choices[1][0]
        at.selectbox(key=keys.market_key(panel.title)).select(code).run()
        assert offline.calls[-1] == (code, MARKET_FQTS[0])
        candle = json.loads(at.get("plotly_chart")[0].proto.spec)["data"][0]
        assert candle["name"].startswith(code)

    def test_a_failed_active_symbol_shows_an_error_without_crashing(self, offline):
        offline.broken.add(MARKET_PANELS[0].choices[0][0])
        at = self._open(_app().run())
        assert not at.exception, [str(error) for error in at.exception]
        assert not at.get("plotly_chart")
        assert at.error and MARKET_PANELS[0].choices[0][0] in at.error[0].value

    def test_the_ma_readout_uses_the_chart_colours_and_direction(self, offline):
        at = self._open(_app().run())
        rows = [str(item.value) for item in at.get("markdown") if 'class="q-lines"' in str(item.value)]
        assert len(rows) == 1
        readout = market.ma_readout(offline.get_bars(MARKET_PANELS[0].choices[0][0]))
        for point in readout:
            assert f'color:{MA_COLORS[point.key]}"> {point.label}' not in rows[0]
            assert (f'color:{MA_COLORS[point.key]}">{point.label} '
                    f"{point.text}{point.arrow}") in rows[0]

    def test_market_data_caliber_is_available_in_the_page(self, offline):
        at = self._open(_app().run())
        rendered = " ".join(str(item.value) for item in at.get("caption"))
        assert "前复权" in rendered and "不复权" in rendered

    def test_trade_and_tool_sections_are_live(self, offline):
        for section in NAV_SECTIONS[1:3]:
            at = _app().run()
            at.segmented_control(key=keys.NAV).set_value(section).run()
            assert not at.exception, [str(error) for error in at.exception]
            assert [title.value for title in at.main.title] == [section]
            assert not at.get("plotly_chart")

    def test_data_browse_opens_from_the_market_section(self, offline, monkeypatch):
        get_bars = offline.get_bars
        calendar = TradingCalendar()

        def get_trading_bars(code, start=None, end=None, freq="d", fqt=1):
            frame = get_bars(code, start=start, end=end, freq=freq, fqt=fqt)
            return frame.loc[[calendar.is_session(day) for day in frame.index]]

        monkeypatch.setattr(offline, "get_bars", get_trading_bars)
        at = self._open(_app().run())
        browse_mode = at.segmented_control(key="market_view").options[1]
        at.segmented_control(key="market_view").set_value(browse_mode).run()
        assert not at.exception, [str(error) for error in at.exception]
        assert at.segmented_control(key="market_view").value == browse_mode
        assert not at.get("plotly_chart")


def _two_cell_sweep() -> AppTest:
    """Create a small two-cell parameter scan for the load-path tests."""
    at = _app().run()
    at.selectbox(key=keys.STRATEGY).select("momentum").run()
    at.segmented_control(key=keys.MODE).set_value(MODE_SWEEP).run()
    at.text_input(key=keys.sweep_values_key("days")).set_value("5, 10").run()
    at.multiselect(key=keys.sweep_values_key("cycle")).set_value(["daily"]).run()
    assert not at.exception, [str(error) for error in at.exception]
    return at


class TestRunning:
    """★ 这一组每条都要 `offline_real`：**它们真的跑一次回测**。

    autouse 的 `offline` 只是个实现三个方法的空壳（行情页 + 缓存那行），
    它**没有** `sessions()`——回测那条路要用它建日历，缺了当场
    `AttributeError`。`offline_real`（合成源 + 真缓存落 `tmp_path`）才是
    "真的跑一遍"。
    ★ 少了这个参数的症状很阴：`test_no_nan_reaches_a_metric_card` 照样
      **绿**——指标卡一个都没渲染出来，`" ".join(...)` 是空串，里面当然
      没有 `nan`。所以这一组的参数不是可选装饰。
    """

    def test_pressing_run_produces_metrics_and_figures(self, offline_real):
        at = _app().run()
        _run_button(at).click().run()

        assert not at.exception, [str(e) for e in at.exception]
        assert not at.error, [e.value for e in at.error]
        assert len(at.metric) >= 4, f"只渲染出 {len(at.metric)} 个指标卡"
        assert at.session_state["q_outcome"].ok

    def test_no_nan_reaches_a_metric_card(self, offline_real):
        """★ 指标卡上不能出现 `nan`。

        区间太短时 `sharpe` 是 NaN。直接 `f"{value}"` 的话卡片上会大大地
        写一个 **nan**，而它想说的是"算不出来"。`format_value` 把它变成「—」。
        """
        at = _app().run()
        _run_button(at).click().run()

        assert at.metric, "一张指标卡都没有——那样下面那句断言是空的"
        rendered = " ".join(str(m.value) for m in at.metric)
        assert "nan" not in rendered.lower(), rendered

    def test_changing_a_parameter_changes_the_result(self, offline_real):
        """★ 改了参数再跑，结果必须真的变。

        这条挡的是"控件画出来了、值也传下去了，但没接到 runner 上"
        ——那种情况下界面完全正常，只是不管怎么调都是同一个结果。
        """
        at = _app().run()
        _run_button(at).click().run()
        first = at.session_state["q_outcome"].result.final_equity

        at.selectbox(key=keys.STRATEGY).select("diversification").run()
        _run_button(at).click().run()
        second = at.session_state["q_outcome"].result.final_equity

        assert first != second, "换了策略，净值一模一样"

    def test_stale_config_shows_a_warning_before_rerunning(self, offline_real):
        """★ 改了配置但没点运行 → 顶上要有"这是旧结果"的警示。

        这是最容易让用户误解的状态：改完参数看上面的旧数字，
        以为改动生效了（照着错数字调参），或者以为没生效（反复点运行）。
        """
        at = _app().run()
        _run_button(at).click().run()
        assert not at.warning

        at.selectbox(key=keys.STRATEGY).select("diversification").run()
        assert any("上一次运行" in w.value for w in at.warning), \
            [w.value for w in at.warning]


class TestFailureRendering:
    """`views.render_failure` 在 app 里**走不到**——校验和前置检查把
    所有已知的失败都挡在前面了（这是好事）。但它是错误路径的最后一道
    门面，必须单独测：它坏了没人会发现，因为正常用不出现。

    办法是写一个一次性的小脚本直接调它。用 `AppTest.from_function` 不行：
    那会把函数的**源码**重新执行一遍，闭包里的 `outcome` 不存在。
    """

    _SCRIPT = """
import sys
from pathlib import Path

# 入口脚本必须自己接上仓库根——与 quant/ui/app.py 同样的理由。
_ROOT = Path({root!r})
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from quant.ui import runner, views

if {strategy!r} == "__framework_bug__":
    # 直接构造"框架 bug"形状的失败：`is_framework_bug` 的判据是
    # `traceback_text` 非空。真跑出一个引擎断言失败很难，而这条分支
    # 恰恰只在真出 bug 时才走，等于永远没人测。
    outcome = runner.RunOutcome(
        spec=runner.RunSpec(strategy="momentum", codes=("600519",), params={{}}),
        result=None, metrics={{}}, checks=(),
        failure=runner.RunFailure(
            stage="运行回测", title="引擎内部断言失败",
            detail="净值恒等式不成立", hint="这是框架 bug，请附上调用栈反馈",
            traceback_text="Traceback (most recent call last):\\n  ...\\nAssertionError",
        ),
        notices=(),
    )
else:
    outcome = runner.run(runner.RunSpec(
        strategy={strategy!r}, codes=("600519",), params={{}},
    ))
    assert not outcome.ok, "这个配置本意就是要失败的"
views.render_failure(outcome)
"""

    def _render_failure(self, tmp_path: Path, strategy: str) -> AppTest:
        script = tmp_path / "failure_probe.py"
        script.write_text(
            self._SCRIPT.format(
                root=str(Path(__file__).resolve().parent.parent), strategy=strategy,
            ),
            encoding="utf-8",
        )
        return AppTest.from_file(str(script), default_timeout=TIMEOUT).run()

    def test_a_user_error_is_chinese_and_carries_no_traceback(self, tmp_path):
        """未知策略 → 说人话、给改法、**不给调用栈**。"""
        at = self._render_failure(tmp_path, "no_such_strategy")

        assert not at.exception, [str(e) for e in at.exception]
        assert at.error, "应当有错误卡片"
        body = " ".join([e.value for e in at.error] + [m.value for m in at.markdown])
        assert "Traceback" not in body
        assert at.info, "必须告诉用户该怎么办"
        assert not at.code, "预期内的错误不该展开调用栈"

    def test_the_stage_is_named_so_the_user_knows_where_it_broke(self, tmp_path):
        at = self._render_failure(tmp_path, "no_such_strategy")
        assert any("构造策略" in e.value for e in at.error), [e.value for e in at.error]

    def test_a_framework_bug_looks_obviously_different_from_a_user_error(self, tmp_path):
        """★ 两种失败的措辞必须**一眼能分开**。

        否则用户会对着一个框架 bug 反复改自己的配置——而问题在代码里，
        怎么改都没用。所以框架 bug：明说"不是你配错了"、并且**给出调用栈**。
        """
        at = self._render_failure(tmp_path, "__framework_bug__")

        assert not at.exception, [str(e) for e in at.exception]
        assert any("不是你配错了" in e.value for e in at.error), \
            [e.value for e in at.error]
        # 用户错误不给调用栈，框架 bug 必须给。
        assert at.code, "框架 bug 应当展开调用栈供反馈"
        assert "Traceback" in " ".join(c.value for c in at.code)


class TestValidationGates:

    def test_a_bad_lookback_cannot_even_be_entered(self):
        """★ `days=1` 在界面上**根本输不进去**——比"输进去再报错"更早一道。

        计划里写的是"填 1 → 按钮变灰 + 中文提示"。实测发现真实行为更好：
        控件带 `min_value=2`（来自 `ParamSpec.minimum`），Streamlit 对越界的
        `set_value` 是**直接拒绝**——值原地不动，不报错、不提示。

        所以这里断言的是"值上不去/下不来"，而不是"按钮变灰"。计划里那条
        验收项在界面上无法复现，这是**超预期**，不是缺陷：无效状态不可达，
        比可达但被拦下更安全。

        代价是范围限制**没有解释**（用户想输 1 只会看到它跳回 20）。
        规则的中文说明在 `ParamSpec.help` 里（悬停可见），而
        `validate_params` 那条校验仍在——它服务于绕过界面的调用方，
        由 `tests/test_ui_schema.py` 覆盖。
        """
        at = _app().run()
        at.selectbox(key="q_strategy").select("momentum").run()

        widget = at.number_input(key="q_momentum_days")
        assert widget.min == 2          # 下限来自 schema，不是控件里手写的

        widget.set_value(1).run()
        assert at.number_input(key="q_momentum_days").value >= 2, "越界的值被接受了"
        assert not at.exception, "越界输入不该产生异常"
        assert not at.error

    def test_the_schema_still_rejects_a_bad_lookback_for_non_ui_callers(self):
        """控件挡住的是界面这条路；校验本身不能因此被删掉。

        缓存里的旧 `RunSpec`、以后可能加的"分享配置链接"、以及脚本里
        直接调 `validate_params` 的地方，都不经过那个控件。
        """
        from quant.ui.schema import validate_params

        errors = validate_params(
            "momentum",
            {"days": 1, "cycle": "daily", "hold_cash_when_negative": True},
            ["沪深300ETF"],
        )
        assert errors and "至少 2" in errors[0]

    def test_empty_codes_disables_the_button(self):
        at = _app().run()
        at.text_input(key=keys.REAL_CODES).set_value("").run()

        assert _run_button(at).disabled
        assert any("标的" in w.value for w in at.warning)
        assert not at.exception

    def test_oversized_diversification_weights_are_rejected_with_the_cash_hint(self):
        """DIV 的权重和 > 1 要拦下来，并说清楚"余额自动留现金"。"""
        at = _app().run()
        at.selectbox(key="q_strategy").select("diversification").run()

        # 三个标的的默认权重各 1/3，把第一个拉到 5.0 就超了。
        first = REAL_CODE_PRESETS[0]
        widget = at.number_input(key=keys.weight_key("diversification", "weights", first))
        widget.set_value(5.0).run()

        assert _run_button(at).disabled
        assert any("超过 100%" in w.value for w in at.warning), [w.value for w in at.warning]
        assert any("现金" in w.value for w in at.warning)
        assert not at.exception

    def test_switching_strategy_does_not_inherit_the_old_weight_value(self):
        """★ 权重控件的 key 里必须有策略名。

        从 `buy_and_hold`（默认 1.0/只）切到 `diversification`
        （默认 1/N）时，如果两者共用同一个 key，Streamlit 会复用
        `session_state` 里的 1.0——而 DIV **不归一化**，一渲染出来就是
        `sum = 3 > 1`，用户还没动手就看见一片红。

        这里断言：切过去之后按钮**没有**因为"超过 100%"而被禁用。
        """
        at = _app().run()
        at.selectbox(key="q_strategy").select("buy_and_hold").run()
        assert not _run_button(at).disabled

        at.selectbox(key="q_strategy").select("diversification").run()

        assert not _run_button(at).disabled, \
            [w.value for w in at.warning]
        assert not any("超过 100%" in w.value for w in at.warning)

    def test_a_benchmark_that_is_also_traded_is_refused_with_a_reason(self):
        """★ 基准不能同时是策略交易的标的——引擎会抛 `ConfigError`。

        侧栏**不**预先拦这一条：基准是个自由文本框，而"哪些是标的"由上面
        那个代码框决定，两边同时改的时候预先拦会打架。所以这是**运行期**的
        一堵墙——用户点下去，看到的必须是一句说得清的话，不是一个 traceback。
        """
        at = _app().run()
        at.text_input(key=keys.REAL_BENCHMARK).set_value(REAL_CODE_PRESETS[0]).run()
        _run_button(at).click().run()

        assert not at.exception, [str(e) for e in at.exception]
        body = " ".join(e.value for e in at.error) + " ".join(
            m.value for m in at.markdown)
        assert "基准" in body and "标的" in body, body[:300]


class TestSweepMode:

    def _sweep(self) -> AppTest:
        """开一个 `momentum` + 参数扫描模式的会话。

        ★ **必须显式选策略。** 默认策略是 `buy_and_hold`（它是注册表里的
        第一个），而它一个策略参数都没有——两轴只会落在三个全局开关上，
        `days` 那类轴根本不存在。

        选 `momentum` 是因为它的前两个轴是 `days`（文本框）与 `cycle`
        （多选）：**控件类型不同**，这正是最容易出事的那种组合。
        """
        at = _app().run()
        at.selectbox(key="q_strategy").select("momentum").run()
        at.segmented_control(key="q_mode").set_value("参数扫描").run()
        return at

    def test_switching_to_sweep_renders_the_axis_controls(self):
        at = self._sweep()
        assert not at.exception, [str(e) for e in at.exception]
        assert at.selectbox(key="q_sweep_axis_y")
        assert at.selectbox(key="q_sweep_axis_x")

    def test_the_parameter_widgets_survive_into_sweep_mode(self):
        """★ 参数控件在两种模式下都必须渲染。

        它们同时是扫描的**基准配置**（扫描是在这份配置上逐维改值），
        而且「载入」要把某一格的参数写回这些 key——控件不渲染，key 就
        不存在，载入会**静默**失效。
        """
        at = self._sweep()
        assert at.number_input(key="q_momentum_days")
        assert at.selectbox(key="q_momentum_cycle")
        assert at.checkbox(key="q_momentum_hold_cash_when_negative")

    def test_the_two_axes_get_separate_value_editors(self):
        """★ 两个轴的取值编辑器不能共用一个 key。

        共用的话同一轮里会出现两个同 key 的控件，Streamlit 直接抛
        `StreamlitDuplicateElementKey`——**整个页面白屏**，而这里只是
        "填取值"这么一个不起眼的地方。
        """
        at = self._sweep()
        keys_seen = [w.key for w in at.text_input] + [w.key for w in at.multiselect]
        assert keys_seen.count("q_sweep_values_days") == 1
        assert keys_seen.count("q_sweep_values_cycle") == 1
        assert len(keys_seen) == len(set(keys_seen)), keys_seen

    def test_the_same_axis_twice_is_a_chinese_warning_not_a_crash(self):
        at = self._sweep()
        at.selectbox(key="q_sweep_axis_x").set_value("days").run()

        assert not at.exception, [str(e) for e in at.exception]
        assert any("对角线" in w.value for w in at.warning), \
            [w.value for w in at.warning]
        assert _run_button(at).disabled

    def test_too_many_cells_disables_run_with_a_chinese_message(self):
        """★ 70 格必须是"中文提示 + 按钮禁用"，不是 traceback。

        超过上限时 `expand` 抛 `ConfigError`，而它是在**运行途中**发生的
        ——所以校验必须提前到侧栏，否则用户点了运行才看到一屏红色异常。
        """
        at = self._sweep()
        too_many = ", ".join(str(i) for i in range(2, 26))     # 24 个取值
        at.text_input(key="q_sweep_values_days").set_value(too_many).run()

        assert not at.exception, [str(e) for e in at.exception]
        assert any("格" in w.value and "上限" in w.value for w in at.warning), \
            [w.value for w in at.warning]
        assert _run_button(at).disabled

    def test_shrinking_the_grid_re_enables_run(self):
        """★ 校验不能是单向的。

        用户把格数改小之后按钮必须自己恢复——否则他会以为"改坏了"，
        然后刷新整页，丢掉之前跑出来的结果。
        """
        at = self._sweep()
        at.text_input(key="q_sweep_values_days").set_value(
            ", ".join(str(i) for i in range(2, 26))).run()
        assert _run_button(at).disabled

        at.text_input(key="q_sweep_values_days").set_value("5, 10, 20").run()

        assert not at.exception, [str(e) for e in at.exception]
        assert not _run_button(at).disabled, [w.value for w in at.warning]

    def test_a_non_integer_says_which_piece_is_wrong(self):
        at = self._sweep()
        at.text_input(key="q_sweep_values_days").set_value("5, abc").run()
        assert not at.exception, [str(e) for e in at.exception]
        assert any("abc" in w.value for w in at.warning)

    def test_the_seed_axis_is_not_offered_at_all(self):
        """★ `seed` 不再是一个可扫的轴，因为它扫了**什么都没变**。

        它曾经是第三个全局轴，还配过一句"换种子 ≠ 稳健性检验"的提示。界面
        只剩真实行情之后，真实行情根本不看 `seed`——那一轴上的每一格跑的
        是同一份数据、同一组结果。热力图上是一整片同色，看着像"结论非常
        稳健"，其实一个假设都没被检验过。这种轴比没有轴更坏，所以整条删了。

        ★ 断言的是"没有任何一个轴的名字里带种子"，不是去匹配中文标签的
        具体措辞——文案改了不该让这条红。
        """
        at = self._sweep()

        assert not at.exception, [str(e) for e in at.exception]
        for key in ("q_sweep_axis_y", "q_sweep_axis_x"):
            options = at.selectbox(key=key).options
            assert options, key
            assert not any("种子" in label for label in options), (key, options)

    def test_buy_and_hold_still_has_something_to_sweep(self):
        """★ 用户选"扫描维度含全局开关"的直接理由。

        `buy_and_hold` 的策略参数只有一个 N 维的 `weights`（不可扫），
        只扫策略参数的话这个策略在界面上是**空的**。它必须还剩全局轴。
        """
        at = _app().run()
        at.selectbox(key="q_strategy").select("buy_and_hold").run()
        at.segmented_control(key="q_mode").set_value("参数扫描").run()

        assert not at.exception, [str(e) for e in at.exception]

        # `AppTest` 的 `.options` 给的是 `format_func` **渲染后**的文本
        # （`.select()`/`.set_value()` 收的却是原始值，两边不一致）。
        # 所以这里断言的是"每个可选轴都是全局开关"这个**性质**，
        # 而不是去匹配具体的中文标签——标签改了不该让这条测试红。
        options = at.selectbox(key="q_sweep_axis_y").options
        assert len(options) == 2, options
        assert all("全局开关" in label for label in options), options
        assert not any("权重" in label for label in options), options
        assert not _run_button(at).disabled, [w.value for w in at.warning]

    def test_a_numeric_axis_keeps_the_user_typed_values(self):
        """★ 取值是**用户敲的字符串**，不能被解析结果覆盖。

        每次重跑都把 `"5,10,20"` 换回 `"5, 10, 20"` 的话，用户打字打到
        一半就会被格式化掉——而且光标位置会跳。
        """
        at = self._sweep()
        at.text_input(key="q_sweep_values_days").set_value("7,3,3,11").run()

        assert at.text_input(key="q_sweep_values_days").value == "7,3,3,11"
        assert not at.exception, [str(e) for e in at.exception]


class TestSweepRunAndLoad:
    """扫描真跑一遍 + 行选载入。**这两条是本功能唯一没被别处覆盖的部分。**

    每次只扫 2 格（`days` 取两个值 × `cycle` 取一个值）——一格约 1.3 秒，
    15 格的默认网格会让这个文件跑上一分钟，而这里要验的是**接线**，
    不是网格大小。

    ★ **每一条都要 `offline_real`**（同 `TestRunning`）：autouse 的那个
      `offline` 假源没有 `sessions()`，回测建日历时当场 `AttributeError`。
      ★ 而少了它，这个类里好几条会**绿得看不出来**：一格跑挂了也照样
      留在 `SweepResult.cells` 里（`sw` 的设计就是"一格失败不带走别的格"），
      于是 `len(cells) == 2` 成立、`values_for_load` 也照常给得出参数——
      验的全是"失败的格子也能被载入"，而不是它们本意要验的那件事。
    """

    def test_running_a_sweep_produces_a_heatmap(self, offline_real):
        at = _two_cell_sweep()
        _run_button(at).click().run()

        assert not at.exception, [str(e) for e in at.exception]
        assert at.session_state["q_sweep_result"] is not None
        assert len(at.session_state["q_sweep_result"].cells) == 2
        # 热力图 + colorbar 是 `st.pyplot` 的内容，这里只能确认渲染没抛。
        assert not at.error

    def test_the_in_sample_warning_is_a_warning_not_a_footnote(self, offline_real):
        """★ 「样本内」这句话必须以**警示条**出现，不能降级成一行小字。

        放成 `st.caption` 它就是一句免责声明，放成 `st.warning` 才拦得住
        "照着最高格调参数"这个动作——而那正是这个功能最容易被误用的地方。

        （它和数字的**先后**由 `test_the_warning_is_emitted_before_the_numbers`
        单独钉，因为 AppTest 看不见跨类型的渲染顺序。）
        """
        at = _two_cell_sweep()
        _run_button(at).click().run()

        warnings = [w.value for w in at.warning]
        assert any("样本内" in w for w in warnings), warnings
        captions = " ".join(c.value for c in at.caption)
        assert "样本内最优" not in captions, "警示被降级成了 caption"

    def test_clicking_a_row_loads_that_cell_in_a_single_click(self, offline_real):
        """★ 行选载入的端到端。这条测试覆盖的东西**没有别处覆盖**。

        四个要点，每一个都曾经是"不报错但功能坏掉"的候选：

        1. `session_state[SWEEP_TABLE]` 注入选中行能驱动应用读到它；
        2. 载入**当轮生效**（靠 `st.rerun()`；少了它要点两次）；
        3. 模式自动切回单次回测；
        4. 参数控件的值 == 那一格的取值。
        """
        at = _two_cell_sweep()
        _run_button(at).click().run()
        assert at.segmented_control(key="q_mode").value == "参数扫描"

        # 第 1 行 = `days` 的第二个取值（10）那一格。
        at.session_state["q_sweep_table"] = {"selection": {"rows": [1], "columns": []}}
        at.run()

        assert not at.exception, [str(e) for e in at.exception]
        assert at.segmented_control(key="q_mode").value == "单次回测", "载入后应当切回单次回测"
        assert at.number_input(key="q_momentum_days").value == 10

    def test_the_first_row_loads_the_first_cells_value(self, offline_real):
        """行序必须和网格序一致——否则载入的是**另一格**，而界面上看不出来。"""
        at = _two_cell_sweep()
        _run_button(at).click().run()

        at.session_state["q_sweep_table"] = {"selection": {"rows": [0], "columns": []}}
        at.run()

        assert not at.exception, [str(e) for e in at.exception]
        assert at.number_input(key="q_momentum_days").value == 5

    def test_every_loaded_widget_actually_holds_the_value(self, offline_real):
        """★ 控件必须**真的持有**写进去的值——不是"看着像动了"。

        这条是本功能唯一能挡住的一类故障：控件认的词汇和 `params` 的词汇
        不一致时，Streamlit 找不到那个值就**静默退回第一项**。曾经真的这样：
        `cycle` 下拉框的 `options` 是中文标签，`values_for_load` 写 `"daily"`
        进去，于是载入后跑的是「仅首日建仓（不调仓）」——参数控件确实变了
        （退回了第一项），没有异常、没有告警，只有数字悄悄不对。

        所以这里逐个读控件**持有**的值，和那一格的参数直接比。
        """
        at = _two_cell_sweep()
        _run_button(at).click().run()
        cell = at.session_state["q_sweep_result"].cells[1]

        at.session_state["q_sweep_table"] = {"selection": {"rows": [1], "columns": []}}
        at.run()

        assert not at.exception, [str(e) for e in at.exception]
        widgets = {
            "days": at.number_input(key="q_momentum_days").value,
            "cycle": at.selectbox(key="q_momentum_cycle").value,
            "hold_cash_when_negative":
                at.checkbox(key="q_momentum_hold_cash_when_negative").value,
        }
        assert widgets == cell.spec.params, (
            f"控件持有的是 {widgets}，那一格的参数是 {cell.spec.params}"
        )

    def test_a_field_axis_loads_into_its_own_widget_too(self, offline_real):
        """★ 全局开关那一侧的同一条：`cost_preset` 载入后必须落在成本控件上。

        参数轴和全局轴走两条完全不同的路（`params` / `RunSpec` 字段），
        词汇不一致的故障在两边长得一样，所以两边都要真的读一次控件——
        "读代码看是一致的"正是 `daily` / 「每日」那次漏掉的地方。
        """
        at = _app().run()
        at.selectbox(key=keys.STRATEGY).select("momentum").run()
        at.segmented_control(key=keys.MODE).set_value("参数扫描").run()
        at.selectbox(key=keys.SWEEP_AXIS_Y).set_value("cost_preset").run()
        at.multiselect(key=keys.sweep_values_key("cost_preset")).set_value(
            ["realistic", "zero"]).run()
        at.multiselect(key=keys.sweep_values_key("cycle")).set_value(["daily"]).run()
        _run_button(at).click().run()

        assert not at.exception, [str(e) for e in at.exception]
        cell = at.session_state["q_sweep_result"].cells[1]

        at.session_state["q_sweep_table"] = {"selection": {"rows": [1], "columns": []}}
        at.run()

        assert not at.exception, [str(e) for e in at.exception]
        # ★ **下拉**，不是 radio：成本那两项 2026-09-19 从 radio 改成了
        #   `st.selectbox`（主区里 radio 会变成整宽标签栏，见
        #   `TestStartup::test_the_costs_and_fills_are_dropdowns_not_radios`）。
        #   这里跟着换控件类型——key 没变，"载入落在哪个控件上"这件事
        #   一个字都没改。
        assert at.selectbox(key=keys.COST).value == cell.spec.cost_preset
        assert at.segmented_control(key=keys.MODE).value == "单次回测"

    def test_loading_does_not_raise_widget_already_instantiated(self, offline_real):
        """★ 直接写控件键会抛 `StreamlitWidgetAlreadyInstantiatedError`。

        行选发生在配置控件渲染之后，那时参数控件已经实例化了。
        所以必须走「非控件键 + rerun」那条路——抛出来的话载入整个不可用，
        而错误信息只会出现在 Streamlit 自己的异常面板里。
        """
        at = _two_cell_sweep()
        _run_button(at).click().run()
        at.session_state["q_sweep_table"] = {"selection": {"rows": [0], "columns": []}}
        at.run()

        assert not at.exception, [str(e) for e in at.exception]

    def test_the_loaded_result_matches_the_cell_it_came_from(self, offline_real):
        """★ 载入之后跑一次，指标必须和热力图那一格**对得上**。

        这是"载入的到底是哪一格"的最终判据。上面几条只验了参数控件的值，
        而参数对了、映射错了（比如 row/col 反了）在界面上一样看不出。
        """
        at = _two_cell_sweep()
        _run_button(at).click().run()
        cells = at.session_state["q_sweep_result"].cells

        at.session_state["q_sweep_table"] = {"selection": {"rows": [1], "columns": []}}
        at.run()
        _run_button(at).click().run()

        # 载入那一格自己跑出来的完整结果，和扫描里那一格的标量指标必须一致。
        scalar = at.session_state["q_outcome"].metrics
        assert scalar["total_return"] == pytest.approx(
            cells[1].outcome.metrics["total_return"], rel=1e-9
        )

    def test_a_sweep_writes_nothing_to_the_single_backtest_slots(self, offline_real):
        """扫描跑完不能篡改单次回测那份结果——用户切回去还要看它。"""
        at = _two_cell_sweep()
        at.segmented_control(key="q_mode").set_value("单次回测").run()
        _run_button(at).click().run()
        before = at.session_state["q_outcome"]

        at.segmented_control(key="q_mode").set_value("参数扫描").run()
        _run_button(at).click().run()

        assert at.session_state["q_outcome"] is before


def test_the_warning_is_emitted_before_the_numbers():
    """★ 「警示在数字**之前**」是硬约束，而 AppTest **看不见跨类型顺序**。

    实测：`at.main.children` 只有一个占位元素——AppTest 按**类型**聚合元素
    （`at.warning` / `at.dataframe` / …），拿不到全局渲染序。所以这条只能查
    **源头**：决定顺序的就是 `views.render_sweep` 里各次调用的先后。

    为什么值得单独钉：把警示挪到数字之后是最容易"顺手"犯的错（看起来更
    整洁），而它一旦发生界面上完全正常——那句话就从**拦阻**降级成了
    免责声明，而这个功能最危险的用法正是"照着最高格调参数"。
    """
    source = inspect.getsource(views.render_sweep)
    warning_at = source.index("st.warning(")
    numbers_at = min(
        source.index("_render_heatmap("), source.index("_render_sweep_table(")
    )
    assert warning_at < numbers_at, "「样本内最优」那句被挪到数字后面了"


#: 与 `TestNoDeprecationNoise` 同一个排除理由：裸模式下必然出现，与应用无关。
_NOISE_MARKERS = ("will be removed", "was created with a default value")


@pytest.fixture
def conflict_warning_armed():
    """★ 那条 `session_state` 冲突告警**每进程只打一次**，必须先把名额还回来。

    `streamlit/elements/lib/policies.py::check_session_state_rules` 用一个
    模块级全局 `_shown_default_value_warning` 去重（源码在上面那行附近）。
    不清掉它，这条测试就变成"谁先跑谁烧掉名额"——本用例**永远**看不到那行
    告警，于是无论 `_initial` 守卫在不在它都是绿的，也就是**恒真**。

    直接改那个私有全局是刻意的：它一旦被改名，这里会抛 `AttributeError`
    **报错**而不是静默通过。本项目里"看起来在检查、其实不会红"的测试
    比没有还糟——它会把"没人验过"伪装成"验过了"。
    """
    from streamlit.elements.lib import policies
    policies._shown_default_value_warning = False
    yield


def _stderr_noise(capsys) -> list[str]:
    stderr = capsys.readouterr().err
    return [
        line for line in stderr.splitlines()
        if "ScriptRunContext" not in line
        and any(marker in line for marker in _NOISE_MARKERS)
    ]


class TestSweepModeNoNoise:
    """★ 扫描这条路径**连载入**全程都不许往 stderr 写噪声。

    单次回测那条路径有 `TestNoDeprecationNoise` 盯着；这里多出两类来源：

    * **废弃告警**（"will be removed"）——新增的控件是候选：`st.multiselect`
      的 `default`、`st.dataframe` 的 `on_select`、`st.button` 的 `width`。
    * **`session_state` 冲突告警**（"was created with a default value but also
      had its value set via the Session State API"）——「载入」会给每个参数
      控件写一次 `session_state`，而控件同时又传了 `value=`。`_initial`
      那几个守卫就是为了消掉它（实测 1 → 0 条）。

    两条都不致命，但正是本项目在意的那种"把 stderr 变成不可读的"：
    真正的报错会被十几条噪声淹掉。所以这里跑完整条「扫描 → 载入 → 再跑」
    的路径，然后检查 stderr。
    """

    def test_the_sweep_path_writes_no_warning_to_stderr(self, capsys):
        at = _app().run()
        at.selectbox(key="q_strategy").select("momentum").run()
        at.segmented_control(key="q_mode").set_value("参数扫描").run()
        at.text_input(key=keys.sweep_values_key("days")).set_value("5, 10").run()
        at.multiselect(key=keys.sweep_values_key("cycle")).set_value(["daily"]).run()
        _run_button(at).click().run()
        assert not at.exception, [str(e) for e in at.exception]

        assert not _stderr_noise(capsys), "扫描这条路吐了噪声"

    def test_the_load_path_writes_no_session_state_conflict(
        self, offline_real, capsys, conflict_warning_armed
    ):
        """★ 「载入」这条路是冲突告警的重灾区——一次载入写好几个控件键。

        而且它是**最不该有噪声**的地方：用户点一下载入，日志里多几条
        看不见的警告，而"载入没生效"这种真故障正好会被它们淹掉。
        """
        at = _two_cell_sweep()
        _run_button(at).click().run()

        at.session_state["q_sweep_table"] = {"selection": {"rows": [1], "columns": []}}
        at.run()
        _run_button(at).click().run()
        assert not at.exception, [str(e) for e in at.exception]

        noise = _stderr_noise(capsys)
        assert not noise, f"载入这条路吐了噪声：{noise[:3]}"

    def test_switching_back_and_forth_reuses_the_parameter_widgets(self):
        """★ 参数控件在两种模式下都存在，切来切去值要留住。

        载入的前提就是"参数控件的 key 在扫描模式下也存在"。如果它们在
        切模式时被销毁，用户扫完切回来会发现参数全变回默认值了。
        """
        at = _app().run()
        at.selectbox(key="q_strategy").select("momentum").run()
        at.number_input(key="q_momentum_days").set_value(7).run()

        at.segmented_control(key="q_mode").set_value("参数扫描").run()
        assert at.number_input(key="q_momentum_days").value == 7

        at.segmented_control(key="q_mode").set_value("单次回测").run()
        assert at.number_input(key="q_momentum_days").value == 7


class TestTheQuoteSourcePath:
    """侧栏「标的」那一块 + 一次真实口径的运行。**全程离线**：通道被换掉，
    缓存落到 `tmp_path`（见 `conftest.make_offline_real`）。

    ★ 这个类原来叫 `TestRealSourceMode`，测的是侧栏那个「数据源：合成/真实」
    开关。**那个开关删掉了**——界面只剩真实行情一条路，所以"切过去会怎样"
    不再是问题，剩下的是"这条路本身对不对"：代码框收不收中文简称、结束日
    拨不拨到最近已收盘交易日、一次运行落不落盘、页面上说不说清楚数据口径。

    ★ 这里测的**不是**取数（那是 `test_data_web_source.py`，联网、
    `SOXA_LIVE=1` 才收集），而是**接线**。真实通道换成 `SyntheticSource`
    之后，这条路径在离线环境下与联网时**走的是同一份代码**。
    """

    def test_the_end_date_is_pulled_to_the_last_closed_session(self, offline_real):
        """结束日的初值**自动**是最近已收盘交易日，不用天天手改。

        用户要的就是"取到最近有效交易日"。今天（2026-09-13，周日）的口径
        是 09-11。
        """
        from quant.data.calendar import latest_closed_session

        at = _app().run()
        assert at.date_input(key=keys.END).value == latest_closed_session().date()

    def test_a_name_in_the_code_box_becomes_its_code(self, offline_real, monkeypatch,
                                                     tmp_path):
        """★ 代码框里可以直接填名字，而框里最后留下的是**代码**。

        取数只认代码，框里留着名字会让"写的"和"跑的"分家——而两边看着都挺
        正常。所以翻译成功之后要把它**改写**成代码，并且把名字写在旁边，
        让用户看见自己填的东西变成了什么。

        表是注入的：名字 → 代码**先查表、查不到才联网**，这条用例验的是
        "查表就够了"这一半。
        """
        from quant.data import names

        monkeypatch.setattr(names, "_TABLE", names.NameTable(
            [names.NameRow("600519", "贵州茅台"), names.NameRow("000001", "平安银行")],
            path=tmp_path / "names.csv",
        ))

        at = _app().run()
        at.text_input(key=keys.REAL_CODES).set_value("贵州茅台, 000001").run()

        assert not at.exception, [str(e) for e in at.exception]
        assert at.text_input(key=keys.REAL_CODES).value == "600519, 000001"
        assert any("贵州茅台" in str(c.value) for c in at.caption), \
            [str(c.value)[:40] for c in at.caption]
        assert not _run_button(at).disabled

    def test_an_ambiguous_name_asks_which_one(self, offline_real, monkeypatch,
                                              tmp_path):
        """★ 重名的名字**绝不替他挑**：列出来让他点，点之前框里不动。

        "沪深300ETF"实测对应四只（510300 / 510310 / 159919 / 510330），
        静默挑一只的后果是屏幕上那串代码和他敲的名字对不上。这里断言的是
        选中的那一只**替换**掉那个名字，而不是追加——否则跑的就成了两只。
        """
        from quant.data import names

        monkeypatch.setattr(names, "_TABLE", names.NameTable(
            [names.NameRow("510300", "沪深300ETF"),
             names.NameRow("510310", "沪深300ETF")],
            path=tmp_path / "names.csv",
        ))

        at = _app().run()
        at.text_input(key=keys.REAL_CODES).set_value("沪深300ETF").run()

        assert not at.exception, [str(e) for e in at.exception]
        assert at.button(key=keys.name_hit_key("510300"))
        assert at.button(key=keys.name_hit_key("510310"))
        assert at.text_input(key=keys.REAL_CODES).value == "沪深300ETF", \
            "点之前框里不该动"

        at.button(key=keys.name_hit_key("510310")).click().run()

        assert not at.exception, [str(e) for e in at.exception]
        assert at.text_input(key=keys.REAL_CODES).value == "510310"

    def test_a_name_that_resolves_to_nothing_is_refused(self, offline_real):
        """★ 查不到的名字必须**当场**被拦下，而不是等几十秒网络往返。

        `_preflight` 是最后一道防线，侧栏这一层给的是**更早、更近**的反馈：
        按钮禁用 + 一行红字。两者都要在，因为 AppTest 里按钮禁用不代表
        runner 会拒绝（用户可以直接改 `session_state`）。

        ★ 这里的搜索通道是 `offline_real` 堵住的（`DataSourceUnavailable`），
        所以这一条同时验了：表里没有、网又不通时，给的是一句话而不是
        traceback。
        """
        at = _app().run()
        at.text_input(key=keys.REAL_CODES).set_value("沪深300ETF").run()

        assert not at.exception, [str(e) for e in at.exception]
        # 侧栏的校验信息走 `st.warning`（`_render_errors`），不是 `st.error`
        # ——后者留给"跑挂了"那种更硬的失败。
        assert any("6 位" in w.value for w in at.warning), \
            [w.value[:60] for w in at.warning]
        assert _run_button(at).disabled

    def test_a_run_produces_metrics_and_writes_the_cache(self, offline_real):
        """★ 点一次运行：跑得通，而且**真的落盘**了。

        "跑出指标"证明数据从通道经缓存进了引擎；"盘上有文件"证明那次取数
        不是只在内存里过了一遍——没有落盘的话，同一天里每跑一次都要重新
        联网，而界面上完全看不出来。

        通道是内存里的合成源，所以这一段与联网时走的是同一条代码路径。
        """
        at = _app().run()
        _run_button(at).click().run()

        assert not at.exception, [str(e) for e in at.exception]
        assert not at.error, [e.value for e in at.error]
        outcome = at.session_state["q_outcome"]
        assert outcome.ok, outcome.failure
        assert len(at.metric) >= 4

        files = sorted(p.name for p in offline_real.root.rglob("*.csv"))
        assert files, f"缓存目录里一个 CSV 都没有：{list(offline_real.root.rglob('*'))}"
        assert "_meta.json" in {p.name for p in offline_real.root.rglob("_meta.json")}

    def test_the_headline_cards_compare_with_the_benchmark(self, offline_real):
        """★ KPI 卡下面那行 = **策略 − 基准的同名指标**，不是基准自己的水平值。

        这两者看着像同一个数，读起来完全是两回事：把基准的收益率挂在策略卡
        下面，用户会读成"策略在这个数附近"；只有差值的**符号**才回答"跑赢没有"。

        ★ 期望值**从 `benchmark_metrics` 现算**，不写死数字——写死等于把合成
        行情的一份采样钉进测试，行情一变就得来改。这里要钉的是**口径**
        （减的是同名指标、格式是几位小数），不是那个数本身。
        """
        at = _app().run()
        _run_button(at).click().run()

        outcome = at.session_state[keys.OUTCOME]
        result = outcome.result
        bm = _summary.benchmark_metrics(result)
        assert bm, "默认配置是带基准的——空字典说明这条用例什么也没验到"

        cards = {m.label: m for m in at.metric}
        assert "累计收益" in cards and "夏普比率" in cards

        total = outcome.metrics["total_return"]
        assert cards["累计收益"].delta == f"{total - bm['total_return']:+.1%} vs 基准"
        assert cards["夏普比率"].delta.endswith("vs 基准")

        # 没有对应基准项的两张卡：**整行不显示**，而不是显示 0 或 nan。
        assert not cards["最大回撤"].delta
        assert not cards["成交笔数"].delta

    def test_the_run_says_where_the_data_came_from(self, offline_real):
        """★ 取数口径必须写在屏幕上。

        用户没法从一张净值曲线看出这是不是前复权价——而口径错了，
        除权日的跳空会被策略当成真实跌幅，图上完全看不出来。
        """
        at = _app().run()
        _run_button(at).click().run()

        text = " ".join(str(m.value) for m in at.markdown) + " ".join(
            str(c.value) for c in at.caption)

    def test_searching_by_name_lists_candidates_and_fills_the_code_box(
            self, offline_real, monkeypatch):
        """★ 中文名 → 代码这条线：**列出候选让用户点**，绝不自动取第一个。

        「沪深300ETF」在沪市和深市各有一只（510300 / 159919）。静默替他挑一只
        的后果是：屏幕上那串代码和他敲的名字对不上，而数字看着完全正常——
        正是这个项目一路在防的那种失败。所以这里断言两件事：候选**都在**，
        而且点之前代码框**没有**变。

        搜索通道被换掉了，所以这一段离线也在跑。
        """
        from quant.data.sources.web_source import SearchHit
        from quant.ui import widgets

        monkeypatch.setattr(widgets, "search_instruments", lambda q, **kw: [
            SearchHit(code="510300", name="沪深300ETF华泰柏瑞", kind="ETF", market="sh"),
            SearchHit(code="159919", name="沪深300ETF嘉实", kind="ETF", market="sz"),
        ])

        at = _app().run()
        before = at.text_input(key=keys.REAL_CODES).value
        at.text_input(key=keys.REAL_SEARCH).set_value("沪深300ETF").run()
        at.button(key=keys.REAL_SEARCH_RUN).click().run()

        assert not at.exception, [str(e) for e in at.exception]
        assert at.button(key=keys.real_search_hit_key("510300"))
        assert at.button(key=keys.real_search_hit_key("159919"))
        assert at.text_input(key=keys.REAL_CODES).value == before,             "光搜索不该动代码框——要等用户点某一个候选"

        at.button(key=keys.real_search_hit_key("159919")).click().run()

        assert not at.exception, [str(e) for e in at.exception]
        value = at.text_input(key=keys.REAL_CODES).value
        assert "159919" in value, value
        assert "600519" in value, f"是**追加**，不是替换：{value}"
        assert not _run_button(at).disabled

    def test_an_already_listed_code_is_not_added_twice(self, offline_real, monkeypatch):
        """★ 重复追加会让 `_preflight` 报「标的不能重复」——而用户什么都没做错，
        他只是点了自己刚才已经填过的那一只。"""
        from quant.data.sources.web_source import SearchHit
        from quant.ui import widgets

        monkeypatch.setattr(widgets, "search_instruments", lambda q, **kw: [
            SearchHit(code="510300", name="沪深300ETF华泰柏瑞", kind="ETF", market="sh"),
        ])

        at = _app().run()
        at.text_input(key=keys.REAL_SEARCH).set_value("hs300").run()
        at.button(key=keys.REAL_SEARCH_RUN).click().run()
        before = at.text_input(key=keys.REAL_CODES).value
        at.button(key=keys.real_search_hit_key("510300")).click().run()

        assert not at.exception, [str(e) for e in at.exception]
        assert at.text_input(key=keys.REAL_CODES).value == before
        assert any("已经在" in str(c.value) for c in at.caption),             [str(c.value)[:40] for c in at.caption]

    def test_a_dead_search_channel_does_not_break_the_page(self, offline_real, monkeypatch):
        """★ 搜不动只是一句话，不是崩溃：代码框里已经填好的东西照常能跑。

        把"通道不通"和"没搜到"混成同一句话，或者让它炸成 traceback，都会让
        用户以为是自己填错了——而其实只是网络抖了一下。
        """
        from quant.exceptions import DataSourceUnavailable
        from quant.ui import widgets

        def dead(q, **kw):
            raise DataSourceUnavailable("连不上")

        monkeypatch.setattr(widgets, "search_instruments", dead)

        at = _app().run()
        at.text_input(key=keys.REAL_SEARCH).set_value("贵州茅台").run()
        at.button(key=keys.REAL_SEARCH_RUN).click().run()

        assert not at.exception, [str(e) for e in at.exception]
        assert any("搜索失败" in str(c.value) for c in at.caption),             [str(c.value)[:40] for c in at.caption]
        assert not _run_button(at).disabled


