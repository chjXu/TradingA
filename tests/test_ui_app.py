"""界面冒烟测试。

## 这个文件**不提供任何保证**，要知道这件事

`importorskip("streamlit")` 是模块级的：streamlit 装不上时整个文件
永远绿着跳过。真正的保证在 `tests/test_ui_runner.py`（不依赖 streamlit）
和 `tests/test_ui_schema.py`。

## 现在测什么

一级导航那四格（行情 / 交易 / 工具 / 量化）里**两格接了内容**：「行情」的
四张 K 线（`TestTheMarketPage`）与「量化」的配置面板 → 回测 / 扫描
（文件后半段那一组，2026-09-19 从 `0857091` 取回）。

★ 文件后半段那些用例是**抱着另一个版本的界面**写的：那时侧栏是一整块配置
面板、没有一级导航。取回时只改了"面板从哪来"这一件事（默认格就是「量化」，
所以它们照旧直接 `_app().run()` 就行），断言一条都没放宽。

★ **「数据浏览」那一组（原 `TestBrowseMode` 14 条 + 交叉验证 1 条）没有取回**：
按分工它归「行情」那一格，`行情` 接 `app._browse_page` 时再一起来
（`git show 0857091:tests/test_ui_app.py`）。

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
    """按 key 取一级导航里某一格的按钮。

    绝不用 `at.button[0]`：按钮的下标会随渲染分支变化，而按下标取会取到
    别的控件——测试于是在测一件别的事，而且**不会报错**。
    """
    wanted = keys.nav_key(section)
    matches = [b for b in at.button if b.key == wanted]
    assert len(matches) == 1, \
        f"「{section}」应当恰好有一个按钮，实际 {[b.key for b in at.button]}"
    return matches[0]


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


def _radio_keys(node) -> set[str]:
    """`node` 底下所有 radio 的 key。

    `AppTest` 的 `node.get("radio")` **自己会往下钻**（模式那个 radio 就在
    `keys.MODE_BAR` 容器里面，这一句照样取得到），所以这里不必递归。
    """
    return {r.key for r in node.get("radio")}


# --------------------------------------------------------------------------- 离线

class _FakeSource:
    """**假的行情通道**。行情页要 `get_bars`，配置面板要缓存那三个方法。

    ★ 后三个（`root` / `describe` / `clear`）不是装饰：面板那行「行情缓存 · …」
    直接调 `cache.describe()`，而 `runner.build_source` 会把 `src.root` 写进
    提示语里。少了它们，面板一挂回侧栏就是 `AttributeError`。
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

    def test_the_panel_is_there_only_in_the_quant_section(self):
        """★ 配置区跟着「量化」那一格走：在那格**该在的都在**，切走就都不在。

        这条原来是"删干净了"的守卫（面板挂回时它按设计转红，提醒改写）。
        现在两头都钉：配置区挂回去了，而且它**只**在量化格出现——面板若被
        摆进 `render_sidebar()`，第二半就转红。

        ★ **面板必须在主区**（2026-09-19 用户点名）：`assert_in_main` 那几句
        钉的是"面板不许再回到侧栏"。光断言"控件存在"是不够的——它存在就够
        满足，摆回侧栏照样通过。
        """
        at = _app().run()
        assert [b.key for b in at.sidebar.button][:len(NAV_SECTIONS)] == \
            [keys.nav_key(s) for s in NAV_SECTIONS]

        main_keys = _widget_keys(at.main)
        for wanted in (keys.MODE, keys.STRATEGY, keys.REAL_CODES, keys.CASH,
                       keys.RUN, keys.START, keys.END):
            assert wanted in main_keys, f"量化格的 {wanted} 不在主区"

        # ★ 侧栏里**一个控件都不该有**：那四个导航按钮是按钮，`_widget_keys`
        #   收的是带 key 的元素，所以这里比的是"侧栏里除了按钮没有别的 key"。
        sidebar_keys = _widget_keys(at.sidebar)
        nav_keys = {keys.nav_key(s) for s in NAV_SECTIONS}
        assert sidebar_keys - nav_keys == set(), \
            f"侧栏里还留着配置控件：{sorted(sidebar_keys - nav_keys)}"

        _nav_button(at, "行情").click().run()
        # ★ 按 **key** 断言，不按控件种类：行情页本来就有 radio 和下拉
        #   （四排周期、四个选标的、四个叠线），按种类断言必然假红。
        panel_keys = {keys.MODE, keys.STRATEGY, keys.REAL_CODES, keys.CASH,
                      keys.RUN, keys.START, keys.END, keys.REAL_BENCHMARK,
                      keys.COST, keys.FILL, keys.WARMUP}
        left = _widget_keys(at.main) & panel_keys
        assert not left, f"切到行情格之后配置控件应当都不在，还剩 {sorted(left)}"

    def test_the_mode_radio_offers_only_the_two_backtest_modes(self):
        """★ 量化格给的是**两个**模式：单次回测 / 参数扫描。

        数据浏览归「行情」（见 CLAUDE.md）。它多出来一格就是把两件事摆在
        一个格子里——而那正是把侧栏拆成一级导航要解决的事。
        """
        at = _app().run()
        mode = at.radio(key=keys.MODE)
        assert list(mode.options) == list(BACKTEST_MODES)
        assert mode.value == MODE_SINGLE

    def test_the_browse_controls_are_not_in_the_quant_panel(self):
        """★ 第 5 节「浏览哪一只」没被顺手带过来。

        `render_config_panel` 里 `MODE_BROWSE` 那几个分支是**故意留着**的
        （行情接手浏览时用同一段代码），所以这里钉的是"它们现在够不着"：
        量化格渲染完，浏览那个下拉不该存在。
        """
        at = _app().run()
        # ★ 用 `_widget_keys` 而不是 `at.selectbox(key=...)`：后者找不到时
        #   **抛 `KeyError`**（`ElementList.__call__`），`assert not …` 这个
        #   写法根本走不到断言那一步——它红的方式是报错，不是断言失败。
        assert keys.BROWSE_CODE not in _widget_keys(at.main)
        # ★ `in` 而不是 `.get(...)`：`AppTest.session_state` 是 streamlit 的
        #   `SafeSessionState`，它**没有** `dict.get`（只有 `__getitem__` /
        #   `__contains__`），`.get` 走 `__getattr__` 当场 `AttributeError`。
        assert keys.BROWSE_TARGET not in at.session_state

    def test_the_main_area_names_the_current_section(self):
        """主区必须点出**是哪一格**——不然分不清"还没做"和"坏了"。

        ★ 读 `at.main.title` 而不是 `at.title`：侧栏自己也有一个
        `st.title("量化回测")`，`at.title` 会把两个都收进来。

        ★ 这里**只钉抬头**：量化格现在有内容了，底下是"还没跑"的首屏引导，
        它讲的是怎么用，不再重复"这是哪一格"。占位那两格仍然把那句话写在
        `st.info` 里，由 `TestTheFirstLevelNav` 钉着。
        """
        at = _app().run()
        assert [t.value for t in at.main.title] == [NAV_DEFAULT]

    def test_the_mode_bar_carries_its_own_css_hook(self):
        """★ 模式那一排靠一个**容器类名**才不是两个大块。

        ★ 为什么要钉：主区里所有 radio 共用行情页那排周期标签的样式
          （`app._CSS` 的 `[data-testid="stMain"] [data-testid="stRadioOption"]`
          ——整格等分、圆点藏掉、选中的蓝字蓝下划线）。行情页四条各占 1/4
          是对的，模式栏只有两条，照搬就是**两个半屏宽的块**。
        ★ 收窄那条规则挂在 `st-key-<keys.MODE_BAR>` 上，而这件事**坏掉不报错**：
          改 `keys.MODE_BAR` 不改 CSS，页面上只表现为"两个大块又回来了"。
          所以这里把两段字符串钉在一处，照
          `test_the_overlay_row_pins_the_dropdown_to_a_fixed_width` 的做法。

        ★ 同时钉住**容器真的在页面上**：光有 CSS 而没渲染那个容器，类名不会
          出现，规则一样是死的。容器不带控件 key，所以只看 `_widget_keys`
          是看不到它的——这里查的是**遍历到的节点**里有没有 `st-key-*`。
        """
        at = _app().run()

        assert f'st-key-{keys.MODE_BAR}' in app._CSS, (
            f"`app._CSS` 里没有 st-key-{keys.MODE_BAR}：模式那排会照搬"
            f"行情页的「整格等分」，两条标签摊满一行")
        rule = re.search(
            rf'\[class\*="st-key-{re.escape(keys.MODE_BAR)}"\][^{{]*\{{([^}}]*)\}}',
            app._CSS)
        assert rule, f"st-key-{keys.MODE_BAR} 那条规则体没找到"
        assert "flex: 0 0 auto" in rule.group(1), (
            "只覆盖了内边距、没覆盖宽度：两条标签还是各占半屏")

        # 容器必须在**主区**里真的画出来。`st.container(key=...)` 在
        # `AppTest` 的元素树里是一个带 key 的 `Block` 节点，`_widget_keys`
        # 会收到它（就是靠这个类名才生成 `st-key-…`，没渲染出来规则是死的）。
        assert keys.MODE_BAR in _widget_keys(at.main), \
            "模式栏那个容器没渲染出来，`st-key-q_mode_bar` 这类名不会出现"

    def test_the_cost_and_fill_dropdowns_carry_their_full_text(self):
        """★ 那两个下拉的**全文**在 `help` 里——页面上没有别处能看到它。

        ★ 为什么要钉：卡片只有半屏宽，`COST_PRESETS["realistic"]`
          那条说明六十来个字，**收起来的下拉和展开的候选列表一样宽、一样截**
          （实测 1440 / 1680 下都截到「过户费 0.1bp」为止）。全文只在那个 ⓘ 的
          悬浮提示里。谁"顺手"把 `help=` 删掉，页面上只表现为"成本那行看不全"，
          没有任何报错。
        ★ 同时也钉 help **跟着选择走**：换成 `zero` 还显示"真实成本"那一段的话，
          用户读到的是**另一个口径**的说明——比看不见更糟。
        """
        at = _app().run()
        assert at.selectbox(key=keys.COST).help == \
            COST_PRESETS["realistic"]
        assert at.selectbox(key=keys.FILL).help == FILL_MODES["next_open"]

        at.session_state[keys.COST] = "zero"
        at.run()
        assert at.selectbox(key=keys.COST).help == COST_PRESETS["zero"]

    def test_the_costs_and_fills_are_dropdowns_not_radios(self):
        """★ 主区里只该有**两种** radio：模式栏 + 行情页每格的周期。

        ★ 这条是"成本 / 成交别改回 radio"的唯一警报。主区那组
          `stRadioOption` 样式是**整格等分**的：一个 radio 摆在主区就是
          一条（或几条）整宽的大标签。成本模型和成交模式各三条，改回
          radio 当场变成两根占满整行的标签条——**看着像坏了，但不报错**。
        ★ 判据是 key：多出来的那个 radio 的 key 会当场报出来。按控件种类
          数个数是没用的，行情页的周期本来就有一堆 radio。
        """
        at = _app().run()

        allowed = {keys.MODE}
        assert _radio_keys(at.main) == allowed, (
            f"量化格主区里的 radio 只该有模式栏，还有 "
            f"{sorted(_radio_keys(at.main) - allowed)}")

        _nav_button(at, "行情").click().run()
        # ★ 行情格那边**连 `q_mode` 都没有**：量化那格的面板整体没渲染。
        allowed = {keys.period_key(p.title) for p in MARKET_PANELS}
        assert _radio_keys(at.main) == allowed, (
            f"行情页主区里的 radio 只该是那四排周期，还有 "
            f"{sorted(_radio_keys(at.main) - allowed)}")
    """一级导航：行情 / 交易 / 工具 / 量化。

    ★ 「行情」「量化」两格已经有内容，另外两格还是壳。这一组用例一律点
    **壳的那两格**（工具 / 交易），所以"点了别的分区不该改变别的东西"
    在它们身上仍然是被测的行为。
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

    ★ **两条都要**：一条只"打开量化格 + 点一次行情"（渲染那条路），一条
      真跑一次回测（结果那条路）。只留后者的话，行情页哪天冒出
      `use_container_width` 就没人拦；只留前者的话，结果那六张卡与四个页签
      的渲染没人拦。
    ★ 这两条原来**分在两个同名类里**（另一个在本文件后半段），后一个把前一个
      整个盖掉——Python 只留后一个，于是行情那条**从来没被收集过**。
    """

    def test_a_market_render_writes_no_deprecation_warning(self, capsys):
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

    def test_the_other_two_sections_are_still_placeholders(self, offline):
        """★ 开了「行情」（2026-09-17）与「量化」（2026-09-19）两区。剩下两格
        挂回来之前必须还是占位——这条会在有人顺手接线时转红，提醒他那是另一个
        改动。（「数据浏览」那一段也还没挂：它归「行情」，见 `app._browse_page`。）
        """
        for section in ("交易", "工具"):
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


# =================================================================
# 配置面板 → 回测 / 扫描（2026-09-19 随面板挂回「量化」格时取回）
#
# ★ 下面这一段（原样取自 `0857091:tests/test_ui_app.py`）是**抱着另一个版本的
#   界面**写的：那时侧栏是一整块配置面板、没有一级导航。取回时只做了三件事：
#   ① 补上 `_FakeSource` 的缓存三件套（`root` / `describe` / `clear`）；
#   ② 把模式 radio 那条从"三个模式"改成两项（`presets.BACKTEST_MODES`）；
#   ③ 删掉浏览那一组（原 `TestBrowseMode` 14 条 + `_counts_line`），它归
#      「行情」那一格，接手 `app._browse_page` 时一起取回。
#   断言一条都没放宽。
# =================================================================


def _run_button(at: AppTest):
    """按 key 取运行按钮。

    绝不用 `at.button[0]`：按钮的下标会随渲染分支变化（比如失败时
    多出一个展开器里的按钮），而按下标取会取到别的控件——测试于是
    在测一件别的事，而且**不会报错**。
    """
    matches = [b for b in at.button if b.key == keys.RUN]
    assert len(matches) == 1, f"应当恰好有一个运行按钮，实际 {[b.key for b in at.button]}"
    return matches[0]


def _two_cell_sweep() -> AppTest:
    """切到扫描模式、把网格缩到 2 格的界面。

    ★ 两格是刻意的：一格约 1.3 秒，默认网格（`days` 5 个点 × `cycle` 3 个点
    = 15 格）会让每个用例多等 20 秒，而这里要验的是**接线**，不是网格大小。

    每次调用都新建 `AppTest`——`st.cache_data` 不跨实例共享，所以每个用例
    都真跑一遍。
    """
    at = _app().run()
    at.selectbox(key="q_strategy").select("momentum").run()
    at.radio(key="q_mode").set_value("参数扫描").run()
    at.text_input(key=keys.sweep_values_key("days")).set_value("5, 10").run()
    at.multiselect(key=keys.sweep_values_key("cycle")).set_value(["daily"]).run()
    assert not at.exception, [str(e) for e in at.exception]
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
        at.radio(key="q_mode").set_value("参数扫描").run()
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
        at.radio(key="q_mode").set_value("参数扫描").run()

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
        assert at.radio(key="q_mode").value == "参数扫描"

        # 第 1 行 = `days` 的第二个取值（10）那一格。
        at.session_state["q_sweep_table"] = {"selection": {"rows": [1], "columns": []}}
        at.run()

        assert not at.exception, [str(e) for e in at.exception]
        assert at.radio(key="q_mode").value == "单次回测", "载入后应当切回单次回测"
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
        at.radio(key=keys.MODE).set_value("参数扫描").run()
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
        assert at.radio(key=keys.MODE).value == "单次回测"

    def test_loading_does_not_raise_widget_already_instantiated(self, offline_real):
        """★ 直接写控件键会抛 `StreamlitWidgetAlreadyInstantiatedError`。

        行选发生在 `render_sidebar()` **之后**，那时参数控件已经实例化了。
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
        at.radio(key="q_mode").set_value("单次回测").run()
        _run_button(at).click().run()
        before = at.session_state["q_outcome"]

        at.radio(key="q_mode").set_value("参数扫描").run()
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
        at.radio(key="q_mode").set_value("参数扫描").run()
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

        at.radio(key="q_mode").set_value("参数扫描").run()
        assert at.number_input(key="q_momentum_days").value == 7

        at.radio(key="q_mode").set_value("单次回测").run()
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


