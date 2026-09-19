"""入口。**很薄**——侧栏在 `widgets.py`，主区各分区的渲染在 `views.py`。

```bash
streamlit run quant/ui/app.py
```

## 这个文件只做三件事

1. 画左侧面板、拿回**一级导航选中的那一格**；
2. 按那一格决定主区画什么（`行情` 走 `_market_page`，`量化` 走 `_quant_page`，
   剩下两格一句占位）；
3. 把各分区需要的接线摆好。

所有真实逻辑都在 `runner.py` / `market.py` / `sweep.py` / `browse.py`（都不依赖
streamlit，可单测）。这里刻意不写任何判断——`if strategy == ...`、
`if costs == zero` 这类分支一个都不该出现在这里，它们属于 `schema.py` 和
`views.py`。

## 四个分区一个接一个地建

`行情`（2026-09-17）与 `量化`（2026-09-19）已经接上，**`交易` / `工具` 两格
仍是壳**——点它写一句占位。

`量化` 这一格挂回来的东西：`widgets.render_config_panel(presets.BACKTEST_MODES)`
（模式 radio 只有"单次回测 / 参数扫描"两项）+ `_quant_page` 那段接线
（`_current_spec` → 指纹 → `_run_and_store` → `render_results`）。

★ **还有一段没挂**：`app._browse_page`（数据浏览）与 `views.render_browse*`。
按分工它归 `行情` 那一格（`widgets.py` 那段 ★ 里的原话是"行情要浏览那一套"），
所以它留在本文件末尾的"暂时摘下来的部分"里，一个调用点都没有——**别删**。
`render_config_panel` 里 `MODE_BROWSE` 那几个分支是同一件事的另一半，同理。

## 那时仍然不要用 `st.form`

表单提交按钮在 `AppTest` 里的取用方式和普通按钮不同，而配置面板只需要
"改配置 → 点运行"，普通按钮足够。用普通按钮还多一个好处：**每改一个
控件就重跑一次脚本**，于是"结果已过期"的警示能立刻出现，而表单要等
提交才更新——那就没机会提示了。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

# ★ 入口脚本必须先把**仓库根**放进 `sys.path`，而且必须用绝对导入。
#
# Streamlit 把入口脚本当成一个**孤立的模块**执行（`exec(code, module.__dict__)`），
# `__package__` 是空的——所以 `from . import runner` 会抛
# `ImportError: attempted relative import with no known parent package`。
# 这个错误在 `streamlit run` 和 `AppTest` 下**一模一样**地发生。
#
# 而 Streamlit 只把**脚本所在目录**（`quant/ui/`）加进 `sys.path`，
# 不是当前工作目录，所以 `import quant` 也找不到——除非用户恰好从仓库根
# 启动并且根目录也在路径上。与其要求启动方式，不如自己把根接上：
# `parents[2]` 就是仓库根（app.py → ui → quant → 仓库根）。
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from quant.data.calendar import latest_closed_session       # noqa: E402
from quant.exceptions import ConfigError, QuantError        # noqa: E402
from quant.ui import keys, market, presets, runner, sweep, views, widgets  # noqa: E402
from quant.ui.browse import build_browse                    # noqa: E402
from quant.ui.presets import MARKET_PANELS                  # noqa: E402
from quant.ui.runner import RunOutcome, RunSpec             # noqa: E402
from quant.ui.schema import params_from_ui                  # noqa: E402


@st.cache_data(show_spinner=False, max_entries=8)
def _cached_run(spec_json: str) -> RunOutcome:
    """跑一次回测，按配置指纹缓存。

    ★ 缓存边界**只吃字符串**。不直接把 `RunSpec` 交给 `st.cache_data`：
    那要靠 Streamlit 内部怎么哈希 dataclass / dict，是实现细节，改了会让
    缓存静默失效，或者更糟——两个不同配置命中同一个键。

    而 `spec_cache_key()` 的输出本身就是一份合法的 `to_payload()`，
    所以"键"和"载荷"是同一个字符串，不需要两套序列化。
    """
    return runner.run(RunSpec.from_payload(json.loads(spec_json)))


@st.cache_data(show_spinner=False, max_entries=512)
def _cached_cell(spec_json: str) -> sweep.CellOutcome:
    """跑一格回测，只留能进缓存的那点东西。

    ★ 和 `_cached_run` 是**两条互不相干**的缓存，不能合并。

    `_cached_run` 是 `max_entries=8` 而且返回**整个 `RunOutcome`**（含七百
    多行的净值与权重 DataFrame）。36 格的扫描会立刻把它们互相驱逐——等于
    没有缓存，每轮重跑 36 次——并且吃掉几百 MB。而 `max_entries=512` 配上
    只有标量的 `CellOutcome`，几十格扫描是几十 KB。

    代价：扫完点某一格「载入」时，那一格会被**重跑一次**（约 1.3 秒）。
    这个代价换的是单次回测那条路的内存不被扫描污染。
    """
    return sweep.cell_outcome(
        runner.run(RunSpec.from_payload(json.loads(spec_json)))
    )

#: `session_state` 的键。**定义在 `keys.py`**——「载入」那边也要拼同一批
#: 字符串，散在两处迟早会漂，而漂了不报错。
_KEY_RESULT = keys.OUTCOME       # 上一次成功的 RunOutcome
_KEY_KEY = keys.RESULT_KEY       # 那份结果对应的配置指纹
_KEY_FAILURE = keys.FAILURE      # 上一次失败，失败时结果保持不变

#: 应用图标：Material Symbols 的连字名。**两处共用这一个常量**——浏览器标签页
#: （下面的 `page_icon`）和侧栏标题前那块方牌（`_CSS` 里的 `::before` 用
#: `.replace` 塞进去，因为那段样式里满是 CSS 的花括号，用不了 f-string）。
_APP_ICON = "insights"

st.set_page_config(
    page_title="量化回测", page_icon=f":material/{_APP_ICON}:", layout="wide"
)

#: 页级样式。**只管观感，不含任何判断**——它在这里而不是在 `views.py`，
#: 是因为它和 `set_page_config` 是同一件事（页面外壳），而 `views` 负责的是
#: 「结果长什么样」。
#:
#: ★ 配色**不在这里**，在仓库根的 `.streamlit/config.toml`（theme 那一段）。
#:   两处分开是有意的：那个文件只在工作目录是仓库根时被读到，而这段样式
#:   无论从哪个目录启动都生效——所以观感的**骨架**（间距、卡片、标题）走
#:   这段 CSS，**配色**走配置。
#:
#: ★ 选择器只用 `data-testid`，不用 class 名（`st-emotion-cache-xxxx` 那种
#:   哈希每次发版都变，写它的样式会在某次升级后**静默失效**——页面看着
#:   只是"没那么紧凑了"，没人会去查）。`stMain` / `stMetric` 这些是
#:   streamlit 自己的测试锚点，比 class 稳。
_CSS = """
<style>
  /* 主区整体收紧一档：出厂间距在宽屏上等于把信息摊开，一屏放不下三行。 */
  [data-testid="stMain"] .block-container { padding-top: 2.2rem; padding-bottom: 2rem; }
  [data-testid="stMain"] [data-testid="stVerticalBlock"] { gap: 0.6rem; }

  /* 小节标题加一条左侧色条——页面上"这一段在讲什么"要能一眼扫出来，
     出厂的全靠字号差一档，长页面里扫不动。 */
  [data-testid="stMain"] h3 {
    font-size: 1.02rem;
    padding: 0.1rem 0 0.1rem 0.55rem;
    border-left: 3px solid #2f6fdd;
  }

  /* 指标卡：数字放大、标签压小，差值一行不换行。 */
  [data-testid="stMetric"] {
    background: #fbfcfe;
    border: 1px solid #e3e8ef;
    border-radius: 8px;
    padding: 0.55rem 0.7rem;
  }
  [data-testid="stMetricValue"] { font-size: 1.45rem; line-height: 1.2; }
  [data-testid="stMetricLabel"] p { font-size: 0.78rem; color: #5b6673; }
  [data-testid="stMetricDelta"] { font-size: 0.78rem; }

  /* 侧栏标题（「量化回测」）前面挂一块**应用图标**：窄牌 + 边框，1.1rem × 1.5rem。
     要更窄/更小，改这组数就行（`width` / `height` / `flex-basis` 三处一起改，
     不然 flex 会把宽度拉回去）。
     ★ 用 `::before` 而不是往标题里塞 HTML：`st.title` 仍然是个正经的 h1
       （语义、搜索、无障碍都在），而"长什么样"整块留在样式里——和这个文件
       的分工一致（观感在这，结构在 `widgets.py`）。
     ★ `content` 是 Material Symbols 的**连字**，字体是 streamlit 自己打包的
       （`@font-face` 里就叫 `Material Symbols Rounded`，在
       `static/css/index.*.css` 里核过）。字形与一级导航那四个是同一套，
       图标名与浏览器标签页共用 `_APP_ICON`。 */
  [data-testid="stSidebar"] h1::before {
    content: "__APP_ICON__";
    font-family: "Material Symbols Rounded";
    font-feature-settings: "liga";
    font-size: 0.8rem;
    color: #2f6fdd;
    width: 1.1rem; height: 1.5rem; flex: 0 0 1.1rem;
    display: inline-flex; align-items: center; justify-content: center;
    border: 1px solid #d8e2f4;
    border-radius: 0.3rem;
    background: #ffffff;
    margin-right: 0.4rem;
    vertical-align: middle;
  }

  /* 侧栏：标题压小，控件之间收紧 */
  [data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.55rem; }
  [data-testid="stSidebar"] h1 { font-size: 1.25rem; }
  [data-testid="stSidebar"] h3 { font-size: 0.95rem; }

  /* 表格头稍微加深，和卡片边框同一族颜色 */
  [data-testid="stDataFrame"] { border: 1px solid #e3e8ef; border-radius: 8px; }

  /* 行情页 K 线的**高度跟着窗口高矮走**（2026-09-18 起）。
     ★ 为什么要 CSS：`views._market_chart` 里那个 `height` 是**死像素**，而
       服务端**不知道窗口多高**——想让图在竖屏上长起来，只能把这件事交给
       浏览器。所以那条路是 `st.plotly_chart(height="stretch")`（元素撑满
       容器）+ 这里给容器一个高度。
     ★ 那个 `clamp` 的三段各有理由：
       · 地板 **340px** = `views._MARKET_CHART_HEIGHT`，也就是改之前那个死数
         ——**任何窗口下都不会比原来更矮**，这条改动只往"变大"的方向走；
       · 中间 `50vh - 22rem` 是从**实测倒推**的：整页高 = 固定开销 + 2×图高
         （四格是 2×2 两排），实测**固定开销 645px**（页头 + 两排的标题 + 三行
         控件 + 说明：图 340px 时最后一格底边在 **1325px**，1325 − 2×340 = 645），
         所以一格最多 `(100vh − 645) / 2 = 50vh − 20.2rem`，取 **22rem** 留
         59px 余量。★ 于是"**装得下就一定装得下**"：视口高 ≥ 约 1384px 时
         这幅图开始长（低于它压在地板上），一路长到 720px 封顶为止。
       · 上限 **720px**：再高就是"一根蜡烛占半屏"，2×2 的意义就没了。
       ★ 实测（playwright，视口宽 1680，量的是**最后一格的底边**——`stMain`
       的 `scrollHeight` 不行，它被主区自己的高度顶着，恒等于视口高）：

           视口高   图高   最后一格底边
            900    340      1325   ← 地板那一档，与改之前逐像素相同
           1080    340      1325
           1200    340      1325
           1440    368      1381   ← 开始长，仍在一屏内
           1600    448      1541
           1920    608      1781
           2160    720      2085   ← 封顶

       ★ **别把中段调回 `16rem`**：那是照"每排约 250px 开销"估的（估错了，
       实测是 645/2 ≈ 322），16rem 会让 1440 高的窗口上最后一格底边跑到
       1573px——第二排被挤出一屏，而图看着"变大了"，**不报错**。
     ★ `!important` 在这一版**不是必须的**（实测：`stPlotlyChart` 那三层
       ——它自己、`stFullScreenFrame`、`stElementContainer`——的 `style` 属性
       都是空的，没有行内高度跟这条规则争）。留着是因为 `height="stretch"`
       这种参数将来完全可能被实现成行内样式，而那种退化在页面上只表现为
       "大屏上图还是那么矮"——**不报错**。
     ★ 选择器是 `stPlotlyChart`——**全应用只有这一处用 plotly**
       （浏览页和结果页都是 matplotlib 的 `st.pyplot`）。哪天别处也用 plotly，
       这条要收窄到行情页那个容器上，别留着它去改别的页面。 */
  [data-testid="stMain"] [data-testid="stPlotlyChart"] {
    height: clamp(340px, calc(50vh - 22rem), 720px) !important;
  }

  /* 行情页「均线 ▾ + 读数」那一行：**左边那格钉死 96px**（2026-09-18 起）。
     ★ 为什么要 CSS：`st.columns` 的 `spec` 只收**比例**（`[96, "stretch"]`
       当场抛 `StreamlitInvalidParameterTypeError`），而比例是按窗口算的
       ——窄了就把「布林线」截成「布…」，**截断不报错**。所以格子这里钉死，
       控件那边也钉死（`widgets._OVERLAY_SELECT_WIDTH`，同一个数）。
     ★ 为什么不用 `st.container(horizontal=True)` 让两个元素自己排：那样读数
       变成**按内容宽**排（实测同一份读数：横向容器里 498px，列里 592px 且跟着
       窗口缩），窗口一窄它不缩、整行往外顶。
     ★ `!important` 在这一版**不是必须的**（实测：把两个 `!important` 去掉重跑，
       左格照样是 96px——列宽是**样式表**给的，那几个 `stColumn` 的 `style`
       属性都是空的，这条选择器已经压过它）。留着是防哪天 streamlit 改成写行内
       宽度——那种退化**不报错**，只表现为"窗口一窄字又少了一截"。
     ★ 选择器挂在**那一行的容器**上（`keys.overlay_row_key` →
       `st-key-q_market_overlay_row_<区域名>`），不是挂在所有 `stColumn` 上：
       这条要只管行情页那一行。★ 那个类名是**接口**，改 key 等于这条静默失效
       （页面看着只是"叠线那格又变宽了"）。 */
  [class*="st-key-q_market_overlay_row_"] [data-testid="stColumn"]:first-child {
    flex: 0 0 96px !important;
    min-width: 96px !important;
  }

  /* 行情页每格图上方那行读数（`views.render_market_readout`）。
     ★ 这里只有**间距与字号**（骨架），**颜色一个都不写**——均线色和布林线色
       都是**语义色**，同一份 token（`figures.MA_COLORS` / `BOLL_COLORS`）
       已经在画图那一层用了，抄进这里就是第二个要同步的地方。所以那一行是
       带着 `style="color:…"` 的内联色渲染出来的。
     ★ 类名从 `.q-ma` 改成 `.q-lines`（2026-09-18）：这一行现在装的不只是均线
       ——叠布林线的时候里面是「上轨 / 中轨 / 下轨」，叫 `q-ma` 就是句假话。
     ★ 行距压到 0.85：这一行紧挨着上面的控件和下面的图，和两边都拉开一点，
       不然四格里每一格都像两段不相干的东西堆在一起。
     ★ 那一行的**折行间距**（`row-gap`）比行内的（0.6rem）小得多，但**不能是
       0**：均线读数是五格（`MA_WINDOWS`），窄框里会折成两行，行内间距是 0
       的话上下两排数字会贴成一块。
     ★ **2026-09-18 用户删了两行**，删的都是**页面上的那一行**，挂回去的话
       这里也要一起补——不然那行会是没有间距的一坨裸文字（不报错）：
       ①`.q-quote`（报价行：价格 / 涨跌幅 / 开 高 低，随 `render_market_quote`
       一起删）；②`.q-vma` + `.q-vma-label`（成交量均线那一行，随
       `render_market_volume_ma` 一起删）——它当时和这一行共用下面这段骨架
       （选择器是 `.q-ma, .q-vma`），重写时照这个样子再来一份就行。 */
  .q-lines {
    display: flex; flex-wrap: wrap; align-items: baseline;
    gap: 0.15rem 0.6rem;
    line-height: 1.35;
    margin: 0.1rem 0 0.25rem 0.1rem;
    font-size: 0.78rem; margin-top: -0.15rem; row-gap: 0.3rem;
  }

  /* 行情页每格最上面那一排周期标签（`widgets.market_period`）——**整格宽
     的一排标签栏**，选中的那个蓝字 + 蓝下划线，照东财 `分时 五日 日K 周K
     月K 更多▾` 那一排。
     ★ 控件本身还是 `st.radio(horizontal=True)`，下面这几条**只改它长什么样**：
       "哪个被选中"始终是 streamlit 的事（`session_state` / `AppTest` 都认它）。
       换成自己拼的 HTML 按钮就等于把这件事从 streamlit 手里拿走。
     ★ 选择器按**实测的 DOM** 写（2026-09-18 用 playwright 在真页面上 dump 的）：
       `stRadioGroup`（`role=radiogroup`）里是四个 `stRadioOption`（`<label>`），
       选中的那个带 **`data-selected="true"`**——所以不用 `:has()` 也能选中它；
       每个 label 里是一段视觉隐藏的 `<span>`（装 `<input type=radio>`）加几个
       包装 div，文字在 `div[data-testid="stMarkdownContainer"] > p` 里。
       ★ **圆点是两层**，别只藏一层：外面那层是 `16×16`、`border-radius: 50%`、
       带底色的 div（选中的是蓝的、没选的是 `rgba(31,39,51,.2)`），里面那层才是
       那个**空** div。只藏里面那层的话，外面那圈**原样还在**——实测就是四个
       实心圆点排在标签栏里，而它看着还挺正常。所以两层一起藏：空 div 用
       `:empty`，它的外壳用 `:has(> div:empty)` 认（那是唯一一个"以空 div 为
       直接子元素"的 div）。
       ★ 拿不准就**重新 dump 一次**，别照猜的写——这类规则失效时**不报错**，
       只是看着"没那么像东财了"。
     ★ `stRadioGroup` 出厂是 `gap: 16px` + 挤在左边（实测 240px 宽），要
       `gap: 0` 才能在整格里四格等分。而**光给 `stRadioGroup` 写 `width: 100%`
       不够**：它上面两层（`stRadio` / `stElementContainer`）是 `fit-content`，
       百分比是相对它们算的——实测那样写出来还是 230px 挤在左边。
       所以必须把这两层一起撑开，而 `stElementContainer` 是**每个元素**都有的
       容器（图、表、markdown 全是它），不能全局改宽度——用 `:has()` **只挑
       里面装了 radio 的那些**。
     ★ 这是这段样式里唯一一处 `:has()`。它只管"撑多宽"，不是用来选选中态的
       （那个有 `data-selected`，见上）；真遇到不认 `:has()` 的浏览器，表现是
       **这一排没铺满、缩在左边**，一眼看得见，不会静默画错。
     ★ label 出厂是 `display: block`，靠里面那层包装 div 排版；这里改成
       `display: flex` + `justify-content: center`，圆点隐藏之后文字就居中。
       ★ 下划线用 `border-bottom` + `margin-bottom: -1px` 压在标签栏那条底线上，
       不然选中态会多出一条悬空的线。
     ★ **作用域是 `stMain`**（主区）：现在主区里**只有**周期是 radio（一级导航
       是按钮、叠线是下拉）。哪天主区多了别的 radio，它也会变成这个样子——
       那时该做的是给这一排加一个稳定的包裹标记，**不是**放宽/收紧这几条规则。
     ★ 那个蓝 `#2f6fdd` 就是 `.streamlit/config.toml` 里的 `primaryColor`，
       在这里**是第三处**抄它（另两处：上面 h3 那条左侧色条、侧栏标题的图标）。
       知道会不同步，仍然这么写：选中态那个蓝**必须**和主题同一个蓝，
       而这三处都是"骨架"这一侧的东西。★ 真去改主题色的话，这三处要一起看。 */
  [data-testid="stMain"] [data-testid="stRadio"],
  [data-testid="stMain"] [data-testid="stElementContainer"]:has([data-testid="stRadio"]) {
    width: 100%;
  }
  [data-testid="stMain"] [data-testid="stRadioGroup"] {
    width: 100%; gap: 0;
    border-bottom: 1px solid #e3e8ef;
  }
  [data-testid="stMain"] [data-testid="stRadioOption"] {
    flex: 1 1 0;
    display: flex; align-items: center; justify-content: center;
    padding: 0.1rem 0.4rem 0.28rem 0.4rem;
    margin-bottom: -1px;
    border-bottom: 2px solid transparent;
  }
  /* 圆点：两层一起藏（空 div + 它的外壳），标签栏里不要它——选中态由颜色和
     下划线说。只藏一层的话另一层还看得见，见上面那段 ★。 */
  [data-testid="stMain"] [data-testid="stRadioOption"] div:empty,
  [data-testid="stMain"] [data-testid="stRadioOption"] div:has(> div:empty) {
    display: none;
  }
  [data-testid="stMain"] [data-testid="stRadioOption"] [data-testid="stMarkdownContainer"] p {
    margin: 0; font-size: 0.82rem; color: #5b6673;
  }
  [data-testid="stMain"] [data-testid="stRadioOption"][data-selected="true"] {
    border-bottom-color: #2f6fdd;
  }
  [data-testid="stMain"] [data-testid="stRadioOption"][data-selected="true"] [data-testid="stMarkdownContainer"] p {
    color: #2f6fdd; font-weight: 600;
  }

  /* 量化页顶上那排模式标签（`widgets._render_mode_bar` 的容器，
     `keys.MODE_BAR` → DOM 上的 `st-key-q_mode_bar`）。
     ★ 上面那组 `stRadioOption` 规则是**整格等分**——行情页四条各占 1/4，
       四张 K 线并排时那是对的。照搬到只有两条的模式栏上就是两个半屏宽的
       块（宽屏上一块 800px），看着不像标签。
     ★ 所以这里**只覆盖"占多宽"**：`flex` 从"等分"改成"按自己的字宽"，
       左右各留一点内边距。颜色 / 圆点 / 蓝下划线全部沿用上面那组，一个字
       都不重写——两处各写一份就是两个要同步的地方。
     ★ 为什么要给这一排加容器（而不是把上面那组收窄）：那组规则是**行情页
       四条周期**的样子，按 `stMain` 生效；收窄它就得同时说清"哪些 radio
       算行情页的"，而周期控件的 key 里带区域名、没有稳定的公共前缀。
       给它自己一个容器最省事，也是那段 ★ 里本来就写好的做法。
     ★ 容器 key 是**接口**：改 `keys.MODE_BAR` 这条规则就静默失效（页面看着
       只是"两个大块又回来了"），`tests/test_ui_app.py` 有一条把这两段字符串
       钉在一起。 */
  [class*="st-key-q_mode_bar"] [data-testid="stRadioOption"] {
    flex: 0 0 auto;
    padding-left: 1.1rem;
    padding-right: 1.1rem;
  }
</style>
""".replace("__APP_ICON__", _APP_ICON)


def _inject_css() -> None:
    """把上面那段样式塞进页面。必须在 `set_page_config` 之后调用。"""
    st.markdown(_CSS, unsafe_allow_html=True)


def _current_spec(ui: dict) -> RunSpec:
    """界面原始值 → `RunSpec`。翻译全在 `schema`/`runner` 里做。

    用 `params_from_ui`（而不是 `spec_from_ui`）是刻意的：`RunSpec.params`
    不接受 `name`/`codes`，而那两个键**正是** `spec_from_ui` 会加上的。
    """
    return RunSpec(
        strategy=ui["strategy"],
        codes=ui["codes"],
        params=params_from_ui(ui["strategy"], ui["raw_params"], ui["codes"]),
        start=ui["start"],
        end=ui["end"],
        initial_cash=ui["initial_cash"],
        benchmark=ui["benchmark"],
        cost_preset=ui["cost_preset"],
        fill=ui["fill"],
        warmup=ui["warmup"],
        # ★ `seed` 由 `RunSpec` 的默认值兜住，界面不暴露它（真实行情不看它）。
    )


def main() -> None:
    _inject_css()
    # ★ **必须在最前面**：它往控件键里倒值，而控件一旦实例化就写不进去了。
    #   见 `_apply_pending_load` 的 ★。
    _apply_pending_load()

    # ★ 一级导航决定主区画什么。建好一区开一区：「行情」「量化」接上了，
    #   另外两格（交易 / 工具）照旧一句占位。
    section = widgets.render_sidebar()
    if section == "行情":
        _market_page()
    elif section == "量化":
        _quant_page()
    else:
        views.render_section_placeholder(section, widgets.nav_blurb(section))


# ------------------------------------------------------------------ 量化

def _quant_page() -> None:
    """「量化」那一格：主区的配置卡 + 回测 / 扫描的结果。

    ★ **版面**：抬头 → 配置区（模式标签栏 + 四张卡，见
      `widgets.render_config_panel`）→ 结果。配置区**不在侧栏**——侧栏现在
      只有一级导航那四个按钮，改参数不必在一条窄栏里上下找。抬头排在配置区
      **前面**：卡是"这一页的配置"，得先有"这是哪一页"。

    ★ 面板随分区卸载：切到别的分区时这些控件不再渲染，`session_state` 里那些
    控件键会被 Streamlit 清掉——切回来面板回默认值，而结果与指纹还在，
    于是顶上挂着「配置改过了」那条警示。认下来了，理由写在
    `widgets.render_sidebar` 的 ★。

    ★ 模式的分派顺序**不能动**：扫描先走（它自己画热力图与明细表），剩下的才是
    单次回测。数据浏览不在这里——它归「行情」那一格，见 `_browse_page`。
    """
    views.render_quant_header()

    ui, errors = widgets.render_config_panel(presets.BACKTEST_MODES)

    if ui["mode"] == presets.MODE_SWEEP:
        _sweep_page(ui, errors)
        return

    try:
        spec = _current_spec(ui)
        current_key = runner.spec_cache_key(spec)
    except Exception:
        # 兜底。**这条路理论上走不到**：`spec_from_ui` 对任何策略名都能给出
        # 配置（未知策略得到空参数），`codes=()` 也合法。
        #
        # 留着是因为真抛了就意味着 schema 有 bug，而此时给用户一个"还没跑"
        # 的可用界面，比让 Streamlit 甩一屏 traceback 好——用户至少还能
        # 改配置自救。注意这里**不是**在兜框架 bug 的底：渲染期的异常由
        # app 外面那层 Streamlit 自己的错误界面负责。
        views.render_empty()
        return

    # 只有**按钮按下且配置合法**时才真的跑。`errors` 非空时按钮是禁用的，
    # 这个条件是对"禁用没生效"这类前端问题的兜底。
    if ui["submitted"] and not errors:
        _run_and_store(current_key)

    # 过期的结果**照样显示**（用户要能对着旧数字看），只是顶上挂一条
    # 警示。所以这里只调它、不看返回值：没有"因为过期就不显示"这条路径。
    views.render_stale_warning(current_key, st.session_state.get(_KEY_KEY))

    failure = st.session_state.get(_KEY_FAILURE)
    outcome = st.session_state.get(_KEY_RESULT)

    if failure is not None:
        views.render_failure(failure)
    if outcome is not None:
        views.render_results(outcome)
    elif failure is None:
        views.render_empty()


# ------------------------------------------------------------------ 行情

#: 行情页几列。★ 两列是**版面**决定的：四张 K 线并排都放得下宽度，但横轴
#: 会被压到看不清蜡烛；一列四张则第一张和第四张隔了几屏，四张之间的对比
#: 就没了。2×2 是"四张同屏又各自看得清"的那一档。
_MARKET_COLUMNS = 2


def _market_page() -> None:
    """行情：四个区域各一张 K 线，每格**三个**控件（周期 / 看哪只标的 / 叠什么）。

    ★ 取数走 `runner.real_cache()`——和回测、浏览**同一条路**：同一份落盘
    缓存、同一套通道回退（腾讯 → 腾讯美股 → 新浪）。在这一页另开一条取数
    路径的话，"界面上看到的行情"和"回测真正用的行情"会是两份东西，而它们
    只会在某天悄悄分叉。

    ★ 区间由 `market.window()` 定，长度来自**那一格自己的**周期控件
    （`presets.MARKET_PERIODS`，四个周期各取多久写在表里）；端点取**最近一个
    已收盘的交易日**：和回测用的是同一个 `latest_closed_session()`，所以这一页
    的最后一根 K 线和回测能拿到的最新一根是同一根。
    ★ 周期是**每格一个**（用户明确要的位置：控件在那张图自己的框里面），
    所以窗口也只能**在循环里**算——提到循环外面就是四格共用一个周期了。

    ★ 取回来的**永远是日线**，周 / 月 / 年由 `market.resample` 在本地合并
    （`market.build` 里做），所以换周期只是换个看法，缓存一份就够。

    ★ 一格里取不到**不影响**另外三格：`market.build` 把失败变成一句话，
    不往外抛（理由在那个函数里）。

    ★ 每一格**带边框**（`st.columns(..., border=True)`）——四张图并排时，
      没有框的话四格之间只有空白，分不清"哪张图归哪个下拉、哪个标题"。
      这里用的是 streamlit 自己画的框，不往 `_CSS` 里加列样式：`stColumn`
      是全应用共用的 testid，按它写规则会把**所有**页面的列一起改掉，
      而那是另一个改动。

    ★ 标题在**框外面**，所以每排铺**两行**列：上一行不带边框、只放标题，
      下一行带边框、放框里的东西。两行列数相同（`len(row)`），所以标题正好
      落在自己的框正上方。之所以不让标题待在框里（那样一行就够），是因为
      用户要的是"标题在框上方"——而"框"就是那个带边框的列，包含它的一切。
    """
    views.render_market_header()

    source = runner.real_cache()

    as_of = latest_closed_session()

    for row_start in range(0, len(MARKET_PANELS), _MARKET_COLUMNS):
        row = MARKET_PANELS[row_start:row_start + _MARKET_COLUMNS]

        for panel, column in zip(row, st.columns(len(row))):
            with column:
                views.render_market_title(panel)

        for panel, column in zip(row, st.columns(len(row), border=True)):
            with column:
                # ★ 框里三行，就按这个顺序（照东财那一页排的，用户 2026-09-18
                #   点名"跟东财一样，将日周月年K线重新布局"）：
                #     ①整行的一排周期标签（日K / 周K / 月K / 年K）
                #     ②整行的选标的下拉
                #     ③「均线 ▾」+ 它右边那行读数
                #   ①②由 `widgets.market_controls` 摆，③由
                #   `widgets.market_overlay_row` 摆（它把右边那格**交出来**，
                #   因为读数要等 `market.build` 之后才画得出来）。
                code, period = widgets.market_controls(panel)
                overlay, readout_slot = widgets.market_overlay_row(panel)
                # ★ 控件**先渲染、先取值**，再算窗口——顺序反了就是"换了周期
                #   要等下一轮才生效"（和一级导航那条 `st.rerun()` 是同一类坑，
                #   只是这里靠顺序就够了：窗口是在本轮之后才算的）。
                #   ★ 每格**各取各的窗口**：周期是每格自己的，取多长自然也是
                #   （`period.lookback_years`）——所以窗口不能提到循环外面算。
                start, end = market.window(as_of, period)
                view = market.build(source, panel, code, start, end, period,
                                    overlay=overlay)
                # ★ 读数画进**上面交出来的那一格**（不是这里的主流程）：
                #   streamlit 的列是"位置"不是"时间"，`with slot:` 写在 build
                #   之后，元素照样落在③那一行的右边。★ 图和读数**看同一个
                #   `view.overlay`**：只改一半的话读数里那串数字和图上的线对
                #   不上，而两边各自看着都正常。
                with readout_slot:
                    views.render_market_readout(view)
                views.render_market_panel(view)


# ------------------------------------------------------- 量化格的接线（活的）
#
# ★ 这几段是 `_quant_page` 的帮手：跑一次并落进 `session_state`、把「载入」
#   写下的参数倒进控件键、扫描那一页的逐格跑与行选载入。
#
# ★ 还剩**一段没挂**：`_browse_page`（数据浏览的右半屏），在下面 —— 它归
#   「行情」那一格。


def _run_and_store(cache_key: str) -> None:
    """跑一次，把结果或失败写进 `session_state`。

    ★ 失败时**不清掉上一次的结果**：用户改了参数跑挂了，右边还有
    一份能看的旧结果 + 一条错误说明，比整屏变空好得多。

    指纹只在**成功**时更新。失败时屏幕上那份结果仍然是更早某一次的，
    此时更新指纹会让它被标成"和当前配置一致"——正好说反。
    """
    with st.spinner("正在跑回测……"):
        outcome = _cached_run(cache_key)

    if outcome.ok:
        st.session_state[_KEY_RESULT] = outcome
        st.session_state[_KEY_FAILURE] = None
        st.session_state[_KEY_KEY] = cache_key
    else:
        st.session_state[_KEY_FAILURE] = outcome
        # 指纹**不更新**：屏幕上显示的结果还是更早那一次的，指着它说
        # "和当前配置一致"是错的。


# ========================================================== 暂时摘下来的部分
#
# ★ 下面这一段（数据浏览）**一个调用点都没有**：按分工它归「行情」那一格
#   （`widgets.py` 那段 ★ 的原话是"行情要浏览那一套"）。行情接它的时候要做
#   两件事：把 `_browse_page` 挂进 `main()` 的行情分支，以及给
#   `views.render_browse*` 那三条路一个入口。
#
#   ★ 另一半在 `widgets.render_config_panel` 里：`MODE_BROWSE` 那几个分支
#   （第 5 节「浏览哪一只」、`_backtest_container` 的折叠、跳过参数校验、
#   藏运行按钮）。那时把 `presets.MODE_BROWSE` 传进 `modes`，两边一起活。
#
#   ★ 上面的 import 照旧留着（`build_browse` 现在只被这个函数用到）：挂回去的
#   时候少一个 import 就是一个 `NameError`，而那是运行时才炸的。


def _browse_page(ui: dict) -> None:
    """浏览模式的右半屏。

    ★ 这一页**不写任何 `session_state`**：它是只读的。上一次单次回测的结果
    仍然留在 `OUTCOME` 里，切回去还在（用户切过来看一眼行情，不该丢掉
    刚跑出来的净值）。

    ★ `_current_spec` 与 `build_browse` 都可能抛（`ConfigError` /
    `NoDataError` / `ValueError`）——都变成**一句话**，不给 traceback。
    `start > end` 是最容易撞上的一个：浏览模式不走 `_preflight`，所以那条
    规则由 `build_browse` 里的 `check_window` 兜住。其余异常**照旧不接**：
    那是框架 bug，需要完整调用栈。
    """
    code = ui.get("browse_code")
    if not code:
        views.render_browse_empty()
        return

    try:
        data = build_browse(_current_spec(ui), code)
    except (QuantError, ValueError) as exc:
        views.render_browse_blocked(str(exc) or type(exc).__name__)
        return

    views.render_browse(data)


# ------------------------------------------------------------------ 参数扫描

def _apply_pending_load() -> None:
    """把上一次「载入」写下的参数倒进真正的控件键。

    ★ **必须在最开头、`render_sidebar()` 之前。**

    行选发生在 `views._render_sweep_table` 里，那一刻 `render_sidebar()`
    早就跑完了——直接写参数控件的 key 会抛
    `StreamlitWidgetAlreadyInstantiatedError`（实测）。所以「载入」先写一个
    **非控件键** `PENDING_LOAD`，再 `st.rerun()`；到这里才倒进真正的控件键。

    `st.rerun()` 不能省：少了它，载入会**晚一整轮**才生效——用户点完什么
    都不会发生，只会以为按钮坏了（实测：加了它，点击当轮就能读到新值）。
    """
    pending = st.session_state.pop(keys.PENDING_LOAD, None)
    if not pending:
        return
    for key, value in pending.items():
        st.session_state[key] = value


def _sweep_page(ui: dict, errors: list) -> None:
    """扫描模式的右半屏。"""
    axes = ui["sweep_axes"]
    if axes is None or errors:
        views.render_sweep_blocked(errors)
        return

    try:
        base = _current_spec(ui)
    except Exception:
        views.render_sweep_blocked(errors)
        return

    # 基准配置改过之后，屏幕上那份结果已经不对应了——但**照样显示**，
    # 只是顶上挂一条警示（和单次回测同一条规矩）。
    result = st.session_state.get(keys.SWEEP_RESULT)
    if result is not None:
        views.render_stale_warning(
            runner.spec_cache_key(base), runner.spec_cache_key(result.base)
        )

    if ui["submitted"]:
        _run_sweep(base, axes)
        result = st.session_state.get(keys.SWEEP_RESULT)

    if result is None:
        views.render_sweep_empty(axes)
        return

    views.render_sweep(result, metric_key=ui["sweep_metric"], on_load=_load_cell)


def _run_sweep(base: RunSpec, axes: tuple) -> None:
    """逐格跑，带进度，结果写进 `session_state`。"""
    total = len(axes[0].values) * len(axes[1].values)

    with st.status(f"正在扫 {total} 格……", expanded=False) as status:
        bar = st.progress(0.0)

        def tick(done: int, count: int) -> None:
            bar.progress(done / count, text=f"{done} / {count} 格")

        try:
            result = sweep.run_sweep(base, axes, _run_one, progress=tick)
        except ConfigError as exc:
            # `check_axes` 已经在侧栏挡过一道，这里是兜底。**不能让它抛出去**：
            # 抛出去整个页面只剩一屏 traceback，而用户刚才的网格是合法的
            # 之外的某种边界，改一下就好。
            status.update(label="扫描配置有问题", state="error")
            st.error(str(exc))
            return

        bar.progress(1.0, text=f"{total} / {total} 格")
        status.update(
            label=f"扫完 {total} 格"
                  + (f"，其中 {result.n_failed} 格没跑出来" if result.n_failed else ""),
            state="complete",
        )

    st.session_state[keys.SWEEP_RESULT] = result


def _run_one(spec: RunSpec) -> sweep.CellOutcome:
    """一格。走轻量缓存，键还是那份配置指纹。"""
    return _cached_cell(runner.spec_cache_key(spec))


def _load_cell(cell: sweep.Cell) -> None:
    """把某一格的参数写进 `PENDING_LOAD`，然后立刻重跑。

    ★ `st.rerun()` 是**必须的**——见 `_apply_pending_load`。这三行就是
    `sweep.values_for_load` 之外的全部胶水；"哪些控件键取什么值"的判断
    在 `sweep` 里，可单测。
    """
    st.session_state[keys.PENDING_LOAD] = sweep.values_for_load(cell)
    st.rerun()


main()
