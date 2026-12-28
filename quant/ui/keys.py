"""控件 key 与 `session_state` 键的**唯一来源**。

**纯 Python，不 import streamlit**——和 `runner.py` 同一条铁律，所以它能在
没有 streamlit 的环境里被单测。

## 为什么要把 key 收成一个模块

参数扫描的「载入」必须写出**和 `widgets.py` 完全一样的**控件 key：它把某一格
的参数写进 `session_state`，靠 Streamlit 自己的规则让左侧控件跟着变。

而 key 拼错**不会抛任何异常**——症状只是"点了载入，左边参数没动"，用户多半
会以为自己没点中。这类 bug 能一直活到线上。把规则收成一处、两边共用，
它就**不可能漂**——这比任何一条测试都硬。

## 两类键必须分开

* **控件键**：`st.number_input(key=...)`、`st.dataframe(key=...)` 用。Streamlit
  会管它们（控件不渲染时被清理、实例化后不许再赋值）。
* **状态键**：我们自己往 `session_state` 里塞的东西（上次的结果、待载入的参数）。

两者**重名会直接炸**（`StreamlitAPIException`：key 已被控件占用）。所以命名上
刻意分开：控件键都是 `q_` 加**控件名**，状态键都带 `_` 前缀之外还叫得出区别——
见下面分区。
"""

from __future__ import annotations

__all__ = [
    "PREFIX",
    "global_key",
    "param_key",
    "weight_key",
    "sweep_values_key",
    # 控件键 · 全局
    "STRATEGY", "START", "END", "CASH",
    "COST", "FILL", "WARMUP", "RUN", "MODE",
    "NAV_BUTTON", "nav_key",
    # 控件键 · 真实行情
    "REAL_CODES", "REAL_BENCHMARK", "CACHE_CLEAR",
    "ASSET_CATEGORY", "ASSET_LIST_REFRESH", "asset_codes_key",
    "OFFLINE", "COMMON_START", "MAX_WEIGHT", "MAX_EXPOSURE", "STOP", "RF",
    "TRAIN", "TEST", "CANDIDATES", "OBJECTIVE", "VALIDATION_CYCLE", "VALIDATION_CASH", "PREMIUM_FILTER",
    "REAL_SEARCH", "REAL_SEARCH_RUN", "real_search_hit_key",
    "NAMES_REFRESH", "NAME_HIT", "name_hit_key",
    # 控件键 · 数据浏览
    "BROWSE_CODE",
    # 控件键 · 行情
    "MARKET_OVERLAY", "MARKET_PERIOD", "MARKET_SELECT",
    "market_key", "overlay_key", "period_key",
    # 控件键 · 扫描
    "SWEEP_AXIS_Y", "SWEEP_AXIS_X", "SWEEP_VALUES", "SWEEP_TABLE",
    "SWEEP_METRIC",
    # 状态键（非控件）
    "SNAPSHOT", "LAST_RESULT", "HORIZON", "LEDGER", "PAPER_NOTE",
    "OUTCOME", "RESULT_KEY", "FAILURE", "SWEEP_RESULT", "PENDING_LOAD",
    "HISTORY", "CONTINUE", "ARCHIVED", "VALIDATED", "USE_ARCHIVED_BARS",
    "BROWSE_TARGET", "REAL_SEARCH_HITS", "NAME_HITS", "NAMES_STATUS", "NAV",
]

PREFIX = "q_"


def global_key(name: str) -> str:
    """全局控件的 key：`q_<name>`。"""
    return f"{PREFIX}{name}"


def param_key(strategy: str, param: str) -> str:
    """策略参数控件的 key：`q_<strategy>_<param>`。

    ★ **必须含策略名**。否则从 `buy_and_hold`（默认 1.0/只）切到
    `diversification`（默认 1/N）时，Streamlit 会复用 `session_state` 里的
    1.0——而 DIV 不归一化，一渲染出来就是 `sum = N > 1`，用户还没动手就
    看见一片红。
    """
    return f"{PREFIX}{strategy}_{param}"


def weight_key(strategy: str, param: str, code: str) -> str:
    """每个标的一个权重框的 key：`q_<strategy>_<param>_<code>`。"""
    return f"{param_key(strategy, param)}_{code}"


def sweep_values_key(axis_key: str) -> str:
    """某个扫描轴的取值编辑器的 key：`q_sweep_values_<轴名>`。

    ★ **必须含轴名。** 和 `param_key` 含策略名是同一个理由，但这里更硬——
    两条都是本机实测的，不是推断：

    * **同轮撞车 → 硬报错。** 纵轴和横轴的取值编辑器是同一轮里渲染的两个
      控件；共用一个 key 会抛 `StreamlitDuplicateElementKey: There are
      multiple elements with the same key='q_values'`，整个页面白屏。
    * **跨轮换轴 → 静默清空。** 用户在纵轴和横轴之间切换时，控件类型跟着
      变（数值轴是 `text_input`，分类轴是 `multiselect`）。同一个 key 先后
      绑给两种类型**不抛异常**，Streamlit 直接把存着的值丢掉换成新类型的
      空值——实测 `'5,10,20'` 变成 `[]`。症状是"换了个轴，取值全没了"，
      而且什么提示都没有。
    """
    return f"{SWEEP_VALUES}_{axis_key}"


# --------------------------------------------------------------- 控件键 · 全局

STRATEGY = global_key("strategy")
START = global_key("start")
END = global_key("end")
CASH = global_key("cash")
COST = global_key("cost")
FILL = global_key("fill")
WARMUP = global_key("warmup")
RUN = global_key("run")

#: 模式开关。**是控件键**——「载入」要把它切回单次回测。
MODE = global_key("mode")
SNAPSHOT = global_key("snapshot")
LAST_RESULT = global_key("last_result")
HORIZON = global_key("horizon")
LEDGER = global_key("ledger")
PAPER_NOTE = global_key("paper_note")

#: 模式 segmented control 的容器 key，供界面测试稳定定位。
MODE_BAR = global_key("mode_bar")

#: 一级导航那四个按钮的 key 前缀（一个分区一个），与选中态 `NAV`（见「状态键」
#: 一节）配对。
NAV_BUTTON = global_key("nav_button")


def nav_key(section: str) -> str:
    """某个一级分区的按钮 key：`q_nav_button_<分区名>`。

    ★ **必须含分区名**：四个按钮是**同一轮渲染里的四个控件**，共用一个 key 会
    抛 `StreamlitDuplicateElementKey`——整页白屏。和 `param_key` 含策略名、
    `sweep_values_key` 含轴名是同一条规矩。
    """
    return f"{NAV_BUTTON}_{section}"

# --------------------------------------------------------- 控件键 · 真实行情

#: 代码文本框与基准文本框。
REAL_CODES = global_key("real_codes")
ASSET_CATEGORY = global_key("asset_category")
ASSET_LIST_REFRESH = global_key("asset_list_refresh")
OFFLINE = global_key("offline")
COMMON_START = global_key("common_start")
MAX_WEIGHT = global_key("max_weight")
MAX_EXPOSURE = global_key("max_exposure")
STOP = global_key("drawdown_stop")
RF = global_key("risk_free")
TRAIN = global_key("train_sessions")
TEST = global_key("test_sessions")
CANDIDATES = global_key("candidates")
OBJECTIVE = global_key("objective")
VALIDATION_CYCLE = global_key("validation_cycle")
VALIDATION_CASH = global_key("validation_cash")
VALIDATION_STRATEGY = global_key("validation_strategy")
VALIDATION_VOL = global_key("validation_vol")
VALIDATION_FILTER = global_key("validation_filter")
VALIDATION_WEAK_CAP = global_key("validation_weak_cap")
VALIDATION_WARMUP = global_key("validation_warmup")
PREMIUM_FILTER = global_key("premium_filter")


def asset_codes_key(category: str) -> str:
    """某种资产类别下拉选中项的独立 key，切类别时保留各自选择。"""
    suffix = {"个股": "stocks", "ETF": "etfs"}.get(category, "other")
    return global_key(f"asset_codes_{suffix}")


REAL_BENCHMARK = global_key("real_benchmark")
#: 「清空行情缓存」按钮。
CACHE_CLEAR = global_key("cache_clear")

#: 「按名字搜索」的输入框与按钮。真实通道**取数**只认代码，名字要靠 suggest
#: 接口查——这两件东西就是那条路的入口。
REAL_SEARCH = global_key("real_search")
REAL_SEARCH_RUN = global_key("real_search_run")
#: 候选按钮的 key 前缀。一个命中一个按钮，所以 key 里必须含代码；否则两个
#: 候选会撞成同一个 key，Streamlit 直接抛 `StreamlitDuplicateElementKey`。
REAL_SEARCH_HIT = global_key("real_search_hit")


def real_search_hit_key(code: str) -> str:
    """某个候选标的的按钮 key：`q_real_search_hit_<code>`。"""
    return f"{REAL_SEARCH_HIT}_{code}"


#: 「刷新名称表」按钮：一次拉全市场的名单（几十秒），并进 `data/names.py` 那张表。
#:
#: ★ 它**必须**是个显式按钮。表是给"每次渲染都要问一遍"用的（代码框旁边那行
#: 小字、浏览页的下拉项），那种地方不能联网；而建表是一次**几十秒**的联网动作，
#: 更不能挂在渲染上。
NAMES_REFRESH = global_key("names_refresh")

#: 代码框里"名字撞了多个"时，候选按钮的 key 前缀。
#:
#: ★ 和 `REAL_SEARCH_HIT` **不能共用一个前缀**：两处可能在同一轮渲染里给出
#: 同一个代码的候选（代码框里填了「沪深300ETF」，搜索框也搜了它），撞 key
#: 直接抛 `StreamlitDuplicateElementKey`，整页白屏。
NAME_HIT = global_key("name_hit")


def name_hit_key(code: str) -> str:
    """某个名字候选的按钮 key：`q_name_hit_<code>`。"""
    return f"{NAME_HIT}_{code}"

# --------------------------------------------------------- 控件键 · 数据浏览

#: 数据浏览看哪一只标的。
#:
#: ★ 它的选项列表随 `codes` 变，而它又是**控件键**——切走再切回时
#: Streamlit 会把不渲染的控件 key 清掉，于是"上次看的那只"会**静默回到
#: 第一项**（实测）。所以另存一个非控件键 `BROWSE_TARGET` 当记忆，
#: 重建控件时用它选初值。
BROWSE_CODE = global_key("browse_code")

# --------------------------------------------------------------- 控件键 · 行情

#: 行情页每个区域一个「看哪只标的」的下拉，key 前缀。
MARKET_SELECT = global_key("market_select")


def market_key(panel: str) -> str:
    """某个市场分区的标的控件 key：`q_market_select_<分区名>`。"""
    return f"{MARKET_SELECT}_{panel}"


#: 行情页每个区域一个「周期」（日线 / 周线 / 月线 / 年线）控件，key 前缀。
MARKET_PERIOD = global_key("market_period")


def period_key(panel: str) -> str:
    """某个市场分区的周期控件 key：`q_market_period_<分区名>`。"""
    return f"{MARKET_PERIOD}_{panel}"


#: 行情页每个区域一个「叠均线还是布林线」的控件，key 前缀。
MARKET_OVERLAY = global_key("market_overlay")


def overlay_key(panel: str) -> str:
    """某个市场分区的叠线控件 key：`q_market_overlay_<分区名>`。"""
    return f"{MARKET_OVERLAY}_{panel}"


#: 主区行情分区控件与它们的非控件记忆。未显示的控件会由 Streamlit 清理，
#: 所以要把最后选择另存一份，切换市场组或页面后才能恢复。
MARKET_VIEW = "market_view"
MARKET_PANEL = "market_panel"
MARKET_LAST_VIEW = global_key("market_last_view")
MARKET_LAST_PANEL = global_key("market_last_panel")
MARKET_SAVED = global_key("market_saved")


def market_saved_key(field: str, panel: str) -> str:
    """某个市场组控件的非控件记忆键。"""
    return f"{MARKET_SAVED}_{field}_{panel}"


# --------------------------------------------------------------- 控件键 · 扫描

SWEEP_AXIS_Y = global_key("sweep_axis_y")
SWEEP_AXIS_X = global_key("sweep_axis_x")
#: 热力图看哪个指标。**是控件键**——它只影响怎么看，不影响配置。
#:
#: ★ 它**不属于扫描的轴**：改它不该让已经跑出来的结果作废。与扫描设置放在
#: 同一张配置卡上，方便一起调整。
SWEEP_METRIC = global_key("sweep_metric")
#: 两个轴的取值文本，`{轴名: "5,10,20"}`。**是控件键**（每轴一个输入框）。
SWEEP_VALUES = global_key("sweep_values")
#: 明细表。带 `on_select` 所以是控件键，它的选中态存在 `session_state` 里，
#: `AppTest` 也是往这个键注入 `{"selection": {"rows": [...]}}` 来驱动行选。
SWEEP_TABLE = global_key("sweep_table")

# ------------------------------------------------------- 状态键（**不是**控件）

#: 上一次成功的 `RunOutcome`。
OUTCOME = global_key("outcome")
VALIDATED = global_key("validated")
HISTORY = global_key("history")
CONTINUE = global_key("continue")
ARCHIVED = global_key("archived")
USE_ARCHIVED_BARS = global_key("use_archived_bars")
#: 那份结果对应的配置指纹。
RESULT_KEY = global_key("result_key")
#: 上一次失败。
FAILURE = global_key("failure")
#: 上一次扫描的 `SweepResult`。
SWEEP_RESULT = global_key("sweep_result")
#: 待载入的 `{控件键: 值}`。
#:
#: ★ 它**必须是非控件键**。行选发生在 `views.render_sweep` 里，那一刻
#: 参数控件已经实例化——直接写参数控件的 key 会抛
#: `StreamlitWidgetAlreadyInstantiatedError`。所以先写这里，
#: 下一次 run 的最开头再倒进真正的控件键。
PENDING_LOAD = global_key("pending_load")

#: 上一次浏览的标的代码。**非控件键**——见 `BROWSE_CODE`。
#:
#: 它必须能跨模式活下来：切到参数扫描再切回来，用户期待的还是刚才那只。
#: 控件键做不到这件事（不渲染就被清理），所以值单独存一份。
BROWSE_TARGET = global_key("browse_target")

#: 上一次搜索的 `{"query": ..., "hits": [...]}`。**非控件键**。
#:
#: ★ 为什么要存下来而不是当场渲染：Streamlit 每次交互都重跑整个脚本，点了
#: 一个候选之后要重跑一次才轮到「把代码写进代码框」，那一轮里输入框还是
#: 原来那几个字——不存的话候选列表会当场消失，用户点了个空。
#:
#: ★ 也不能只存 `hits`：还要能区分"搜过了但没匹配"和"还没搜过"。前者要给出
#: 一句「没有匹配」，后者什么都不该显示。
REAL_SEARCH_HITS = global_key("real_search_hits")

#: 代码框里**每项**的解析结果：`{"text": 那一轮的原文, "results": {项: Resolution}}`。
#:
#: ★ 存下来是为了**不重复联网**。代码框里填了表里没有的名字时，`names.resolve`
#: 会走一次 suggest；而 Streamlit 每动一下控件就重跑整个脚本——按别的控件一下
#: 就再搜一次，是完全不能接受的。所以按「原文没变就复用」来记：原文一变（用户
#: 改了框）整份作废，因为那一项可能已经不在里面了。
#:
#: ★ 存的是 `Resolution` 而不是命中的那些行：**"没搜到"也要记**。只记命中的话，
#: 一个查不到的名字会在每次重跑时反复联网。
NAME_HITS = global_key("name_hits")

#: 上一次「刷新名称表」的结果（一句话）。**非控件键**。
NAMES_STATUS = global_key("names_status")

#: 一级导航现在停在哪一格。**状态键**——四个按钮各自是控件键
#: （`nav_key`），这个只记"选中的是哪一个"。
#:
#: ★ 必须自己存一份：`st.button` 的返回值**只在被按下的那一轮为真**，下一轮
#: 就变回 False。光靠按钮的返回值记不住选中态，页面上会变成"刚才点亮的那个
#: 又灭了"。
NAV = global_key("nav")
