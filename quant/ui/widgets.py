"""研究参数和工作区控件。控件按策略、资产类别和标的分别维护状态。"""

from __future__ import annotations

import datetime as _dt
from typing import TYPE_CHECKING, Any, Sequence

import streamlit as st

if TYPE_CHECKING:  # ★ 只给类型用：`from __future__ import annotations` 让注解不求值，
    from streamlit.delta_generator import DeltaGenerator  # 运行时不必 import 它

from . import keys, market, runner, sweep
from .presets import (
    ALLOCATION_STRATEGY,
    ASSET_CATEGORIES,
    ASSET_DEFAULT_CODES,
    ASSET_DEFAULT_NAMES,
    COST_PRESETS,
    DEFAULT_BENCHMARK,
    DEFAULT_START,
    DEFAULT_SINGLE_STRATEGY,
    DEFAULT_VALIDATION_STRATEGY,
    MOMENTUM_PROFILES,
    VALIDATION_OPTIONS,
    VALIDATION_STRATEGIES,
    VIX_PROFILES,
    VIX_EXIT_MODES,
    VIX_STRATEGIES,
    VIX_THRESHOLD_STRATEGIES,
    FILL_MODES,
    MARKET_PERIOD_DEFAULT,
    MARKET_PERIODS,
    MODE_BROWSE,
    MODE_SINGLE,
    MODE_SWEEP,
    MODE_VALIDATE,
    MODE_COMPARE,
    STRATEGY_LABELS,
    NAV_DEFAULT,
    NAV_SECTIONS,
    OVERLAYS,
    OVERLAY_DEFAULT,
    MarketPanel,
    MarketPeriod,
    describe_instrument,
)
from .schema import (
    CYCLE_CHOICES,
    Kind,
    PARAM_SPECS,
    cycle_label,
    default_ui,
    validate_params,
)
from ..data import names, treasury
from ..data.vix import align_vix, load_vix
from ..data.sources.csv_source import CsvSource
from ..backtest.risk import RiskLimits
from ..backtest.validation import WalkForward
from ..data.calendar import latest_closed_session
from ..data.instrument import AssetClass, Instrument
from ..data.sources.web_source import is_quote_code, search_instruments
from ..exceptions import ConfigError, QuantError

__all__ = [
    "market_controls",
    "market_overlay",
    "market_period",
    "market_select",
    "nav_blurb",
    "render_config_panel",
    "render_navigation",
    "render_tools",
    "render_workspace_header",
]


def _parse_codes(text: str) -> list[str]:
    """把「逗号/空格/顿号分隔」的代码串拆开。

    ★ 顺手去重（保持顺序）：multiselect 里选不出重复项，而文本框里
    `600519, 600519` 是**很容易**敲出来的，`_preflight` 会因此报
    「标的不能重复」——那句话对着一个看起来只有一只标的的输入框毫无帮助。
    """
    seen: dict[str, None] = {}
    for chunk in text.replace(",", " ").replace("，", " ").replace("、", " ").split():
        if chunk:
            seen.setdefault(chunk, None)
    return list(seen)


def _render_real_codes(errors: list[str], *, single: str | None = None) -> list[str]:
    """按资产类别和名称选择标的；代码只作为回测内部值传递。"""
    category_key = keys.param_key(single, "category") if single else keys.ASSET_CATEGORY
    type_column, refresh_column = st.columns(
        [1.6, 1], vertical_alignment="bottom",
    )
    with type_column:
        category = st.selectbox(
            "资产类别",
            options=list(ASSET_CATEGORIES),
            key=category_key,
            persist_state="session",
            **_initial_index(category_key, ASSET_CATEGORIES.index("ETF")),
        )
    with refresh_column:
        if st.button("更新", icon=":material/refresh:", key=keys.ASSET_LIST_REFRESH,
                     help="按当前类别更新名称列表。"):
            _refresh_names_table("ETF" if category == "ETF" else "沪深A")

    table = names.default_table()
    options, labels = _asset_choices(category, table)
    if status := st.session_state.pop(keys.NAMES_STATUS, None):
        st.caption(status)
    if single:
        key = keys.param_key(single, f"asset_{category}")
        # 保留各方案和各类别自己的选择，不覆盖多标的策略的标的池。
        pinned = [c for c in ASSET_DEFAULT_CODES[category] if c in labels]
        options = pinned + [c for c in options if c not in pinned]
        code = st.selectbox("标的名称", options, format_func=labels.get,
                            key=key, persist_state="session")
        return [code]
    selected_key = keys.asset_codes_key(category)
    defaults = [code for code in ASSET_DEFAULT_CODES[category] if code in options]
    codes = st.multiselect(
        "标的名称",
        options=options,
        format_func=lambda code: labels[code],
        key=selected_key,
        persist_state="session",
        **_initial_default(selected_key, defaults),
        help="可多选。个股和 ETF 分别保留上次选择。",
    )
    if not codes:
        errors.append("至少要选择一个标的。")
    return list(codes)


def _asset_choices(category: str, table: names.NameTable) -> tuple[list[str], dict[str, str]]:
    """从本地证券名称表构造个股/ETF池，并补齐离线默认项。"""
    expected = AssetClass.STOCK if category == "个股" else AssetClass.ETF
    rows = {
        row.code: row for row in table.symbols()
        if row.code.isdigit() and len(row.code) == 6
        and Instrument.from_code(row.code, name=row.name).asset_class is expected
    }
    for code, name in ASSET_DEFAULT_NAMES.items():
        if Instrument.from_code(code).asset_class is expected:
            rows.setdefault(code, names.NameRow(code, name))

    ordered = sorted(rows.values(), key=lambda row: (row.name, row.market, row.code))
    counts: dict[str, int] = {}
    for row in ordered:
        counts[row.name] = counts.get(row.name, 0) + 1
    labels = {
        row.code: (
            f"{row.name}（{_venue_name(row.code, row.market)}）"
            if counts[row.name] > 1 else row.name
        )
        for row in ordered
    }
    return [row.code for row in ordered], _unique_labels(labels)


def _unique_labels(labels: dict[str, str]) -> dict[str, str]:
    """同名且同市场时追加序号，避免两项显示相同导致下拉选错。"""
    seen = {}
    result = {}
    for code, label in sorted(labels.items()):
        count = seen[label] = seen.get(label, 0) + 1
        result[code] = label if count == 1 else f"{label} · {count}"
    return {code: result[code] for code in labels}


def _venue_name(code: str, market: str = "") -> str:
    venue = {"SH": "沪市", "SZ": "深市", "BJ": "北交所"}.get(market.upper())
    if venue:
        return venue
    if code.startswith(("4", "8", "92")):
        return "北交所"
    if code.startswith(("5", "6", "9")):
        return "沪市"
    if code.startswith(("0", "1", "2", "3")):
        return "深市"
    return "其他"


def _asset_labels(codes: Sequence[str], table: names.NameTable | None = None) -> dict[str, str]:
    table = table or names.default_table()
    base = {
        code: table.name_of(code) or ASSET_DEFAULT_NAMES.get(code, "未命名标的")
        for code in codes
    }
    counts: dict[str, int] = {}
    for label in base.values():
        counts[label] = counts.get(label, 0) + 1
    return _unique_labels({
        code: f"{label}（{_venue_name(code)}）" if counts[label] > 1 else label
        for code, label in base.items()
    })


def _name_results(text: str, tokens: Sequence[str],
                  table: names.NameTable) -> dict[str, names.Resolution]:
    """把框里每一项翻译成代码，**结果按原文缓存一轮**。

    ★ 缓存是必需的：填了表里没有的名字时，翻译要联网；而 Streamlit 每动
    一下别处的控件就会重跑整个脚本——不缓存就是"每按一次按钮搜一次网"。

    ★ 原文一变就整份作废：那一项可能已经不在框里了，而按项缓存会让一个
    已经被删掉的项一直陪着（`NAME_HITS` 里存着它当初的原文）。
    """
    cache = st.session_state.get(keys.NAME_HITS)
    if not isinstance(cache, dict) or cache.get("text") != text:
        cache = {"text": text, "results": {}}
        st.session_state[keys.NAME_HITS] = cache
    results: dict[str, names.Resolution] = cache["results"]
    for token in tokens:
        if token not in results:
            results[token] = names.resolve(token, table=table)
    return results


def _replace_token(text: str, token: str, code: str) -> None:
    """把框里**那一项**替换成代码，然后重跑。走 `PENDING_LOAD`，
    理由同 `_add_code`（此刻代码框早就实例化好了）。"""
    st.session_state[keys.PENDING_LOAD] = {
        keys.REAL_CODES: text.replace(token, code, 1)}
    st.rerun()


def _render_names_table() -> None:
    """名称表：**一行**，左边状态、右边刷新按钮。

    ★ 把 `as_of` 显示出来是**必需**的，不是装饰：这张表只增不删、没有任何
    自动过期（`data/names.py` 顶部），所以它可能陈旧——改名 / ST / 新股 /
    退市都会让它漂。不写日期，用户会默认它是"现在的名字"，而它可能是一年前的。

    ★ 挤成一行是有意的：这块是**维护动作**，不是每天要看的东西。按钮在右边、
    状态在左边，读起来是"这行是说表的"。
    """
    col_info, col_button = st.columns([2.2, 1])
    with col_button:
        clicked = st.button(
            "刷新名称表", key=keys.NAMES_REFRESH, width="stretch",
            help="拉一次全市场名单（几十秒，一页 100 条、约 55 页），"
                 "并进本地那张表。之后填名字就不必联网。"
                 "这张表只增不删，不会自动过期。",
        )
    # ★ 先处理点击、再画左边那行：两边都在同一次渲染里，但状态得是**刷新后**
    #   的。列是容器，画在按钮之后的内容照样落在左列（不是落在按钮下面）。
    if clicked:
        _refresh_names_table()
    with col_info:
        st.caption(_names_line())


def _names_line() -> str:
    status = st.session_state.get(keys.NAMES_STATUS)
    if status:
        return status
    table = names.default_table()
    if table.as_of:
        return f"名称表 {len(table)} 条 · 建到 {table.as_of}"
    return "名称表未建 · 刷新一次就能离线认名字"


def _refresh_names_table(market: str = "沪深A") -> None:
    """拉全市场名单并进表。**失败只给一句话**——名称表是加速用的，
    它挂了不影响回测，用户要做的只是继续填代码。"""
    try:
        with st.spinner("正在拉全市场名单…"):
            frame = runner.real_cache().list_symbols(market)
    except (QuantError, NotImplementedError) as exc:
        st.session_state[keys.NAMES_STATUS] = f"刷新失败：{exc}"
        return
    rows = [names.NameRow(str(r["code"]), str(r["name"]), str(r.get("market") or ""))
            for r in frame.to_dict("records")]
    added = names.default_table().update(rows)
    names.default_table().save()
    table = names.reload_table()
    st.session_state[keys.NAMES_STATUS] = (
        f"已并入 {added} 条，表里共 {len(table)} 条（{table.as_of}）"
    )


def _render_real_search(codes: Sequence[str]) -> None:
    """按名字搜代码：一个输入框、一个搜索按钮、每个候选一个按钮。

    ★ 候选**列出来让用户点**，绝不自动取第一个。「沪深300ETF」在沪市和深市
    各有一只以上（实测 510300 / 510310 / 159919 / 510330…），挑哪只是用户的
    事；静默替他挑一个的后果是屏幕上那串代码和他敲的名字对不上，而数字看着
    完全正常——正是这个项目一路在防的那种失败。

    ★ 搜索是**联网**的（腾讯 suggest 接口），所以它必须是一个显式动作
    （按钮），不能跟着输入框每敲一个字就发一次请求。
    """
    query = st.text_input(
        "按名字搜索（可留空）", key=keys.REAL_SEARCH,
        placeholder="沪深300ETF / 贵州茅台 / hs300",
        **_initial(keys.REAL_SEARCH, ""),
        help="上面那个框**已经能直接填名字**，这里留的是「不知道叫什么」的时候："
             "中文名、拼音、代码都行，搜出来是**候选列表**——同名标的（比如"
             "沪深300ETF 有好几只）要你自己挑一只。",
    )

    if st.button("搜索", key=keys.REAL_SEARCH_RUN, disabled=not query.strip()):
        _store_hits(query)

    found = st.session_state.get(keys.REAL_SEARCH_HITS)
    if not found:
        return
    hits = found.get("hits") or ()
    if not hits:
        st.caption(f"没有搜到「{found.get('query', '')}」——换个说法，或者直接填代码。")
        return

    st.caption("点一个加进上面的代码框：")
    for hit in hits:
        if st.button(hit.label, key=keys.real_search_hit_key(hit.code)):
            _add_code(hit.code, codes)


def _store_hits(query: str) -> None:
    """搜一次，把结果存进 `session_state`（**非控件键**）。

    ★ 通道不通的时候只给一句话，不给 traceback：搜索失败不影响已经填好的
    代码照常回测，用户要做的只是换个办法拿代码（自己敲）。
    """
    try:
        hits = search_instruments(query.strip())
    except QuantError as exc:
        st.session_state[keys.REAL_SEARCH_HITS] = {"query": query, "hits": ()}
        st.caption(f"搜索失败：{exc}")
        return
    st.session_state[keys.REAL_SEARCH_HITS] = {"query": query, "hits": tuple(hits)}


def _add_code(code: str, codes: Sequence[str]) -> None:
    """把一个候选代码追加进代码框，然后立刻重跑。

    ★ 走 `PENDING_LOAD`（`_apply_pending_load` 在下一轮最开头把它倒进真正的
    控件键）——「搜索」这几个按钮渲染时 `text_input(key=REAL_CODES)` 早就
    实例化好了，直接写它会抛 `StreamlitWidgetAlreadyInstantiatedError`。
    和参数扫描的「载入」是同一套机制，不另造一个。

    ★ 追加到**框里原本那段文字**上，不是拼 `codes`：框里可能有还没翻译成功的
    项（一个查不到的名字），拿 `codes` 重拼会把它**静默抹掉**——用户看着自己
    刚敲的东西凭空少了一项。名字留给代码框自己翻译，这里只负责把代码接上去。
    """
    if code in codes:
        st.caption(f"{code} 已经在代码框里了。")
        return
    text = str(st.session_state.get(keys.REAL_CODES, "")).rstrip(" \t,，、")
    merged = f"{text}, {code}" if text else code
    st.session_state[keys.PENDING_LOAD] = {keys.REAL_CODES: merged}
    st.rerun()


def _render_real_cache() -> None:
    cache = runner.real_cache()
    st.caption(f"行情缓存 · {cache.describe()}")
    with st.popover("清空行情缓存", icon=":material/delete_outline:"):
        st.caption("会移除本地行情 CSV，下次回测需要联网。实验档案仍保留。")
        if st.button("确认清空", key=keys.CACHE_CLEAR):
            cache.clear()
            st.cache_data.clear()
            st.rerun()


def _parse_date(text: str) -> _dt.date:
    try:
        return _dt.date.fromisoformat(text)
    except ValueError:
        return _dt.date(2022, 1, 1)


def _initial(key: str, value: Any) -> dict[str, Any]:
    """控件初值——但 `key` 已经在 `session_state` 里时**不传**。

    Streamlit 在"传了 `value=`（或 `index=`）**且** `session_state` 里有值"
    时，会往日志打一条 `The widget with key "..." was created with a default
    value but also had its value set via the Session State API`。

    平时无所谓，但「载入」会给每个参数控件写一次 `session_state`——一次载入
    就是好几条噪声。这正是本项目在意的那种"把 stderr 变成不可读的"，
    而代价只是一个三元表达式。实测：噪声 1 → 0 条，载入照常生效。
    """
    return {} if key in st.session_state else {"value": value}


def _initial_index(key: str, index: int) -> dict[str, Any]:
    """`selectbox` 版的 `_initial`——那边初值叫 `index`。"""
    return {} if key in st.session_state else {"index": index}


def _initial_default(key: str, value: Any) -> dict[str, Any]:
    """`multiselect` 版的 `_initial`——那边初值叫 `default`。"""
    return {} if key in st.session_state else {"default": value}


def _current_choice(key: str, options: dict[str, str]) -> str:
    """那个下拉**现在选的是哪一项**（`options` 的键）。

    ★ 只给"要在控件**外面**用到当前选值"的地方用——比如 `help=`：它是渲染
      那一刻要算出来的，而 `st.selectbox` 的返回值那一刻还没拿到。
    ★ 认的判据和 streamlit 一样：`session_state` 里有就用它，**没有就是第一项**
      （`_initial_index(key, 0)` 那几处传的就是 0）。存着的值不在 `options` 里
      （改过 `presets`、或是上个版本留下的）也退回第一项——`.get` 的默认值那
      一条就是干这个的，不这么写会当场 `KeyError`。
    """
    stored = st.session_state.get(key)
    return stored if stored in options else next(iter(options))


#: 一级导航每个分区的**图标与一句话说明**。
#:
#: ★ 图标串（`:material/xxx:`）是 streamlit 自己的语法，所以这张表住在这里而不是
#: `presets.py`——那个模块必须保持 streamlit 无关（见模块顶部那条铁律）。分区
#: 名字本身在 `presets.NAV_SECTIONS`，那里才是"界面词汇"该待的地方。
#:
#: ★ 图标名写错**不报错**：前端在字体里找不到这个名字就什么都不画，页面上只是
#: 空一块——看不出是 bug。所以只挑 Material 那一套里标准的名字，别用品牌图标。
_NAV_STYLE: dict[str, tuple[str, str]] = {
    "总览": (":material/grid_view:", "决策驾驶舱、收盘计划和回测总览。"),
    "日报": (":material/newspaper:", "收盘研究、预警和每日运行记录。"),
    "资产": (":material/account_balance_wallet:", "个人账本、跟踪收益与风险分析。"),
    "再平衡": (":material/balance:", "比较持仓配置、整手调仓成本与历史压力下的损益归因。"),
    "定投": (":material/savings:", "比较 ETF 定投方式、核对逐月投入并反推长期目标所需的月供。"),
    "行情": (":material/candlestick_chart:", "本地行情与技术指标。"),
    "估值": (":material/price_check:", "核对 ETF 折溢价，拆分净值变化并比较建仓时机。"),
    "宏观": (":material/public:", "全球市场、利率、汇率、商品与 ETF 风险联动。"),
    "研究": (":material/science:", "市场环境、策略对照、参数优化与样本外验证。"),
    "生命周期": (":material/timeline:", "跟踪三组前向表现、复核策略与管理研究档案。"),
    "策略": (":material/account_tree:", "策略库与运行状态。"),
    "回测": (":material/query_stats:", "策略回测、参数扫描与滚动验证。"),
    "交易": (":material/swap_horiz:", "模拟账户、订单和成交记录。"),
    "风控": (":material/shield:", "风险敞口、回撤与风控事件。"),
}


def render_tools() -> None:
    """本地数据维护入口：清理行情缓存、刷新名称表。"""
    st.markdown('<div class="q-page-eyebrow">DATA TOOLS / 03</div>', unsafe_allow_html=True)
    st.title("工具")
    st.caption("维护本地行情缓存与标的名称数据。")
    cache_card, names_card = st.columns(2, border=True)
    with cache_card:
        st.subheader(":material/database: 行情缓存")
        _render_real_cache()
    with names_card:
        st.subheader(":material/list_alt: 标的名称表")
        _render_names_table()


def render_workspace_header() -> None:
    st.header("量化研究", anchor=False, icon=":material/query_stats:")


def _render_nav() -> str:
    if st.session_state.get(keys.NAV) not in NAV_SECTIONS:
        st.session_state[keys.NAV] = NAV_DEFAULT
    active = st.session_state[keys.NAV]
    with st.sidebar.container(key="desk_nav", gap="xxsmall"):
        for section in NAV_SECTIONS:
            st.button(section, key=keys.nav_key(section), width="stretch",
                      icon=_NAV_STYLE[section][0], type="primary" if active == section else "tertiary",
                      on_click=st.session_state.update, args=({keys.NAV: section},))
    return active


def nav_blurb(section: str) -> str:
    """某一格的一句话说明。主区的占位要用它——**别在 `views` 里再抄一份**。"""
    return _NAV_STYLE[section][1]


def market_select(panel: MarketPanel) -> str:
    """Select a symbol from the active market group and remember the choice."""
    options = [code for code, _ in panel.choices]
    labels = dict(panel.choices)
    widget_key = keys.market_key(panel.title)
    saved_key = keys.market_saved_key("code", panel.title)
    saved = st.session_state.get(saved_key)
    if widget_key not in st.session_state and saved in options:
        st.session_state[widget_key] = saved
    code = st.selectbox(
        "看哪只", options,
        key=widget_key,
        format_func=lambda code: f"{code} · {labels[code]}",
        label_visibility="visible",
        width="stretch",
    )
    st.session_state[saved_key] = code
    return code


def market_period(panel: MarketPanel) -> MarketPeriod:
    """Select a chart period and remember the choice for this market group."""
    labels = [period.label for period in MARKET_PERIODS]
    period_key = keys.period_key(panel.title)
    saved_key = keys.market_saved_key("period", panel.title)
    saved = st.session_state.get(saved_key)
    if period_key not in st.session_state and saved in labels:
        st.session_state[period_key] = saved
    choice = st.segmented_control(
        "周期", labels,
        key=period_key,
        **({"default": MARKET_PERIOD_DEFAULT} if period_key not in st.session_state else {}),
        required=True,
        width="stretch",
    )
    st.session_state[saved_key] = choice
    return market.period_of(choice)


def market_overlay(panel: MarketPanel) -> str:
    """Select moving averages or Bollinger bands and remember the choice."""
    widget_key = keys.overlay_key(panel.title)
    saved_key = keys.market_saved_key("overlay", panel.title)
    saved = st.session_state.get(saved_key)
    if widget_key not in st.session_state and saved in OVERLAYS:
        st.session_state[widget_key] = saved
    overlay = st.selectbox(
        "叠线", list(OVERLAYS),
        key=widget_key,
        **({"index": list(OVERLAYS).index(OVERLAY_DEFAULT)}
           if widget_key not in st.session_state else {}),
        label_visibility="visible",
        width="stretch",
    )
    st.session_state[saved_key] = overlay
    return overlay




def market_controls(panel: MarketPanel) -> tuple[str, MarketPeriod]:
    """Render the symbol and period controls above the focused market chart."""
    code_col, period_col = st.columns([1.65, 1])
    with code_col:
        code = market_select(panel)
    with period_col:
        period = market_period(panel)
    return code, period


def market_overlay_row(panel: MarketPanel) -> tuple[str, DeltaGenerator]:
    """Create a compact overlay selector beside the latest line readings."""
    left, right = st.columns(_OVERLAY_ROW_WIDTHS)
    with left:
        overlay = market_overlay(panel)
    return overlay, right


_OVERLAY_ROW_WIDTHS = (1, 5)


def render_navigation() -> str:
    """绘制工作台侧栏。"""
    return _render_nav()


#: 每个模式一句话，给模式选择器下面的 `st.caption` 用。
#:
#: ★ 和选择器的 `help` 分开：`help` 说的是"这几个模式分别是什么"，
#: 而 caption 说的是"你**现在**选的这个在干什么"。合成一句话的话，
#: 用户选完还得自己去里面找哪半句说的是他选的那个。
_MODE_BLURBS: dict[str, str] = {
    MODE_SINGLE: "固定策略参数，查看区间表现、风险与成交。",
    MODE_SWEEP: "观察结论对参数变化是否敏感。",
    MODE_VALIDATE: "用过去的窗口选择动量参数，在下一段交易日验证。",
    MODE_COMPARE: "对齐历史实验的交易日，比较相同区间的表现。",
    MODE_BROWSE: "检查行情缺口、一字板与零成交。",
}

_COST_LABELS = {"realistic": "真实成本", "zero": "零成本（对账用）"}
_FILL_LABELS = {
    "next_open": "T+1 开盘成交 · 默认",
    "same_close": "当日收盘成交 · 乐观",
    "legacy": "旧版成交 · 存在前视偏差",
}


def _cards_row(labels: Sequence[str]) -> list[DeltaGenerator]:
    """创建带标题的配置卡，并返回卡片供调用方填充。"""
    cards = st.columns(len(labels), border=True)
    for label, card in zip(labels, cards):
        with card:
            st.markdown(f"#### {label}")
    return cards


def _render_mode_bar(modes: Sequence[str]) -> str:
    """同一工作区中的研究步骤。"""
    if len(modes) == 1:
        mode = modes[0]
        st.caption(_MODE_BLURBS[mode])
        return mode
    with st.container(key=keys.MODE_BAR):
        mode = st.segmented_control(
            "研究模式", label_visibility="collapsed",
            options=list(modes),
            key=keys.MODE, persist_state="session",
            **({"default": modes[0]} if keys.MODE not in st.session_state else {}),
            required=True,
            width="content",
            help="  ".join(_MODE_BLURBS[m] for m in modes),
        )
    return mode


def _sync_strategy(source: str, destination: str) -> None:
    selected = st.session_state[source]
    if selected in VALIDATION_STRATEGIES:
        st.session_state[destination] = selected


def _profile_caption(strategy: str) -> None:
    risk = MOMENTUM_PROFILES[strategy].risk_params()
    st.caption(f"年化波动目标 {risk['target_vol_pct']}% · 弱市仓位上限 {risk['weak_cap_pct']}%　"
               "市场过滤已开启，每周复核仓位。可在「动态仓位动量轮动」自定义风险参数。")


def _validation_controls(strategy: str, errors: list[str]) -> tuple[dict, WalkForward | None]:
    managed = strategy != "momentum"
    cycle = st.selectbox("调仓周期", ["daily", "weekly", "monthly"],
                         format_func=cycle_label, key=keys.VALIDATION_CYCLE, persist_state="session",
                         **_initial_index(keys.VALIDATION_CYCLE, 2 if managed else 0))
    params = {"cycle": cycle}
    if strategy in MOMENTUM_PROFILES:
        params.update(MOMENTUM_PROFILES[strategy].risk_params())
        _profile_caption(strategy)
    elif managed:
        params["target_vol_pct"] = st.number_input(
            "年化目标波动率（%）", 1, 100, step=1, key=keys.VALIDATION_VOL,
            persist_state="session", **_initial(keys.VALIDATION_VOL, 12))
        params["market_filter"] = st.checkbox(
            "市场环境过滤", key=keys.VALIDATION_FILTER, persist_state="session",
            **_initial(keys.VALIDATION_FILTER, True))
        params["weak_cap_pct"] = st.number_input(
            "弱市仓位上限（%）", 0, 75, step=5, key=keys.VALIDATION_WEAK_CAP,
            disabled=not params["market_filter"], persist_state="session",
            help="站上 60 日均线的标的未过半时，仓位取此上限与波动目标推算仓位中的较小值。0 表示空仓。",
            **_initial(keys.VALIDATION_WEAK_CAP, 0))
        st.caption("无正动量时留现金。每周和选股日复核仓位。")
    else:
        params["hold_cash_when_negative"] = st.checkbox(
            "无正动量时持有现金", key=keys.VALIDATION_CASH,
            persist_state="session", **_initial(keys.VALIDATION_CASH, True))
    candidates = "21, 41, 61, 81" if strategy in MOMENTUM_PROFILES else "5, 10, 20, 40, 60"
    raw = st.text_input("候选回看期（收盘价数量）", key=keys.CANDIDATES, persist_state="session",
                        help="21 个收盘价对应 20 日涨幅，各轮仅按训练期评分选择。",
                        **_initial(keys.CANDIDATES, candidates))
    left, right = st.columns(2)
    train = left.number_input("训练天数", 20, 2500, step=1, key=keys.TRAIN,
                              persist_state="session", **_initial(keys.TRAIN, 252))
    test = right.number_input("验证天数", 5, 500, step=1, key=keys.TEST,
                              persist_state="session", **_initial(keys.TEST, 63))
    labels = {"sharpe": "夏普比率", "total_return": "累计收益", "calmar": "卡玛比率"}
    objective = st.selectbox("训练目标", list(labels), format_func=labels.get,
                             key=keys.OBJECTIVE, persist_state="session")
    plan = None
    try:
        plan = WalkForward(tuple(int(x) for x in _parse_codes(raw)), train, test, objective)
    except ValueError:
        errors.append("回看期请填写用逗号分隔的整数。")
    except ConfigError as exc:
        errors.append(str(exc))
    return params, plan


def _benchmark(errors: list[str], codes: Sequence[str]) -> str | None:
    table = names.default_table()
    choices, labels = _asset_choices("ETF", table)
    remembered = st.session_state.get(keys.REAL_BENCHMARK)
    if remembered and remembered not in ("custom", "none") and remembered not in labels:
        choices.append(remembered)
        labels[remembered] = table.name_of(remembered) or "自定义基准"
    options = [DEFAULT_BENCHMARK, "none", *[c for c in choices if c != DEFAULT_BENCHMARK], "custom"]
    labels.update({"none": "不设基准", "custom": "自定义基准…"})
    benchmark = st.selectbox("比较基准", options, key=keys.REAL_BENCHMARK,
                             persist_state="session", format_func=labels.get)
    if benchmark == "none":
        return None
    if benchmark == "custom":
        benchmark = st.text_input("自定义基准代码", key=keys.global_key("custom_benchmark"),
                                  persist_state="session").strip()
        if not is_quote_code(benchmark):
            errors.append("请填写有效的基准代码。")
    if benchmark in codes:
        errors.append("比较基准已在组合内，请更换基准或选择不设基准。")
    return benchmark


def _risk_inputs() -> RiskLimits:
    with st.expander("组合风控", icon=":material/shield:"):
        cap = st.number_input("单标的目标上限（%）", 1, 100, key=keys.MAX_WEIGHT,
                              persist_state="session", **_initial(keys.MAX_WEIGHT, 100))
        exposure = st.number_input("组合目标上限（%）", 1, 100, key=keys.MAX_EXPOSURE,
                                   persist_state="session", **_initial(keys.MAX_EXPOSURE, 100))
        stop = st.number_input("回撤熔断（%，0 关闭）", 0, 100, key=keys.STOP,
                               persist_state="session", **_initial(keys.STOP, 0))
        st.caption("上限作用于调仓目标，实际仓位随价格波动。收盘触发熔断后持续申请清仓，期间停止开仓。")
    return RiskLimits(cap / 100, exposure / 100, stop / 100)


@st.cache_data(max_entries=24, show_spinner=False)
def _treasury_dates(root, code, start, end, common, stamps):
    """只读取本地快照。文件时间戳参与缓存键，修改参数不会重复读取同一份日线。"""
    primary = CsvSource(root / "d_fqt1").get_bars(code, start, end)
    vix = load_vix(root.parent / "VIX_History.csv", min_rows=1)
    dates = treasury.local_bars(root).index
    return treasury.effective_dates(align_vix(primary.index, vix), dates, common_start=common)


def _treasury_hint(code, start, end, common, offline, errors):
    root = runner.DEFAULT_CACHE_ROOT
    paths = (root / "d_fqt1" / f"{code}.csv", root / "d_fqt0" / f"{treasury.CODE}.csv",
             root.parent / "VIX_History.csv")
    if end.isoformat() < treasury.LISTED or start.isoformat() > treasury.DIVIDENDS_THROUGH:
        errors.append(f"回测区间须与十年国债 ETF 可用期相交（{treasury.LISTED} 至 {treasury.DIVIDENDS_THROUGH}）。")
        return
    if start.isoformat() < treasury.LISTED:
        st.caption(f"十年国债 ETF 于 {treasury.LISTED} 上市。" +
                   ("从首个共同报价日建仓。取消勾选可保留上市前的主标的交易。" if common else
                    "保留上市前的主标的交易，空仓时持现金，首次取得国债报价后再转入。"))
    try:
        stamps = tuple(path.stat().st_mtime_ns for path in paths)
        first, last = _treasury_dates(root, code, start, end, common, stamps)
    except (OSError, ValueError, QuantError) as exc:
        # 恢复档案时允许本地文件已移除，原始价格与分红均保存在档案中。
        if offline and not st.session_state.get(keys.ARCHIVED):
            errors.append(f"无法确定国债回测区间。{exc}")
        return
    st.caption(f"本地行情预计回测区间为 {first:%Y-%m-%d} 至 {last:%Y-%m-%d}。"
               + ("" if offline else "联网更新后以实际覆盖为准。"))


def render_config_panel(modes: Sequence[str]) -> tuple[dict[str, Any], list[str]]:
    """始终展示研究模式与运行按钮，侧栏仅放本次研究的配置。"""
    from ..strategy.registry import available

    errors: list[str] = []
    bar, action = st.columns([3, 1], vertical_alignment="center")
    with bar:
        mode = _render_mode_bar(modes)
    if mode == MODE_COMPARE:
        return {"mode": mode}, []
    if mode == MODE_BROWSE:
        return _render_browse_config_panel(available(), errors)

    validation = mode == MODE_VALIDATE
    plan = None
    with st.sidebar:
        st.subheader("研究参数", icon=":material/tune:")
        if validation:
            strategy = st.selectbox("验证策略", VALIDATION_OPTIONS,
                                    format_func=STRATEGY_LABELS.get, key=keys.VALIDATION_STRATEGY,
                                    persist_state="session", on_change=_sync_strategy,
                                    args=(keys.VALIDATION_STRATEGY, keys.STRATEGY),
                                    **_initial_index(keys.VALIDATION_STRATEGY,
                                                     VALIDATION_OPTIONS.index(DEFAULT_VALIDATION_STRATEGY)))
            if strategy == ALLOCATION_STRATEGY:
                st.caption("原五只 ETF · 每周复核 · 仅使用本地快照")
                st.caption("训练 252 日，样本外验证 63 日。每轮比较 20、40、60、80 日动量，"
                           "最多持有 2、3、5 只，目标波动率 16% 或 20%。")
                return {"mode": mode, "strategy": strategy}, []

        latest = latest_closed_session().date()
        selected = st.session_state.get(keys.STRATEGY, DEFAULT_SINGLE_STRATEGY)
        if not validation and selected in VIX_THRESHOLD_STRATEGIES:
            codes = _render_real_codes(errors, single=selected)
        elif not validation and selected in VIX_STRATEGIES:
            from ..strategy.vix_sp500 import CODE
            codes = [CODE]
            st.caption("固定标的 · 标普500ETF华夏")
        else:
            codes = _render_real_codes(errors)
        if validation:
            raw_params, plan = _validation_controls(strategy, errors)
        else:
            strategies = available()
            profiles = [*VIX_PROFILES, *MOMENTUM_PROFILES]
            options = [*profiles, *(s for s in strategies if s not in profiles)]
            strategy = st.selectbox(
                "策略", options, key=keys.STRATEGY, persist_state="session",
                format_func=lambda s: STRATEGY_LABELS.get(s, strategies[s]),
                on_change=_sync_strategy, args=(keys.STRATEGY, keys.VALIDATION_STRATEGY),
                **_initial_index(keys.STRATEGY, options.index(DEFAULT_SINGLE_STRATEGY)),
            )
            with st.expander("策略参数", expanded=strategy in (*VALIDATION_STRATEGIES, "trend_rotation", *VIX_STRATEGIES),
                             icon=":material/tune:"):
                if strategy in MOMENTUM_PROFILES:
                    _profile_caption(strategy)
                if strategy in VIX_PROFILES:
                    from .vix_study import profile_example

                    profile = profile_example(strategy)
                    # 仅给首次进入的控件设初值。沿用用户改动及已恢复的档案。
                    st.session_state.setdefault(keys.START, _parse_date(profile.start))
                    st.session_state.setdefault(keys.END, min(_parse_date(profile.end), latest))
                    st.session_state.setdefault(keys.REAL_BENCHMARK, "none")
                    st.session_state.setdefault(keys.OFFLINE, profile.offline)
                    if strategy == "vix_extreme":
                        st.markdown("**起始日开盘买入 · 目标仓位 100%**")
                raw_params = _render_params(strategy, codes)
                if strategy == "vix_extreme":
                    exit_key = keys.param_key(strategy, "exit_mode")
                    mode_after_sale = st.selectbox(
                        "卖出后资金安排", list(VIX_EXIT_MODES), format_func=VIX_EXIT_MODES.get,
                        key=exit_key, persist_state="session", **_initial_index(exit_key, 0))
                    if mode_after_sale != "cash":
                        raw_params[mode_after_sale] = True
                if raw_params.get("idle_bond"):
                    st.caption(f"VIX ≤ 下阈值时卖出主标的并买入{treasury.NAME}，"
                               "VIX ≥ 上阈值时卖出国债并买回主标的。只在信号触发时切换。")
                    st.caption("国债使用本地不复权日线，含现金分红。回测截止日取共同数据的末日。")
                elif raw_params.get("keep_half"):
                    st.caption("VIX ≤ 下阈值时减到半仓，VIX ≥ 上阈值时恢复满仓。"
                               "两次调仓之间持有份额不变，仓位随价格浮动。")
                elif strategy in VIX_THRESHOLD_STRATEGIES:
                    first = "首次建仓后" if strategy == "vix_extreme" else "空仓起步，"
                    st.caption(f"{first}VIX ≥ 上阈值时买入，VIX ≤ 下阈值时清仓。两线之间保持原仓位。")
                if strategy == "vix_sp500":
                    st.caption("只读取本地 VIX 日线。预算与分档均关闭时仅按均线调仓。"
                               "实际仓位与目标相差不足 5 个百分点时不调仓，清仓除外。")
                if strategy == "trend_rotation":
                    st.caption("需 120 根有效日线。收盘高于 120 日均线、20 日和回看期涨幅均为正才参与。相关系数达到 0.85 时跳过后选标的。")

        premium = False
        if strategy in (*MOMENTUM_PROFILES, "managed_momentum"):
            premium = st.checkbox("动态溢价分位过滤", key=keys.PREMIUM_FILTER, persist_state="session",
                                  help="需本地 ETF 不复权收盘价与历史单位净值。默认关闭。")
            if premium:
                raw_params["premium_filter"] = True
                st.caption("每只 ETF 与自身此前 252 个观测比较，滞后 3 个交易日。正溢价达到第 80 分位"
                           "暂停加仓，达到第 95 分位将原目标上限减半。仅支持次日开盘成交。")
                if not validation:
                    st.caption("单次回测和扫描需要在起始日前备足分位历史。原五只 ETF 的本地缓存可从 2025-05-07 起使用。")
        left, right = st.columns(2)
        # 日期控件默认只能往前选十年，VIX 历史回测的起止日期都可能更早。
        earliest = _dt.date(1990, 1, 1) if strategy in VIX_STRATEGIES else None
        start = left.date_input("起始日期", key=keys.START, persist_state="session", min_value=earliest,
                                **_initial(keys.START, _parse_date(DEFAULT_START)))
        end = right.date_input("截止日期", key=keys.END, persist_state="session", min_value=earliest,
                               **_initial(keys.END, latest))
        if start is None or end is None:
            errors.append("请补全回测起止日期。")
            start, end = start or _parse_date(DEFAULT_START), end or latest
        if start >= end:
            errors.append("起始日期必须早于截止日期。")
        if end > latest:
            errors.append(f"请选择 {latest} 或更早的截止日期。")
        common = st.checkbox("从首个共同报价日开始", key=keys.COMMON_START,
                             persist_state="session", **_initial(keys.COMMON_START, True),
                             help="之后使用标的交易日并集，保留中间的行情缺口。")
        benchmark = _benchmark(errors, codes)
        initial_cash = st.number_input("初始资金（元）", min_value=10_000.0, max_value=1e9,
                                       step=100_000.0, format="%.0f", key=keys.CASH,
                                       persist_state="session", **_initial(keys.CASH, 1_000_000.0))
        risk = _risk_inputs()
        with st.expander("成交与绩效", icon=":material/receipt_long:"):
            cost_preset = st.selectbox("成本模型", list(COST_PRESETS),
                                       format_func=_COST_LABELS.get, key=keys.COST,
                                       help=COST_PRESETS[_current_choice(keys.COST, COST_PRESETS)],
                                       persist_state="session")
            st.caption(COST_PRESETS[cost_preset])
            if strategy in VIX_STRATEGIES or (premium and not validation):
                fill = "next_open"
                warmup = st.number_input("预热交易日", 0, 250, step=5, key=keys.WARMUP,
                                         persist_state="session", **_initial(keys.WARMUP, 100 if premium else 120))
                st.caption("首笔在起始日开盘撮合，后续收盘信号在下一交易日开盘成交。"
                           if strategy == "vix_extreme" else "境内收盘计算信号，下一交易日开盘成交。")
            elif validation:
                fill = "next_open"
                warmup = st.number_input("首轮训练前预热交易日", 0, 250, step=5,
                                         key=keys.VALIDATION_WARMUP, persist_state="session",
                                         **_initial(keys.VALIDATION_WARMUP, 0))
                st.caption("预热不计入训练收益。验证期沿用训练历史，按次日开盘撮合。")
            else:
                fill = st.selectbox("成交模式", list(FILL_MODES), format_func=_FILL_LABELS.get,
                                    key=keys.FILL, persist_state="session",
                                    help=FILL_MODES[_current_choice(keys.FILL, FILL_MODES)])
                warmup = st.number_input("预热交易日", 0, 250, step=5, key=keys.WARMUP,
                                         persist_state="session", **_initial(keys.WARMUP, 0))
            rf = st.number_input("年化无风险利率（%）", -10.0, 50.0, step=0.1, key=keys.RF,
                                 persist_state="session", **_initial(keys.RF, 2.0))
        with st.expander("行情来源", icon=":material/database:"):
            offline = st.toggle("仅使用本地快照", key=keys.OFFLINE, persist_state="session",
                                help="读取已缓存的前复权日线，可能早于请求截止日。")
            _render_real_cache()
        if strategy == "vix_extreme" and raw_params.get("idle_bond") and codes and start < end:
            _treasury_hint(codes[0], start, end, common, offline, errors)

    axes = None
    metric = sweep.HEAT_METRICS[0].key
    if mode == MODE_SWEEP:
        with st.container(border=True):
            axes, metric, problems = _render_sweep(strategy, premium=premium)
            errors.extend(problems)
    if not validation:
        errors.extend(validate_params(strategy, raw_params, codes))
    if fill != "next_open":
        st.warning(FILL_MODES[fill])
    _render_errors(list(dict.fromkeys(errors)))
    label = {MODE_SWEEP: "开始扫描", MODE_VALIDATE: "运行验证"}.get(mode, "运行回测")
    submitted = action.button(label, icon=":material/play_arrow:", key=keys.RUN,
                              type="primary", width="stretch", disabled=bool(errors))
    return dict(mode=mode, sweep_axes=axes, sweep_metric=metric, codes=tuple(codes),
                strategy=strategy, raw_params=raw_params, start=start.isoformat(),
                end=end.isoformat(), initial_cash=float(initial_cash), benchmark=benchmark,
                cost_preset=cost_preset, fill=fill, warmup=warmup, risk=risk,
                rf=rf / 100, common_start=common, offline=offline,
                plan=plan, submitted=submitted), errors


def _render_browse_config_panel(
    strategies: dict[str, str], errors: list[str],
) -> tuple[dict[str, Any], list[str]]:
    """浏览模式把数据筛选放在主面板，回测专用控件留在折叠区。"""
    real_target = latest_closed_session()

    asset_card, range_card = _cards_row(("标的池", "检查区间"))
    with asset_card:
        code_errors: list[str] = []
        codes = _render_real_codes(code_errors)
        errors.extend(
            message for message in code_errors
            if message != "至少要填一个标的。" or codes
        )
        with st.expander("名称与行情工具", expanded=False):
            _render_names_table()
            _render_real_search(codes)
            _render_real_cache()

    with range_card:
        start_col, end_col = st.columns(2)
        with start_col:
            start = st.date_input(
                "起始日期", key=keys.START,
                **_initial(keys.START, _parse_date(DEFAULT_START)),
            )
        with end_col:
            end = st.date_input(
                "结束日期", key=keys.END,
                **_initial(keys.END, real_target.date()),
            )
        st.caption(f"可用行情截至 {real_target:%Y-%m-%d}")
        if end > real_target.date():
            errors.append(
                f"行情最远只能到 {real_target:%Y-%m-%d}，当前结束日 {end} 超出了。"
            )

    benchmark_card, target_card = _cards_row(("比较基准", "查看标的"))
    with benchmark_card:
        bench_text = st.text_input(
            "基准代码（留空则不加入候选）",
            key=keys.REAL_BENCHMARK,
            **_initial(keys.REAL_BENCHMARK, DEFAULT_BENCHMARK),
            help=f"例如中证500 ETF：{DEFAULT_BENCHMARK}。",
        )
        benchmark = bench_text.strip() or None
        if benchmark is not None and not is_quote_code(benchmark):
            errors.append(f"基准 {benchmark!r} 不是有效的行情代码。")
        elif benchmark and benchmark in names.default_table():
            st.caption(names.default_table().label(benchmark))

    with target_card:
        candidate_benchmark = benchmark if benchmark and is_quote_code(benchmark) else None
        options = list(dict.fromkeys(
            [*codes, *([candidate_benchmark] if candidate_benchmark else [])]
        ))
        if options:
            browse_code = st.selectbox(
                "要检查的标的", options=options,
                format_func=_browse_label,
                key=keys.BROWSE_CODE,
                **_initial_index(keys.BROWSE_CODE, _browse_index(options)),
            )
            st.session_state[keys.BROWSE_TARGET] = browse_code
        else:
            browse_code = None
            st.caption("先在标的池中填写一只股票或 ETF。")

    # 保持回测配置控件挂载，避免切换模式时丢失用户参数。
    with st.expander("回测设置 · 浏览模式不会使用", expanded=False):
        strategy = st.selectbox(
            "策略", options=list(strategies),
            format_func=lambda name: strategies[name] or name,
            key=keys.STRATEGY,
        )
        raw_params = _render_params(strategy, codes)

        cash_col, warm_col = st.columns(2)
        with cash_col:
            initial_cash = st.number_input(
                "初始资金（元）", min_value=10_000.0, max_value=1e9,
                step=100_000.0, format="%.0f",
                key=keys.CASH, **_initial(keys.CASH, 1_000_000.0),
            )
        with warm_col:
            warmup = st.number_input(
                "预热交易日", min_value=0, max_value=250, step=5,
                key=keys.WARMUP, **_initial(keys.WARMUP, 0),
                help="设为 0 时，动量策略从首个有效信号开始持仓。",
            )
        cost_preset = st.selectbox(
            "成本模型", options=list(COST_PRESETS),
            format_func=lambda key: _COST_LABELS.get(key, key),
            key=keys.COST,
            help=COST_PRESETS[_current_choice(keys.COST, COST_PRESETS)],
        )
        fill = st.selectbox(
            "成交模式", options=list(FILL_MODES),
            format_func=lambda key: _FILL_LABELS.get(key, key),
            key=keys.FILL,
            help=FILL_MODES[_current_choice(keys.FILL, FILL_MODES)],
        )

    _render_errors(errors)
    values: dict[str, Any] = {
        "mode": MODE_BROWSE,
        "sweep_axes": None,
        "sweep_metric": sweep.HEAT_METRICS[0].key,
        "browse_code": browse_code,
        "codes": tuple(codes),
        "strategy": strategy,
        "raw_params": raw_params,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "initial_cash": float(initial_cash),
        "benchmark": benchmark,
        "cost_preset": cost_preset,
        "fill": fill,
        "warmup": int(warmup),
        "submitted": False,
    }
    return values, errors


# --------------------------------------------------------------------- 内部

def _backtest_container(mode: str):
    """Wrap the shared configuration for backtests and parameter sweeps."""
    return st.container()


def _browse_label(code: str) -> str:
    """浏览页下拉里的一行：**名字在最前**，后面才是交易规则。

    ★ 名字排第一是有意的：下拉列表可用宽度有限，这一行可能被截断，而用户在这一格里找的是
    "茅台"，不是"±10%"。表里没有这只（新上市 / 退市 / 表太旧）就退回只给
    代码和规则——**不编名字**。
    """
    rules = describe_instrument(code)
    name = names.default_table().name_of(code)
    return f"{code} · {name}（{rules}）" if name else f"{code}（{rules}）"


def _browse_index(options: Sequence[str]) -> int:
    """「浏览哪一只」控件的初值下标。

    ★ 这个控件的**选项集会随 `codes` 变**，而 `selectbox` 在当前值不在选项
    里时会**静默退回第一项**（实测 `"B"` → `"A"`，无异常、无提示）。所以
    初值由记在 `BROWSE_TARGET` 里的那只标的决定；它已经不在选项里（用户把
    正在浏览的标的取消了勾选）时退回 0——那时候"看的是另一只了"由**图的
    标题**兜住，标题里写着代码。
    """
    remembered = st.session_state.get(keys.BROWSE_TARGET)
    return options.index(remembered) if remembered in options else 0


def _render_params(strategy: str, codes: Sequence[str]) -> dict[str, Any]:
    """按 schema 画出该策略的参数控件，返回**界面原始值**。"""
    specs = PARAM_SPECS.get(strategy, [])
    if not specs:
        st.caption("这个策略没有可调参数。")
        return {}

    defaults = default_ui(strategy, codes)
    ui: dict[str, Any] = {}

    for spec in specs:
        key = keys.param_key(strategy, spec.key)   # ← key 里必须有策略名

        if spec.kind in (Kind.WEIGHTS_BY_CODE, Kind.WEIGHTS_BY_ORDER):
            if not codes:
                ui[spec.key] = {}
                continue
            st.caption(spec.label)
            columns = st.columns(min(len(codes), 2))
            per_code = defaults.get(spec.key, {})
            labels = _asset_labels(codes)
            with st.container(horizontal=True):
                reset = st.button("恢复默认", key=f"{key}_reset")
                equal = st.button("等权分配", key=f"{key}_equal")
            if reset or equal:
                for code in codes:
                    st.session_state[keys.weight_key(strategy, spec.key, code)] = (
                        1.0 / len(codes) if equal else float(per_code[code])
                    )
            ui[spec.key] = {
                code: columns[i % len(columns)].number_input(
                    labels[code], min_value=0.0, step=0.01, format="%.4f",
                    key=wkey, **_initial(wkey, float(per_code.get(code, 0.0))),
                    help=spec.help, persist_state="session",
                )
                for i, code in enumerate(codes)
                for wkey in (keys.weight_key(strategy, spec.key, code),)
            }
            if spec.hint:
                st.caption(spec.hint(codes, ui[spec.key]))

        elif spec.kind is Kind.INT:
            ui[spec.key] = st.number_input(
                spec.label,
                min_value=int(spec.minimum if spec.minimum is not None else 0),
                max_value=int(spec.maximum if spec.maximum is not None else 10**9),
                step=int(spec.step or 1), key=key, persist_state="session",
                **_initial(key, int(spec.default if spec.default is not None else 0)),
                help=spec.help,
            )

        elif spec.kind is Kind.CYCLE:
            # ★ 选项是**真实值**（`"daily"`），中文只走 `format_func` 显示。
            #
            # 反过来（选项给标签、`ui` 里存标签）看着更省事，但控件
            # `session_state` 里持有的就成了标签——而 `values_for_load`
            # 写的是 `spec.params` 里的真实值。两者一混，「载入」把 `"daily"`
            # 塞进一个只认「每日」的下拉框，Streamlit 找不到这个选项，
            # **静默退回第一项**（`None` = 仅首日建仓）。症状是载入成功、
            # 参数也动了，跑出来的却是另一组配置，而且什么都不报。
            #
            # 这样改之后"控件的词汇 == `params` 的词汇"，`values_for_load`
            # 不需要任何翻译；顺带和成本/成交模式那两个 radio、以及扫描轴
            # 的多选框（都是"值 + `format_func`"）保持同一个形状。
            choices = list(CYCLE_CHOICES.values())
            index = choices.index(spec.default)
            ui[spec.key] = st.selectbox(
                spec.label, options=choices, format_func=cycle_label,
                key=key, **_initial_index(key, index), help=spec.help, persist_state="session")

        elif spec.kind is Kind.BOOL:
            ui[spec.key] = st.checkbox(
                spec.label, key=key, **_initial(key, bool(spec.default)),
                help=spec.help, persist_state="session")

    return ui


def _render_errors(errors: Sequence[str]) -> None:
    for message in errors:
        st.warning(message)


def _render_sweep(
    strategy: str, *, premium: bool = False,
) -> tuple[tuple[sweep.SweepAxis, ...] | None, str, list[str]]:
    """扫描设置：两个轴 + 各自的取值编辑器 + 看哪个指标。

    返回 `(两个轴, 指标键, 错误)`。轴为 `None` 表示有错误、不能扫。

    照 `schema.ParamSpec.validate` 的既有惯例，校验**返回中文错误**而不是
    抛异常——调用方把它们并进错误列表、禁用运行按钮。所以这里永远不抛。

    ★ 取值编辑器的 key 必须**按轴**区分（`keys.sweep_values_key`），不能
    两个轴共用一个。共用的话同一轮里会出现两个同 key 的控件，直接抛
    `StreamlitDuplicateElementKey`——整个页面白屏。
    """
    specs = sweep.axis_specs(strategy)
    if premium:
        specs = tuple(axis for axis in specs if axis.key != "fill")
    by_key = {spec.key: spec for spec in specs}
    options = list(by_key)
    errors: list[str] = []

    for axis_key in (keys.SWEEP_AXIS_Y, keys.SWEEP_AXIS_X):
        if st.session_state.get(axis_key) not in options:
            st.session_state.pop(axis_key, None)

    def _label(axis_key: str) -> str:
        spec = by_key[axis_key]
        group = {"param": "策略", "field": "成交", "risk": "风控"}[spec.target]
        return f"{group} · {spec.label}"

    # 一行三个：两个轴 + 看哪个指标。指标排在**同一行**是有意的——它和两个
    # 轴一样是"这一张网格怎么看"，不是下面那张明细表的属性。
    col_y, col_x, col_metric = st.columns(3)
    with col_y:
        y_key = st.selectbox(
            "纵轴（行）", options=options, format_func=_label,
            key=keys.SWEEP_AXIS_Y, persist_state="session",
            **_initial_index(keys.SWEEP_AXIS_Y, 0),
        )
    with col_x:
        x_key = st.selectbox(
            "横轴（列）", options=options, format_func=_label,
            key=keys.SWEEP_AXIS_X, persist_state="session",
            **_initial_index(keys.SWEEP_AXIS_X, 1 if len(options) > 1 else 0),
        )

    # 看哪个指标。**只影响怎么看，不影响配置**——所以它换一下不该让已经
    # 跑出来的结果作废，也因此它不在可扫的轴里。
    metric_labels = [column.label for column in sweep.HEAT_METRICS]
    with col_metric:
        metric_choice = st.selectbox(
            "热力图指标", options=metric_labels, key=keys.SWEEP_METRIC, persist_state="session",
            **_initial_index(keys.SWEEP_METRIC, 0),
            help="颜色方向随指标变：「年化波动」是越小越好，其余都是越大越好。"
                 "colorbar 上会写明方向。",
        )
    metric = sweep.HEAT_METRICS[metric_labels.index(metric_choice)].key

    # 第二行：一个轴一个取值编辑器，按轴分列。
    #
    # ★ 两个轴选中**同一个维度**时只画一个编辑器（`dict.fromkeys` 去重）。
    # 画两个的话会生成两个同 key 的控件，Streamlit 抛
    # `StreamlitDuplicateElementKey` ——整页白屏。而它本该只是一句
    # "换一个轴"的提示，用户还来得及自己改回来。
    # ★ 列数因此是**算出来的**（1 或 2），不能写死 2：写死的话那个重复的
    # 情况下右边会空出一格，看着像"另一个轴的编辑器丢了"。
    raws: dict[str, Any] = {}
    order = list(dict.fromkeys((y_key, x_key)))
    for axis_key, column in zip(order, st.columns(len(order))):
        spec = by_key[axis_key]
        widget = keys.sweep_values_key(axis_key)

        with column:
            if spec.numeric:
                raws[axis_key] = st.text_input(
                    f"「{spec.label}」的取值（逗号分隔）", key=widget, persist_state="session",
                    **_initial(widget, _join_values(spec.default)),
                    help=spec.help or "用逗号分隔，会自动去重并升序排列。",
                )
            else:
                raws[axis_key] = st.multiselect(
                    f"「{spec.label}」的取值",
                    options=list(spec.choices),
                    format_func=spec.label_for,
                    key=widget, persist_state="session",
                    **_initial_default(widget, list(spec.default)),
                    help=spec.help,
                )

    axes: list[sweep.SweepAxis] = []
    for axis_key in (y_key, x_key):
        axis, error = sweep.axis_from_input(by_key[axis_key], raws[axis_key])
        if error is not None:
            errors.append(error)
        else:
            axes.append(axis)

    if errors:
        return None, metric, errors

    # 格数上限与"两个轴是同一维度"都走 `sweep.check_axes`——和 `expand`
    # 同一份判据。放在这里，用户改完取值就看见红字，而不是点了运行才炸。
    grid_error = sweep.check_axes(axes)
    if grid_error is not None:
        return None, metric, [grid_error]
    st.caption(f"共 {len(axes[0].values) * len(axes[1].values)} 组。扫描轴的取值将覆盖侧栏同名参数。")
    return tuple(axes), metric, []


def _join_values(values: Sequence[Any]) -> str:
    """数值轴的初值：`(5, 10, 20)` → `"5, 10, 20"`。"""
    return ", ".join(str(value) for value in values)
