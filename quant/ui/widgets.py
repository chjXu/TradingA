"""界面控件与配置面板。**这是全项目唯一 import streamlit 的地方之一。**

控件本身不含判断逻辑——每个控件生成**界面原始值**，翻译与校验都交给
`schema`。所以这个模块里没有一处 `if strategy == ...`：策略之间的差异
（`weights` 是 dict 还是 list、有没有 `cycle`）全部由 `PARAM_SPECS` 描述。

## 每个控件都必须有显式 `key`

不是风格问题。`streamlit.testing.v1.AppTest` 按下标取控件
（`at.number_input[3]`）会随渲染分支变化，加了 `key` 才能稳定地
`at.number_input(key=...)`。

## 权重控件的 key 必须含策略名

否则从 `buy_and_hold`（默认 1.0/只）切到 `diversification`（默认 1/N）时，
Streamlit 会复用 `session_state` 里那个 1.0——而 DIV 不归一化，
一渲染出来就是 `sum = N > 1`，用户还没动手就看见一片红。
"""

from __future__ import annotations

import datetime as _dt
from typing import TYPE_CHECKING, Any, Sequence

import streamlit as st

if TYPE_CHECKING:  # ★ 只给类型用：`from __future__ import annotations` 让注解不求值，
    from streamlit.delta_generator import DeltaGenerator  # 运行时不必 import 它

from . import keys, market, runner, sweep
from .presets import (
    ASSET_CATEGORIES,
    ASSET_DEFAULT_CODES,
    ASSET_DEFAULT_NAMES,
    COST_PRESETS,
    DEFAULT_BENCHMARK,
    DEFAULT_START,
    FILL_MODES,
    MARKET_PERIOD_DEFAULT,
    MARKET_PERIODS,
    MODE_BROWSE,
    MODE_SINGLE,
    MODE_SWEEP,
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
from ..data import names
from ..data.calendar import latest_closed_session
from ..data.instrument import AssetClass, Instrument
from ..data.sources.web_source import is_quote_code, search_instruments
from ..exceptions import QuantError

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


def _render_real_codes(errors: list[str]) -> list[str]:
    """按资产类别和名称选择标的；代码只作为回测内部值传递。"""
    type_column, refresh_column = st.columns(
        [1.6, 1], vertical_alignment="bottom",
    )
    with type_column:
        category = st.selectbox(
            "资产类别",
            options=list(ASSET_CATEGORIES),
            key=keys.ASSET_CATEGORY,
            **_initial_index(keys.ASSET_CATEGORY, ASSET_CATEGORIES.index("ETF")),
        )
    with refresh_column:
        if st.button("刷新名单", key=keys.ASSET_LIST_REFRESH,
                     help="从行情源更新本地下拉名单；不会显示证券代码。"):
            _refresh_names_table()

    table = names.default_table()
    options, labels = _asset_choices(category, table)
    selected_key = keys.asset_codes_key(category)
    defaults = [code for code in ASSET_DEFAULT_CODES[category] if code in options]
    codes = st.multiselect(
        "标的名称",
        options=options,
        format_func=lambda code: labels[code],
        key=selected_key,
        **_initial_default(selected_key, defaults),
        help="可多选；选中的资产类别会分别保留。下拉项只显示名称。",
    )
    if not codes:
        errors.append("至少要选择一个标的。")
    st.caption(
        f"{_names_line()} · {len(options)} 个{category}可选 · 已选 {len(codes)} 只"
    )
    return list(codes)


def _asset_choices(category: str, table: names.NameTable) -> tuple[list[str], dict[str, str]]:
    """从本地证券名称表构造个股/ETF池，并补齐离线默认项。"""
    expected = AssetClass.STOCK if category == "个股" else AssetClass.ETF
    rows = {
        row.code: row for row in table.symbols()
        if row.code.isdigit() and len(row.code) == 6
        and Instrument.from_code(row.code, name=row.name).asset_class is expected
    }
    for code in ASSET_DEFAULT_CODES[category]:
        rows.setdefault(code, names.NameRow(
            code, ASSET_DEFAULT_NAMES.get(code, code),
        ))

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
    return [row.code for row in ordered], labels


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
    return {
        code: f"{label}（{_venue_name(code)}）" if counts[label] > 1 else label
        for code, label in base.items()
    }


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


def _refresh_names_table() -> None:
    """拉全市场名单并进表。**失败只给一句话**——名称表是加速用的，
    它挂了不影响回测，用户要做的只是继续填代码。"""
    try:
        with st.spinner("正在拉全市场名单…"):
            frame = runner.real_cache().list_symbols()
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
    """缓存状态 + 一个清空按钮。

    ★ 把状态显示出来是有意的：这块是**真实行情与网络之间唯一的中间层**，
    用户得能看见"这次是读的缓存还是重新联网了"，否则一个陈旧的价格
    与一个刚取回来的价格在界面上长得一模一样。
    """
    cache = runner.real_cache()
    st.caption(f"行情缓存 · {cache.describe()}")
    if st.button("清空行情缓存", key=keys.CACHE_CLEAR,
                 help="下次取数会重新联网。前复权价在除权时会追溯改写，"
                      "所以跨天时缓存本来就会自动失效。"):
        cache.clear()
        st.cache_data.clear()
        st.caption("已清空。")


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
    "行情": (":material/candlestick_chart:", "看行情本身：K 线、缺口、涨跌停一字板、零成交。"),
    "交易": (":material/swap_horiz:", "模拟账户、订单、持仓与成交记录。"),
    "工具": (":material/build:", "本地行情缓存与标的名称表维护。"),
    "量化": (":material/functions:", "策略回测与参数扫描。"),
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
    """Render the masthead for the single quantitative research workspace."""
    st.markdown(
        """<div class="q-terminal-bar">
          <div class="q-brand-lockup">
            <span class="q-brand-mark">Q</span>
            <div>
              <div class="q-brand-name">QSTOCK</div>
              <div class="q-brand-subtitle">QUANT RESEARCH TERMINAL</div>
            </div>
          </div>
          <div class="q-terminal-meta">
            <span class="q-live-dot"></span><span>本地研究</span>
            <span class="q-meta-divider"></span>
            <span class="q-meta-secondary">回测 · 参数稳健性</span>
          </div>
        </div>""",
        unsafe_allow_html=True,
    )


def _render_nav() -> str:
    """保留旧导航调用兼容；应用入口只使用量化工作台页眉。"""
    render_workspace_header()
    st.session_state.setdefault(keys.NAV, NAV_DEFAULT)
    return st.segmented_control(
        "研究工作区",
        options=list(NAV_SECTIONS),
        format_func=lambda section: f"{_NAV_STYLE[section][0]} {section}",
        key=keys.NAV,
        required=True,
        width="stretch",
        help=" · ".join(f"{section}：{_NAV_STYLE[section][1]}" for section in NAV_SECTIONS),
    )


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
    """绘制主区导航；侧栏不再占用页面空间。"""
    return _render_nav()


#: 每个模式一句话，给模式选择器下面的 `st.caption` 用。
#:
#: ★ 和选择器的 `help` 分开：`help` 说的是"这几个模式分别是什么"，
#: 而 caption 说的是"你**现在**选的这个在干什么"。合成一句话的话，
#: 用户选完还得自己去里面找哪半句说的是他选的那个。
_MODE_BLURBS: dict[str, str] = {
    MODE_SINGLE: "固定策略参数，查看区间表现、风险与成交。",
    MODE_SWEEP: "观察结论对参数变化是否敏感。",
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
    """主区顶上那排模式标签（「单次回测 / 参数扫描」），返回选中的那个。

    用原生 `segmented_control` 显示模式，避免整行 radio 按钮把内容区切成大块。
    """
    if len(modes) == 1:
        mode = modes[0]
        st.caption(_MODE_BLURBS[mode])
        return mode
    with st.container(key=keys.MODE_BAR):
        mode = st.segmented_control(
            "模式",
            options=list(modes),
            key=keys.MODE,
            **({"default": modes[0]} if keys.MODE not in st.session_state else {}),
            required=True,
            width="content",
            help="；".join(_MODE_BLURBS[m] for m in modes) + "。",
        )
    st.caption(_MODE_BLURBS[mode])
    return mode


def render_config_panel(
    modes: Sequence[str],
) -> tuple[dict[str, Any], list[str]]:
    """Render the main research configuration and return raw values with validation errors."""
    from ..strategy.registry import available

    strategies = available()
    errors: list[str] = []

    mode = _render_mode_bar(modes)
    if mode == MODE_BROWSE:
        return _render_browse_config_panel(strategies, errors)

    # -------------------------------------------------- 回测与扫描
    #
    # ★ 参数控件在**每一种模式下都渲染**（下面的 `_render_params` 是
    # 无条件调用的）。两个理由：一是它们同时就是扫描的**基准配置**
    # （扫描是在这份配置上逐维改值），二是「载入」要把某一格的参数写回
    # 这些控件的 key——控件不渲染，key 就不存在，载入会静默失效。
    #
    # ★ 两张卡的**先后是依赖，不是排版**：「策略与参数」里 `_render_params`
    # 要拿「标的」那份 `codes`（权重类参数按代码展开），所以左边那张必须先
    # 算完。列是容器，语句按源码顺序执行。
    with _backtest_container(mode):
        real_target = latest_closed_session()

        card_codes, card_strategy = _cards_row(("标的范围", "策略与参数"))
        with card_codes:
            codes = _render_real_codes(errors)
            with st.expander("行情缓存", expanded=False):
                _render_real_cache()

        with card_strategy:
            strategy = st.selectbox(
                "策略", options=list(strategies),
                format_func=lambda name: strategies[name] or name,
                key=keys.STRATEGY,
            )

            raw_params = _render_params(strategy, codes)

        card_range, card_bench = _cards_row(("回测区间", "评估口径"))
        with card_range:
            col_a, col_b = st.columns(2)
            with col_a:
                start = st.date_input(
                    "起始", key=keys.START,
                    **_initial(keys.START, _parse_date(DEFAULT_START)))
            with col_b:
                # 结束日初值 = 最近一个**已收盘**交易日（当天盘中那根没走完的
                # K 线不算）。★ 只当**初值**用：用户手动改过之后 `_initial`
                # 看到 session_state 里已有值就不传初值了，不会天天覆盖他填的。
                end = st.date_input(
                    "结束", key=keys.END,
                    **_initial(keys.END, real_target.date()))
            cash_col, warm_col = st.columns(2)
            with cash_col:
                initial_cash = st.number_input(
                    "初始资金（元）", min_value=10_000.0, max_value=1e9,
                    step=100_000.0, format="%.0f",
                    key=keys.CASH, **_initial(keys.CASH, 1_000_000.0))
            with warm_col:
                warmup = st.number_input(
                    "预热交易日", min_value=0, max_value=250, step=5,
                    key=keys.WARMUP, **_initial(keys.WARMUP, 0),
                    help="设成 0 时，动量策略在前 N 个交易日空仓（净值平坦）"
                         "——这是「不回补历史」的诚实结果。")
            # 上限由**数据源**决定，不由用户决定：行情最远只有到最近已收盘
            # 交易日。这里只**报错**、不偷偷把它改小——悄悄改掉用户填的日期，
            # 他会以为自己回测到了 2026 年。
            st.caption(f"行情数据截至 {real_target:%Y-%m-%d}")
            if end > real_target.date():
                errors.append(
                    f"行情最远只能到 {real_target:%Y-%m-%d}"
                    f"（最近已收盘交易日），当前结束日 {end} 超出了。"
                )

        with card_bench:
            # ★ 基准也必须是代码：中文简称在行情通道里取不到。
            bench_text = st.text_input(
                "比较基准（6 位代码；留空则不对比）",
                key=keys.REAL_BENCHMARK,
                **_initial(keys.REAL_BENCHMARK, DEFAULT_BENCHMARK),
                help=f"例如中证500ETF 是 {DEFAULT_BENCHMARK}。",
            )
            benchmark = bench_text.strip() or None
            if benchmark is not None and not is_quote_code(benchmark):
                errors.append(
                    f"基准 {benchmark!r} 不是可取的 6 位代码。"
                    f"中证500ETF 请填 {DEFAULT_BENCHMARK}。"
                )
            elif benchmark and benchmark in names.default_table():
                # 基准**不接受名字**（它只有一格，还要参与报表里的相对指标
                # 计算，换名字＝换一整列数），所以这里只把代码翻成名字给人看
                # ——免得用户盯着 `510500` 反复确认是不是他要的那只。
                st.caption(f"基准是 {names.default_table().label(benchmark)}")

            # 成本与成交是这次回测的统一评估口径。下拉显示短标签，完整定义
            # 保留在 help 中，避免长描述挤占配置面板。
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
            if fill != "next_open":
                st.warning(
                    "当前不是默认的 `next_open`。`legacy` 复刻的是旧代码的"
                    "**前视偏差**（用决策时刻还不存在的价格成交），"
                    "只用来看「修好了多少」，不要用它评估策略。"
                )

    # ------------------------------------------------------------ 浏览
    #
    # ★ 在 `_backtest_container` **外面**：浏览模式下那个容器是折叠的
    #   expander，而这张卡正是浏览**唯一**要看的东西，折进去就成了"要用
    #   的东西收在'数据浏览用不到'里"。
    #
    # ★ 排在「基准」那张卡**之后**：候选里要含基准（基准那份行情也值得
    # 看一眼），而基准的控件在上面。
    browse_code: str | None = None

    # ------------------------------------------------------------ 扫描
    sweep_axes: tuple[sweep.SweepAxis, ...] | None = None
    sweep_metric = sweep.HEAT_METRICS[0].key
    if mode == MODE_SWEEP:
        (card,) = _cards_row(("扫描维度",))
        with card:
            sweep_axes, sweep_metric, sweep_errors = _render_sweep(strategy)
        errors.extend(sweep_errors)

    # ------------------------------------------------------------ 校验
    #
    # ★ 数据浏览**跳过参数校验**：这一页不跑策略，权重和为 1.5 与它毫无
    # 关系。挡住它只会让用户在一个与当前页面无关的地方看到红字。
    # 剩下的那条（至少选一个标的）对两个模式都成立，所以照样拦。
    all_errors = list(errors)
    all_errors += validate_params(strategy, raw_params, codes)
    _render_errors(all_errors)

    # 按钮**右对齐**：它作用在整组配置上，而不是某一张卡。
    _, right = st.columns((3, 1))
    with right:
        submitted = st.button(
            "▶ 开始扫描" if mode == MODE_SWEEP else "▶ 运行回测",
            type="primary", key=keys.RUN,
            disabled=bool(all_errors), width="stretch",
        )
    if all_errors:
        st.caption("配置有误，运行按钮已禁用。")

    values: dict[str, Any] = {
        "mode": mode,
        "sweep_axes": sweep_axes,
        "sweep_metric": sweep_metric,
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
        "submitted": submitted,
    }
    return values, all_errors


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
            columns = st.columns(min(len(codes), 3))
            per_code = defaults.get(spec.key, {})
            labels = _asset_labels(codes)
            ui[spec.key] = {
                code: columns[i % len(columns)].number_input(
                    labels[code], min_value=0.0, step=0.01, format="%.4f",
                    key=wkey, **_initial(wkey, float(per_code.get(code, 0.0))),
                    help=spec.help,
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
                step=int(spec.step or 1), key=key,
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
                key=key, **_initial_index(key, index), help=spec.help)

        elif spec.kind is Kind.BOOL:
            ui[spec.key] = st.checkbox(
                spec.label, key=key, **_initial(key, bool(spec.default)),
                help=spec.help)

    return ui


def _render_errors(errors: Sequence[str]) -> None:
    for message in errors:
        st.warning(message)


def _render_sweep(
    strategy: str,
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
    by_key = {spec.key: spec for spec in specs}
    options = list(by_key)
    errors: list[str] = []

    st.caption(
        "每个格子跑一次完整回测。**纵轴是行、横轴是列**"
        "（第 0 轴变化最慢）——热力图的行列与下面明细表的行按同一个规则排，"
        "所以两边不会错位。"
    )

    def _label(axis_key: str) -> str:
        spec = by_key[axis_key]
        return f"{spec.label}（{'策略参数' if spec.target == 'param' else '全局开关'}）"

    # 一行三个：两个轴 + 看哪个指标。指标排在**同一行**是有意的——它和两个
    # 轴一样是"这一张网格怎么看"，不是下面那张明细表的属性。
    col_y, col_x, col_metric = st.columns(3)
    with col_y:
        y_key = st.selectbox(
            "纵轴（行）", options=options, format_func=_label,
            key=keys.SWEEP_AXIS_Y,
            # 第 0 个轴 = 该策略第一个可扫的策略参数；`buy_and_hold` 这类
            # 没有策略参数的会落到 `cost_preset`，一样能扫。
            **_initial_index(keys.SWEEP_AXIS_Y, 0),
        )
    with col_x:
        x_key = st.selectbox(
            "横轴（列）", options=options, format_func=_label,
            key=keys.SWEEP_AXIS_X,
            **_initial_index(keys.SWEEP_AXIS_X, 1 if len(options) > 1 else 0),
        )

    # 看哪个指标。**只影响怎么看，不影响配置**——所以它换一下不该让已经
    # 跑出来的结果作废，也因此它不在可扫的轴里。
    metric_labels = [column.label for column in sweep.HEAT_METRICS]
    with col_metric:
        metric_choice = st.selectbox(
            "热力图指标", options=metric_labels, key=keys.SWEEP_METRIC,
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
                    f"「{spec.label}」的取值（逗号分隔）", key=widget,
                    **_initial(widget, _join_values(spec.default)),
                    help=spec.help or "用逗号分隔，会自动去重并升序排列。",
                )
            else:
                raws[axis_key] = st.multiselect(
                    f"「{spec.label}」的取值",
                    options=list(spec.choices),
                    format_func=spec.label_for,
                    key=widget,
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
    return tuple(axes), metric, []


def _join_values(values: Sequence[Any]) -> str:
    """数值轴的初值：`(5, 10, 20)` → `"5, 10, 20"`。"""
    return ", ".join(str(value) for value in values)
