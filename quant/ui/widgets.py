"""左侧配置面板。**这是全项目唯一 import streamlit 的地方之一。**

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
    REAL_CODE_PRESETS,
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
from ..data.sources.web_source import is_quote_code, search_instruments
from ..exceptions import QuantError

__all__ = [
    "market_controls",
    "market_overlay",
    "market_period",
    "market_select",
    "nav_blurb",
    "render_config_panel",
    "render_sidebar",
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
    """真实模式的标的选择：一个文本框，**代码或名字都行**。

    ★ 名字不是"另一个框"，而是这同一个框里的一种写法。理由是用户手上那张
    纸上写的是「贵州茅台」，而不是"先去别处搜一下、再回来填代码"。翻译在
    这里当场完成，框里最后留下的**永远是代码**——取数只认代码，留下名字会
    让"框里写的"和"实际跑的"分家，而屏幕上两串字符看着都挺正常。

    ★ 翻译**先表后网**（`names.resolve`）：表是离线瞬时的；只有表里查不到、
      且用户敲的确实是名字时，才会走一次联网的 suggest。
    """
    text = st.text_input(
        "标的（代码或名字）",
        key=keys.REAL_CODES,
        **_initial(keys.REAL_CODES, ", ".join(REAL_CODE_PRESETS)),
        placeholder="贵州茅台, 000001, 510300",
        help="逗号或空格分隔，**代码或名字都行**：`贵州茅台`、`600519`、"
             "`沪深300ETF` 都可以。名字会当场换成代码——重名的"
             "（沪深300ETF 有 4 只）会让你挑一只；取数只认代码，"
             "所以框里最后留的是代码。",
    )

    tokens = _parse_codes(text)
    if not tokens:
        errors.append("至少要填一个标的。")
        return []

    table = names.default_table()
    results = _name_results(text, tokens, table)

    codes: list[str] = []
    candidates: list[tuple[str, tuple]] = []
    unknown: list[str] = []
    for token in tokens:
        found = results[token]
        if found.kind == "code" and found.code:
            codes.append(found.code)
        elif found.kind == "candidates":
            candidates.append((token, found.hits))
        else:
            unknown.append(f"{token}（{found.note}）" if found.note else token)

    if unknown:
        errors.append(
            f"这几项既不是代码、也没查到名字：{'、'.join(unknown)}。"
            "要 6 位数字（如 600519），指数请带 sh/sz 前缀（如 sh000300）。"
        )

    if candidates:
        token, hits = candidates[0]
        st.caption(f"「{token}」对应好几只，点一只换进上面的框：")
        for hit in hits:
            if st.button(hit.label, key=keys.name_hit_key(hit.code)):
                _replace_token(text, token, hit.code)

    # 全部翻译成功、且框里确实变了 → 把它改写成代码，然后重跑，
    # 让用户**看见**自己填的名字变成了什么。不写回去的话，框里留着名字，
    # 而跑的是代码——两边不一致，且没有任何地方显示这件事。
    if codes and not unknown and not candidates and codes != tokens:
        st.session_state[keys.PENDING_LOAD] = {keys.REAL_CODES: ", ".join(codes)}
        st.rerun()

    # 代码框旁边那行小字：**只查表、不联网**。表里没有就什么都不说——
    # 这里编不出名字（也不该编），而这里也不是搜名字的地方。
    known = [table.label(c) for c in codes if c in table]
    if known:
        st.caption("已识别：" + " · ".join(known))
    return codes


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

    ★ 挤成一行是有意的：这块是**维护动作**，不是每天要看的东西，可它每次
    渲染都占三行侧栏。按钮在右边、状态在左边，读起来是"这行是说表的"。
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
    "交易": (":material/swap_horiz:", "下单与成交。还没有实盘那套东西，这一格先空着。"),
    "工具": (":material/build:", "名称表、行情缓存这些杂项。还没搬进来。"),
    "量化": (":material/functions:", "策略回测与参数扫描。"),
}


def _render_nav() -> str:
    """侧栏顶部的**一级导航**：四个带图标的按钮，选中的那个是蓝底。

    ★ 这一层**目前只是壳**：点它只换高亮，下面的内容不动。所以选中的那一格会
    把自己的说明写一行小字出来（`_NAV_STYLE` 的第二项）——"点了一下什么都没
    发生"必须看得出来是还没接上，而不是坏了。

    ★ 选中态存在 `session_state[keys.NAV]`，不靠按钮的返回值：`st.button` 只在
    **被按下的那一轮**返回真，下一轮就变回 False——光靠它记不住"现在在哪一格"，
    页面上会变成"刚点亮的那个又灭了"。写 `NAV` 是安全的：它是我们自己拥有的
    状态键，不是控件键，不受"渲染后不能赋值"那条限制（见 `keys.PENDING_LOAD`）。

    ★ 但**光写状态还不够，必须 `st.rerun()`**。`type=` 是**画的参数**：它在这一轮
    渲染这个按钮的时候就已经定了，而"被按下"是渲染**之后**才知道的——于是
    不 rerun 的话，点完的那一轮高亮还留在**旧**格子上，要等下一次交互才跟上
    （实测：`.click().run()` 之后断言 `proto.type == "primary"` 拿到 `secondary`）。
    这和「载入某一格」需要 `st.rerun()` 是同一个坑，同一套解法。

    ★ 说明那行小字**不在这里画**：主区（`views.render_section_placeholder`）已经
    写了同一句话，侧栏再写一遍就是同一屏上两遍。
    """
    current = st.session_state.setdefault(keys.NAV, NAV_DEFAULT)
    for section in NAV_SECTIONS:
        icon, blurb = _NAV_STYLE[section]
        if st.button(
            section, key=keys.nav_key(section), icon=icon, help=blurb,
            type="primary" if section == current else "secondary",
            width="stretch",
        ):
            st.session_state[keys.NAV] = section
            st.rerun()
    return current


def nav_blurb(section: str) -> str:
    """某一格的一句话说明。主区的占位要用它——**别在 `views` 里再抄一份**。"""
    return _NAV_STYLE[section][1]


def market_select(panel: MarketPanel) -> str:
    """行情页一个区域的选标的下拉。返回**选中的代码**。

    ★ 选项标签是 `代码 · 中文名`：只给代码没人认得出（`sh513880` 是什么？），
      只给名字又取不了数（真实通道只认代码）。两个都给，用户才知道自己在选
      什么，也才看得出**选中的是哪一只**。

    ★ `key` 含**区域名**（`keys.market_key`）：四个下拉是同一轮渲染里的四个
      控件，共用 key 会抛 `StreamlitDuplicateElementKey` 整页白屏。不用下标
      是因为区域可增删，下标一挪位，存着的选择会**静默跑到别的那一格头上**。

    ★ `format_func` 而不是把标签拼进选项值：`session_state` 里存的必须是
      **代码**（`views` 要拿它去取数），存的要是 `"sh513880 · 日经225ETF华安"`
      那种字符串，取数时还得再切一刀——而那一刀切错了没人会发现。

    ★ **标签不显示**（`label_visibility="collapsed"`），但不是删掉：下拉里
      每一行已经写着「代码 · 中文名」，上面再印一句「看哪只」是重复；而这一格
      的边界由外面那个带边框的列画（`app._market_page` 的 `st.columns(border=True)`），
      四个下拉各自已经在自己的框里，不需要再靠一行字去认。
      留着 label 本身是因为它还在 DOM 里（无障碍读屏要念它），只是肉眼看不见。
    """
    options = [code for code, _ in panel.choices]
    labels = dict(panel.choices)
    return st.selectbox(
        "看哪只", options,
        key=keys.market_key(panel.title),
        format_func=lambda code: f"{code} · {labels[code]}",
        label_visibility="collapsed",
        width="stretch",
    )


def market_period(panel: MarketPanel) -> MarketPeriod:
    """某个行情区域框里的「周期」：**整格宽的一排标签栏**（日K / 周K / 月K / 年K）。

    ★ **每格一个，就在那个框里面、在最上面**——用户明确要的位置（"放在每个
      子框当中"）：周期是"这张图"的属性，摆在页头会让人以为它只作用于某一张图。

    ★ **2026-09-18 重新布局成东财那一排**：整格宽、四格等分、选中的那个**蓝字
      + 蓝下划线**（东财的 `分时 五日 日K 周K 月K 更多▾` 就是这一排，用户点名
      "跟东财一样"）。★ 它原来和别人挤在同一行的 2/7 里，四个选项**当场折成
      两行**（实测：`日线 周线` / `月线 年线`）——所以那次改的不是好看，是它
      本来就摆不下。

    ★ 控件本身还是 `st.radio(horizontal=True)`——"标签栏"那个样子是
      `app._CSS` 里几条 `stRadioOption` 规则画出来的（选中态在 DOM 上就是
      `data-selected="true"`，圆点是个空 `div`，两条都按实测的 DOM 写）。
      ★ **别为了这个换控件**：`radio` 是 `session_state` + `AppTest` 都认的那一个，
      换成自己拼的 HTML 按钮就等于把"选中了哪个"从 streamlit 手里拿走。

    ★ 标签**收起来**（`collapsed`）：这一排自己在最上面一格，但它上下都是控件，
      再摊开一行「周期」只是多占一行。删掉 label 也不行——那样读屏软件念不出
      来这个控件是干什么的。

    ★ `session_state` 里存的是**标签**（"周K"），和 `MODES` / `NAV_SECTIONS`
      同一条规矩——所以返回给调用方的是**周期对象**，翻译只在这一处做：
      `market` 拿到的是能直接用的东西（`window` / `resample` / `view_window`
      都要它），不必各自再解析一遍中文。

    ★ key 含**区域名**（`keys.period_key`），和下面那个标的下拉同一条规矩：四个是
      同轮渲染的四个控件，共用一个 key 会白屏；而含名字不含下标，是因为区域
      可增删，下标一挪位选择会静默跑到别的那一格头上。
    """
    labels = [period.label for period in MARKET_PERIODS]
    choice = st.radio(
        "周期", labels,
        index=labels.index(MARKET_PERIOD_DEFAULT),
        key=keys.period_key(panel.title),
        horizontal=True,
        label_visibility="collapsed",
    )
    return market.period_of(choice)


def market_overlay(panel: MarketPanel) -> str:
    """某个行情区域框里的「均线 / 布林线」——K 线那一格叠哪一套。返回**中文标签**。

    ★ **二选一**（`OVERLAYS` 只有两项），不是一个复选框：布林线三条轨加上五条
      均线一起画就是十一条线挤在一格里。这是用户 2026-09-18 点名要的形状，
      照东财 K 线页那个「均线 ▾」下拉。

    ★ **它是下拉，不是 `market_period` 那种横排 radio**（用户 2026-09-18 第二次
      点名）：东财那一格本来就是「均线 ▾」一个按钮，点开再选——**照它的样子**。
      和上面那排「日K 周K 月K 年K」形状不同是**故意的**，别"统一"成一种：
      周期四个选项要一眼看全（券商 app 那排 K 线按钮），叠线两个选项、选完
      只需要看见**选中的那一个**。

    ★ 标签**收起来**（`collapsed`）：它右边紧挨着一行读数，摊开标签就是多占一行。
      收起来只是**不显示**，label 不能删——删了读屏软件念不出这个控件是干什么的
      （同 `market_period`）。

    ★ `session_state` 里存的就是**界面上那个中文标签**（"均线" / "布林线"）。

    ★ key 含**区域名**（`keys.overlay_key`）：四格是同轮渲染的四个控件，
      共用一个 key 直接白屏。

    ★ 它的位置**在这一格控件的第三行、那行读数左边**（`market_overlay_row`）：
      东财那一页也是「均线 ▾」打头、后面跟着每条线的数值，而且这么排之后
      "换了叠线"和"读数跟着换"这两件事**贴在一起**——它们是同一次选择的两面
      （图和读数必须看同一个 `view.overlay`，见 `views.render_market_readout`）。
    """
    return st.selectbox(
        "叠线", list(OVERLAYS),
        index=list(OVERLAYS).index(OVERLAY_DEFAULT),
        key=keys.overlay_key(panel.title),
        label_visibility="collapsed",
        # ★ **死像素宽**（2026-09-18 起）：这个控件**不跟着窗口变**。
        #   ★ 别想着写 `width="content"` 让它贴着字——本机这版 streamlit 的
        #   `selectbox` **不收** `content`（只有 `stretch` 或一个整数像素），
        #   传了当场 `StreamlitInvalidWidthError`，四格全白。
        #   ★ 也别改回 `"stretch"` + 靠外面那格的**比例**去卡：比例是按窗口算的，
        #   窗口一窄就截断，而**截断不报错**（详见 `_OVERLAY_SELECT_WIDTH`）。
        width=_OVERLAY_SELECT_WIDTH,
    )


#: 「均线 ▾」那个下拉的**死像素宽**（`market_overlay` 的 `width=`），
#: 也是 `market_overlay_row` 左边那格的宽（那一格由 `app._CSS` 钉住）。
#:
#: ★ **2026-09-18 从"比例"改成"死像素"**。原来这一行是 `st.columns((1, 3))`：
#:   左边那格有多少像素**跟着浏览器窗口走**，于是窗口一窄就截断，而**截断
#:   不报错**（也不保证有省略号）。实测（playwright，视口宽 2560→800 各量一次，
#:   控件内文需要的宽度是 **44px**）：
#:
#:       视口   下拉宽   内文宽
#:       1280    85px     51px   ← 刚好放下
#:       1100    62px     28px   ← 截断成「布…」
#:        900    37px     16px   ← 只剩省略号
#:
#:   ★ 那次改动的经过，别重犯：用户说"均线框太大了" → 从 `1:3` 收到 `1:5`
#:   → 用户回"框里的字都显示不全了"。**当时只在 1680px 下量过**，那一档确实
#:   放得下。教训是**比例不能按"大窗口下刚好放得下"来定**——它总会在某个窗口
#:   宽度上截断，而那种失败在页面上只表现为"字少了一截"。
#: ★ 这个数怎么来的：**14px 下三个汉字 42px**，控件另有 **34px** 固定开销
#:   （内边距 + 箭头），所以 76px 是下限；取 **96px** 留余量（四个框对齐、
#:   主题字号将来变大一点也不至于当场截断）。★ **别往小改**：压到 76 以下
#:   就是上面那张表里的"截断"那一行。
#: ★ 右边那格（读数 `.q-lines`）**跟着窗口伸缩**，窄了只是按 `flex-wrap`
#:   多折一行——那是这一页本来就认下来的行为，不是坏了。所以这个数是
#:   **左边**的约束定的，和右边无关。
#:
#: ★ **这个数有两处，两边必须一致**（2026-09-18 定下来，实测见下）：
#:   ①控件自己的 `width=`（这里，Python 端）——它保证**内容不截断**；
#:   ②左格那条 CSS（`app._CSS` 里 `st-key-q_market_overlay_row_` 那条，
#:     浏览器端）——它保证**格子也不留空档、也不被挤到溢出**。
#:   只做 ①：窗口一宽，格子按比例能到两三百像素，比控件宽得多——下拉和读数
#:   之间空一大截；只做 ②：CSS 哪天没命中（类名变了之类）就退回比例截断
#:   那条老路，而**截断不报错**。所以两处都写，且写同一个数。
#:   ★ 实测（playwright，改完之后量**真页面**，视口宽 2560→800 八档）：那一行
#:   四格都在，左格恒 **96px**、下拉恒 **96px**、内容区 **62px**（装得下
#:   「布林线」那 42px），全程不截断、不溢出。★ 那八档里**每一档**都是 96——
#:   这正是"死像素"和比例的区别。
_OVERLAY_SELECT_WIDTH = 96


def market_controls(panel: MarketPanel) -> tuple[str, MarketPeriod]:
    """一个区域框里**最上面那两行**：先整行的一排周期标签，再整行的选标的下拉。

    ★ 2026-09-18 重新布局成东财那样（用户点名"跟东财一样，将日周月年K线重新
      布局"），**从"三个控件挤一行"改成两行各占整格**：

          日K   周K   月K   年K          ← 整行标签栏（`market_period`）
          [sh000001 · 上证指数      ▾]   ← 整行（`market_select`）

      ★ 原来那版是 `st.columns((3, 2, 2))` 里塞三个控件，周期只有 2/7 宽，四个
      标签**当场折成两行**（实测 `日线 周线` / `月线 年线`）——所以那次不是
      "换个好看的排法"，是它本来就摆不下。整行之后四格等分，谁都不折。

    ★ 代价认下来了：一格**多出一行**（两行控件变三行，第三行见
      `market_overlay_row`）。这正是以前三个挤一行要省的东西——现在用东财的
      排法换掉了，别拿"高度"当理由改回去。

    ★ 三件事仍然是三处独立的摆位，各自还是独立函数（`market_select` /
      `market_period` / `market_overlay`）。它们的 `key` 都含区域名
      （`keys.market_key` / `keys.period_key` / `keys.overlay_key`），
      分成几行都不改变这一点。

    ★ 返回 `(代码, 周期对象)`——叠线不在里面：它和那行读数是**同一行**
      （`market_overlay_row`），而读数要拿到 `PanelView` 才画得出来，
      那个值要在 `market.build` **之后**才有。
    """
    period = market_period(panel)
    code = market_select(panel)
    return code, period


def market_overlay_row(panel: MarketPanel) -> tuple[str, DeltaGenerator]:
    """框里**第三行**：左边「均线 ▾」，右边是那行读数要写进去的**槽位**。

    ★ 返回那个空列（`DeltaGenerator`）而不是自己画读数，是因为读数的内容是
      `views.render_market_readout(view)`，而 `view` 只有在 `market.build`
      之后才存在——那时这一行早就摆好了。`app._market_page` 于是：

          overlay, slot = widgets.market_overlay_row(panel)
          view = market.build(..., overlay=overlay)
          with slot:
              views.render_market_readout(view)

      ★ **槽位是能后填的**：streamlit 的列是"位置"不是"时间"，`with slot:`
      写在后面，元素照样落进那一列的格子里，不会跑到页面底下。
      ★ 别改成"先 build 再摆控件"：`market.build` 的 `overlay`
      参数正是这个下拉的值，而控件必须排在取数**之前**（"控件先于取数"这条
      在周期那边已经写死过一次，见 `app._market_page` 的 ★）。

    ★ **外面那层带 key 的容器只是为了给 CSS 一个钩子**（2026-09-18 加的，
      `keys.overlay_row_key`）：左格要钉在 `_OVERLAY_SELECT_WIDTH` 上，而
      `st.columns` 的 `spec` **只收比例**——`[96, "stretch"]` 那种写法当场抛
      `StreamlitInvalidParameterTypeError: Invalid 'spec' type… Provided type:
      list`（"96 像素 + 剩下都给它"这件事它做不到），比例则会在窄窗口下把
      「布林线」截成「布…」。所以：**比例只管兜底，像素由 CSS 钉**。
      ★ 于是框里第三行的元素树**多了一层**：`Block`（这个容器）里面才是
      那一行 `st.columns` 的两格——`tests/test_ui_app.py::
      test_the_controls_are_stacked_in_the_eastmoney_order` 按这个结构读，
      改这里要一起改（它那一条钉的就是"谁在哪一行"）。
    """
    with st.container(key=keys.overlay_row_key(panel.title)):
        # ★ 比例只是**兜底**（CSS 没命中时的退路）：左格真正的宽由 `app._CSS`
        #   钉死在 `_OVERLAY_SELECT_WIDTH`。右格 `stretch`——窗口宽窄只改变
        #   读数那行的宽度，窄了它按 `flex-wrap` 多折一行。
        left, right = st.columns(_OVERLAY_ROW_WIDTHS)
        with left:
            overlay = market_overlay(panel)
    return overlay, right


#: 「叠线 + 读数」那一行左右两格的**比例**。
#:
#: ★ 它现在只是**兜底**：左格真实的宽是 `_OVERLAY_SELECT_WIDTH` 那个死像素
#:   （`app._CSS` 里 `flex: 0 0 96px` 钉的）。留着它是因为"CSS 没命中"这种事
#:   不会报错——那时退回这里，页面还是四级比例的旧样子（不至于乱）。
#: ★ `(1, 3)` 是用户 2026-09-18 那一轮**回退**回来的值：`1:5` 在 1440px 下
#:   只有 67px，把「布林线」截成了「布…」。**别再往小调**，理由见
#:   `_OVERLAY_SELECT_WIDTH`（比例定不了这件事，定不了就是截断）。
_OVERLAY_ROW_WIDTHS = (1, 3)


def render_sidebar() -> str:
    """画出左侧面板，返回**一级导航选中的那一格**。

    ★ 这里**只画导航和标题**。配置面板是 `app._quant_page` 在选中「量化」
    之后自己调的（`render_config_panel`）——挂在 `main()` 里而不是这里，
    是因为"哪一格需要面板"是分区的判断，不是侧栏的判断。

    ★ 因此**切到别的分区时面板不渲染**，而 Streamlit 会把没渲染的控件键
    从 `session_state` 里清掉：切走再切回来，量化格的面板回到默认值。
    结果与配置指纹留在 `session_state`，所以那时会看见「配置改过了」那条
    警示——不是静默的错误，但也别把它当成 bug 去"修"（要治得上非控件键
    持久化，见 `keys.PENDING_LOAD` 那套）。
    """
    with st.sidebar:
        st.title("量化回测")
        return _render_nav()


#: 每个模式一句话，给模式 radio 下面的 `st.caption` 用。
#:
#: ★ 和 radio 的 `help` 分开：`help` 说的是"这几个模式分别是什么"，
#: 而 caption 说的是"你**现在**选的这个在干什么"。合成一句话的话，
#: 用户选完还得自己去里面找哪半句说的是他选的那个。
_MODE_BLURBS: dict[str, str] = {
    MODE_SINGLE: "单次回测：配置 → 运行 → 看结果",
    MODE_SWEEP: "参数扫描：每个格子跑一次完整回测",
    MODE_BROWSE: "数据浏览：不跑策略，只看这份行情长什么样",
}


def _cards_row(labels: Sequence[str]) -> list[DeltaGenerator]:
    """铺一排白卡，返回**卡本身**（调用方 `with` 进去画内容）。

    照 `app._market_page` 的「两行同宽」铺法：上一行不带边框、只放
    `#### 标题`，下一行 `border=True` 放内容。两行列数相同，标题才落在
    自己那张卡的正上方。★ 和行情页那段不共用一个函数：那里是"四个区域 ×
    每格三行控件"的一个循环，形状不同，硬合并会把两边都拧成一团。

    ★ 标题**必须在框外**（和 `views.render_market_title` 同一条）：框就是
    那个带边框的列，包含它的一切——标题放进框里，"标题在框上方"这件事就没了。
    """
    for label, column in zip(labels, st.columns(len(labels))):
        with column:
            st.markdown(f"#### {label}")
    return st.columns(len(labels), border=True)


def _render_mode_bar(modes: Sequence[str]) -> str:
    """主区顶上那排模式标签（「单次回测 / 参数扫描」），返回选中的那个。

    ★ 外面那层 `st.container(key=keys.MODE_BAR)` **不是包着好看**：主区里
      所有 radio 共用行情页那排周期标签的样式（整格等分、圆点藏掉、蓝色
      下划线），两条标签摊满一行就是两个半屏宽的大块。容器上的 key 会变成
      `st-key-q_mode_bar` 这个类名，`app._CSS` 用它把这一排单独收窄。
      去掉容器 = 那条规则**静默失效**（页面看着只是"两个大块又回来了"），
      `tests/test_ui_app.py` 有一条把这两段字符串钉在一起。

    ★ 标签**不显示**（`label_visibility="collapsed"`），但不是删掉：删了读屏
      软件念不出这一排是干什么用的（和 `market_period` 同一条）。这一排本来
      就是"选一个模式"，模式名就是它自己的标签。
    """
    with st.container(key=keys.MODE_BAR):
        mode = st.radio(
            "模式", options=list(modes),
            horizontal=True, key=keys.MODE,
            **_initial_index(keys.MODE, 0),
            label_visibility="collapsed",
            help="；".join(_MODE_BLURBS[m] for m in modes) + "。",
        )
    st.caption(_MODE_BLURBS[mode])
    return mode


def render_config_panel(
    modes: Sequence[str],
) -> tuple[dict[str, Any], list[str]]:
    """画出量化格的配置区，返回 `(界面原始值, 错误列表)`。

    这个函数**只负责画和收值**，不做校验以外的任何判断——校验本身也调用
    `schema.validate_params`，规则只有一份。

    ★ 版面：**主区，不是侧栏**。顶上一条模式标签栏，下面四张白卡
      （标的 / 策略与参数 / 区间·资金 / 基准），运行按钮右对齐在最后。
      卡是"标题在框外、框里有边框"，和行情页同一个铺法（`_cards_row`）。
      侧栏现在只有一级导航那四个按钮——主区一行摆得下四组控件，改参数不必
      在一条窄栏里上下找，而"我在哪一格"那件事归侧栏。

    ★ `modes` 是**这一格给出来的模式**（`presets.MODES` / `BACKTEST_MODES`）。
    不写死成三个的理由：一级导航把"模式"这件事提到了分区那一层——「量化」
    只负责回测那两条路，「数据浏览」归「行情」。参数化而不是复制一份面板，
    是因为这两格要的是**同一份**控件与同一套校验。

    ★ 于是 `if mode == MODE_BROWSE` 那几处（「浏览哪一只」那张卡、
    `_backtest_container` 的折叠、跳过参数校验、藏运行按钮）在
    `BACKTEST_MODES` 下**够不着**——那是**故意的**，别删：它们是「行情」
    接手 `app._browse_page` 时要用的同一段代码，那时把 `MODE_BROWSE` 传
    进来就活过来了。

    ★ 「标的」那张卡里还有三行（`_render_names_table` / `_render_real_search` /
    `_render_real_cache`）按分工归「工具」那一格，**暂时留在这里**：代码框的
    名字→代码翻译要靠本地名称表，把「刷新名称表」摘走，那条路就退化成每次
    查网。工具那一格建起来时，这三行是连续的一段，整体搬过去。
    """
    from ..strategy.registry import available

    strategies = available()
    errors: list[str] = []

    mode = _render_mode_bar(modes)

    # ------------------------------------------------- 回测才用得到的那几组
    #
    # ★ 数据浏览下这一段折进一个**折叠的 expander**，而不是
    # `if mode != MODE_BROWSE` 干脆不渲染。理由见 `_backtest_container`：
    # 不渲染的控件，它的 key 会被 Streamlit 清理，切回单次回测时策略与
    # 参数**静默重置**——用户看见的是"我刚才调的那组参数没了"。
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

        card_codes, card_strategy = _cards_row(("标的", "策略与参数"))
        with card_codes:
            codes = _render_real_codes(errors)
            _render_names_table()
            _render_real_search(codes)
            _render_real_cache()

        with card_strategy:
            strategy = st.selectbox(
                "策略", options=list(strategies),
                format_func=lambda name: f"{name} — {strategies[name]}",
                key=keys.STRATEGY,
            )

            raw_params = _render_params(strategy, codes)

        card_range, card_bench = _cards_row(("区间 · 资金", "基准 · 成本 · 成交"))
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
            st.caption(f"行情的终点上限：**{real_target:%Y-%m-%d}**"
                       "（最近一个已收盘的交易日）。")
            if end > real_target.date():
                errors.append(
                    f"行情最远只能到 {real_target:%Y-%m-%d}"
                    f"（最近已收盘交易日），当前结束日 {end} 超出了。"
                )

        with card_bench:
            # ★ 基准也必须是代码：中文简称在行情通道里取不到。
            bench_text = st.text_input(
                "基准（6 位代码，留空＝不设）",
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

            # 成本与成交模式放在这张卡里：它们和基准一样，都是**不随策略变**
            # 的全局口径（"这份结果是怎么算出来的"），而左边那张卡装的是
            # 这只标的、这套策略的**参数**。两张卡的分工就是"参数 / 口径"。
            #
            # ★ 这两项是**下拉，不是 radio**（2026-09-19 从 radio 改过来）。
            #   主区里所有 radio 共用行情页那排周期标签的样式（整格等分、
            #   圆点藏掉、蓝色下划线），这两项做成 radio 就是两条整宽的大
            #   标签。下拉也顺手省掉了原来那个「高级」折叠——两项各占一行，
            #   不必再点一次。换控件类型不影响 `keys.COST` / `keys.FILL`
            #   这个身份，所以「载入某一格」那套照旧。
            #
            # ★ 两个下拉都带 `help=`，而 `help` 要的是**当前那一项的全文**：
            #   卡片只有半屏宽，`realistic` 那条说明六十来个字放不下——实测
            #   1440 与 1680 下都截到「过户费 0.1bp」为止，而**展开的候选列表
            #   和控件同宽，也一样截**，所以全文在页面上根本没有别处可看。
            #   `presets.COST_PRESETS` 的文案**不许为了排版缩短**：那是界面上
            #   唯一讲清"真实成本"扣了哪几项的地方，缩短等于把口径说明删掉。
            cost_preset = st.selectbox(
                "成本模型", options=list(COST_PRESETS),
                format_func=lambda key: COST_PRESETS[key],
                key=keys.COST,
                help=COST_PRESETS[_current_choice(keys.COST, COST_PRESETS)],
            )
            fill = st.selectbox(
                "成交模式", options=list(FILL_MODES),
                format_func=lambda key: FILL_MODES[key],
                key=keys.FILL,
                help=FILL_MODES[_current_choice(keys.FILL, FILL_MODES)],
            )
            if fill != "next_open":
                st.warning(
                    "当前不是默认的 `next_open`。`legacy` 复刻的是旧代码的"
                    "**前视偏差**（用决策时刻还不存在的价格成交），"
                    "只用来看「修好了多少」，不要用它评估策略。"
                )
            st.caption(
                "提示：把成本切成零成本，可以看见自检清单里那条"
                "「成本拖累量级」检查从正常值掉出去——那是唯一能发现"
                "「成本整个没接上」的东西。"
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
    if mode == MODE_BROWSE:
        (card,) = _cards_row(("浏览哪一只",))
        with card:
            options = [*codes, *([benchmark] if benchmark else [])]
            if options:
                browse_code = st.selectbox(
                    "标的", options=options,
                    format_func=_browse_label,
                    key=keys.BROWSE_CODE,
                    **_initial_index(keys.BROWSE_CODE, _browse_index(options)),
                )
                # 写**非控件键**：切到别的模式再切回来时 `BROWSE_CODE` 会被
                # Streamlit 清掉（不渲染的控件 key 不保留），只有它能记住。
                st.session_state[keys.BROWSE_TARGET] = browse_code
            else:
                st.caption("先在上面「标的」那张卡里选至少一个标的。")

    # ------------------------------------------------------------ 扫描
    sweep_axes: tuple[sweep.SweepAxis, ...] | None = None
    sweep_metric = sweep.HEAT_METRICS[0].key
    if mode == MODE_SWEEP:
        (card,) = _cards_row(("扫描设置",))
        with card:
            sweep_axes, sweep_metric, sweep_errors = _render_sweep(strategy)
        errors.extend(sweep_errors)

    # ------------------------------------------------------------ 校验
    #
    # ★ 数据浏览**跳过参数校验**：这一页不跑策略，权重和为 1.5 与它毫无
    # 关系。挡住它只会让用户在一个与当前页面无关的地方看到红字。
    # 剩下的那条（至少选一个标的）对两个模式都成立，所以照样拦。
    all_errors = list(errors)
    if mode != MODE_BROWSE:
        all_errors += validate_params(strategy, raw_params, codes)
    _render_errors(all_errors)

    # 浏览模式没有运行按钮：这一页是**看**数据的，没有"运行"这个动作。
    # 按钮没有状态，藏掉不丢任何东西（与控件不同）。
    submitted = False
    if mode != MODE_BROWSE:
        # 按钮**右对齐**：它作用在这一整页的配置上，跟着某一张卡走会让人以为
        # 只作用于那张卡。左格空着是刻意的——`st.columns` 只有比例，没有
        # "靠右"这种参数，而按比例留白正好就是"贴着右边"。
        _, right = st.columns((3, 1))
        with right:
            submitted = st.button(
                "▶ 开始扫描" if mode == MODE_SWEEP else "▶ 运行回测",
                type="primary", key=keys.RUN,
                disabled=bool(all_errors),
                # `st.button` 的宽度默认是 `content`（按钮只有文字那么宽），
                # 这里要撑满右边那格。注意**不是** `use_container_width`：
                # 那个参数过了 2025-12-31 的移除期限，每次渲染都会往 stderr
                # 打一条废弃告警（今天是 2026-09）。`st.dataframe` 那边
                # 反而不用写——它的 `width` 默认就是 `stretch`。
                width="stretch",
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


# --------------------------------------------------------------------- 内部

def _backtest_container(mode: str):
    """装"只有回测才用得到"的那几组控件的容器。

    ★ 数据浏览下折进一个**折叠的 expander**，而不是不渲染。Streamlit 会
    **清理不渲染的控件所占的 key**（`keys.py` 的既有注释），于是切回单次
    回测时 `q_strategy` 掉回第一项、每个权重回到默认值——用户看见的是
    "我刚才调的那组参数没了"，而没有任何提示。

    折叠的 expander **子控件照常执行**（本机实测；`widgets` 里「高级 ·
    成本与成交模式」的控件一直是在 expander 外被读取的，既有的那十几条
    测试就是这项事实的长期证据），所以状态不丢。

    单次回测/参数扫描下用 `st.container()`：与改动前**完全一样**，不多出
    一层需要展开的壳。
    """
    if mode == MODE_BROWSE:
        return st.expander("策略与成本 · 数据浏览用不到", expanded=False)
    return st.container()


def _browse_label(code: str) -> str:
    """浏览页下拉里的一行：**名字在最前**，后面才是交易规则。

    ★ 名字排第一是有意的：侧栏窄，这一行会被截断，而用户在这一格里找的是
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
            ui[spec.key] = {
                code: columns[i % len(columns)].number_input(
                    code, min_value=0.0, step=0.01, format="%.4f",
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
