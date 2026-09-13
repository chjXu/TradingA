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
from typing import Any, Sequence

import streamlit as st

from . import keys, runner, sweep
from .presets import (
    BENCHMARK_PRESETS,
    CODE_PRESETS,
    COST_PRESETS,
    DEFAULT_END,
    DEFAULT_START,
    FILL_MODES,
    MODE_BROWSE,
    MODE_SINGLE,
    MODE_SWEEP,
    MODES,
    REAL_CODE_PRESETS,
    REAL_DEFAULT_BENCHMARK,
    SOURCES,
    SOURCE_REAL,
    SOURCE_SYNTHETIC,
    SYNTHETIC_FLAG_DEFAULTS,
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
from ..data.calendar import latest_closed_session
from ..data.sources.web_source import is_quote_code, search_instruments
from ..exceptions import QuantError

__all__ = ["render_sidebar"]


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
    """真实模式的标的选择：一个 6 位代码文本框。"""
    st.caption(
        "真实行情**取数**只认代码。不知道代码就用下面的「按名字搜索」——"
        "中文名、拼音、代码都能搜（`沪深300ETF` / `hs300`），搜出来的代码"
        "直接填进这里；指数会自动带上 `sh`/`sz` 前缀。"
    )
    text = st.text_input(
        "标的代码（逗号或空格分隔）",
        key=keys.REAL_CODES,
        **_initial(keys.REAL_CODES, ", ".join(REAL_CODE_PRESETS)),
        placeholder="600519, 000001, 510300",
    )
    codes = _parse_codes(text)
    if not codes:
        errors.append("至少要填一个代码。")
        return []
    bad = [c for c in codes if not is_quote_code(c)]
    if bad:
        errors.append(
            f"这几项不是可取的代码：{'、'.join(bad)}。"
            "要 6 位数字（如 600519），指数请带 sh/sz 前缀（如 sh000300）。"
        )
    return codes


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
        help="中文名、拼音、代码都行。搜到的是**候选列表**——同名标的（比如"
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
    """
    if code in codes:
        st.caption(f"{code} 已经在代码框里了。")
        return
    merged = [*codes, code]
    st.session_state[keys.PENDING_LOAD] = {keys.REAL_CODES: ", ".join(merged)}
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


def render_sidebar() -> tuple[dict[str, Any], list[str]]:
    """画出整个左侧面板，返回 `(界面原始值, 错误列表)`。

    这个函数**只负责画和收值**，不做校验以外的任何判断——校验本身也调用
    `schema.validate_params`，规则只有一份。
    """
    from ..strategy.registry import available

    strategies = available()
    errors: list[str] = []

    with st.sidebar:
        st.title("量化回测")

        # ---------------------------------------------------------- 模式
        #
        # 放在最上面：它决定这一页在干什么。
        #
        # ★ 参数控件在**三种模式下都渲染**（下面的 `_render_params` 是
        # 无条件调用的）。两个理由：一是它们同时就是扫描的**基准配置**
        # （扫描是在这份配置上逐维改值），二是「载入」要把某一格的参数写回
        # 这些控件的 key——控件不渲染，key 就不存在，载入会静默失效。
        mode = st.radio(
            "模式", options=list(MODES),
            horizontal=True, key=keys.MODE,
            **_initial_index(keys.MODE, 0),
            help="单次回测看一组参数的细节；参数扫描把一组参数各跑一遍，"
                 "看结论稳不稳；数据浏览直接看行情本身（停牌 / 涨跌停 / "
                 "零成交标在 K 线上）。",
        )
        st.caption({
            MODE_SINGLE: "单次回测：配置 → 运行 → 看结果",
            MODE_SWEEP: "参数扫描：每个格子跑一次完整回测",
            MODE_BROWSE: "数据浏览：不跑策略，只看这份行情长什么样",
        }[mode])

        # ---------------------------------------------------------- 数据源
        #
        # ★ 开关就放在「1 · 标的」里，因为标的的**输入方式**由它决定：
        #   合成是「从预设里挑一只」，真实是「填 6 位代码」。
        st.subheader("1 · 标的")
        source = st.radio(
            "数据源", options=list(SOURCES),
            format_func=lambda key: SOURCES[key],
            horizontal=True, key=keys.SOURCE,
            # `radio` 的初值叫 `index`（不是 `value`），所以用 `_initial_index`。
            # 下标由 `SOURCE_SYNTHETIC` 反查，不写死 0——选项顺序改了也不会漂。
            **_initial_index(keys.SOURCE, list(SOURCES).index(SOURCE_SYNTHETIC)),
            help="合成数据不联网、可复现；真实行情走腾讯/新浪免费通道并落盘缓存。"
                 "★ 参数扫描只用合成数据（真实数据下每一格都要取数）。",
        )
        real_target = latest_closed_session()

        # ★ 刚切到真实时，把结束日**自动**拨到最近已收盘交易日——用户要的就是
        #   "取到最近有效交易日"，不该让他每天手改一次日期。
        #   只在**切换那一刻**写一次，之后他手动改的日期不会被覆盖。
        #   写 `keys.END` 必须在下面 `st.date_input(key=END)` 实例化**之前**，
        #   否则 Streamlit 会抛「不能给已实例化的控件赋值」。
        if source == SOURCE_REAL and st.session_state.get(keys.SOURCE_SEEN) != SOURCE_REAL:
            st.session_state[keys.END] = real_target.date()
        st.session_state[keys.SOURCE_SEEN] = source

        if source == SOURCE_REAL:
            codes = _render_real_codes(errors)
            _render_real_search(codes)
            _render_real_cache()
        else:
            codes = st.multiselect(
                "选择标的（合成数据）",
                options=list(CODE_PRESETS),
                default=list(CODE_PRESETS[:3]),
                format_func=lambda c: f"{c}（{describe_instrument(c)}）",
                key=keys.CODES,
                help="这里只会生成合成行情，不联网。标的类型决定成本与 T+1/T+0。",
            )
            if not codes:
                errors.append("至少要选一个标的。")

        # ------------------------------------------------- 回测才用得到的一段
        #
        # ★ 数据浏览下这一段折进一个**折叠的 expander**，而不是
        # `if mode != MODE_BROWSE` 干脆不渲染。理由见 `_backtest_container`：
        # 不渲染的控件，它的 key 会被 Streamlit 清理，切回单次回测时策略与
        # 参数**静默重置**——用户看见的是"我刚才调的那组参数没了"。
        with _backtest_container(mode):
            st.subheader("2 · 策略")
            strategy = st.selectbox(
                "策略", options=list(strategies),
                format_func=lambda name: f"{name} — {strategies[name]}",
                key=keys.STRATEGY,
            )

            raw_params = _render_params(strategy, codes)

            # 成本与成交模式紧挨着策略：它们和策略一起构成"我用什么规则跑"，
            # 而这两项与策略参数一样，都是数据浏览用不到的。
            with st.expander("高级 · 成本与成交模式", expanded=False):
                cost_preset = st.radio(
                    "成本模型", options=list(COST_PRESETS),
                    format_func=lambda key: COST_PRESETS[key],
                    key=keys.COST,
                )
                fill = st.radio(
                    "成交模式", options=list(FILL_MODES),
                    format_func=lambda key: FILL_MODES[key],
                    key=keys.FILL,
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

        # ---------------------------------------------------------- 区间
        st.subheader("3 · 区间与资金")
        col_a, col_b = st.columns(2)
        with col_a:
            start = st.date_input(
                "起始", key=keys.START,
                **_initial(keys.START, _parse_date(DEFAULT_START)))
        with col_b:
            end = st.date_input(
                "结束", key=keys.END,
                **_initial(keys.END, _parse_date(DEFAULT_END)))
        if source == SOURCE_REAL:
            # 上限由**数据源**决定，不由用户决定：真实行情最远只有到最近已收盘
            # 交易日。这里只**报错**、不偷偷把它改小——悄悄改掉用户填的日期，
            # 他会以为自己回测到了 2026 年。
            st.caption(f"真实行情的终点上限：**{real_target:%Y-%m-%d}**"
                       "（最近一个已收盘的交易日）。")
            if end > real_target.date():
                errors.append(
                    f"真实行情最远只能到 {real_target:%Y-%m-%d}"
                    f"（最近已收盘交易日），当前结束日 {end} 超出了。"
                )
        initial_cash = st.number_input(
            "初始资金（元）", min_value=10_000.0, max_value=1e9,
            step=100_000.0, format="%.0f",
            key=keys.CASH, **_initial(keys.CASH, 1_000_000.0))

        # ---------------------------------------------------------- 基准
        st.subheader("4 · 基准")
        if source == SOURCE_REAL:
            # ★ 真实模式下基准也必须是代码：默认的 `DEFAULT_BENCHMARK`
            #   是中文简称「中证500ETF」，真实通道取不到。
            bench_text = st.text_input(
                "基准（6 位代码，留空＝不设）",
                key=keys.REAL_BENCHMARK,
                **_initial(keys.REAL_BENCHMARK, REAL_DEFAULT_BENCHMARK),
                help=f"例如中证500ETF 是 {REAL_DEFAULT_BENCHMARK}。",
            )
            benchmark = bench_text.strip() or None
            if benchmark is not None and not is_quote_code(benchmark):
                errors.append(
                    f"基准 {benchmark!r} 不是可取的 6 位代码。"
                    f"中证500ETF 请填 {REAL_DEFAULT_BENCHMARK}。"
                )
        else:
            benchmarks = [b for b in BENCHMARK_PRESETS if b not in codes]
            if len(benchmarks) != len(BENCHMARK_PRESETS):
                st.caption("：已把被选作策略标的的基准从候选里去掉——"
                           "基准不能同时是交易标的。")
            benchmark = st.selectbox(
                "基准（合成）",
                options=["（不设基准）", *benchmarks],
                key=keys.BENCHMARK,
                help="基准由合成数据现场生成，与策略标的不相关。",
            )
            benchmark = None if benchmark.startswith("（") else benchmark

        # ---------------------------------------------------------- 浏览
        #
        # ★ 排在「4 · 基准」**之后**：候选里要含基准（基准那份行情也值得
        # 看一眼），而基准的控件在上面。
        browse_code: str | None = None
        if mode == MODE_BROWSE:
            st.subheader("5 · 浏览哪一只")
            options = [*codes, *([benchmark] if benchmark else [])]
            if options:
                browse_code = st.selectbox(
                    "标的", options=options,
                    format_func=lambda c: f"{c}（{describe_instrument(c)}）",
                    key=keys.BROWSE_CODE,
                    **_initial_index(keys.BROWSE_CODE, _browse_index(options)),
                )
                # 写**非控件键**：切到别的模式再切回来时 `BROWSE_CODE` 会被
                # Streamlit 清掉（不渲染的控件 key 不保留），只有它能记住。
                st.session_state[keys.BROWSE_TARGET] = browse_code
            else:
                st.caption("先在上面「1 · 标的」里选至少一个标的。")

        with st.expander("合成数据 · 现实的麻烦", expanded=False):
            if source == SOURCE_REAL:
                st.caption(
                    "当前是**真实行情**，下面这些开关不生效——真实数据里停牌、"
                    "涨跌停、零成交量本来就存在，不需要「制造」。"
                    "界面会把它们按默认值（四个全开）提交。"
                )
            listing_jitter = st.checkbox(
                "标的错位上市", key=keys.JITTER, **_initial(keys.JITTER, True),
                help="部分标的晚于回测起点才有行情——这在真实数据里是常态。")
            with_gaps = st.checkbox("停牌缺口", key=keys.GAPS,
                                    **_initial(keys.GAPS, True))
            with_limits = st.checkbox(
                "涨跌停", key=keys.LIMITS, **_initial(keys.LIMITS, True),
                help="含一字板，这类日子是卖不掉的。")
            with_zero_volume = st.checkbox(
                "零成交量", key=keys.ZERO_VOLUME,
                **_initial(keys.ZERO_VOLUME, True))

            seed = st.number_input(
                "随机种子", min_value=0, max_value=10**9, step=1,
                key=keys.SEED, **_initial(keys.SEED, 42),
                help="同一份配置 + 同一种子 = 逐位相同的结果。")
            warmup = st.number_input(
                "预热交易日", min_value=0, max_value=250, step=5,
                key=keys.WARMUP, **_initial(keys.WARMUP, 0),
                help="设成 0 时，动量策略在前 N 个交易日空仓（净值平坦）——"
                     "这是「不回补历史」的诚实结果。")

        # ---------------------------------------------------------- 扫描
        sweep_axes: tuple[sweep.SweepAxis, ...] | None = None
        sweep_metric = sweep.HEAT_METRICS[0].key
        if mode == MODE_SWEEP:
            sweep_axes, sweep_metric, sweep_errors = _render_sweep(strategy)
            errors.extend(sweep_errors)

        # ---------------------------------------------------------- 校验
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
            submitted = st.button(
                "▶ 运行回测", type="primary", key=keys.RUN,
                disabled=bool(all_errors),
                # `st.button` 的宽度默认是 `content`（按钮只有文字那么宽），
                # 这里要撑满侧栏。注意**不是** `use_container_width`：
                # 那个参数过了 2025-12-31 的移除期限，每次渲染都会往 stderr
                # 打一条废弃告警（今天是 2026-09）。`st.dataframe` 那边
                # 反而不用写——它的 `width` 默认就是 `stretch`。
                width="stretch",
            )
        if all_errors:
            st.caption("配置有误，运行按钮已禁用。")

    # ★ 真实模式下把四个合成开关**强制回默认**——不是只把控件藏起来。
    #   上面那段是折在 expander 里的（key 因此一直活着），用户切回合成模式时
    #   里面还留着他上次的值；如果他刚刚把「停牌缺口」关掉再切到真实模式，
    #   那个 False 会跟着进 spec，被 `_preflight` 拦下并说「合成开关被改过」——
    #   而界面上那四个控件**根本就没显示**，用户完全不知道它在说什么。
    flags = {
        "listing_jitter": listing_jitter,
        "with_gaps": with_gaps,
        "with_limits": with_limits,
        "with_zero_volume": with_zero_volume,
    }
    if source == SOURCE_REAL:
        flags = dict(SYNTHETIC_FLAG_DEFAULTS)

    values: dict[str, Any] = {
        "mode": mode,
        "source": source,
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
        "seed": int(seed),
        "warmup": int(warmup),
        **flags,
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

    st.subheader("5 · 扫描设置")
    st.caption(
        "每个格子跑一次完整回测。**纵轴是行、横轴是列**"
        "（第 0 轴变化最慢）——热力图的行列与下面明细表的行按同一个规则排，"
        "所以两边不会错位。"
    )

    def _label(axis_key: str) -> str:
        spec = by_key[axis_key]
        return f"{spec.label}（{'策略参数' if spec.target == 'param' else '全局开关'}）"

    col_y, col_x = st.columns(2)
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

    # ★ 两个轴选中**同一个维度**时只画一个取值编辑器。
    #
    # 画两个的话会生成两个同 key 的控件，Streamlit 抛
    # `StreamlitDuplicateElementKey` ——整页白屏。而它本该只是一句
    # "换一个轴"的提示，用户还来得及自己改回来。
    raws: dict[str, Any] = {}
    for axis_key in dict.fromkeys((y_key, x_key)):
        spec = by_key[axis_key]
        widget = keys.sweep_values_key(axis_key)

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

    # ★ `seed` 的说明不能只藏在 tooltip 里。"换几份合成行情还灵不灵"和
    # "统计意义上的稳健性检验"是两件完全不同的事，而前者极容易被当成后者
    # ——那正好是这个功能最该防住的自我欺骗。
    if "seed" in (y_key, x_key):
        st.info(by_key["seed"].help)

    # 看哪个指标。**只影响怎么看，不影响配置**——所以它换一下不该让已经
    # 跑出来的结果作废，也因此它不在可扫的轴里。
    metric_labels = [column.label for column in sweep.HEAT_METRICS]
    metric_choice = st.selectbox(
        "热力图指标", options=metric_labels, key=keys.SWEEP_METRIC,
        **_initial_index(keys.SWEEP_METRIC, 0),
        help="颜色方向随指标变：「年化波动」是越小越好，其余都是越大越好。"
             "colorbar 上会写明方向。",
    )
    metric = sweep.HEAT_METRICS[metric_labels.index(metric_choice)].key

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
