"""量化研究工作台入口。

```bash
streamlit run quant/ui/app.py
```

## 这个文件负责

1. 渲染量化工作台外壳；
2. 连接回测配置、参数扫描和结果展示。

回测和扫描逻辑在 `runner.py` / `sweep.py`；策略参数与结果渲染分别由
`schema.py` / `views.py` 负责。

量化工作台提供 `widgets.render_config_panel(presets.BACKTEST_MODES)`
（模式 segmented control 只有"单次回测 / 参数扫描"两项）+ `_quant_page` 那段接线
（`_current_spec` → 指纹 → `_run_and_store` → `render_results`）。

## 量化配置区不使用 `st.form`

表单提交按钮在 `AppTest` 里的取用方式和普通按钮不同，而配置面板只需要
"改配置 → 点运行"，普通按钮足够。用普通按钮还多一个好处：**每改一个
控件就重跑一次脚本**，于是"结果已过期"的警示能立刻出现，而表单要等
提交才更新——那就没机会提示了。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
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

from quant.data import names                                # noqa: E402
from quant.data.calendar import latest_closed_session       # noqa: E402
from quant.backtest.order import Side                       # noqa: E402
from quant.data.sources.web_source import is_quote_code     # noqa: E402
from quant.exceptions import ConfigError, QuantError        # noqa: E402
from quant.paper import PaperAccount                        # noqa: E402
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

#: 浏览器标签页图标：Material Symbols 的连字名。
_APP_ICON = "insights"

st.set_page_config(
    page_title="量化研究", page_icon=f":material/{_APP_ICON}:", layout="wide",
    initial_sidebar_state="collapsed",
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
  /* Research-terminal shell: a dark masthead over quiet, paper-like work surfaces. */
  [data-testid="stMain"] .block-container {
    max-width: 1640px;
    padding-top: 1rem;
    padding-bottom: 2.75rem;
  }
  [data-testid="stMain"] [data-testid="stVerticalBlock"] { gap: 0.72rem; }
  .q-terminal-bar {
    display: flex; align-items: center; justify-content: space-between; gap: 1rem;
    box-sizing: border-box; width: 100%; padding: 15px 20px; margin: 0 0 14px;
    color: #edf7f5; border: 1px solid #244047; border-radius: 15px;
    background: linear-gradient(112deg, #10232a 0%, #17343b 55%, #1b4145 100%);
    box-shadow: 0 10px 26px rgba(18, 41, 46, .11);
  }
  .q-brand-lockup, .q-terminal-meta { display: flex; align-items: center; }
  .q-brand-lockup { gap: 12px; min-width: 0; }
  .q-brand-mark {
    display: grid; place-items: center; width: 38px; height: 38px; flex: 0 0 38px;
    color: #102b2e; border-radius: 11px; background: #80d9c4;
    font-size: 19px; font-weight: 850; letter-spacing: -.06em;
  }
  .q-brand-name { font-size: 16px; font-weight: 780; letter-spacing: .13em; line-height: 1.2; }
  .q-brand-subtitle { margin-top: 3px; color: #9db9b8; font-size: 9px; font-weight: 650; letter-spacing: .19em; }
  .q-terminal-meta { gap: 10px; color: #c6d7d5; font-size: 11px; font-weight: 550; }
  .q-live-dot { width: 7px; height: 7px; border-radius: 50%; background: #80d9c4; box-shadow: 0 0 0 4px rgba(128, 217, 196, .13); }
  .q-meta-divider { width: 1px; height: 17px; background: rgba(222, 241, 237, .2); }
  .q-page-eyebrow { margin: 0 0 -.48rem; color: #438b7c; font-size: 10px; font-weight: 750; letter-spacing: .15em; }
  [data-testid="stTitle"] h1 { color: #14292c; font-size: 2rem; font-weight: 720; letter-spacing: -.035em; }
  [data-testid="stCaptionContainer"] { color: #6e7e7e; }
  [data-testid="stVerticalBlockBorderWrapper"] {
    border-color: #dce6e3; border-radius: 14px; background: #fff;
    box-shadow: 0 4px 16px rgba(24, 52, 55, .035);
  }
  [data-testid="stSegmentedControl"] { padding: 4px; border: 1px solid #dce6e3; border-radius: 11px; background: #eaf0ee; }
  [data-testid="stSegmentedControl"] button { border-radius: 8px; }
  [data-testid="stMetric"] { padding: 13px 15px; border: 1px solid #e0e9e6; border-radius: 12px; background: #fbfdfc; }
  [data-testid="stPlotlyChart"] { overflow: hidden; border: 1px solid #e2eae7; border-radius: 12px; background: #fff; }
  [data-testid="stDataFrame"] { overflow: hidden; border: 1px solid #e0e9e6; border-radius: 11px; }
  [data-testid="stTabs"] button[role="tab"] { font-weight: 620; }
  @media (max-width: 640px) {
    .q-terminal-bar { padding: 12px 14px; }
    .q-terminal-meta { gap: 7px; font-size: 10px; }
    .q-terminal-meta .q-meta-secondary { display: none; }
  }
</style>
"""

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

    widgets.render_workspace_header()
    _quant_page()


# ------------------------------------------------------------------ 量化

def _quant_page() -> None:
    """Render the research configuration, then the stored backtest or sweep result."""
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

def _market_page() -> None:
    """Render a market group selector and one full-width chart, or open data browsing."""
    views.render_market_header()

    if keys.MARKET_VIEW not in st.session_state:
        st.session_state[keys.MARKET_VIEW] = st.session_state.get(
            keys.MARKET_LAST_VIEW, "K 线行情",
        )
    market_view = st.segmented_control(
        "行情功能", ("K 线行情", "数据浏览"), key=keys.MARKET_VIEW,
        required=True, width="content",
    )
    st.session_state[keys.MARKET_LAST_VIEW] = market_view
    if market_view == "数据浏览":
        ui, errors = widgets.render_config_panel((presets.MODE_BROWSE,))
        if errors:
            return
        _browse_page(ui)
        return

    source = runner.real_cache()
    as_of = latest_closed_session()
    panel_titles = [panel.title for panel in MARKET_PANELS]
    if keys.MARKET_PANEL not in st.session_state:
        last_panel = st.session_state.get(keys.MARKET_LAST_PANEL, panel_titles[0])
        st.session_state[keys.MARKET_PANEL] = (
            last_panel if last_panel in panel_titles else panel_titles[0]
        )
    selected_title = st.segmented_control(
        "市场分区", panel_titles,
        key=keys.MARKET_PANEL,
        required=True,
        width="stretch",
    )
    st.session_state[keys.MARKET_LAST_PANEL] = selected_title
    panel = next(item for item in MARKET_PANELS if item.title == selected_title)

    with st.container(border=True):
        st.caption(f"行情基准日 {as_of:%Y-%m-%d} · 滚轮缩放 · 拖动浏览")
        code, period = widgets.market_controls(panel)
        overlay, readout_slot = widgets.market_overlay_row(panel)
        start, end = market.window(as_of, period)
        view = market.build(source, panel, code, start, end, period, overlay=overlay)
        with readout_slot:
            views.render_market_readout(view)
        views.render_market_panel(view)


# ------------------------------------------------------------------ 模拟交易

def _quote_frame(source, code: str, end: pd.Timestamp) -> pd.DataFrame:
    """取最近一段不复权日线作为模拟成交参考；由 DiskBarCache 复用行情。"""
    return source.get_bars(
        code, start=end - pd.Timedelta(days=120), end=end, freq="d", fqt=0,
    )


def _run_and_store(cache_key: str) -> None:
    """Run one backtest and preserve the previous successful result on failure."""
    with st.spinner("正在跑回测……"):
        outcome = _cached_run(cache_key)

    if outcome.ok:
        st.session_state[_KEY_RESULT] = outcome
        st.session_state[_KEY_FAILURE] = None
        st.session_state[_KEY_KEY] = cache_key
    else:
        st.session_state[_KEY_FAILURE] = outcome


def _trade_page() -> None:
    """Render the local paper account overview, order ticket, positions, and history."""
    st.markdown('<div class="q-page-eyebrow">PAPER DESK / 02</div>', unsafe_allow_html=True)
    st.title("交易")
    st.caption("本地账户 · 按已收盘行情撮合 · 不连接券商")

    try:
        account = PaperAccount()
    except (ValueError, OSError) as exc:
        st.error(f"模拟账户读取失败：{exc}")
        return

    if not account.initialized:
        with st.container(border=True):
            st.markdown("#### 创建本地账户")
            st.caption("账户资金和订单记录保存在本机。")
            initial_cash = st.number_input(
                "初始资金（元）", min_value=10_000.0, max_value=1_000_000_000.0,
                value=1_000_000.0, step=100_000.0, format="%.0f",
                key="paper_initial_cash",
            )
            if st.button("创建模拟账户", type="primary", key="paper_create_account"):
                try:
                    account.initialize(initial_cash)
                except (ValueError, OSError) as exc:
                    st.error(str(exc))
                else:
                    st.rerun()
        return

    as_of = latest_closed_session()
    source = runner.real_cache()
    table = names.default_table()
    st.caption(f"账户行情日：{as_of:%Y-%m-%d}")
    order_column, account_column = st.columns([1.15, 1])
    with order_column:
        with st.container(border=True):
            st.markdown("#### 新建模拟订单")
            code = st.text_input(
                "证券代码", placeholder="例如 510300",
                key="paper_order_code",
                help="支持股票和 ETF 代码；指数不可下单。",
            ).strip()
            quote_slot = st.container()
            form_slot = st.container()
    with account_column:
        overview_slot = st.container(border=True)

    frames: dict[str, pd.DataFrame] = {}
    prices: dict[str, float] = {}
    errors: dict[str, str] = {}
    wanted = list(account.portfolio.positions)
    if code and is_quote_code(code) and code not in wanted:
        wanted.append(code)
    for ticker in wanted:
        try:
            frame = _quote_frame(source, ticker, as_of)
            frames[ticker] = frame
            if len(frame):
                prices[ticker] = float(frame["close"].iloc[-1])
        except (QuantError, ValueError, OSError) as exc:
            errors[ticker] = str(exc)
    account.mark(as_of, prices)

    quote_frame = frames.get(code)
    with quote_slot:
        if quote_frame is not None and len(quote_frame):
            quote_date = quote_frame.index[-1]
            st.metric(
                f"{table.label(code)} · 收盘价 · {quote_date:%Y-%m-%d}",
                f"¥{float(quote_frame['close'].iloc[-1]):,.3f}",
            )
            if quote_date.normalize() != as_of.normalize():
                st.warning("行情日期早于账户基准日，当前价格不可用于提交订单。")
        elif code and code in errors:
            st.warning(f"行情读取失败：{errors[code]}")
        elif code and not is_quote_code(code):
            st.warning("请输入有效的 6 位证券代码。")
        else:
            st.caption("输入代码后显示最近收盘价。")

    with form_slot:
        with st.form("paper_order_form"):
            side_col, shares_col = st.columns([1, 1.4])
            with side_col:
                side_label = st.selectbox("方向", ("买入", "卖出"), key="paper_order_side")
            with shares_col:
                shares = st.number_input(
                    "股数", min_value=1, max_value=100_000_000, value=100, step=100,
                    key="paper_order_shares",
                )
            submitted = st.form_submit_button("提交模拟订单", type="primary")

    result_message = None
    if submitted:
        if not code or not is_quote_code(code):
            st.error("请输入有效的行情代码。")
        elif code.lower().startswith(("sh000", "sz399")):
            st.error("指数没有可交易份额，请改用对应 ETF 或股票代码。")
        elif quote_frame is None or quote_frame.empty:
            st.error(errors.get(code, "当前代码没有可用的已收盘行情，订单未提交。"))
        elif quote_frame.index[-1].normalize() != as_of.normalize():
            st.error(
                f"最新行情日期是 {quote_frame.index[-1]:%Y-%m-%d}，"
                f"账户基准日是 {as_of:%Y-%m-%d}；行情过旧，订单未提交。"
            )
        else:
            latest = quote_frame.iloc[-1]
            bar = {name: float(latest[name]) for name in ("open", "high", "low", "close", "volume")}
            prev_close = float(quote_frame["close"].iloc[-2]) if len(quote_frame) > 1 else None
            try:
                report = account.submit(
                    code, Side.BUY if side_label == "买入" else Side.SELL,
                    int(shares), date=quote_frame.index[-1], bar=bar,
                    prev_close=prev_close,
                )
            except (ValueError, OSError) as exc:
                st.error(f"订单未提交：{exc}")
            else:
                if report.fills:
                    fill = report.fills[0]
                    result_message = (
                        f"模拟成交：{fill.side.label} {fill.code} {fill.shares:,} 股，"
                        f"成交价 ¥{fill.price:,.3f}，显性费用 ¥{fill.cost.explicit_total:,.2f}。"
                    )
                else:
                    reason = report.rejections[0].reason if report.rejections else "订单未成交"
                    result_message = f"订单被拒：{reason}"

    if result_message:
        if result_message.startswith("模拟成交"):
            st.success(result_message)
        else:
            st.warning(result_message)

    with overview_slot:
        portfolio = account.portfolio
        st.markdown("#### 账户摘要")
        st.caption(
            f"初始资金 ¥{portfolio.initial_cash:,.0f} · "
            f"持仓 {len(portfolio.positions)} 只"
        )
        equity_col, cash_col = st.columns(2)
        pnl_col, fee_col = st.columns(2)
        equity_col.metric("账户净值", f"¥{portfolio.equity:,.2f}")
        cash_col.metric("可用现金", f"¥{portfolio.available_cash:,.2f}")
        pnl_col.metric("累计盈亏", f"¥{portfolio.equity - portfolio.initial_cash:,.2f}")
        fee_col.metric("累计费用", f"¥{portfolio.total_fees:,.2f}")

    if errors:
        with st.expander("行情读取问题"):
            for ticker, detail in errors.items():
                st.caption(f"{table.label(ticker)}：{detail}")

    positions_tab, history_tab = st.tabs(["持仓", "订单与成交记录"])
    with positions_tab:
        if portfolio.positions:
            rows = []
            for ticker, position in sorted(portfolio.positions.items()):
                quote_date = (
                    frames[ticker].index[-1].strftime("%Y-%m-%d")
                    if ticker in frames and len(frames[ticker]) else "缓存估值"
                )
                rows.append({
                    "证券": table.label(ticker),
                    "行情日期": quote_date,
                    "持仓": position.shares,
                    "可卖": position.available_shares,
                    "成本价": position.cost_basis,
                    "最新价": position.last_price,
                    "市值": position.market_value,
                    "浮动盈亏": position.unrealized_pnl,
                    "收益率": position.return_pct / 100,
                })
            st.dataframe(
                pd.DataFrame(rows).set_index("证券"), width="stretch",
                column_config={
                    "成本价": st.column_config.NumberColumn(format="¥%.3f"),
                    "最新价": st.column_config.NumberColumn(format="¥%.3f"),
                    "市值": st.column_config.NumberColumn(format="¥%.2f"),
                    "浮动盈亏": st.column_config.NumberColumn(format="¥%.2f"),
                    "收益率": st.column_config.NumberColumn(format="%.2f%%"),
                },
            )
        else:
            st.info("当前没有持仓。")

    with history_tab:
        if account.history:
            st.caption("按时间倒序展示最近 100 条记录。")
            history = pd.DataFrame(account.history[-100:]).rename(columns={
                "date": "日期", "code": "代码", "side": "方向", "shares": "股数",
                "price": "成交价", "gross": "成交额", "fees": "显性费用",
                "slippage": "滑点成本", "status": "状态", "reason": "说明",
            })
            st.dataframe(history.iloc[::-1], hide_index=True, width="stretch")
        else:
            st.info("尚无订单或成交记录。")


# =========================================================== 数据浏览接线
#
# 数据浏览复用量化配置面板的行情区间与标的选择，不运行策略；入口在行情页的
# 「行情功能」控件中。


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

    ★ **必须在最开头、配置控件渲染之前。**

    行选发生在 `views._render_sweep_table` 里，那一刻配置控件已经实例化——
    直接写参数控件的 key 会抛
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
