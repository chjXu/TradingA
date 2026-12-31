"""资产页。个人记账与查看分析都不触发联网、委托或收盘计划。"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .. import assets, closing
from ..analytics import assets as analysis
from ..data import closing as quotes
from ..data.calendar import TradingCalendar
from ..strategy.allocation import US
from . import assets_data as data
from . import charts, close_day, closing_panel, keys, runner
from .dashboard import chart


def _table(frame):
    formats = {}
    for c in frame.select_dtypes("number"):
        fmt = "percent" if c in ("账户权重", "波动贡献", "年化波动") else "%.2f"
        if c in ("单位成本", "收盘价", "成交价"):
            fmt = "%.4f"
        if c == "份额":
            fmt = "%d"
        formats[c] = st.column_config.NumberColumn(format=fmt)
    st.dataframe(frame, column_config=formats, hide_index=True, width="stretch")


def _write(book, event, prices):
    try:
        assets.append(data.database(), book.revision, event, prices)
    except close_day.ERRORS as exc:
        st.warning(f"本次操作未写入。{exc}")
        return
    st.session_state["asset_receipt"] = {"undo": "已撤销最后一笔记录。", "opening": "已创建个人账本。"}.get(
        event["kind"], "流水已保存，账户已重新核算。")
    st.rerun()


def _create(book, prices):
    dates = data.dates(prices)
    st.subheader("从一份收盘持仓开始")
    st.caption("选定起始日后，后续交易和资金进出从下一个交易日开始记。账户独立保存在本机，仅覆盖这五只 ETF 和现金。")
    with st.form(f"asset_open_{book.revision}"):
        left, right = st.columns(2)
        day = left.selectbox("期初收盘日", dates[::-1], key="asset_start")
        cash = right.number_input("期初现金（元）", min_value=0., step=1000., key="asset_cash")
        shares, costs = {}, {}
        for code in close_day.CODES:
            left, right = st.columns(2)
            shares[code] = left.number_input(f"{data.NAMES[code]}（份）", min_value=0,
                                             step=100, key=f"asset_shares_{code}")
            cost = right.number_input(f"{code} 含费单位成本（元）", min_value=0., value=None,
                                      format="%.4f", step=.001, placeholder="留空按期初收盘价",
                                      key=f"asset_cost_{code}")
            if cost is not None:
                costs[code] = cost
        if st.form_submit_button("创建本地个人账本", type="primary"):
            _write(book, dict(kind="opening", date=day, cash=cash, shares=shares, costs=costs), prices)


def _journal(book, prices):
    dates = [s for s in data.dates(prices) if s > book.opening["date"]]
    with st.expander("记一笔流水　·　买卖、分红、出入金"):
        if dates:
            kind = st.segmented_control("流水类型", list(data.KINDS), format_func=data.KINDS.get,
                                        default="buy", required=True, key="asset_entry_kind")
            with st.form(f"asset_entry_{book.revision}_{kind}"):
                left, right = st.columns(2)
                event = dict(kind=kind, date=left.selectbox("发生日", dates[::-1], key="asset_day"))
                if kind in ("buy", "sell", "dividend"):
                    event["code"] = right.selectbox("基金", close_day.CODES, format_func=data.NAMES.get,
                                                    key="asset_code")
                if kind in ("buy", "sell"):
                    a, b, c = st.columns(3)
                    event.update(shares=a.number_input("成交份额", min_value=0, step=100, key="asset_qty"),
                                 price=b.number_input("成交单价", min_value=0., format="%.4f", step=.001,
                                                      key="asset_price"),
                                 fee=c.number_input("费用合计（元）", min_value=0., key="asset_fee"))
                else:
                    event["amount"] = st.number_input("到账或转出金额（元）", min_value=0., key="asset_flow")
                st.caption("仅记录已经发生的流水，不向券商下单。同日入金按日初、出金按日末处理，买卖按录入顺序处理。")
                if st.form_submit_button("保存流水", type="primary"):
                    _write(book, event, prices)
        else:
            st.caption("当前只有期初收盘持仓。下一交易日行情更新后即可记账。")
        last = book.entries[-1] if book.entries else book.opening
        label = data.KINDS.get(last["kind"], "期初持仓")
        detail = f"{last['date']} {label} {data.NAMES.get(last.get('code'), '')}"
        if "amount" in last:
            detail += f" ¥{last['amount']:,.2f}"
        elif last["kind"] in ("buy", "sell"):
            detail += f" {last['shares']} 份 × {last['price']:.4f}"
        checked = st.checkbox(f"确认撤销最后录入的记录　{detail}", key=f"asset_confirm_{book.revision}")
        if st.button("撤销最后一笔" if book.entries else "撤销开户", disabled=not checked,
                     key=f"asset_undo_{book.revision}"):
            _write(book, dict(kind="undo"), prices)


def _overview(report):
    df = report.daily
    left, right = st.columns([1.75, 1])
    with left, st.container(key="desk_card_asset_nav"):
        st.markdown("**累计收益**")
        if len(df) > 1:
            curves = (df[["nav"]]-1).rename(columns={"nav": "账户"})
            if "hold" in df and not df.nav.sub(df.hold).abs().lt(1e-10).all():
                curves["期初持仓不动"] = df.hold - 1
            chart(charts.line_chart(curves, height=243))
            if "hold" in df:
                st.caption(f"相对期初持仓不动　{(df.nav.iloc[-1] - df.hold.iloc[-1])*100:+.2f} 个百分点")
            else:
                st.caption("已剔除出入金影响。区间内有资金变动，暂停静态持仓对照。")
        else:
            st.info("当前只有一份持仓记录，下一次估值后显示收益曲线。")
    with right, st.container(key="desk_card_asset_weights"):
        st.markdown("**当前资产分布**")
        values = report.holdings.value.rename(index=data.NAMES)
        values.loc["现金"] = df.cash.iloc[-1]
        values = values[values > 0]
        if not values.empty:
            fig = go.Figure(go.Pie(labels=values.index, values=values.values, hole=.71, sort=False,
                                   textinfo="none", marker_colors=list(charts.COLORS),
                                   hovertemplate="%{label}　%{percent}<br>¥%{value:,.2f}<extra></extra>"))
            fig.update_layout(template="plotly_dark", height=243, margin=dict(t=8, b=4, l=0, r=0),
                              paper_bgcolor="rgba(0,0,0,0)", legend=dict(font_size=11),
                              annotations=[dict(x=.5, y=.5, showarrow=False, font_size=14,
                                                text=f"投资仓位<br>{report.holdings.weight.sum():.1%}")])
            chart(fig)
        st.caption(f"可用现金 ¥{df.cash.iloc[-1]:,.2f}　·　持仓市值 ¥{df.market.iloc[-1]:,.2f}")
    st.markdown("**持仓明细**")
    _table(data.positions(report))
    st.caption("持仓浮盈按含费单位成本计算。期初已有浮盈不计入所选区间的净损益。")


def _attribution(report):
    a = report.attribution
    st.markdown("**各基金净损益（元）**")
    pnl = a.net.sort_values()
    if pnl.abs().max() > 1e-6:
        fig = go.Figure(go.Bar(y=pnl.index.map(data.NAMES), x=pnl.values, orientation="h",
                              marker_color=[charts.GAIN if x >= 0 else charts.LOSS for x in pnl],
                              texttemplate="%{x:+,.2f}", textposition="outside", cliponaxis=False,
                              hovertemplate="%{y}　¥%{x:+,.2f}<extra></extra>"))
        span = pnl.abs().max()
        fig.update_xaxes(range=[min(0., pnl.min()) - .28*span, max(0., pnl.max()) + .28*span])
        chart(charts._style(fig, 248).update_layout(hovermode="closest"))
    _table(data.attribution(report))
    st.caption(f"卖出已实现 ¥{a.realized.sum():+,.2f}　+　持仓浮盈变化 ¥{a.float_change.sum():+,.2f}"
               f"　+　现金分红 ¥{a.dividend.sum():,.2f}　=　净贡献 ¥{a.net.sum():+,.2f}。"
               "显性费用已计入成本或卖出收入，模拟滑点已含在成交价中。")


def _risk(report, prices):
    holdings = report.holdings
    equity = report.daily.equity.iloc[-1]
    if equity <= 0:
        st.info("当前没有资产可供风险分析。")
        return
    with st.container(key="desk_card_asset_stress"):
        st.markdown("**情景试算**　·　按当前份额，现金不变")
        groups = {"三只美股 ETF": US, "亚太精选": {"159687"}, "港股红利低波": {"159545"}}
        shocks = {}
        for col, (name, codes) in zip(st.columns(3), groups.items()):
            value = col.slider(name, -30, 30, -5, format="%d%%", key=f"asset_shock_{name}")
            shocks.update({code: value/100 for code in codes})
        impact = analysis.stress(holdings, shocks)
        a, b, c = st.columns(3)
        a.metric("假设损益（元）", f"{impact.sum():+,.2f}")
        b.metric("对总资产的影响", f"{impact.sum()/equity:+.2%}")
        c.metric("情景总资产（元）", f"{equity+impact.sum():,.2f}")
        st.caption("滑块表示假设的场内价格涨跌幅。试算不预测走势，不修改账户和委托。")
    if prices is None:
        st.info("未找到与封存日匹配的快照，暂不计算波动和相关性。")
        return
    window = st.segmented_control("历史窗口", [20, 60, 120], format_func=lambda x: f"{x} 日",
                                  default=60, required=True, key="asset_risk_window")
    dates = TradingCalendar().sessions(prices.index[0], prices.index[-1])[-window-1:]
    risk = analysis.risk(prices.reindex(dates), holdings, window=window)
    a, b, c = st.columns(3)
    a.metric("组合年化波动", f"{risk.volatility:.2%}")
    b.metric("三只美股 ETF 合计", f"{risk.us_weight:.2%}")
    c.metric("最大单只权重", f"{risk.largest:.2%}")
    table = pd.DataFrame({"基金": holdings.index.map(data.NAMES), "账户权重": holdings.weight,
                          "年化波动": risk.returns.std()*252**.5, "波动贡献": risk.contribution,
                          "情景损益（元）": impact})
    _table(table)
    st.caption("波动贡献按当前权重和历史协方差计算，允许负值。三只美股 ETF 按基金分类汇总，不代表穿透后的地区或行业敞口。")
    names = ["标普 500", "纳指 100", "纳指科技", "亚太精选", "港股红利低波"]
    st.markdown(f"**近 {window} 个交易日收益相关性**")
    if risk.returns.std().eq(0).any():
        st.caption("零波动标的的相关性不可计算。")
    fig = charts.heatmap(risk.returns.corr(), names, names, percent=False)
    fig.update_traces(zmin=-1, zmax=1)
    chart(fig)


def _flows(report):
    daily = report.daily
    st.markdown("**现金变动**")
    transactions = data.transactions(report)
    if transactions.empty:
        st.caption("所选区间没有已成交流水或资金进出。")
    else:
        _table(transactions)
    st.caption(f"入金 ¥{daily.deposits.sum():,.2f}　·　出金 ¥{daily.withdrawals.sum():,.2f}　·　"
               f"期末现金 ¥{daily.cash.iloc[-1]:,.2f}")
    st.markdown("**逐次估值**")
    fields = {"equity": "权益", "market": "持仓市值", "cash": "现金", "pnl": "本段损益", "nav": "净值"}
    frame = daily[list(fields)].rename(columns=fields).iloc[::-1].copy()
    frame.insert(0, "估值日", frame.index.strftime("%Y-%m-%d"))
    _table(frame)


def _report(source, report, prices):
    df = report.daily
    first, last = df.index[0], df.index[-1]
    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption(f"{source}　·　{first:%Y-%m-%d} 至 {last:%Y-%m-%d}　·　{len(df)} 次收盘估值　·　不复权")
        st.download_button("导出区间明细", data.export(report, source), file_name=f"{source}-{last:%Y%m%d}.zip",
                           mime="application/zip", on_click="ignore", icon=":material/download:")
        if source in (data.PERSONAL, data.DEMO):
            st.button("比较再平衡方案", key="asset_balance", icon=":material/balance:",
                      on_click=st.session_state.update, args=({keys.NAV: "再平衡", "balance_source": source},))
    if last < quotes.closing_session():
        st.warning("估值日期早于最近收盘日。可在「总览 → 收盘决策」更新行情并核对跟踪记录。")
    cols = st.columns(4)
    cols[0].metric("总资产（元）", f"{df.equity.iloc[-1]:,.2f}", border=True)
    cols[1].metric("区间净损益（元）", f"{df.pnl.sum():+,.2f}", border=True)
    cols[2].metric("区间收益率", f"{df.nav.iloc[-1]-1:+.2%}", border=True)
    cols[3].metric("区间最大回撤", f"{df.drawdown.min():.2%}", border=True)
    view = st.segmented_control("分析内容", ["持仓与净值", "损益归因", "风险分析", "资金流水"],
                                default="持仓与净值", required=True, label_visibility="collapsed",
                                key="asset_view", persist_state="session")
    if view == "风险分析":
        _risk(report, prices)
    elif view == "损益归因":
        _attribution(report)
    elif view == "资金流水":
        _flows(report)
    else:
        _overview(report)


def _link_to_tracking(report, records):
    day = str(report.daily.index[-1].date())
    if not records:
        with st.container(horizontal=True, vertical_alignment="center"):
            transfer = st.button("用个人持仓预览收盘计划", icon=":material/arrow_forward:", key="asset_preview",
                                 disabled=report.daily.equity.iloc[-1] <= 0)
            st.caption("仅替换预览的现金和份额，历史峰值从本次收盘起算。确认起点后才创建模拟账本。")
        if transfer:
            st.session_state[keys.PENDING_LOAD] = {
                keys.NAV: "总览", "close_peak": 0., "close_cash": max(0., float(report.daily.cash.iloc[-1])),
                "close_from_assets": day, "desk_show_close": True,
                **{f"close_qty_{c}": int(q) for c, q in report.holdings.shares.items()},
            }
            st.rerun()
        return
    latest = records[0]
    with st.expander("个人持仓与收盘跟踪对照"):
        if day != latest["date"]:
            st.caption(f"个人估值日 {day}，跟踪封存日 {latest['date']}。日期不同，暂停对照。")
            return
        if report.daily.equity.iloc[-1] <= 0:
            st.caption("当前个人账户没有资产。")
            return
        rows = []
        for row in latest["rows"]:
            c = row["code"]
            weight = report.holdings.at[c, "weight"]
            rows.append({"基金": data.NAMES[c], "个人权重": f"{weight:.2%}",
                         "模拟持仓权重": f"{row['held']:.2%}", "模拟目标权重": f"{row['target']:.2%}",
                         "个人减目标（百分点）": f"{100*(weight-row['target']):+.2f}"})
        _table(pd.DataFrame(rows))
        st.caption(f"按 {day} 各自账户权益计算。模拟目标对应独立跟踪账户的持仓与风险状态。")


def _snapshot(path):
    stat = path.stat()
    return closing_panel._read_snapshot(path, stat.st_mtime_ns, stat.st_size)


def _page():
    paths = quotes.available(runner.DEFAULT_CACHE_ROOT)
    notice = st.session_state.pop("asset_receipt", None)
    if notice:
        for key in ("asset_qty", "asset_price", "asset_fee", "asset_flow"):
            st.session_state.pop(key, None)
        st.success(notice)
    default = data.PERSONAL if data.database().is_file() else data.TRACKING if close_day.ledger().is_file() else data.DEMO
    left, right = st.columns([2, 1], vertical_alignment="bottom")
    source = left.segmented_control("资产来源", [data.PERSONAL, data.TRACKING, data.DEMO],
                                    default=None if "asset_source" in st.session_state else default,
                                    required=True, key="asset_source", persist_state="session")
    if source == data.TRACKING:
        records = closing.history(close_day.ledger())
        if not records:
            st.info("尚无封存记录。在「总览 → 收盘决策」确认模拟起点后，跟踪数据将出现在这里。")
            return
        dates = [r["date"] for r in reversed(records)]
        path = next((p for p in paths if p.stem == records[0]["snapshot"]), None)
        prices = None
        if path:
            try:
                prices = assets.prices_for(_snapshot(path), runner.DEFAULT_CACHE_ROOT)
            except close_day.ERRORS as exc:
                st.caption(f"原快照读取失败。仅显示封存数据。{exc}")
        st.caption("仅核算已封存的模拟成交与权益。收益和区间回撤按封存日计算，未封存日期不插值，不含分红。")
    else:
        if not paths:
            st.info("请在「总览 → 收盘决策」更新五只 ETF 的行情后再查看资产。")
            return
        personal = assets.load(data.database()) if source == data.PERSONAL else assets.Book()
        opening = personal.opening
        prices = assets.prices_for(_snapshot(paths[0]), runner.DEFAULT_CACHE_ROOT,
                                   start=opening["date"] if opening else None)
        if source == data.PERSONAL:
            if not opening:
                _create(personal, prices)
                return
            book = personal
            _journal(book, prices)
        else:
            book = data.demo(prices)
            st.caption("只读示例　·　60 个交易日前按预设权重将 10 万元折成整手持仓，余款留现金。期间不交易、不计分红，不写入账本。")
        dates = data.dates(prices.loc[book.opening["date"]:])
    if not dates:
        st.info("暂无可用估值日期。")
        return
    since = right.selectbox("分析起点（收盘后）", dates, key=f"asset_since_{source}")
    report = (analysis.tracked(records, since=since) if source == data.TRACKING
              else book.report(prices, since=since))
    _report(source, report, prices)
    if source == data.PERSONAL:
        _link_to_tracking(report, closing.history(close_day.ledger()))


def render():
    try:
        _page()
    except close_day.ERRORS as exc:
        st.warning(f"资产核算未完成。{exc}")
