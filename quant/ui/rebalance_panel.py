"""个人再平衡中心。页面只读本地收盘数据和个人账本。"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .. import assets
from ..analytics import allocation as alloc
from ..data import closing as quotes
from ..portfolio.cost import CostModel
from ..report import rebalance as report
from ..strategy.allocation import US
from . import assets_data, charts, close_day, keys, presets, rebalance_data as data, runner
from .dashboard import chart

VIEWS = ("配置对比", "调仓清单", "风险与压力", "历史压力")
SHORT = {"159655": "标普 500", "159659": "纳指 100", "159509": "纳指科技",
         "159687": "亚太精选", "159545": "港股红利低波"}


@st.cache_data(max_entries=4, show_spinner=False)
def _market(selected):
    return data.load_market(selected)


def _settings():
    codes = close_day.CODES
    with st.expander("配置约束、风险预算与交易成本"):
        a, b, c = st.columns(3)
        cash = a.number_input("最低现金（%）", 0, 100, 10, key="balance_cash")
        single = b.number_input("单只上限（%）", 1, 100, 35, key="balance_single")
        us = c.number_input("三只美股 ETF 合计上限（%）", 0, 100, 55, key="balance_us")
        vol = a.number_input("年化波动上限（%）", 1, 100, 15, key="balance_vol")
        band = b.number_input("调仓偏离带（百分点）", 0., 20., 2., .5, key="balance_band")
        market = c.toggle("叠加收盘风控", value=True, key="balance_market",
                          help="叠加市场强弱、VIX、个人净值回撤和滞后溢价限制。")
        st.markdown("**风险预算份数**")
        budgets = {code: col.number_input(SHORT[code], 1, 100, 20, key="balance_budget_"+code)
                   for code, col in zip(codes, st.columns(len(codes)))}
        st.caption("各份数按合计数归一化。相同份数代表等风险贡献目标，仅用于风险预算方案。")
        custom = None
        if st.checkbox("加入自定比例方案", key="balance_custom"):
            custom = {c: col.number_input(SHORT[c]+"（%）", 0., 100.,
                      100*presets.ASSET_DEFAULT_WEIGHTS[c], .5, key="balance_target_"+c)/100
                      for c, col in zip(codes, st.columns(len(codes)))}
            st.caption(f"原始合计 {sum(custom.values()):.1%}，不足 100% 的部分留作现金。自定比例也接受限额检查。")
        st.markdown("**试算费率**")
        a, b, c, d = st.columns(4)
        rate = a.number_input("佣金（万分之）", 0., 50., 2.5, .1, key="balance_rate")
        minimum = b.number_input("单笔最低佣金（元）", 0., 100., 5., .5, key="balance_min")
        transfer = c.number_input("过户费（万分之）", 0., 10., .1, .1, key="balance_transfer")
        slip = d.number_input("滑点（基点）", 0., 100., 2., .5, key="balance_slip")
        st.caption("按本项目 ETF 成本模型估算。佣金设为零时不收最低佣金。")
    cost = CostModel(commission_rate=rate/10000, commission_min=minimum,
                     transfer_fee_rate=transfer/10000, slippage_bps=slip)
    return dict(cash=cash/100, single=single/100, us=us/100, volatility=vol/100, band=band/100,
                market=market), dict(cost=cost, custom=custom, budgets=budgets)


def _table(rows):
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height="content")


def _metrics(items):
    with st.container(horizontal=True):
        for label, value in items:
            st.metric(label, value, border=True)


def _compare(doc, active):
    with st.container(key="desk_card_balance_allocation", gap="small"):
        st.markdown(f"**当前持仓与{active['name']}**")
        funds = active["positions"]
        names = [SHORT[x["code"]] for x in funds]+["现金"]
        fig = go.Figure()
        for field, label, color in (("held", "当前", "#839bb4"), ("target", "约束目标", charts.COLORS[1]),
                                    ("weight", "整手试算后", charts.COLORS[0])):
            w = [x[field] for x in funds]
            fig.add_bar(x=names, y=w+[max(0., 1-sum(w))], name=label, marker_color=color,
                        hovertemplate="%{y:.2%}<extra></extra>")
        charts._style(fig, 264).update_layout(barmode="group", bargap=.3)
        fig.update_yaxes(tickformat=".0%", rangemode="tozero")
        chart(fig)
        st.caption(f"最大单只偏离从 {active['original_drift']*100:.2f} 降至 {active['drift']*100:.2f} 个百分点。"
                   if active["drift"] < active["original_drift"] else
                   f"试算后最大单只偏离 {active['drift']*100:.2f} 个百分点。")
    st.markdown("**同一账户与行情下的方案对比**")
    _table(report.comparison(doc))
    st.caption("年化波动包含现金。持仓部分波动剔除现金，按各基金在持仓中的占比计算，便于区分仓位和配置的影响。"
               "双边换手按买卖成交额之和除以原权益计算。")
    st.markdown("**目标偏离与约束**")
    _table(report.positions(doc, active))
    st.caption("待调百分点为约束目标减当前权重。基础配比沿用项目的五只 ETF 权重。"
               "最小方差在可用仓位内求解，受溢价限制的资金不分给其他标的。")


def _orders(doc, active):
    orders = active["orders"]
    def amount(side):
        return sum(o["gross"] for o in orders if o["side"] == side)
    _metrics([("预计卖出额", f"{amount('sell'):,.2f}"), ("预计买入额", f"{amount('buy'):,.2f}"),
              ("费用及滑点", f"{active['cost']:,.2f}"), ("试算后现金", f"{active['cash']:,.2f}")])
    st.markdown("**先卖后买　·　按收盘价试算**")
    if orders:
        _table(report.tickets(active))
    else:
        st.info("该方案没有模拟委托。")
    st.caption(f"起始现金 {doc['cash']:,.2f} 元　·　显性费用 {active['fees']:,.2f} 元　·　"
               f"滑点 {active['slippage']:,.2f} 元　·　试算后权益 {active['equity']:,.2f} 元。"
               "滑点已计入成交价。假设当前份额均可卖出，卖出回款可当次使用。")
    st.markdown("**调仓前后份额**")
    _table(report.positions(doc, active))


def _risk(doc, active, shocks):
    st.markdown("**风险贡献占比**")
    _table(report.risk_rows(doc, active))
    st.caption("贡献按各基金与组合的协方差计算，允许负值，空仓时不显示。预算只约束风险预算方案的初配。"
               "溢价限制、仓位上限和整手取整会使实际贡献偏离预算。")
    names = [SHORT[f["code"]] for f in doc["funds"]]
    fig = charts.heatmap(doc["correlation"], names, names, percent=False)
    fig.update_traces(zmin=-1, zmax=1)
    st.markdown(f"**近 {doc['limits']['window']} 个交易日的收益相关性**")
    chart(fig)
    st.markdown("**同一价格冲击下的方案损益（元）**")
    _table(report.scenarios(doc, shocks))
    st.caption("价格冲击仅作用于调仓后的持仓。净损益包含本次调仓成本，现金不计息。")


def _shocks():
    groups = (("三只美股 ETF", US, -10), ("亚太精选", ("159687",), -5), ("港股红利低波", ("159545",), -5))
    shocks = {}
    with st.expander("设置压力测试情景"):
        for col, (label, codes, initial) in zip(st.columns(3), groups):
            pct = col.slider(label, -40, 40, initial, format="%d%%", key="balance_shock_"+label)
            shocks.update({c: pct/100 for c in codes})
    return {c: shocks[c] for c in close_day.CODES}


def _results(doc, snapshot):
    base = doc["plans"][0]
    _metrics([("账户权益（元）", f"{doc['equity']:,.2f}"), ("当前投资仓位", f"{base['exposure']:.2%}"),
              ("当前年化波动", f"{base['volatility']:.2%}"), ("有效仓位上限", f"{doc['ceiling']:.1%}")])
    st.caption(report.constraints(doc))
    if base["issues"]:
        st.info(f"当前持仓超出以下试算限制　·　{'、'.join(base['issues'])}。")
    if not doc["limits"]["market"]:
        st.warning("收盘风控已关闭。本次试算未叠加市场强弱、VIX、账户回撤和溢价限制。")
    plans = {p["name"]: p for p in doc["plans"]}
    with st.container(horizontal=True, vertical_alignment="bottom"):
        name = st.selectbox("查看方案", list(plans), index=list(plans).index(alloc.BUDGET),
                            key="balance_plan", width=200)
        view = st.segmented_control("试算内容", VIEWS, required=True, key="balance_view",
                                    default=None if "balance_view" in st.session_state else VIEWS[0])
    active = plans[name]
    if active["retry"] < 0:
        st.warning("未找到满足整手、成本和限额要求的方案，已保留原持仓。")
    elif active["retry"] > 0:
        st.caption("偏离带内维持原仓位会超限，已取消偏离带并按扣费后权益重新取整。")
    if view == VIEWS[3]:
        from . import stress_panel
        stress_panel.render(doc, snapshot, active)
        return
    if view == VIEWS[0]:
        _compare(doc, active)
    elif view == VIEWS[1]:
        _orders(doc, active)
    shocks = _shocks()
    if view == VIEWS[2]:
        st.caption(f"价格冲击　·　美股 {shocks['159655']:+.0%}　·　亚太 {shocks['159687']:+.0%}　·　"
                   f"港股红利 {shocks['159545']:+.0%}")
        _risk(doc, active, shocks)
    with st.expander("数据、算法与试算假设"):
        for text in report.assumptions(doc):
            st.write(text)
        st.caption(f"行情版本 {doc['snapshot']}　·　采集 {doc['fetched']}")
    page, package = report.export(doc, name, shocks)
    title = f"{doc['source']}_再平衡_{doc['date']}"
    with st.container(horizontal=True, vertical_alignment="center"):
        st.download_button("下载试算报告", page, title+".html", "text/html", on_click="ignore",
                           icon=":material/download:")
        st.download_button("导出方案明细", package, title+".zip", "application/zip", on_click="ignore",
                           icon=":material/download:")
        st.caption("包含当前来源的持仓和资金明细。只在本地试算，不修改账本或发送委托。")


def _page():
    available = data.sources()
    if not available:
        st.info("暂无估值行情。请在「总览 → 收盘决策」更新五只 ETF 行情后再试。")
        return
    default = assets_data.PERSONAL if assets_data.database().is_file() else assets_data.DEMO
    latest = max(available, key=lambda k: available[k].day)
    with st.container(horizontal=True, vertical_alignment="bottom"):
        source = st.segmented_control("持仓来源", [assets_data.PERSONAL, assets_data.DEMO], required=True,
            default=None if "balance_source" in st.session_state else default, key="balance_source")
        selected = st.selectbox("估值行情", list(available), index=list(available).index(latest),
            format_func=lambda k: f"{k} · {available[k].day}", key="balance_market_source", width=265)
        window = st.segmented_control("估计窗口", [20, 60, 120], format_func=lambda n: f"{n} 日",
                                      required=True, default=60, key="balance_window")
    book = assets.load(assets_data.database()) if source == assets_data.PERSONAL else None
    if book is not None and not book.opening:
        st.info("尚无个人期初持仓。请在资产页完成登记，或选择示例组合。")
        st.button("登记个人持仓", key="balance_register", on_click=st.session_state.update,
                  args=({keys.NAV: "资产", "asset_source": assets_data.PERSONAL},))
        return
    choice = available[selected]
    with st.spinner("正在核对本地收盘凭证和账户份额…"):
        snapshot, env = _market(choice)
        statement, prices = data.portfolio(snapshot, book, runner.DEFAULT_CACHE_ROOT)
    if book:
        date = (book.entries or [book.opening])[-1]["date"]
        st.caption(f"个人账本最近登记 {date}　·　行情 {choice.day}　·　未登记的交易和资金变化未计入。")
    else:
        st.info("只读示例组合，按项目预设比例从 60 个交易日前的 10 万元模拟资金起步。")
    if selected == data.SEALED:
        st.caption("使用前向凭证中五只权益 ETF 的价格重新估值。未使用三组模拟持仓，不覆盖个人行情。")
    if choice.day != str(quotes.closing_session().date()):
        st.warning("所选行情已过期，以下仅为历史试算。")
    params, options = _settings()
    doc = data.calculate(choice, snapshot, env, book, statement, prices,
                         limits=alloc.Limits(window=window, **params), **options)
    _results(doc, snapshot)


def render():
    try:
        _page()
    except close_day.ERRORS as exc:
        st.warning(f"再平衡试算未完成。{exc}")
