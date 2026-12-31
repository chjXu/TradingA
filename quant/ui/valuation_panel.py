"""ETF 估值与建仓研究。切换视图和下载均只读取本地文件。"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .. import entry
from ..analytics import valuation
from ..data import closing
from ..report import valuation as report
from ..strategy.allocation import US
from . import charts, close_day, keys, presets, rebalance_data, valuation_day
from .dashboard import chart

VIEWS = ("折溢价总览", "净值与汇率", "建仓时机", "逐期复盘")


@st.cache_data(max_entries=4, show_spinner="正在核对净值配对和历史分位…")
def _market(choice, files):
    return valuation_day.load(choice, files)


@st.cache_data(max_entries=6, show_spinner=False)
def _compare(fund, options):
    return entry.compare(fund, **options)


def _table(rows):
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height="content")


def _metrics(labels):
    with st.container(horizontal=True):
        for title, value in labels:
            st.metric(title, value, border=True)


def _overview(market, fund):
    d = fund.overview
    st.subheader("五只 ETF 的折溢价")
    _table(report.board(market))
    st.caption("回到中位时假设单位净值不变。原策略规则只描述历史信号对仓位的限制。")
    st.markdown(f"**{d['name']}　·　决策日可见的滞后溢价与历史区间**")
    f = fund.frame
    fig = go.Figure()
    for key, name in (("low", "10% 分位"), ("high", "90% 分位")):
        fig.add_scatter(x=f.index, y=f[key], name=name, mode="lines", line=dict(width=1, color="#587898"),
                        fill="tonexty" if key == "high" else None, fillcolor="rgba(90,150,220,0.13)",
                        hovertemplate="%{y:.2%}<extra></extra>")
    for key, name, color in (("median", "历史中位", charts.COLORS[2]), ("premium", "观测折溢价", charts.COLORS[0])):
        fig.add_scatter(x=f.index, y=f[key], name=name, mode="lines", line=dict(color=color, width=2),
                        hovertemplate="%{y:.2%}<extra></extra>")
    charts._style(fig, 285).update_yaxes(tickformat=".1%")
    chart(fig)
    st.caption(report.NOTES[1])
    st.markdown("**最新同日配对　·　事后核对**")
    st.caption(report.NOTES[0])
    _table(report.pairs(market))


def _scenario(market, fund, rows):
    st.subheader("价格变化来自哪里")
    if fund.changes:
        _table(report.changes(fund))
    else:
        st.info("没有可核对的净值区间。")
    st.caption(report.NOTES[2])
    if fund.code in US:
        st.caption(market.meta["fx_note"] or f"美元兑人民币采集于 {market.meta['fx_fetched']}。")
    st.subheader("折溢价回落情景")
    st.caption(report.scenario_text(fund, rows))
    fig = go.Figure(go.Bar(x=[r["label"] for r in rows], y=[r["change"] for r in rows],
                           marker_color=[charts.LOSS if r["change"] < 0 else charts.GAIN for r in rows],
                           text=[f"{r['change']:+.2%}" for r in rows], textposition="auto",
                           hovertemplate="%{x}　%{text}<extra></extra>"))
    charts._style(fig, 212).update_yaxes(tickformat=".1%")
    chart(fig)
    _table(report.scenarios(rows))


def _timing(market, study, settings):
    st.subheader("相同预算下的建仓对照")
    st.caption(report.sample_text(study))
    st.write(report.NOTES[3])
    if not study.cases:
        st.info("没有匹配的完整区间。可切换为全部起点或缩短期限。")
        return
    _table(report.stats(study.summary))
    st.caption(report.NOTES[4])
    if study.settings["overlap"]:
        count, summary = entry.independent(study)
        st.markdown(f"**剔除重叠区间后　·　按时间顺序保留 {count} 期**")
        _table(report.stats(summary))
        if count < 20:
            st.caption("互不重叠的样本不足 20 期，请留意个别行情对统计的影响。")
    curves = pd.DataFrame([{name: c["runs"][name]["net"] for name in entry.METHODS}
                           for c in study.cases], index=pd.to_datetime([c["start"] for c in study.cases]))
    st.markdown("**各起点的期末收益　·　每个点都从现金重新开始**")
    chart(charts.line_chart(curves, height=270).update_traces(mode="markers", marker_size=5))
    if len(curves) < 20:
        st.info("样本少于 20 期，请结合逐期明细查看。")
    st.caption("切换「逐期复盘」可查看具体起点、逐笔成交与现金余额。")
    if st.checkbox("比较五只 ETF 的同类起点", key="valuation_cross"):
        results = {code: _compare(fund, settings) for code, fund in market.funds.items()}
        st.caption("表中为平均收益，各基金分别筛选起点，样本日期可能不同。")
        _table(report.cross(results))
        if settings["overlap"]:
            st.markdown("**剔除重叠区间后的平均收益**")
            _table(report.cross(results, independent=True))


def _case(fund, study):
    if not study.cases:
        st.info("当前条件没有可复盘区间。")
        return None
    options = {c["start"]: c for c in reversed(study.cases)}
    if st.session_state.get("valuation_start") not in options:
        st.session_state.pop("valuation_start", None)
    start = st.selectbox("选择建仓起点", list(options), key="valuation_start", width=330,
                         format_func=lambda s: f"{s} 至 {options[s]['end']}")
    case = options[start]
    st.write(report.case_text(case))
    _table(report.positions(case))
    chart(charts.line_chart(entry.path(fund, study, case), height=265))
    st.markdown("**模拟成交明细　·　金额单位为元**")
    if orders := report.tickets(case):
        _table(orders)
    else:
        st.info("该区间没有模拟成交。")
    st.caption(report.NOTES[4])
    return case


def _settings(fund, view):
    with st.expander("建仓实验与估值假设", expanded=view in VIEWS[1:]):
        with st.container(horizontal=True, vertical_alignment="bottom"):
            horizon = st.segmented_control("比较期限（交易日）", entry.HORIZONS, key="valuation_horizon",
                                           default=20, required=True)
            condition = st.selectbox("按起点信号筛选", entry.FILTERS, key="valuation_filter", width=185)
            independent = st.toggle("仅用不重叠区间", key="valuation_independent")
        with st.container(horizontal=True):
            cash = st.number_input("每期预算（元）", 100., 100_000_000., 100_000., 1000., key="valuation_cash")
            slip = st.number_input("买入滑点（基点）", 0., 100., 2., .5, key="valuation_slip")
        us = fund.code in US
        with st.container(horizontal=True):
            move = st.number_input("美元资产变化（%）" if us else "人民币净值变化（%）",
                                   -50., 50., 0., 1., key="valuation_move_us" if us else "valuation_move_cn")
            fx = st.number_input("美元兑人民币变化（%）", -50., 50., 0., .5,
                                 key="valuation_fx", disabled=not us)
            target = st.number_input("自定折溢价（%）", -50., 50., 0., .5, key="valuation_target")
        st.caption("估值情景只用于价格敏感性试算，不影响历史建仓结果。"
                   + ("美股组假设 100% 美元敞口，资产变化和汇率变化按乘法合并。" if us else "此基金直接输入人民币净值变化。"))
    return (dict(cash=cash, slip=slip, condition=condition, horizon=horizon, overlap=not independent),
            valuation.scenarios(fund, move/100, fx/100 if us else 0., target/100))


def _page():
    options = rebalance_data.sources()
    if not options:
        st.info("还没有可供估值的快照。请先在「总览 → 收盘决策」更新五只 ETF 行情。")
        return
    newest = max(options, key=lambda k: options[k].day)
    with st.container(horizontal=True, vertical_alignment="bottom"):
        kind = st.selectbox("估值行情", list(options), index=list(options).index(newest), key="valuation_source",
                            format_func=lambda k: f"{k} · {options[k].day}", width=260)
        code = st.selectbox("研究基金", close_day.CODES, key="valuation_code", width=285,
                            format_func=lambda k: f"{k}　{presets.ASSET_DEFAULT_NAMES[k]}")
        st.button("刷新本地数据", key="valuation_reload", icon=":material/refresh:")
    choice = options[kind]
    market = _market(choice, valuation_day.inputs(choice))
    fund = market.funds[code]
    d = fund.overview
    if choice.day != str(closing.closing_session().date()):
        st.warning("尚无最近收盘日行情，下方展示历史快照。")
    st.caption(f"收盘日 {d['day']}　·　信号观测日 {d['observed']}　·　按 3 个交易日延迟研究　·　"
               f"实际采集 {market.meta['fetched'][:19].replace('T',' ')}")
    _metrics([("观测折溢价", f"{d['premium']:+.2%}"), ("此前 252 对分位", f"{d['rank']:.1%}"),
              ("回到净值时价格变化", f"{d['parity']:+.2%}"), ("原策略规则", d["rule"])])
    st.caption(f"同日配对收盘价 {d['price']:.3f} 元，单位净值 {d['nav']:.4f} 元。"
               "回到净值的情景假设观测日净值不变。")
    if d["note"]:
        st.info(d["note"])
    view = st.segmented_control("估值内容", VIEWS, key="valuation_view", required=True,
                                default=VIEWS[0], label_visibility="collapsed")
    settings, rows = _settings(fund, view)
    study = _compare(fund, settings)
    case = None
    if view == VIEWS[0]:
        _overview(market, fund)
    elif view == VIEWS[1]:
        _scenario(market, fund, rows)
    elif view == VIEWS[2]:
        _timing(market, study, settings)
    else:
        case = _case(fund, study)
    page, package = report.export(market, fund, study, rows, case)
    stem = f"{code}_估值与建仓_{choice.day}_{settings['horizon']}日"
    with st.container(horizontal=True, vertical_alignment="center"):
        st.button("回放这只 ETF 的定投", key="valuation_savings", icon=":material/savings:",
                  on_click=st.session_state.update,
                  args=({keys.NAV: "定投", "savings_fund": code, "savings_market": kind, "savings_view": "定投对照"},))
        st.download_button("下载估值报告", page, stem+".html", "text/html", key="valuation_html", on_click="ignore")
        st.download_button("导出研究明细", package, stem+".zip", "application/zip", key="valuation_zip", on_click="ignore")
    st.caption(report.NOTES[5])


def render():
    try:
        _page()
    except close_day.ERRORS as exc:
        st.warning(f"本次估值研究未完成。{exc}")
