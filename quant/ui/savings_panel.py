"""定投研究和长期财务测算。两者共用起始月供，历史收益不自动用于推演。"""
from __future__ import annotations

import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .. import assets, savings
from ..analytics import wealth
from ..data import closing
from ..report import savings as report
from . import assets_data, charts, close_day, presets, rebalance_data, runner, valuation_day
from .dashboard import chart

VIEWS = ("定投对照", "逐月明细", "财富目标", "压力情景")
BASKET = "五只 ETF 组合"


@st.cache_data(max_entries=8, show_spinner="正在核对前一交易日信号与逐月现金流…")
def _history(source, inputs, weights, monthly, day, months, slip):
    market = valuation_day.load(source, inputs)
    return savings.compare(market, weights, monthly=monthly, day=day, months=months, slip=slip)


def _metrics(pairs):
    with st.container(horizontal=True):
        for name, value in pairs:
            st.metric(name, value, border=True)


def _table(rows):
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height="content")


def _download(title, data):
    page, bundle = data
    with st.container(horizontal=True, vertical_alignment="center"):
        st.download_button("下载离线报告", page, title+".html", "text/html", key="savings_html", on_click="ignore")
        st.download_button("导出计算明细", bundle, title+".zip", "application/zip", key="savings_zip", on_click="ignore")
        st.caption("仅在本机生成，包含所选金额和推演参数。")


def _comparison(study):
    s = study.settings
    st.subheader(f"同额入金　·　{s['periods']} 期")
    st.caption(f"{s['start']} 至 {s['end']}　·　累计投入 {study.summary[0]['deposits']:,.2f} 元。"
               "入金发生在当日开盘前，历史回放从零持仓开始。")
    _metrics([(r["method"]+"净损益", f"{r['profit']:+,.2f}") for r in study.summary])
    metric = st.segmented_control("对比指标", ["账户权益", "累计净损益", "回撤", "现金占比"],
                                  default="账户权益", required=True, key="savings_metric")
    curves = {}
    for name in savings.METHODS:
        frame = study.daily[name]
        curves[name] = {"账户权益": frame.equity, "累计净损益": frame.equity-frame.deposits,
                        "回撤": frame.drawdown, "现金占比": frame.cash/frame.equity}[metric]
    if metric == "账户权益":
        curves["累计本金"] = study.daily[savings.FIXED].deposits
    chart(charts.line_chart(pd.DataFrame(curves), percent=metric in ("回撤", "现金占比"), height=285))
    _table(report.performance(study))
    st.caption("年化资金收益按实际入金日期计算，不足一年留空。最大回撤基于剔除入金影响的净值。")
    st.markdown("**期末资金去向**")
    fig = go.Figure()
    for label, values, color in report.allocation(study):
        fig.add_bar(name=label, y=savings.METHODS, x=values, orientation="h", marker_color=color,
                    hovertemplate=label+"　%{x:,.2f} 元<extra></extra>")
    charts._style(fig, 192).update_layout(barmode="stack", hovermode="closest")
    fig.update_yaxes(autorange="reversed")
    chart(fig)
    st.write(list(report.history_notes(s))[1])


def _detail(study):
    with st.container(horizontal=True, vertical_alignment="bottom"):
        method = st.segmented_control("查看方式", savings.METHODS, default=savings.VALUE,
                                      required=True, key="savings_method")
        dates = sorted({r["date"] for r in study.records}, reverse=True)
        if st.session_state.get("savings_date") not in dates:
            st.session_state.pop("savings_date", None)
        day = st.selectbox("入金日", dates, key="savings_date", width=200)
    rows = [r for r in study.records if r["method"] == method and r["date"] == day]
    st.caption(f"计划日 {rows[0]['scheduled']}　·　决策日 {rows[0]['signal']}　·　实际入金日 {day}")
    _metrics([(label, report.amount(sum(r[field] for r in rows))) for field, label in
              (("payment", "当期入金"), ("paid", "买入支出"), ("pending", "暂缓余额"), ("loose", "可用余款"))])
    _table(report.tickets(study, method, day))
    st.caption("当期释放可以包括此前暂缓的资金。实际支出还可以使用此前未花完的余款。两类余额均计入现金。")
    st.markdown("**逐月入金和买入**")
    _table(report.periods(study, method))
    st.markdown(f"**期末持仓　·　{study.settings['end']}**")
    _table(report.positions(study, method))


def _replay(monthly, view):
    available = rebalance_data.sources()
    if not available:
        st.info("尚无 ETF 行情。请先在收盘决策页更新五只 ETF 行情，或切换到「财富目标」独立测算。")
        return
    if monthly <= 0:
        st.info("定投回放需要大于零的月供。财富目标允许仅靠初始资产推演。")
        return
    latest = max(available, key=lambda k: available[k].day)
    if st.session_state.get("savings_market") not in available:
        st.session_state.pop("savings_market", None)
    with st.container(horizontal=True, vertical_alignment="bottom"):
        kind = st.selectbox("估值行情", list(available), key="savings_market", width=245,
                            index=None if "savings_market" in st.session_state else list(available).index(latest),
                            format_func=lambda k: f"{k} · {available[k].day}")
        fund = st.selectbox("定投标的", [BASKET, *close_day.CODES], key="savings_fund", width=265,
                            format_func=lambda c: c if c == BASKET else f"{c}　{presets.ASSET_DEFAULT_NAMES[c]}")
        periods = st.segmented_control("回放期数", [6, 12, 0], required=True, default=0,
                                       format_func=lambda n: f"近 {n} 期" if n else "全部", key="savings_periods")
    with st.container(horizontal=True, vertical_alignment="bottom"):
        day = st.number_input("每月入金日", 1, 28, 10, key="savings_day", width=160)
        slip = st.number_input("滑点（基点）", 0., 100., 2., .5, key="savings_slip", width=160)
        custom = fund == BASKET and st.checkbox("调整分配比例", key="savings_custom")
    weights = presets.ASSET_DEFAULT_WEIGHTS.copy() if fund == BASKET else {fund: 1.}
    if custom:
        with st.container(horizontal=True):
            units = {c: st.number_input(f"{c} 份数", 0, 1000, round(w*100), key=f"savings_weight_{c}")
                     for c, w in weights.items()}
        if not sum(units.values()):
            st.info("请为至少一只 ETF 指定正的份数。")
            return
        weights = {c: v/sum(units.values()) for c, v in units.items() if v}
    st.caption("每期分配　"+"　·　".join(f"{c} {w:.1%}" for c, w in weights.items())+"。休市顺延。")
    source = available[kind]
    if source.day != str(closing.closing_session().date()):
        st.warning(f"本地行情截至 {source.day}，以下仅为历史回放。")
    study = _history(source, valuation_day.inputs(source), weights, monthly, day, periods, slip)
    if view == VIEWS[0]:
        _comparison(study)
    else:
        _detail(study)
    with st.expander("数据与计算口径"):
        for line in report.history_notes(study.settings):
            st.write(line)
        st.caption(f"行情版本 {study.settings['market']['key']}。各标的从共同具备历史分位后开始回放。")
    _download(f"ETF定投_{source.day}_{fund}", report.history_export(study))


def _initial():
    if not st.checkbox("用个人账本最新估值作为起点", key="savings_personal"):
        initial = st.number_input("初始资产（元）", 0., 1e10, 0., 10000., key="savings_initial")
        return initial, "手动输入"
    book = assets.load(assets_data.database())
    options = rebalance_data.sources()
    if not book.opening or not options:
        st.info("尚无个人期初持仓或可用行情。取消勾选即可手动填写初始资产。")
        return None, None
    source = max(options.values(), key=lambda v: (v.day, v.kind == rebalance_data.LOCAL))
    snapshot, _ = rebalance_data.load_market(source)
    statement, _ = rebalance_data.portfolio(snapshot, book, runner.DEFAULT_CACHE_ROOT)
    value = float(statement.daily.equity.iloc[-1])
    if book.revision != assets.load(assets_data.database()).revision:
        st.warning("个人账本已更新，请重新载入估值。")
        return None, None
    if source.day != str(closing.closing_session().date()):
        st.warning("个人账本使用的是历史收盘行情，请核对估值日。")
    st.caption(f"按 {source.day} 的{source.kind}估值 {value:,.2f} 元。仅带入总额，"
               "未登记的流水不计入，不复制持仓或修改账本。")
    return value, f"个人账本第 {book.revision} 版，按 {source.day} 的{source.kind}估值"


def _goal(monthly, view):
    initial, source = _initial()
    if initial is None:
        return
    with st.container(horizontal=True):
        goal = st.number_input("目标金额（今天的购买力，元）", 1., 1e11, 1e6, 10000., key="savings_goal")
        years = st.number_input("规划年限", 1, 50, 15, key="savings_years")
        annual = st.number_input("年收益假设（%）", -30., 30., 5., .5, key="savings_rate")
    with st.container(horizontal=True):
        inflation = st.number_input("年通胀（%）", -5., 20., 2., .5, key="savings_inflation")
        step = st.number_input("月供年增幅（%）", 0., 20., 0., .5, key="savings_step")
        shock = st.number_input("一次下跌幅度（%）", 0., 95., 25., 5., key="savings_shock")
    plan = wealth.Plan(monthly, initial, years, goal, annual/100, inflation/100, step/100, shock/100)
    result = wealth.project(plan)
    result["initial_source"] = source
    base = result["scenarios"][0]
    st.caption("按月末入金和扣费后有效年率推演。收益率为独立假设，不引用历史回放结果。")
    _metrics([("期末名义资产", report.amount(base["total"])), ("折合今天购买力", report.amount(base["real"])),
              ("所需起始月供", report.required(base["payment"])), ("购买力差额", f"{base['gap']:+,.2f}")])
    if view == VIEWS[2]:
        st.subheader("基准情景 · 资产与目标")
        st.write(f"维持今天 {goal:,.0f} 元的购买力，{years} 年后需要 **{base['target']:,.2f} 元**。"
                 + ("基准情景期末达到目标。" if base["achieved"] else
                    f"按此假设，起始月供还差 **{report.required(base['payment']-monthly)} 元**。"))
        if base["first"] is not None:
            when = f"第 {base['first']} 个月末" if base["first"] else "规划起点"
            st.caption(f"首次达到目标购买力的时间为{when}。是否达标仍按期末购买力判断。")
        adjusted = math.ceil(base["payment"]*100-1e-7)/100
        if 0 < adjusted <= 1e7 and adjusted != monthly:
            st.button(f"按月供 {adjusted:,.2f} 元回放定投", key="savings_apply", icon=":material/arrow_forward:",
                      on_click=st.session_state.update, args=({"savings_view": VIEWS[0], "savings_monthly": adjusted},),
                      help="仅替换本次试算的月供。历史对照从零开始，每月等额入金，不套用未来收益和递增假设。")
        df = pd.DataFrame(result["paths"][base["name"]]).set_index("month")
        fig = charts.line_chart(df[["total", "deposits", "target"]].rename(columns={
            "total": "名义资产", "deposits": "累计本金", "target": "目标随通胀变化"}), percent=False, height=290)
        fig.update_xaxes(title="经过月数")
        chart(fig)
        _table(report.annual(result, base["name"]))
    else:
        st.subheader("不同情景下的期末购买力")
        cases = result["scenarios"]
        fig = go.Figure(go.Bar(y=[r["name"] for r in cases], x=[r["real"] for r in cases],
                               orientation="h", marker_color=[charts.COLORS[0] if r["achieved"] else charts.COLORS[1]
                               for r in cases], hovertemplate="%{y}　%{x:,.2f} 元<extra></extra>"))
        charts._style(fig, 315).update_yaxes(autorange="reversed")
        fig.update_layout(hovermode="closest")
        fig.add_vline(x=goal, line_dash="dash", line_color=charts.COLORS[2], annotation_text="目标")
        chart(fig)
        _table(report.scenarios(result))
        st.caption(list(report.goal_notes(result))[2])
    with st.expander("测算口径"):
        for line in report.goal_notes(result):
            st.write(line)
    _download(f"长期财富规划_{years}年", report.goal_export(result))
    st.caption("独立情景试算，不代表收益承诺或达标概率。")


def render():
    try:
        with st.container(horizontal=True, vertical_alignment="bottom"):
            view = st.segmented_control("定投与规划", VIEWS, key="savings_view", required=True,
                                        default=None if "savings_view" in st.session_state else VIEWS[0])
            monthly = st.number_input("起始月供（元）", 0., 1e7, 3000., 500., key="savings_monthly", width=190)
        # 只保留此次未挂载的另一组表单值，避免覆盖当前控件事件。
        goal_fields = ("personal", "initial", "goal", "years", "rate", "inflation", "step", "shock")
        history_fields = ("market", "fund", "periods", "day", "slip", "custom", *("weight_"+c for c in close_day.CODES))
        for field in goal_fields if view in VIEWS[:2] else history_fields:
            key = "savings_"+field
            if key in st.session_state:
                st.session_state[key] = st.session_state[key]
        if view in VIEWS[:2]:
            _replay(monthly, view)
        else:
            _goal(monthly, view)
    except close_day.ERRORS as exc:
        st.warning(f"本次定投或规划测算未完成。{exc}")
