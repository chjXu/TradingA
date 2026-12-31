"""在再平衡页复用当前整手方案和估值快照，切换压力区间不会产生订单。"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ..analytics import stress
from ..report import stress as report
from . import charts, close_day, stress_day
from .dashboard import chart


@st.cache_data(scope="session", max_entries=4, show_spinner=False)
def _scan(doc, snap, source, horizon):
    return stress_day.study(doc, snap, source, horizon)


def _table(rows):
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height="content")


def _paths(sample, d, paths):
    selected = d["selected"]
    fig = go.Figure()
    tags = sample.timeline.loc[paths.index]
    dates = paths.index.strftime("%m-%d")
    for name, color in ((stress.BASE, "#8EA9D0"), (selected, charts.COLORS[0])):
        fig.add_scatter(x=dates, y=paths[name], name=name, mode="lines+markers",
                        line=dict(width=2.5, color=color), marker=dict(size=6),
                        hovertemplate="%{y:+,.2f} 元<extra></extra>")
        if selected == stress.BASE:
            break
    if paths[[stress.BASE, selected]].min().min() <= -d["threshold"]*.6:
        fig.add_hline(y=-d["threshold"], line_color=charts.GAIN, line_dash="dot",
                      annotation_text="亏损线", annotation_position="top left")
    charts._style(fig, 275)
    fig.update_xaxes(type="category", nticks=10)
    fig.update_yaxes(tickformat=",.0f", rangemode="tozero")
    chart(fig)
    changes = tags.state[tags.state.ne(tags.state.shift())]
    st.caption("宏观状态变化　"+"　→　".join(f"{day:%m-%d} {state}" for day, state in changes.items()))
    with st.expander("逐日核对损益与宏观条件"):
        _table(report.trace(sample, d, paths))


def _attribution(d):
    st.subheader("损益差来自哪里")
    items = report.decompose(d)
    fig = go.Figure(go.Waterfall(
        x=[k for k, _ in items]+["净差额"], y=[v for _, v in items]+[0],
        measure=["relative"]*3+["total"], connector=dict(line=dict(color="#7691AB")),
        increasing=dict(marker_color=charts.COLORS[0]), decreasing=dict(marker_color=charts.GAIN),
        totals=dict(marker_color=charts.COLORS[1]), textposition="auto",
        text=[report.money(v) for _, v in items]+[report.money(d["delta"])],
        hovertemplate="%{x}　%{text} 元<extra></extra>"))
    charts._style(fig, 232)
    fig.update_layout(showlegend=False, hovermode="closest")
    chart(fig)
    st.caption("先保留当前基金配比，只改变投入金额，再替换为方案配比。基金贡献未扣调仓费用和滑点，净差额已扣。")
    _table(report.funds(d))


def _controls(sample, selected):
    with st.container(horizontal=True, vertical_alignment="bottom"):
        counts = sample.filters.sum()
        options = list(counts.index)
        if st.session_state.get("stress_condition", stress.ALL) not in options:
            st.session_state.pop("stress_condition", None)
        condition = st.selectbox("起点宏观条件", options, key="stress_condition", width=230,
                                 format_func=lambda label: f"{label} · {counts[label]} 期")
        modes = ["当前持仓最差", "所选方案最差", "按日期查看"]
        mode = st.segmented_control("取样方式", modes, key="stress_mode", default=modes[0], required=True)
    starts = stress.ordered(sample, condition, selected if mode == modes[1] else stress.BASE)
    if not len(starts):
        st.info("当前条件下没有完整样本，请选择其他起点条件。")
        return None
    if mode == modes[2]:
        dates = {str(t.date()): str(sample.windows.at[t, "end"].date()) for t in starts.sort_values(ascending=False)}
        if st.session_state.get("stress_start") not in dates:
            st.session_state.pop("stress_start", None)
        day = st.selectbox("历史区间", list(dates), key="stress_start", width=310,
                           format_func=lambda day: f"{day} 至 {dates[day]}")
    else:
        day = starts[0]
    return condition, day


def _page(doc, snapshot, active):
    selected = active["name"]
    if active["retry"] < 0:
        st.info("该方案没有形成可用持仓，请切换其他方案进行历史压力测试。")
        return
    st.subheader("如果这段行情再次出现")
    st.caption("用本次估值的份额和现金回放历史涨跌。只在起点扣一次调仓成本，区间内保持份额不变。"
               "所有金额以元计，结果不代表当时的账户业绩。")
    with st.container(horizontal=True, vertical_alignment="bottom"):
        horizon = st.segmented_control("冲击天数（交易日）", stress.HORIZONS, key="stress_horizon",
                                       default=5, required=True)
        limit = st.number_input("期末亏损线（占期初权益 %）", .1, 100., 5., .5, key="stress_limit", width=210)
        st.caption(f"损失达到 {doc['equity']*limit/100:,.2f} 元计为触线")
    sample = _scan(doc, snapshot, stress_day.companion(doc["date"]), horizon)
    if sample.note:
        st.info(sample.note)
    control = _controls(sample, selected)
    if not control:
        return
    condition, start = control
    d, paths = stress.detail(sample, selected, condition=condition, start=start, limit=limit/100)
    st.markdown(f"**{report.headline(d)}**")
    with st.container(horizontal=True):
        for label, value in report.metrics(d):
            st.metric(label, value, border=True)
    _paths(sample, d, paths)
    if selected != stress.BASE:
        _attribution(d)
    else:
        _table(report.funds(d))
    st.subheader("同段比较与各方案最差表现")
    st.caption(f"起点条件「{condition}」共 {d['samples']} 个区间，完整样本 {d['total']} 个，"
               f"剔除 {d['skipped']} 个缺口。各方案最差区间可能不同。滚动窗口会重叠，触线次数不能当作未来概率。")
    _table(report.plans(d))
    if not d["tail"]:
        st.caption("样本不足 20 期，隐藏最差 5% 均值。")
    st.markdown("**当前持仓表现最弱的互不重叠区间**")
    _table(report.examples(sample, d))
    if d["groups"]:
        st.subheader("触线区间的起点状态")
        st.write(report.coverage(d))
        st.caption(report.GROUP_NOTE)
        _table(report.groups(d))
    with st.expander("回放口径与来源"):
        for line in report.notes(d):
            st.write(line)
    page, package = report.export(sample, d, paths)
    stem = f"{doc['source']}_历史压力_{doc['date']}_{selected}_{horizon}日_{d['start']}"
    with st.container(horizontal=True, vertical_alignment="center"):
        st.download_button("下载压力报告", page, stem+".html", "text/html", key="stress_html", on_click="ignore")
        st.download_button("导出压力明细", package, stem+".zip", "application/zip", key="stress_zip", on_click="ignore")
        st.caption("包含组合市值及损益明细，仅在本机生成。")


def render(doc, snapshot, active):
    try:
        _page(doc, snapshot, active)
    except close_day.ERRORS as exc:
        st.warning(f"本次历史压力回放未完成。{exc}")
