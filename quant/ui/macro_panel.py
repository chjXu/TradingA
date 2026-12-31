"""跨市场观察与策略对照。打开页面仅读取本地快照。"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .. import macro as lab
from ..analytics import macro as analysis
from ..data import closing, macro
from ..report import macro as report
from . import charts, close_day, keys, macro_day as jobs, presets, rebalance_data, runner
from .dashboard import chart
from .research_panel import _metrics

VIEWS = ("市场监测", "ETF 联动", "策略对照", "数据核对")


@st.cache_data(max_entries=6, show_spinner=False)
def _read(path, modified, size):
    snap = jobs.read(path)
    result = analysis.monitor(snap)
    return snap, result, analysis.summary(snap, result)


def _source(path):
    stat = path.stat()
    return path, stat.st_mtime_ns, stat.st_size


def _score(doc):
    return "—" if doc["score"] is None else f"{doc['score']:.0f} / {len(analysis.RULES)}"


def companion(day, key):
    path = macro.latest(runner.DEFAULT_CACHE_ROOT, day)
    if not path:
        return
    try:
        _, _, doc = _read(*_source(path))
        signals = "、".join(doc["triggers"]) or ("资料不足" if doc["missing"] else "暂无触发")
        with st.container(horizontal=True, vertical_alignment="center"):
            st.badge(f"跨市场 · {doc['state']}　{_score(doc)}", color=_color(doc))
            st.caption(f"{signals}　·　独立监测，采集于 {doc['fetched'][:16].replace('T',' ')}")
            st.button("宏观监测", key=key, icon=":material/public:", on_click=st.session_state.update,
                      args=({keys.NAV: "宏观", "macro_day": doc["day"]},))
    except close_day.ERRORS:
        st.caption("当期宏观快照未通过校验，请在宏观页核对。")


def _color(doc):
    return {"常态": "green", "关注": "orange", "高压": "red"}.get(doc["state"], "gray")


def _table(rows):
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def _market(doc, result):
    data = result.daily.tail(60)
    colors = {"高压": "#FF717B", "关注": "#EEB369", "常态": "#2DD4BF", analysis.UNAVAILABLE: "#8999A7"}
    st.subheader("近 60 个交易日的压力变化")
    labels = [f"{state} · {int(n)} 项" if pd.notna(n) else state
              for state, n in zip(data.state, data["count"], strict=True)]
    fig = go.Figure(go.Bar(x=data.index.strftime("%Y-%m-%d"), y=data["count"].fillna(0).clip(lower=.12),
                           marker_color=data.state.map(colors), text=labels, textposition="none",
                           hovertemplate="%{x}　%{text}<extra></extra>"))
    charts._style(fig, 190)
    fig.update_xaxes(type="category", nticks=6)
    fig.update_yaxes(range=[0, 6.2], dtick=2)
    chart(fig)
    st.caption("青色为常态，橙色为关注，红色为高压，灰色为资料不足。每组条件最多计一次。")
    _table(report.flag_rows(doc))
    st.subheader("跨市场行情")
    _table(report.market_rows(doc))
    if result.aligned:
        key = st.selectbox("查看历史走势", list(result.aligned), format_func=macro.NAMES.get,
                           key="macro_indicator")
        item = result.aligned[key]
        name = f"{macro.NAMES[key]}（{macro.MARKETS[key].unit}）"
        chart(charts.line_chart(item.value.where(item.valid).rename(name).to_frame(),
                                percent=False, height=215))
    st.subheader("经济背景")
    st.caption("按采集时可见的最新版本展示。月度指标可能修订，以下数据均不进入历史信号。")
    _table(report.context_rows(doc))


@st.cache_data(max_entries=3, show_spinner=False)
def _etf(choice):
    return rebalance_data.load_market(choice)


@st.cache_data(max_entries=3, show_spinner="正在用相同费用与成交规则复算两组策略…")
def _replay(source, choice):
    snap, _, _ = _read(*source)
    return lab.study(snap, *_etf(choice))


def _link(snap, choice):
    window = st.segmented_control("境内交易日窗口", [20, 60, 120], default=60, required=True,
                                  key="macro_window")
    etf, _ = _etf(choice)
    study = jobs.links(snap, etf, window)
    corr, counts = study["corr"], study["counts"]
    if corr.empty:
        st.info("暂无可供分析的境外市场日线。")
        return
    fund = st.selectbox("重点观察", list(corr.columns), key="macro_fund",
                        format_func=lambda c: f"{c}　{presets.ASSET_DEFAULT_NAMES.get(c, '')}")
    values = corr[fund].dropna()
    if not values.empty:
        key = values.abs().idxmax()
        st.write(f"近 {window} 日与 {fund} 相关系数绝对值最高的是 **{macro.NAMES[key]}**，"
                 f"相关系数 **{values[key]:+.2f}**，共 {counts[key]} 个有效区间。")
    st.caption("将 ETF 日收益与同一区间内已知的外部变动配对。重复报价日不计入样本，"
               "有效区间不足窗口一半或不足 12 期、波动为零时留空。相关性无法说明因果。")
    labels = [f"{macro.NAMES[k]} · {counts[k]} 期" for k in corr.index]
    chart(charts.heatmap(corr, list(corr.columns), labels, percent=False).update_traces(zmin=-1, zmax=1))
    csv = pd.DataFrame(report.corr_rows(study)).to_csv(index=False)
    st.download_button("下载联动矩阵", csv.encode("utf-8-sig"), f"ETF联动_{choice.day}_{window}日.csv",
                       "text/csv", key="macro_links", on_click="ignore")
    st.subheader(f"条件触发后 · {fund} 次日表现")
    st.caption(report.IMPACT_NOTE)
    _table(report.impact_rows(study, fund))
    st.button("查看这只 ETF 的估值与建仓时机", key="macro_valuation", icon=":material/price_check:",
              on_click=st.session_state.update, args=({keys.NAV: "估值", "valuation_code": fund},),
              help="跳转到估值页的最新可用行情，请核对估值日期。")
    return study


def _comparison(source, snap, choice):
    st.caption(report.NOTES[2])
    meta, nav = _replay(source, choice)
    st.write(report.comparison_text(meta))
    _table(report.comparisons(meta))
    st.subheader("累计收益对照 · 2 基点滑点")
    chart(charts.line_chart(nav-1))
    st.subheader("分段检验")
    _table(report.periods(meta))
    st.subheader("不同压力状态下的下一交易日表现")
    _table(report.grouped(meta))
    st.caption(report.NOTES[3])
    return dict(meta=meta, nav=nav, **jobs.links(snap, _etf(choice)[0]))


def _provider(doc):
    sources = {"us2": "美国财政部", "us10": "美国财政部", "vix": "Cboe", "effr": "纽约联储",
               "jobs": "美国劳工统计局", "cpi": "美国劳工统计局"}
    items = {**doc["levels"], **doc["background"]}
    rows = []
    for key, name in macro.NAMES.items():
        item = items.get(key, {})
        rows.append({"指标": name, "来源": sources.get(key, "Yahoo Finance"),
                     "最近观测": item.get("observed", "—"), "采集时间": doc["updated"].get(key, "—"),
                     "异常": doc["errors"].get(key, "—")})
    _table(rows)
    for note in report.NOTES:
        st.write(note)


def _display(source, view, latest):
    snap, result, doc = _read(*source)
    with st.container(horizontal=True, vertical_alignment="center"):
        st.badge(doc["state"], color=_color(doc))
        tag = "　·　事后回看" if doc["fetched"][:10] > doc["day"] else ""
        st.caption(f"境内收盘日 {doc['day']}　·　采集于 {doc['fetched'][:19].replace('T',' ')}{tag}")
    if latest and snap.day < closing.closing_session():
        st.warning("尚无最近收盘日的宏观快照。下方展示上次留存的历史数据。")
    if doc["missing"]:
        st.warning("以下条件资料不足，暂停综合判断。"+"、".join(doc["missing"]))
    if not jobs.complete(doc):
        st.warning("部分指标缺失、过期或沿用缓存，请查看「数据核对」。")
    spread = "—" if doc["spread"] is None else f"{doc['spread']:+.0f} bp"
    def active(key):
        item = doc["levels"].get(key)
        return report.level(key, item) if item and item["valid"] else "—"
    _metrics([("触发项数", _score(doc)), ("美债 10 年减 2 年", spread),
              ("VIX", active("vix")), ("美元兑人民币", active("cny"))])
    if doc["triggers"]:
        st.write("已触发　" + "　·　".join(doc["triggers"]))
    if latest:
        st.button("查看组合历史压力", key="macro_stress", icon=":material/analytics:",
                  on_click=st.session_state.update, args=({keys.NAV: "再平衡", "balance_view": "历史压力"},),
                  help="按再平衡页的估值日回放行情。仅关联估值日同一天的宏观快照。")
    experiment = None
    if view == VIEWS[0]:
        _market(doc, result)
    elif view == VIEWS[3]:
        _provider(doc)
    else:
        choice = jobs.selected_source(snap)
        if not choice:
            st.info("请先在收盘页更新五只 ETF 行情。研究需要宏观快照当日或更早的行情。")
            return
        st.caption(f"境内数据来自{choice.kind}，截至 {choice.day}。仅做历史研究，不改变账户。")
        if view == VIEWS[1]:
            experiment = _link(snap, choice)
        else:
            experiment = _comparison(source, snap, choice)
    page, bundle = report.files(doc, result, experiment)
    title = report.title(experiment)
    with st.container(horizontal=True):
        st.download_button(f"下载{title}简报", page, f"{title}_{doc['day']}.html", "text/html",
                           key="macro_html", on_click="ignore")
        st.download_button("下载研究包", bundle, f"{title}_{doc['day']}.zip", "application/zip",
                           key="macro_zip", on_click="ignore")


def _page():
    with st.container(horizontal=True, vertical_alignment="center"):
        view = st.segmented_control("监测内容", VIEWS, default=VIEWS[0], key="macro_view",
                                    required=True, label_visibility="collapsed")
        if st.button("更新宏观数据", key="macro_update", type="primary", icon=":material/sync:"):
            with st.spinner("正在核对利率、外汇、全球股票、商品和宏观经济指标…"):
                notice = jobs.update()
            if notice["status"] == "运行中":
                st.info(notice["detail"])
            elif notice["status"] != "失败":
                st.session_state["macro_day"] = notice["day"]
                st.success(notice["detail"])
        st.button("刷新", key="macro_reload", icon=":material/refresh:")
    log = jobs.status()
    if log and log["status"] == "失败":
        st.warning(f"上次更新未完成。{log['detail']}")
    paths = {}
    for path in macro.available(runner.DEFAULT_CACHE_ROOT):
        paths.setdefault(path.name[:10], path)
    if not paths:
        st.info("尚无宏观快照。点击「更新宏观数据」获取公开数据，或等待本机收盘计划任务运行。")
        return
    day = next(iter(paths))
    if len(paths) > 1:
        if st.session_state.get("macro_day") not in paths:
            st.session_state["macro_day"] = day
        day = st.selectbox("境内收盘日", list(paths), key="macro_day", width=220)
    _display(_source(paths[day]), view, day == next(iter(paths)))


def render():
    try:
        _page()
    except close_day.ERRORS as exc:
        st.warning(f"本次宏观分析未完成。{exc}")
