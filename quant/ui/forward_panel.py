"""三组账户同场前向验证。页面浏览不联网，不自动启动或补封。"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from .. import closing, forward, optimization as opt
from ..data import forward as feeds
from ..report import forward as report
from . import charts, close_day, forward_day, runner
from .dashboard import chart
from .research_panel import _metrics, _table


@st.cache_data(show_spinner=False, max_entries=3)
def _preview(path, modified, size, previous, cash):
    sample = feeds.read(path.read_bytes(), close_day.CODES)
    return forward.plan(sample, previous, cash=cash)


def _plans(record):
    accounts = record["accounts"]
    selected = opt.Candidate(**accounts[opt.ROLLING]["parameter"])
    st.caption(f"滚动组采用「{selected.label}」，上次训练 {record['trained']}。"
               f"以下委托仅在 {record['next_date']} 开盘模拟一次。")
    orders = []
    for group, state in accounts.items():
        for o in state["orders"]:
            code = o["code"]
            orders.append({"账户": group, "原因": state["reason"], "代码": code,
                           "收盘": record["prices"][code], "当前权重": state["weights"][code],
                           "目标权重": state["targets"][code],
                           "方向": "买入" if o["side"] == "buy" else "卖出", "份额": o["shares"]})
    if orders:
        _table(pd.DataFrame(orders), percentages=["当前权重", "目标权重"], prices=["收盘"])
        st.caption("未列出的账户没有新委托。目标变化不足一手时，零份额委托保留在拒单记录中。")
    else:
        st.info("三组本次均无新委托。")
    if record["missed"]:
        st.warning(f"跳过 {record['missed']} 个决策日，仅执行上次封存订单并逐日估值。")
    with st.expander("持仓、模拟成交与筛选记录"):
        positions = []
        fills = []
        for group, state in accounts.items():
            for code, p in state["portfolio"]["positions"].items():
                positions.append({"账户": group, "代码": code, "份额": p["shares"],
                                  "收盘权重": state["weights"][code]})
            for o in state["executions"]:
                fills.append({"账户": group, "日期": o["date"], "代码": o["code"],
                              "方向": "买入" if o["side"] == "buy" else "卖出",
                              "申报": o["requested"], "成交": o["filled"], "成交价": o["price"],
                              "费用": o["fees"], "滑点": o["slippage"], "状态": o["status"], "说明": o["detail"]})
        if positions:
            _table(pd.DataFrame(positions), percentages=["收盘权重"])
        if fills:
            _table(pd.DataFrame(fills), prices=["成交价"], amounts=["费用", "滑点"])
        else:
            st.caption("本次没有到期的模拟委托。")
        if record["trials"]:
            trials = pd.DataFrame(record["trials"])[
                ["release", "bond", "total", "drawdown", "score", "reason", "chosen"]]
            trials.columns = ["放行比例（%）", "余款配国债（%）", "训练收益", "训练回撤", "得分", "筛选", "选中"]
            _table(trials, percentages=["训练收益", "训练回撤", "得分"])
        st.caption(f"独立快照 {record['snapshot']}　·　{record.get('sealed_at', '未封存')}")


def _history(rows):
    stats = report.summary(rows)
    daily = report.paths(rows)
    n = daily.date.nunique() - 1
    missed = sum(r["missed"] for r in rows)
    st.subheader(f"已封存　{rows[0]['date']} 至 {rows[-1]['date']}")
    if n:
        diff = stats.total.iloc[2] - stats.total.iloc[1]
        _metrics([("已观察交易日", str(n)), ("漏封决策日", str(missed)),
                  ("滚动组相对原策略（百分点）", f"{(stats.total.iloc[2]-stats.total.iloc[0])*100:+.2f}"),
                  ("滚动组相对固定组（百分点）", f"{diff*100:+.2f}")])
        metric = st.segmented_control("前向路径", ["累计收益", "回撤", "国债仓位"], default="累计收益",
                                      required=True, key="forward_metric")
        field = {"累计收益": "nav", "回撤": "drawdown", "国债仓位": "bond_weight"}[metric]
        series = daily.pivot(index="date", columns="group", values=field)[list(forward.GROUPS)]
        chart(charts.line_chart(series - 1 if field == "nav" else series, height=265))
    else:
        st.info("已封存起点。下一交易日收盘对账后，才会产生首个前向收益。")
    stats.columns = ["账户", "权益", "累计收益", "最大回撤", "现金", "应收", "总成本", "成交笔数", "未全成"]
    _table(stats, percentages=["累计收益", "最大回撤"], amounts=["权益", "现金", "应收", "总成本"])
    with st.container(horizontal=True, vertical_alignment="center"):
        day = st.selectbox("查看封存日", [r["date"] for r in reversed(rows)], key="forward_review", width=205)
        st.download_button("导出前向记录", report.bundle(rows), f"前向模拟_{rows[-1]['date']}.zip",
                           "application/zip", on_click="ignore", icon=":material/download:")
        if st.button("离线复核", key="forward_verify"):
            with st.spinner("逐日重放封存时的行情、成交和参数…"):
                count = forward.verify(forward_day.ledger(), close_day.CODES)
            st.success(f"已复核 {count} 次封存，结果一致。")
    _plans(next(r for r in rows if r["date"] == day))


@st.fragment(run_every="5m")
def _watch():
    try:
        if closing.can_freeze(closing.closing_session()) and forward_day.step():
            st.rerun()
    except close_day.ERRORS as exc:
        st.warning(f"本次自动封存未完成，5 分钟后再试。{exc}")


def render():
    st.subheader("三策略前向验证")
    st.caption("原收盘策略保留现金，固定防御组将余款配置给国债，滚动组每 30 个交易日用前 120 日重新筛选。"
               "三组只模拟，独立于个人账本、既有跟踪与历史回测。")
    db = forward_day.ledger()
    rows = forward.history(db)
    previous = rows[-1] if rows else None
    if rows:
        auto = st.toggle("自动更新并封存三组", key="forward_auto",
                         help="停留在本页期间每 5 分钟检查，仅在封存时段且缺当日记录时联网。关闭页面即停止。")
        if auto:
            _watch()
        _history(rows)
    day = closing.closing_session()
    if previous and previous["date"] >= str(day.date()):
        st.caption(f"本次已封存。下一交易日为 {previous['next_date']}，收盘后可推进三组。")
        return
    with st.container(horizontal=True, vertical_alignment="center"):
        refresh = st.button("更新前向行情", key="forward_update", icon=":material/sync:")
        st.caption(f"应到 {day.date()}　·　六只 ETF、净值、VIX 和国债分红独立核对。")
    if refresh:
        with st.spinner("读取行情，核对国债除息记录…"):
            forward_day.update()
    path = feeds.latest(runner.DEFAULT_CACHE_ROOT)
    if not path or not path.name.startswith(f"{day:%Y-%m-%d}_"):
        st.info("请先更新本期前向行情。缺少当日完整快照时不能封存。")
        return
    if not closing.can_freeze(day):
        st.info("下一交易日已开盘，请等待收盘后更新，不补封旧计划。")
        return
    cash = previous["cash"] if previous else st.number_input(
        "每组期初现金（元）", min_value=1., value=100_000., step=10_000., key="forward_cash")
    stat = path.stat()
    with st.spinner("计算三个独立账户与滚动组参数…"):
        preview = _preview(path, stat.st_mtime_ns, stat.st_size, previous, cash)
    st.subheader(f"待封存　{preview['date']}")
    if previous:
        _metrics([(k+"权益", f"{v['daily'][-1]['equity']:,.2f}") for k, v in preview["accounts"].items()])
    _plans(preview)
    st.caption("确认后同日不能重复封存或改写起点。五只权益 ETF 使用不复权价，不另计现金分红。"
               "国债按除息日确权、场内发放日到账。启动后可在本页选择自动更新。")
    if st.button("封存三组计划" if previous else "以此起点启动三组模拟", type="primary", key="forward_seal"):
        with st.spinner("核对并写入三组计划与行情凭证…"):
            forward.seal(db, path.read_bytes(), close_day.CODES, cash=cash,
                         parent=previous["date"] if previous else None)
        st.rerun()
