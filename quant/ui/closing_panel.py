"""收盘工作台。页面加载仅查本地，跟踪账户独立于手动模拟和历史回测。"""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from .. import closing
from ..data import closing as quotes
from . import close_day, presets, runner


def _name(code):
    return presets.ASSET_DEFAULT_NAMES[code]


def _date(value):
    return pd.to_datetime(str(value), format="%Y%m%d").strftime("%Y-%m-%d")


def _initial():
    with st.expander("设置模拟起点　·　输入现金、持有份额与历史峰值"):
        left, right = st.columns(2)
        st.session_state.setdefault("close_cash", 100_000.)
        cash = left.number_input("可用现金（元）", min_value=0., step=1000.,
                                 key="close_cash", persist_state="session")
        peak = right.number_input("历史资产峰值（元，0 表示从本日开始）", min_value=0.,
                                  step=1000., key="close_peak", persist_state="session")
        shares = {}
        for col, code in zip(st.columns(len(close_day.CODES)), close_day.CODES):
            shares[code] = col.number_input(_name(code), min_value=0, step=100,
                                            key=f"close_qty_{code}", persist_state="session")
        st.caption("仅计入这五只 ETF 和现金。初始成本按本日不复权收盘价记录。")
    return dict(cash=cash, shares=shares, peak=peak)


def _decision(plan, status):
    rows = plan["rows"]
    held = sum(r["held"] for r in rows)
    target = sum(r["target"] for r in rows)
    with st.container(key=f"desk_card_close_{status}", gap="small"):
        st.subheader(f"{plan['reason']}　·　{status}")
        st.caption(f"{plan['date']} 收盘　/　{plan['next_date']} 开盘模拟　/　"
                   f"溢价观测 {_date(plan['premium_date'])}　/　"
                   f"VIX {plan['vix']:.2f}（{_date(plan['vix_date'])}）")
        cols = st.columns(4)
        cols[0].metric("模拟总资产（元）", f"{plan['equity']:,.2f}")
        cols[1].metric("收盘仓位", f"{held:.2%}")
        cols[2].metric("目标仓位", f"{target:.2%}", f"{(target-held)*100:+.2f} 个百分点",
                       delta_color="off")
        cols[3].metric("峰值回撤", f"{plan['drawdown']:.2%}")
        orders = {o["code"]: o for o in plan["orders"]}
        lines = []
        for r in sorted(rows, key=lambda r: -r["momentum"]):
            order = orders.get(r["code"])
            action = "—"
            if order:
                side = "买入" if order["side"] == "buy" else "卖出"
                action = f"{side} {order['shares']:,}" if order["shares"] else "不足一手"
            lines.append({"基金": _name(r["code"]), "份额": r["shares"], "收盘价": f"{r['close']:.3f}",
                          "80 日动量": f"{r['momentum']:+.2%}", "溢价": f"{r['premium']:+.2%}",
                          "溢价分位": f"{r['rank']:.1%}", "当前": f"{r['held']:.2%}",
                          "过滤前": "—" if r["before"] is None else f"{r['before']:.2%}",
                          "目标": f"{r['target']:.2%}", "原因": r["status"], "模拟变动（份）": action})
        st.dataframe(pd.DataFrame(lines), hide_index=True, width="stretch")
        strength = "" if plan["strong"] is None else f"　·　站上 60 日均线 {plan['strong']} 只"
        st.caption(f"可用现金 ¥{plan['account']['cash']:,.2f}　·　"
                   f"VIX 与回撤仓位上限 {plan['cap']:.0%}{strength}　·　实际模拟份额受整手和资金限制")
        if plan["missed"]:
            st.warning(f"间隔 {plan['missed']} 个决策日，仅对账和估值，未补造调仓计划。")
        if plan["executions"]:
            st.markdown("**上次计划的模拟成交**")
            st.dataframe(pd.DataFrame([{
                "开盘日": item["date"], "基金": _name(item["code"]),
                "方向": "买入" if item["side"] == "buy" else "卖出",
                "委托": item["requested"], "成交": item["filled"], "成交价": item["price"],
                "费用": item["fees"], "滑点金额": item["slippage"],
                "状态": item["status"], "说明": item["detail"]
            } for item in plan["executions"]]), hide_index=True, width="stretch")


def _audit(snapshot):
    with st.expander("数据检查与策略规则"):
        st.caption(f"更新于 {snapshot.fetched}　·　净值来自天天基金，VIX 来自 Cboe")
        st.dataframe(pd.DataFrame([{
            "基金": _name(c), "代码": c, "行情源": snapshot.sources[c], "日线数": len(frame),
            "收盘日": str(frame.index[-1].date()), "净值截至": str(frame.nav.last_valid_index().date()),
            "溢价观测": _date(int(frame.premium_date.iloc[-1])),
            "VIX 观测": _date(int(frame.vix_date.iloc[-1]))
        } for c, frame in snapshot.panel.items()]), hide_index=True, width="stretch")
        st.caption("固定使用 80 日动量、最多 3 只、20% 波动目标。首次及每周首个交易日复核，其余日期仅检查风险降仓。"
                   "正溢价达到历史第 80 分位或绝对值达到 20% 时不加仓，达到第 95 分位或 30% 时进一步限仓。"
                   "净值按行情滞后 3 个交易日，缺失时暂停。回撤达到 9.5% 时目标归零。")
        st.caption("使用不复权价格，未计分红及份额折算，除权可能影响动量和回撤。模拟成交含默认费用与 2 基点滑点。"
                   "该版本与前复权滚动验证分开记录，未连接券商。")


def _history(records, shown=None):
    if not records:
        return
    with st.expander(f"跟踪记录　·　已封存 {len(records)} 天"):
        st.dataframe(pd.DataFrame([{"日期": p["date"], "权益": p["equity"],
                                    "回撤": f"{p['drawdown']:.2%}", "原因": p["reason"],
                                    "计划笔数": len(p["orders"]), "跳过决策日": p["missed"]}
                                   for p in records]), hide_index=True, width="stretch")
        selected = st.selectbox("复查历史计划", [r["date"] for r in records], key="close_history")
        record = next(p for p in records if p["date"] == selected)
        st.caption(f"封存于 {record['sealed_at']}　·　快照 {record['snapshot']}　·　{record['version']}")
        with st.container(horizontal=True):
            st.download_button("导出已封存计划", json.dumps(record, ensure_ascii=False, indent=2),
                               file_name=f"close-{selected}.json", mime="application/json", on_click="ignore")
            verify = st.button("用原快照复核全部计划", key="close_verify")
        if verify:
            with st.spinner("逐日核对原始快照、模拟成交和计划…"):
                count = close_day.verify()
            st.success(f"已复核 {count} 份计划，结果一致。")
        if selected != shown:
            _decision(record, "历史记录")


@st.cache_data(max_entries=4, show_spinner=False)
def _read_snapshot(path, modified, size):
    return quotes.load(path, close_day.CODES)


@st.fragment(run_every="5m")
def _watch():
    try:
        if close_day.auto_step():
            st.rerun()
    except close_day.ERRORS as exc:
        st.warning(f"自动处理未完成，5 分钟后重试。{exc}")


def _panel():
    with st.container(horizontal=True, vertical_alignment="center"):
        refresh = st.button("更新收盘数据", key="close_update", icon=":material/refresh:")
        auto = st.toggle("自动更新并封存", key="close_auto", persist_state="session",
                         help="停留在总览时每 5 分钟检查一次。北京时间 16:30 后更新行情，仅推进已启动的独立模拟账户。关闭页面即停止。")
        st.caption(f"五只 ETF · 不复权模拟　|　北京时间 16:30 后纳入当天行情　|　应到 {quotes.closing_session().date()}")
    if refresh:
        try:
            with st.spinner("检查五只 ETF 日线、净值和 VIX…"):
                close_day.update()
        except close_day.ERRORS as exc:
            st.warning(f"更新未完成，下面保留上次可用的本地记录。{exc}")
    if auto:
        _watch()
    records = closing.history(close_day.ledger())
    previous = records[0] if records else None
    paths = quotes.available(runner.DEFAULT_CACHE_ROOT)
    if not paths:
        st.info("尚无完整快照。点击「更新收盘数据」后可查看数据检查和模拟计划。")
        _history(records)
        return
    stat = paths[0].stat()
    snapshot = _read_snapshot(paths[0], stat.st_mtime_ns, stat.st_size)
    sealed = previous and previous["date"] >= str(snapshot.day.date())
    if sealed:
        _decision(previous, "已封存")
        if previous["snapshot"] != snapshot.key:
            st.caption("行情版本已变，已封存的计划仍保留当时的输入与结果。")
    else:
        if not previous:
            source_day = st.session_state.get("close_from_assets")
            if source_day:
                st.caption(f"起点已从 {source_day} 个人账本预填，可继续修改。个人流水与模拟跟踪不会自动同步。")
            else:
                st.caption("默认预览使用 10 万元模拟现金、零持仓。可修改起点后再启动，手动模拟账户保持独立。")
        options = {} if previous else _initial()
        record = closing.plan(snapshot, previous=previous, **options)
        _decision(record, "待封存" if previous else "起点预览")
        ready = closing.can_freeze(snapshot.day)
        if not ready:
            st.warning("仅可回看。请在当日收盘数据齐全后、下一交易日开盘前封存。")
        if st.button("封存本日计划" if previous else "以此起点启动模拟跟踪",
                     type="primary", key=f"close_freeze_{snapshot.key}", disabled=not ready):
            closing.freeze(close_day.ledger(), record)
            st.rerun()
    if snapshot.day != quotes.closing_session():
        st.warning("本地收盘快照已过期。请先更新数据。")
    _audit(snapshot)
    _history(records, previous["date"] if sealed else None)


def render():
    try:
        _panel()
    except close_day.ERRORS as exc:
        st.warning(f"收盘计划暂不可用。{exc}")
