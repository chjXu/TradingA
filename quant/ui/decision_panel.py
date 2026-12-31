"""决策驾驶舱与策略研究档案。只有显式提交复核才写入独立日志。"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from .. import forward, lifecycle
from ..analytics import lifecycle as rules
from ..report import daily, forward as evidence, lifecycle as report
from . import assets_data, charts, close_day, daily_run, decision_data as data, forward_day, keys
from .dashboard import chart


def _jump(label, key, section, **settings):
    st.button(label, key=key, icon=":material/arrow_forward:", on_click=st.session_state.update,
              args=({keys.NAV: section, **settings},))


def _header(board, key):
    doc = board.doc
    with st.container(horizontal=True, vertical_alignment="center"):
        if board.current:
            st.badge(f"{board.target} 已封存", color="green", icon=":material/check_circle:")
        elif doc:
            st.badge(f"历史报告 · {doc['date']}", color="orange")
        else:
            st.badge("等待日报", color="gray")
        st.caption(f"应到 {board.target}　·　北京时间 16:30 切换收盘日")
        if board.last_run:
            log = board.last_run
            st.caption(f"最近运行 {log['started'][:16].replace('T',' ')}　{log['status']}")
        st.button("刷新", key=key, icon=":material/refresh:")
    for msg in board.notices:
        st.info(msg, icon=":material/info:")
    if not doc:
        with st.container(horizontal=True):
            _jump("前向验证", "decision_start", "研究", study_view="前向验证")
            _jump("打开日报", "decision_generate", "日报")


def _table(board):
    doc = board.doc
    rows = []
    for a in doc["accounts"]:
        name = a["name"]
        signal = doc["lifecycle"]["groups"][name]
        state = board.statuses.get(name, {})
        rows.append({"策略": name, "系统提示": signal["phase"], "人工状态": state.get("state", "不可用"),
                     "累计收益": daily.pct(a["total"]) if doc["sessions"] else "—",
                     "近 20 日": daily.pct(signal["recent"]), "当前回撤": f"{a['drawdown']:.2%}",
                     "权益仓位": f"{a['equity_weight']:.1%}", "国债仓位": f"{a['bond_weight']:.1%}",
                     "复核安排": report.agenda(state) if state and board.current else "—"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if doc["lifecycle"]["same_parameters"]:
        st.caption("滚动组本期参数与固定国债组相同。两组仍独立核算，解读结果时请考虑参数重合。")


def _assets(board):
    person = board.person
    with st.container(key="desk_card_personal", gap="small"):
        st.markdown("**个人账本**")
        if person:
            p = person
            st.metric(f"账户权益（元） · {p['day']}", f"{p['equity']:,.2f}",
                      chart_data=p["changes"] if len(p["changes"]) > 1 else None,
                      help="曲线为最近最多 60 个估值日的净值，已调整出入金。")
            st.caption(f"现金 {p['cash']:,.2f} 元　·　当前回撤 {p['drawdown']:.2%}")
            code = max(p["weights"], key=p["weights"].get)
            if p["weights"][code] > 0:
                st.write(f"第一大持仓　{assets_data.NAMES[code]}　{p['weights'][code]:.1%}")
            preview = data.reprice(p, board.doc) if board.current else None
            if preview:
                with st.expander("按日报收盘价静态估值"):
                    st.write(f"**{preview['day']} 估算权益　{preview['total']:,.2f} 元**")
                    st.caption(f"沿用 {p['day']} 登记份额和现金，未计之后的交易、分红和出入金。"
                               "本次估算只供核对，不写入账本或参与风险判断。")
                    st.dataframe(pd.DataFrame(preview["items"]), hide_index=True, width="stretch",
                                 column_config={"估算市值": st.column_config.NumberColumn(format="%.2f")})
        else:
            st.caption("暂无个人估值。驾驶舱仅展示已登记的个人账本。")
        with st.container(horizontal=True):
            _jump("查看个人资产", "decision_assets", "资产", asset_source=assets_data.PERSONAL)
            _jump("长期财富规划", "decision_savings", "定投", savings_view="财富目标")
            if person:
                _jump("再平衡试算", "decision_balance", "再平衡", balance_source=assets_data.PERSONAL)
                _jump("历史压力测试", "decision_stress", "再平衡", balance_source=assets_data.PERSONAL,
                      balance_view="历史压力")


def _home():
    board = data.read(personal=True)
    _header(board, "decision_refresh")
    doc = board.doc
    if not doc:
        _assets(board)
        return
    from . import macro_panel
    macro_panel.companion(doc["date"], "decision_macro")
    m = doc["market"]
    life = doc["lifecycle"]
    with st.container(horizontal=True):
        st.metric("池内强弱 · 波动", m["state"], border=True, help="五只权益 ETF 与 VIX 的联合状态。")
        st.metric("站上 60 日均线", f"{m['strong']} / 5", border=True)
        st.metric("预警 / 关注", f"{doc['warning_count']} / {len(doc['alerts'])-doc['warning_count']}", border=True)
        st.metric("待复核策略", str(len(board.pending)) if board.current and board.statuses else "—", border=True)
    left, right = st.columns([1.7, 1])
    with left, st.container(key="desk_card_decisions", gap="small"):
        st.markdown("**收盘重点**")
        st.write(daily.headline(doc))
        for name, task in board.pending.items():
            st.markdown(f":orange-badge[{task}]　{name}")
        for a in doc["alerts"][:3]:
            color = "orange" if a["level"] == "预警" else "blue"
            st.markdown(f":{color}-badge[{a['level']}]　**{a['subject']}**　{a['detail']}")
        if len(doc["alerts"]) > 3:
            st.caption(f"另有 {len(doc['alerts'])-3} 项，请查看完整日报。")
        st.caption(f"VIX {m['vix']:.2f}（{m['vix_date']}）　·　溢价观测 {m['premium_date']}")
        with st.container(horizontal=True):
            _jump("完整日报", "decision_daily", "日报")
            _jump("ETF 估值", "decision_valuation", "估值")
            _jump("策略复核", "decision_manage", "生命周期")
    with right:
        _assets(board)
    st.subheader("三组前向模拟")
    st.caption(f"共同起点 {doc['inception']}　·　连续观测 {life['clean']} 个交易日区间　·　"
               f"累计漏封 {life['missed']} 日　·　{report.timetable(doc)}")
    _table(board)
    st.subheader(f"{doc['next_date']} 开盘模拟计划")
    rows = data.matrix(doc)
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("方向一致仅表示三组有同向整手模拟委托。横线表示无委托，计划不应用于个人账本。")
    else:
        st.caption("三组都没有新委托。")


def _submit(doc, name, revision, prefix):
    # 回调绑定显示表单时的凭证和版本。另一会话更新后不能将旧意见套到新一期。
    try:
        if daily.load(daily_run.root() / doc["date"]) != doc:
            raise ValueError("日报已变化，请刷新后再提交。")
        s = st.session_state
        event = lifecycle.record(data.database(), forward_day.ledger(), doc, name, revision=revision,
                                 state=s[prefix+"state"], note=s[prefix+"note"], period=s[prefix+"period"])
        next_step = f"下次复核日为 {event['due']}。" if event["due"] else "已停止该组人工复核提醒。"
        receipt = (True, f"{name} 已记录为「{event['state']}」。{next_step}三组模拟计划保持不变。")
    except close_day.ERRORS as exc:
        receipt = (False, f"复核未保存。{exc}")
    st.session_state["life_receipt"] = receipt


def _form(board, name):
    if not board.current or not board.statuses:
        st.info("复核表单暂不可用。请先核对当前日报和复核记录。")
        return
    state = board.statuses[name]
    options = lifecycle.options(state["state"])
    prefix = f"life_{name}_{board.doc['lifecycle']['chain'][:12]}_{state['revision']}_"
    with st.form(prefix+"form", enter_to_submit=False):
        st.markdown(f"**记录复核意见　·　{name}**")
        left, right = st.columns(2)
        left.selectbox("人工状态", options, key=prefix+"state",
                       index=options.index(state["state"]) if state["state"] in options else 0)
        right.selectbox("下次复核间隔（交易日）", lifecycle.PERIODS, key=prefix+"period",
                        format_func=lambda n: f"{n} 日 · {lifecycle.next_date(board.doc['date'], n) or '日历未覆盖'}")
        st.text_area("判断依据与下次检查事项", max_chars=500, key=prefix+"note",
                     placeholder="记录触发原因、对照组、待验证的假设或保留当前状态的理由。")
        st.caption("归档后停止人工复核提醒，恢复时先进入重点观察。所有状态均保留自动预警和三组模拟。")
        st.form_submit_button("保存复核", key=prefix+"save", type="primary", on_click=_submit,
                              args=(board.doc, name, state["revision"], prefix))


def _detail(board, name):
    d = board.doc
    life = d["lifecycle"]
    s = life["groups"][name]
    st.markdown(f"**{s['phase']}**　·　自 {s['since']} 起")
    st.write(s["reason"])
    with st.container(horizontal=True):
        st.metric("近 20 日收益", daily.pct(s["recent"]), border=True)
        st.metric("起点以来最大回撤", f"{s['worst']:.2%}", border=True)
        st.metric("累计模拟成本（元）", f"{s['cost']:,.2f}", border=True)
    for pair in s["lags"]:
        gap = pair["gap"]
        label = "样本不足" if gap is None else f"{gap*100:+.2f} 个百分点"
        st.caption(f"近 20 日相对{pair['control']}　{label}　·　连续触发落后条件 {pair['streak']} 期")
    if d["sessions"]:
        frame = evidence.paths(board.records)
        nav = frame.pivot(index="date", columns="group", values="nav")
        peers = list(forward.GROUPS[:forward.GROUPS.index(name)])
        st.markdown("**累计收益与对照**" if peers else "**累计收益**")
        chart(charts.line_chart(nav[[name, *peers]]-1, height=235))
    if life["clean"] < rules.WINDOW:
        st.progress(life["clean"]/rules.WINDOW, text=f"连续封存区间　{life['clean']} / {rules.WINDOW}")
        st.caption(report.timetable(d))
    with st.expander("系统判断规则"):
        for text in report.guidelines():
            st.write(text)


def _history(board, name):
    signals = [dict(封存日=e["date"], 原提示=e["before"] or "—", 新提示=e["phase"], 判断依据=e["reason"])
               for e in reversed(board.doc["lifecycle"]["changes"]) if e["name"] == name]
    st.markdown("**系统阶段变化**")
    st.dataframe(pd.DataFrame(signals), hide_index=True, width="stretch")
    st.markdown("**人工复核记录**")
    if not board.statuses:
        st.warning("人工记录未通过校验，已暂停复核与导出。")
        return
    notes = [dict(记录时间=e["created"][:19].replace("T", " "), 封存日=e["date"], 原状态=e["before"],
                  新状态=e["state"], 当时提示=e["signal"]["phase"], 复核理由=e["note"], 下次复核=e["due"] or "—")
             for e in board.events if e["name"] == name]
    if notes:
        st.dataframe(pd.DataFrame(notes), hide_index=True, width="stretch")
    else:
        st.caption("尚无人工复核记录。")
    page, archive = report.files(board.doc, board.events)
    with st.container(horizontal=True, vertical_alignment="center"):
        st.download_button("下载复核单", page, f"策略复核_{board.doc['date']}.html",
                           "text/html", on_click="ignore", icon=":material/download:")
        st.download_button("导出研究档案", archive, f"策略复核_{board.doc['date']}.json",
                           "application/json", on_click="ignore", icon=":material/download:")
        st.caption("均含三组人工意见，不含个人资产。")


def _manage():
    board = data.read()
    receipt = st.session_state.pop("life_receipt", None)
    if receipt:
        (st.success if receipt[0] else st.warning)(receipt[1])
    _header(board, "life_refresh")
    if not board.doc:
        return
    _table(board)
    groups = list(forward.GROUPS)
    default = next(iter(board.pending), groups[0])
    with st.container(horizontal=True, vertical_alignment="center"):
        name = st.segmented_control("选择策略", groups, default=default, required=True, key="life_name")
        _jump("优化与验证", "life_optimization", "研究", study_view="优化与验证")
        _jump("前向凭证", "life_forward", "研究", study_view="前向验证")
    left, right = st.columns([1.2, 1])
    with left:
        _detail(board, name)
    with right:
        _form(board, name)
    _history(board, name)


def home():
    try:
        _home()
    except close_day.ERRORS as exc:
        st.warning(f"驾驶舱数据不可用。{exc}")


def manage():
    try:
        _manage()
    except close_day.ERRORS as exc:
        st.warning(f"策略复核页面暂不可用。{exc}")
