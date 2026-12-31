"""A 股工作台。回测视图、模拟账本与未接入的实时服务分别标识。"""
from __future__ import annotations

from base64 import b64encode
from dataclasses import asdict
from html import escape
from pathlib import Path
from zipfile import BadZipFile

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ..backtest.order import Side
from ..data.instrument import AssetClass, Instrument
from ..exceptions import QuantError
from ..paper import PaperAccount
from . import archive, assets_panel, charts, closing_panel, keys, library, market, presets, research_panel, views, widgets
from . import workspace_data as data
from .market_plot import validate_bars
from .dashboard import chart
from .schema import cycle_label

STYLE = Path(__file__).with_name("workspace.css")
ERRORS = (OSError, BadZipFile, QuantError, KeyError, TypeError, ValueError,
          AttributeError, IndexError, OverflowError)


def _icon(body, box):
    # Streamlit 会过滤内嵌 svg 元素。只将固定图标和已计算的数值编码成图片。
    source = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{box}" '
              f'preserveAspectRatio="none">{body}</svg>')
    return f'<img src="data:image/svg+xml;base64,{b64encode(source.encode()).decode()}" alt="">'


LOGO = _icon("""
<rect width="38" height="38" rx="11" fill="#2DD4BF"/>
<path d="M9 26V19 M16 26V13 M23 26V17 M30 26V9" fill="none"
 stroke="#0E2730" stroke-width="4.5" stroke-linecap="round"/>""", "0 0 38 38")
BRAND = f'<div class="q-brand">{LOGO}Qstock <small>A 股</small></div>'


def _tone(value):
    if pd.isna(value) or value == 0:
        return ""
    return "q-up" if value > 0 else "q-down"


def _money(v):
    return "—" if pd.isna(v) else f"¥{v:,.2f}"


def _label(title, note=""):
    st.html(f'<div class="q-label"><b>{escape(title)}</b>'
            f'<span class="q-small">{escape(note)}</span></div>')


def _empty(message):
    st.html(f'<div class="q-empty">{escape(message)}</div>')


def _sparkline(values, color):
    if values is None or len(values) < 2:
        return ""
    # 采样实际日终序列，保留最后一个交易日。
    series = values.iloc[::max(1, len(values) // 55)].tolist() + [values.iloc[-1]]
    floor, spread = min(series), max(series) - min(series)
    points = " ".join(f"{100*i/(len(series)-1):.1f},{24-22*(v-floor)/(spread or 1):.1f}"
                      for i, v in enumerate(series))
    body = (f'<polygon points="0,27 {points} 100,27" fill="{color}" opacity=".10"/>'
            f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="1.6"/>')
    return _icon(body, "0 0 100 27")


def _cards(items):
    cards = []
    for i, (label, value, note, values, change) in enumerate(items):
        tone = _tone(change)
        color = {"q-up": charts.GAIN, "q-down": charts.LOSS}.get(tone, charts.COLORS[i])
        cards.append(f'<div class="q-kpi"><div class="q-label">{escape(label)}</div>'
                     f'<div class="q-value {tone}">{escape(value)}</div>'
                     f'<div class="q-note">{escape(note)}</div>{_sparkline(values, color)}</div>')
    st.html('<div class="q-hero">' + "".join(cards) + '</div>')


def _metrics(snapshot=None, account=None):
    if account is not None and account.initialized:
        p = account.portfolio
        equity, held, cash = p.equity, p.market_value, p.cash
        initial = account.initial_cash
        pnl = equity - initial
        daily = {}
    elif snapshot:
        daily = snapshot.daily
        end = snapshot.last
        equity, held, cash = end.equity, end.market_value, end.cash
        initial = snapshot.spec.initial_cash
        pnl = equity - initial
    else:
        _cards([(k, "—", "模拟账户未创建" if account is not None else "暂无数据", None, None)
                for k in ("总资产", "持仓市值", "可用现金", "累计盈亏")])
        return
    _cards([
        ("总资产", _money(equity), f"初始 {_money(initial)}", daily.get("equity"), None),
        ("持仓市值", _money(held), f"仓位 {held/equity:.2%}" if equity else "—",
         daily.get("market_value"), None),
        ("可用现金", _money(cash), f"占比 {cash/equity:.2%}" if equity else "—",
         daily.get("cash"), None),
        ("累计盈亏（元）", f"{pnl:+,.2f}", f"收益率 {pnl/initial:+.2%}", daily.get("nav"), pnl),
    ])


def _names(snapshot):
    s = snapshot.spec
    return {**widgets._asset_labels([*s.trading_codes, *([s.benchmark] if s.benchmark else [])]),
            **snapshot.names}


def _table(frame, formats=None, signed=()):
    if frame.empty:
        _empty("当前没有记录")
        return
    formats = formats or {}
    head = "".join(f"<th>{escape(c)}</th>" for c in frame.columns)
    rows = []
    for values in frame.itertuples(index=False, name=None):
        cells = []
        for col, v in zip(frame.columns, values):
            text = "—" if pd.isna(v) else format(v, formats.get(col, ""))
            tone = _tone(v) if col in signed else ""
            if col == "方向":
                tone = {"买入": "q-up", "卖出": "q-down"}.get(v, "")
            cells.append(f'<td class="{tone}">{escape(text)}</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    st.html(f'<div class="q-table"><table><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def _account_label(record):
    if not record:
        return "本次回测 · 仅当前会话"
    spec = record.info["spec"]
    label = presets.STRATEGY_LABELS[spec["strategy"]]
    if spec["params"].get("premium_filter"):
        label += " · 溢价过滤"
    if spec["params"].get("idle_bond"):
        label += " · 清仓转十年国债"
    if record.info["plan"]:
        label += " · 滚动验证"
    return f"{label} · {record.info['return']:+.2%} · {record.info['end']} · {record.path.stem[-8:]}"


def _choose_snapshot():
    records, skipped = archive.history()
    lookup = {r.path.name: r for r in records}
    latest = st.session_state.get(keys.LAST_RESULT)
    if latest and not any(r.info["run_id"] == latest.result.manifest.run_id and
                          r.info["spec"] == latest.spec.to_payload() for r in records):
        lookup = {"session": None, **lookup}
    if skipped:
        st.sidebar.caption(f"已跳过 {skipped} 份不可读档案")
    if not lookup:
        return None
    labels = {k: _account_label(r) for k, r in lookup.items()}
    if st.session_state.get(keys.SNAPSHOT) not in lookup:
        st.session_state.pop(keys.SNAPSHOT, None)
    key = st.sidebar.selectbox("回测账户数据", list(lookup), format_func=labels.get,
                               key=keys.SNAPSHOT, persist_state="session")
    record = lookup[key]
    try:
        return data.from_record(record) if record else data.from_outcome(latest)
    except ERRORS as exc:
        st.warning(f"无法展示所选档案，请选择其他记录。{exc}")
        return None


def _curve(snapshot):
    with st.container(key="desk_card_curve", gap="small"):
        left, right = st.columns([1, 1.85], vertical_alignment="center")
        with left:
            _label("累计收益")
        with right:
            period = st.segmented_control("收益区间", list(data.RANGES), default="全部",
                                          key=keys.HORIZON, required=True, width="stretch",
                                          label_visibility="collapsed")
        if not snapshot:
            _empty("还没有回测收益曲线，请先在「回测」完成一次运行。")
            return
        values = data.returns_frame(snapshot.daily, period)
        labels = {"nav": "策略收益", "benchmark": _names(snapshot).get(snapshot.spec.benchmark, "基准")}
        fig = go.Figure()
        legend = []
        for i, col in enumerate(values):
            series = values[col]
            if not series.notna().any():
                continue
            color = charts.COLORS[i]
            value = series.iloc[-1]
            text = f"{value:+.2%}" if pd.notna(value) else "缺报价"
            name = labels[col]
            legend.append(f'<span><i style="background:{color}"></i>{escape(name)}'
                          f'<strong class="{_tone(value)}">{text}</strong></span>')
            fig.add_scatter(x=series.index, y=series, mode="lines", name=name,
                            line=dict(width=2.1 if not i else 1.6, color=color),
                            connectgaps=False, fill="tozeroy" if not i else None,
                            fillgradient=dict(type="vertical", colorscale=[
                                [0, "rgba(45,212,191,0.01)"], [1, "rgba(45,212,191,0.24)"]
                            ]) if not i else None,
                            hovertemplate="%{y:+.2%}<extra></extra>")
        if not snapshot.spec.benchmark:
            legend.append("未设基准")
        elif "benchmark" not in values or values.benchmark.isna().any():
            valid = snapshot.daily.benchmark.dropna() if "benchmark" in snapshot.daily else []
            legend.append(f"基准截至 {valid.index[-1]:%Y-%m-%d}" if len(valid) and valid.index[-1] < values.index[-1]
                          else "基准覆盖不完整")
        st.html('<div class="q-legend">' + "".join(legend) + "</div>")
        charts._style(fig, 235)
        fig.update_layout(showlegend=False, margin=dict(t=10, b=8, l=0, r=8))
        fig.update_xaxes(nticks=6, tickformat="%m-%d" if period in ("近一月", "近三月") else "%Y-%m",
                         hoverformat="%Y-%m-%d")
        fig.update_yaxes(tickformat=".0%", nticks=6, gridcolor="#29394a", griddash="dot")
        chart(fig)
        st.caption(f"{values.index[0]:%Y.%m.%d} — {values.index[-1]:%Y.%m.%d}　·　"
                   + ("全期按初始资金计算" if period == "全部" else "按区间首日收盘重新计算"))


def _strategies(snapshot):
    from . import allocation_panel

    with st.container(key="desk_card_strategy", gap="small"):
        _label("策略运行", "运行服务未连接")
        st.button("打开默认策略", key="desk_open_default", icon=":material/layers:", width="stretch",
                  on_click=allocation_panel.open_primary)
        rows = []
        icons = {
            presets.ALLOCATION_STRATEGY: "M3 19h18M5 15V9m5 6V4m5 11V7m5 8v-4",
            "momentum_growth": "M3 18l6-7 4 4 8-10m-6 0h6v6",
            "momentum_stable": "M12 3l8 3v6q0 6-8 10-8-4-8-10V6zM8 12l3 3 5-6",
            "vix_sp500": "M2 12h4l3-8 5 16 3-8h5",
            "vix_threshold": "M3 5h18M3 19h18M3 14l5-4 4 7 5-11 4 6",
            "vix_extreme": "M2 15h5l3-12 4 18 3-10 2 4h3",
            "vix_balanced": "M3 12h18M6 8l4-4 4 4M10 16l4 4 4-4",
            "buy_and_hold": "M4 18V9m6 9V4m6 14v-6m5 6V7",
            "diversification": "M3 7h17l-4-4m5 14H4l4 4",
            "equal_weight": "M4 4h6v6H4zM14 4h6v6h-6zM4 14h6v6H4zM14 14h6v6h-6z",
            "momentum": "M2 17l7-7 4 4 8-9m-7 0h7v7",
            "managed_momentum": "M3 19h18M5 16V9m7 7V4m7 12v-5",
            "trend_rotation": "M3 18l5-8 5 5 8-11M3 8l6-4m7 14h5",
        }
        for key, name in presets.STRATEGY_LABELS.items():
            current = snapshot and key == snapshot.spec.strategy
            if key == presets.DEFAULT_STRATEGY:
                name += " · 默认"
            tag = '<span class="q-tag accent">所选回测</span>' if current else '<span class="q-small">未接入</span>'
            icon = _icon(f'<path d="{icons[key]}" stroke="{"#2dd4bf" if current else "#87b5ff"}" '
                         'stroke-linecap="round" stroke-linejoin="round" stroke-width="1.8" fill="none"/>',
                         "0 0 24 24")
            rows.append(f'<div class="q-strategy"><span class="q-icon {"active" if current else ""}">'
                        f'{icon}</span><div>{name}</div>{tag}</div>')
        st.html("".join(rows))
        st.button("查看策略库", icon=":material/arrow_forward:", width="stretch",
                  on_click=st.session_state.update, args=({keys.NAV: "策略"},))


def _ledger(snapshot):
    with st.container(key="desk_card_ledger", gap="small"):
        choice = st.segmented_control("回测记录", ["持仓", "委托", "成交"], required=True,
                                      default="持仓", key=keys.LEDGER, label_visibility="collapsed")
        if not snapshot:
            _empty("未选择回测记录")
            return
        holdings = choice == "持仓"
        rows = snapshot.holdings() if holdings else (
            snapshot.orders if choice == "委托" else snapshot.fills).iloc[::-1].copy()
        if rows.empty:
            _empty(f"回测账户暂无{choice}记录")
            return
        rows["code"] = rows.code.map(_names(snapshot)).fillna("未命名标的")
        if holdings:
            cols = {"code": "标的", "shares": "数量", "market_value": "期末市值",
                    "weight": "仓位", "pnl": "累计损益"}
        else:
            rows["side"] = rows.side.map({"buy": "买入", "sell": "卖出"})
            rows["date"] = pd.to_datetime(rows.date).dt.strftime("%Y-%m-%d")
            cols = {"date": "处理日", "code": "标的", "side": "方向"}
            if choice == "委托":
                cols.update(requested="委托数量", filled="成交数量", status="状态")
            else:
                cols.update(price="成交价", shares="数量", gross="成交额")
        _table(rows[list(cols)].rename(columns=cols),
               {"数量": ",.0f", "期末市值": ",.2f", "仓位": ".2%", "累计损益": "+,.2f",
                "成交价": ".3f", "成交额": ",.2f"}, signed=("累计损益",))
        st.caption(f"回测{choice} · {len(rows)} 条" + ("　累计损益含已实现与未实现部分" if holdings else ""))


def _risk(snapshot):
    with st.container(key="desk_card_risk", gap="small"):
        _label("风险监控", "回测快照" if snapshot else "无数据")
        if not snapshot:
            _empty("实时风控未连接，暂无回测记录。")
            return
        limits = snapshot.spec.risk
        stop = limits.drawdown_stop
        items = [
            ("组合仓位", snapshot.last.exposure, limits.max_exposure),
            ("最大单标的仓位", snapshot.weights.max() if len(snapshot.weights) else 0, limits.max_weight),
            ("最大回撤", abs(snapshot.daily.drawdown.min()), stop),
        ]
        bars = []
        for title, value, limit in items:
            ref = f"{limit:.0%}" if limit else "熔断关闭"
            color = "#edb45e" if limit and value > limit else "#2dd4bf"
            bars.append(f'<div class="q-bars"><div class="q-line">{title}'
                        f'<strong>{value:.2%} <span class="q-small">/ {ref}</span></strong></div>'
                        f'<div class="q-track"><i style="width:{min(100,value/(limit or 1)*100):.2f}%;'
                        f'background:{color}"></i></div></div>')
        st.html("".join(bars))
        st.caption("仓位对照调仓目标上限，实际值可随市价波动。")


def _summary(snapshot):
    if not snapshot:
        st.caption("回测账户 · 无可用实验　　实盘交易及策略服务未连接")
        return
    spec = snapshot.spec
    label = presets.STRATEGY_LABELS[spec.strategy]
    if spec.params.get("premium_filter"):
        label += " · 溢价过滤"
    if spec.params.get("idle_bond"):
        label += " · 清仓转十年国债"
    if "cycle" in spec.params:
        label += " · " + cycle_label(spec.params["cycle"])
    kind = "滚动验证" if snapshot.validation else "回测账户"
    st.html(f'<div class="q-import"><span class="q-tag accent">{kind}</span>'
            f'<span class="q-small">{escape(label)}　/　{len(spec.trading_codes)} 只标的　/　'
            f'截至 {snapshot.daily.index[-1]:%Y-%m-%d}</span></div>')
    if snapshot.checks:
        st.warning("回测检查待复核 · " + "、".join(snapshot.checks))
    if spec.fill != "next_open" or spec.cost_preset == "zero":
        st.warning("此历史结果使用简化成交假设，请在回测页核对成交时点及成本。")


def _overview(snapshot, account):
    _summary(snapshot)
    _metrics(snapshot)
    main, right = st.columns([2.15, 1], gap="medium")
    with main:
        _curve(snapshot)
        _ledger(snapshot)
    with right:
        _strategies(snapshot)
        _risk(snapshot)
        with st.container(key="desk_card_quick", gap="small"):
            _label("模拟委托", "仅本机")
            st.caption("未接入券商。模拟订单只写入独立的本地账本。")
            st.button("打开模拟委托" if account and account.initialized else "设置模拟账户",
                      key="desk_trade", icon=":material/swap_horiz:", width="stretch",
                      on_click=st.session_state.update, args=({keys.NAV: "交易"},))


def _risk_page(snapshot):
    _summary(snapshot)
    if not snapshot:
        _empty("无回测记录，实时风控服务未连接。")
        return
    left, right = st.columns([2, 1])
    with left, st.container(key="desk_card_riskplot"):
        _label("历史回撤", "按日终净值计算")
        fig = charts.line_chart(snapshot.daily.drawdown.to_frame("回撤"), height=244)
        fig.update_traces(line_color=charts.LOSS, fill="tozeroy", fillcolor="rgba(56,210,153,.09)")
        chart(fig)
    with right:
        _risk(snapshot)
    with st.container(key="desk_card_events"):
        _label("风控事件", "实时风控未连接")
        if snapshot.events.empty:
            _empty("本次回测未记录风控事件。")
        else:
            rows = snapshot.events.iloc[::-1].copy()
            rows["code"] = rows.code.map(_names(snapshot)).fillna("组合")
            rows["date"] = pd.to_datetime(rows.date).dt.date
            st.dataframe(rows.rename(columns={"date": "交易日", "code": "标的", "action": "动作",
                                              "before": "调整前", "after": "调整后"}), hide_index=True)
    st.caption("风控阈值仅作用于回测目标仓位，不控制模拟委托。可在「回测 → 组合风控」修改。")


def trend_example():
    """固定研究期和成本，只从本地读取，不执行回测。"""
    from .runner import RunSpec
    from .schema import default_params

    codes = (*presets.ASSET_DEFAULT_CODES["ETF"], "510300", "518880", "511090")
    return RunSpec(strategy="trend_rotation", codes=codes,
                   params=default_params("trend_rotation", codes),
                   start="2025-01-01", end="2026-12-15", common_start=True,
                   warmup=120, offline=True, fill="next_open", cost_preset="realistic")


def _premium_grid():
    from .premium_study import ROOT

    path = ROOT / "comparison.csv"
    if not path.is_file():
        return
    panel = st.expander("5 只 ETF · 动态溢价过滤前后对照", key="premium_grid",
                        icon=":material/compare_arrows:", on_change="rerun")
    if not panel.open:
        return
    with panel:
        try:
            table = pd.read_csv(path)
            if table.empty:
                st.info("本地尚无溢价分位对照结果。")
                return
            train = st.segmented_control("训练天数", [252, 126], default=252, required=True,
                                         key="premium_grid_train", format_func=lambda n: f"{n} 日")
            rows = table.loc[table["训练天数"] == train].copy()
            row = rows.iloc[0]
            st.caption(f"本地样本外结果 · {row['起始']} 至 {row['截止']} · {row['样本外天数']} 个交易日。"
                       "两组使用相同回看期，每 63 日重新训练。净值延迟 3 日为主实验，5 日用于敏感性检查。")
            cols = ["策略", "延迟天数", "原收益", "新收益", "原最大回撤", "新最大回撤", "原平均仓位", "新平均仓位"]
            st.dataframe(rows[cols], hide_index=True, width="stretch", column_config={
                c: st.column_config.NumberColumn(format="percent") for c in cols[2:]})
            st.caption("新策略仅增加溢价限制。训练长度和延迟测试共用同一验证区间。"
                       "在收益型或稳健型卡片载入溢价分位对照，可逐窗复查。")
            st.download_button("下载溢价对照明细", path.read_bytes(), "premium-comparison.csv",
                               "text/csv", on_click="ignore")
        except ERRORS as exc:
            st.warning(f"无法读取本地溢价对照结果。{exc}")


def _momentum_grid():
    from .momentum_grid import ROOT, TRAIN_WINDOWS, comparison_table

    if not (ROOT / "comparison.csv").is_file():
        return
    panel = st.expander("5 只 ETF · 波动目标与弱市仓位对照", key="momentum_grid",
                        icon=":material/table_chart:", on_change="rerun")
    if not panel.open:
        return
    with panel:
        train = st.segmented_control("训练窗口", TRAIN_WINDOWS, format_func=lambda n: f"{n} 日",
                                     default=TRAIN_WINDOWS[0], required=True, key="grid_train")
        try:
            table = comparison_table(ROOT, train)
            best = table.iloc[0]
            st.caption(f"本地样本外区间 {best['开始']} 至 {best['截止']} · {best['样本外天数']} 个交易日。"
                       "每 63 日按训练夏普比率更新动量周期。表格按全程回撤是否超过 10% 和累计收益排序。")
            if best["回撤达标"]:
                st.markdown(f"**达标组中累计收益最高**　波动目标 {best['波动目标%']}%　·　"
                            f"弱市上限 {best['弱市上限%']}%　·　收益 {best['累计收益']:+.2%}　·　"
                            f"最大回撤 {best['最大回撤']:.2%}")
            st.caption("排名使用已知的验证期结果。成本加压将佣金、最低佣金和滑点翻倍，保持原选参不变。")
            fields = ["波动目标%", "弱市上限%", "累计收益", "最大回撤", "回撤达标", "年化波动",
                      "平均仓位", "累计收益（成本加压）", "最大回撤（成本加压）"]
            visible = table[[field for field in fields if field in table]].copy()
            for col in visible:
                if col in ("波动目标%", "弱市上限%"):
                    visible[col] = visible[col].map(lambda x: f"{x}%")
                elif col == "回撤达标":
                    visible[col] = visible[col].map({True: "达标", False: "超出"})
                else:
                    visible[col] = visible[col].map(lambda x: f"{x:.3%}" if pd.notna(x) else "—")
            st.dataframe(visible.rename(columns={"波动目标%": "波动目标", "弱市上限%": "弱市上限"}),
                         hide_index=True, height=315)
            if (ROOT / "selection.csv").is_file():
                selection = pd.read_csv(ROOT / "selection.csv")
                matched = selection[(selection["训练天数"] == train) & (selection["开始"] == best["开始"])
                                    & (selection["截止"] == best["截止"])]
                if len(matched) == 1:
                    picked = matched.iloc[0]
                    st.info(f"若每轮仅在训练回撤不超过 10% 的候选中选择收益最高的动量周期、波动目标和弱市上限，"
                            f"样本外累计收益为 {picked['累计收益']:+.2%}，最大回撤为 {picked['最大回撤']:.2%}。")
            labels = {r["档案"]: f"波动 {r['波动目标%']}% · 弱市上限 {r['弱市上限%']}% · 收益 {r['累计收益']:+.2%}"
                      for _, r in table.iterrows()}
            item = st.selectbox("查看验证档案", list(labels), format_func=labels.get, key=f"grid_entry_{train}")
            if st.button("打开验证结果", icon=":material/open_in_new:", key="open_grid_entry"):
                records, _ = archive.history(ROOT / "archives")
                selected = next((r for r in records if r.path.name == item), None)
                if selected:
                    library._open(selected)
                else:
                    st.warning("当前验证档案缺失，请重新生成离线对照。")
        except ERRORS as exc:
            st.warning(f"本地对照表暂时无法读取。{exc}")


def _vix_grid():
    from .vix_grid import ROOT, rank, winners

    if not (ROOT / "finalists.csv").is_file():
        return
    panel = st.expander("VIX 买卖阈值扫描 · 最大回撤不超过 10%", icon=":material/table_chart:",
                        key="vix_scan_panel", on_change="rerun")
    if not panel.open:
        return
    with panel:
        periods = {"full": "完整区间", "recent": "后段独立起跑"}
        period = st.segmented_control("比较区间", list(periods), format_func=periods.get,
                                      default="full", required=True, key="vix_grid_period")
        try:
            source = ROOT / f"{period}.csv"
            table = pd.read_csv(source, float_precision="round_trip")
            ranked = rank(table)
            if ranked.empty:
                st.info("未找到有成交且最大回撤不超过 10% 的组合。")
                return
            best = ranked.iloc[0]
            pairs = winners(ranked)
            st.caption(f"本地回测 · {best['开始']} 至 {best['截止']} · {best['天数']} 个交易日 · "
                       f"扫描 {len(table):,} 组，{(table['成交笔数'] > 0).sum():,} 组有成交，"
                       f"其中 {len(ranked):,} 组达标。每个区间从现金开始，排名使用未取整的区间数据。")
            st.markdown("**收益最高的买入 / 卖出阈值**　" + "、".join(f"{b} / {s}" for b, s in pairs))
            for col, (name, value) in zip(st.columns(4), [
                ("累计收益", f"{best['累计收益']:+.2%}"), ("最大回撤", f"{best['最大回撤']:.2%}"),
                ("完整买卖", f"{best['完整买卖']} 轮"), ("平均仓位", f"{best['平均仓位']:.2%}")]):
                col.metric(name, value, border=True)
            curves = pd.read_csv(ROOT / f"nav_{period}.csv", index_col="日期", parse_dates=["日期"])
            key = f"{pairs[0][0]}/{pairs[0][1]}"
            chart(charts.line_chart(curves[list(dict.fromkeys([key, "35/15"]))] - 1, height=250))
            st.caption("图中对比首组最高收益参数和原 35/15。后段包含在完整区间内。"
                       "参数按历史收益筛选，少数交易可能显著影响排名。")
            visible = ranked[["买入", "卖出", "累计收益", "最大回撤", "成交笔数", "完整买卖", "平均仓位"]].copy()
            for field in ("累计收益", "最大回撤", "平均仓位"):
                visible[field] = visible[field].map("{:.2%}".format)
            st.dataframe(visible, hide_index=True, height=265, width="stretch")
            finalists = pd.read_csv(ROOT / "finalists.csv")
            group = finalists[finalists["开始"] == best["开始"]]
            options = {(r["买入"], r["卖出"]): r["档案"] for _, r in group.iterrows()}
            pair = st.selectbox("查看复核档案", sorted(options, key=lambda k: k not in pairs),
                                format_func=lambda k: f"买入 ≥ {k[0]} · 卖出 ≤ {k[1]}",
                                key=f"vix_grid_pair_{period}")
            with st.container(horizontal=True):
                if st.button("打开阈值回测", key="vix_grid_open", icon=":material/open_in_new:"):
                    records, _ = archive.history(ROOT / "archives")
                    selected = next((r for r in records if r.path.name == options[pair]), None)
                    if selected:
                        library._open(selected)
                    else:
                        st.warning("未找到所选阈值的行情档案。")
                st.download_button("下载全部组合", source.read_bytes(), f"vix_{period}.csv",
                                   "text/csv", key="vix_grid_csv", on_click="ignore")
        except ERRORS as exc:
            st.warning(f"扫描结果无法读取，请重新运行阈值研究。{exc}")


def _vix_comparison():
    from .vix_study import ROOT

    path = ROOT / "comparison.csv"
    if not path.is_file():
        st.caption("暂无本地对照结果。可先载入标普 500 回测，或按研究说明生成对照。")
        return
    panel = st.expander("标普 500 · VIX 与买入持有对照", icon=":material/compare_arrows:",
                        key="vix_comparison_panel", on_change="rerun")
    if not panel.open:
        return
    with panel:
        try:
            rows = pd.read_csv(path)
            start = st.selectbox("对照起点", list(rows.start.unique()), key="vix_comparison_start")
            group = rows[rows.start == start].copy()
            first = group.iloc[0]
            st.caption(f"本地历史回测 · {start} 至 {first.end} · {first.sessions} 个交易日 · "
                       "各组独立从现金开始，含成本。两段行情有重叠。")
            nav = pd.read_csv(ROOT / f"nav-{pd.Timestamp(start):%Y-%m-%d}.csv",
                              index_col="date", parse_dates=["date"])
            chart(charts.line_chart(nav - 1))
            for key in ("total_return", "max_drawdown", "average_weight"):
                group[key] = group[key].map("{:.2%}".format)
            group["sharpe"] = group.sharpe.round(2)
            fields = dict(strategy="方案", total_return="累计收益", max_drawdown="最大回撤",
                          average_weight="平均仓位", sharpe="夏普比率", fills="成交笔数")
            st.dataframe(group[list(fields)].rename(columns=fields), hide_index=True, width="stretch")
            st.caption("固定六成按月再平衡。均线组使用 120 日均线和 40% 弱势上限。"
                       "分档组采用三日最高 VIX，预算组采用 10% 预算与 20 日均值。")
            if "VIX 35 买入 / 15 卖出" in nav:
                st.caption("阈值组看 VIX 单日收盘，空仓起步，达到 35 建仓，降至 15 清仓。"
                           "未平仓部分计入期末净值。")
        except ERRORS as exc:
            st.warning(f"本地对照文件无法读取，请重新生成。{exc}")


def _strategy_page():
    from . import allocation_panel

    st.button("管理三组前向策略", key="desk_manage_life", icon=":material/timeline:",
              on_click=st.session_state.update, args=({keys.NAV: "生命周期"},))
    st.caption("策略运行服务未连接 · 以下策略可用于历史回测，不会自动下单。")
    notes = {
        **{key: ("起始日开盘建仓。" if cls.entry_on_start else "空仓起步。")
                + f"默认 VIX ≥ {cls.buy} 买入，≤ {cls.sell} 清仓。标的和两条阈值均可调整。"
                + ("卖出后可持现金、保留 50% 底仓或转入十年国债 ETF。" if cls.entry_on_start else "")
           for key, cls in presets.VIX_PROFILES.items()},
        **{key: f"年化波动目标 {cls.target_pct}% · 弱市仓位上限 40%。每月选取正动量第一名，"
                "每周复核仓位，无正动量时持有现金。"
           for key, cls in presets.MOMENTUM_PROFILES.items()},
        "buy_and_hold": "按配置比例建仓，之后持有。权重会按合计值归一化。",
        "vix_threshold": "自选单一标的，空仓起步。默认 VIX 达到 35 时买入，降至 15 时清仓。",
        "vix_sp500": "仅持有标普500ETF华夏与现金。用 10% 风险预算除以 VIX 的 20 日平均值确定仓位，"
                     "最高 100%。ETF 收盘未站上 120 日均线时，目标仓位最高 40%。",
        "equal_weight": "按等权方式建立初始组合，观察分散持有的区间表现。",
        "diversification": "按目标权重与调仓周期重新分配资金，可保留现金。",
        "momentum": "按回看期收益评估标的，支持无正动量时持有现金及滚动验证。",
        "managed_momentum": "按动量选 1 只，每周复核波动和市场强弱。示例使用原 5 只 ETF，按月轮动，年化波动目标 12%，仅使用本地行情。",
        "trend_rotation": "先检查长短期趋势，再按收益与波动的比值排序。默认每月选至多两只，相关系数达到 0.85 时跳过后选标的，空缺留现金。",
    }
    records, _ = archive.history()
    for strategy, name in presets.STRATEGY_LABELS.items():
        recent = next((r for r in records if r.info["spec"]["strategy"] == strategy), None)
        with st.container(key=f"desk_card_{strategy}"):
            _label(name, ("默认策略 · " if strategy == presets.DEFAULT_STRATEGY else "") + "运行状态 · 未连接")
            if strategy == presets.ALLOCATION_STRATEGY:
                st.write("原五只 ETF 每周按正动量和风险贡献配置。结合目标波动率、市场强度、"
                         "VIX、溢价分位和账户回撤调整仓位，剩余资金留现金。")
                st.caption("训练 252 日 · 样本外验证 63 日 · 16% / 20% 波动目标 · 24 组候选参数")
                st.button("载入主验证版", key=f"desk_config_{strategy}", icon=":material/layers:",
                          on_click=allocation_panel.open_primary)
                allocation_panel.render_rebalance()
                continue
            st.write(notes[strategy])
            if strategy in presets.MOMENTUM_PROFILES:
                st.caption("原 5 只 ETF · 训练 252 日 · 验证 63 日 · 本地快照 · 2024-09-02 至 2026-12-15")
            if strategy == "vix_sp500":
                st.caption("本地日线 · 境内收盘时只看此前已完成的美股交易日 · 下个境内交易日开盘成交。"
                           "10% 是仓位计算参数，最大回撤可能超过 10%。")
            if strategy in presets.VIX_THRESHOLD_STRATEGIES:
                st.caption("使用本地历史数据。VIX 信号只看境内决策日之前的美股收盘值，下个境内交易日开盘撮合。")
            if strategy == "trend_rotation":
                st.caption("8 只 ETF 示例在默认组合上加入沪深 300、黄金和 30 年国债。"
                           "2025-01-01 至 2026-12-15，预热 120 日，只读本地行情。")
            with st.container(horizontal=True, vertical_alignment="center"):
                config = {keys.NAV: "回测", keys.MODE: presets.MODE_SINGLE,
                          keys.STRATEGY: strategy, keys.ARCHIVED: None}
                if strategy in presets.VALIDATION_STRATEGIES:
                    config[keys.VALIDATION_STRATEGY] = strategy
                if strategy in presets.VIX_PROFILES:
                    if st.button(f"载入{name}回测", key=f"desk_config_{strategy}", icon=":material/tune:"):
                        from .vix_study import profile_example
                        library.restore(profile_example(strategy))
                elif strategy == "vix_threshold":
                    if st.button("载入 35 买入 / 15 卖出", key="desk_config_vix_threshold", icon=":material/tune:"):
                        from .vix_study import threshold_example
                        library.restore(threshold_example())
                elif strategy == "vix_sp500":
                    if st.button("载入标普 500 回测", key="desk_config_vix_sp500", icon=":material/tune:"):
                        from .vix_study import example
                        library.restore(example())
                else:
                    st.button("配置回测", key=f"desk_config_{strategy}", icon=":material/tune:",
                              on_click=st.session_state.update, args=({keys.PENDING_LOAD: config},))
                if strategy in presets.MOMENTUM_PROFILES and st.button(
                    f"载入{name}滚动验证", key=f"desk_validate_{strategy}", icon=":material/layers:",
                ):
                    from .momentum_study import profile_example
                    spec, plan = profile_example(strategy)
                    library.restore(spec, asdict(plan))
                if strategy in presets.MOMENTUM_PROFILES and st.button(
                    f"载入{name}溢价分位对照", key=f"desk_premium_{strategy}", icon=":material/compare_arrows:",
                ):
                    from .premium_study import example as premium_example
                    spec, plan = premium_example(strategy)
                    library.restore(spec, asdict(plan))
                if strategy == "managed_momentum" and st.button(
                    "载入 5 只 ETF 滚动验证", key="desk_momentum_example", icon=":material/layers:",
                ):
                    from .momentum_study import example
                    spec, plan = example()
                    library.restore(spec, asdict(plan))
                if strategy == "trend_rotation" and st.button(
                    "载入 8 只 ETF 示例", key="desk_trend_example", icon=":material/layers:",
                ):
                    library.restore(trend_example())
                if recent:
                    if st.button("载入最近记录", key=f"desk_restore_{strategy}"):
                        library._open(recent)
                    st.caption(f"历史区间 {recent.info['start']} 至 {recent.info['end']}")
            if strategy in presets.MOMENTUM_PROFILES:
                st.caption("溢价分位对照沿用同一套动量选参、波动目标和市场过滤，比较加入溢价限制前后的样本外结果。")
            if strategy == "managed_momentum":
                _premium_grid()
                _momentum_grid()
            if strategy == "vix_threshold":
                _vix_grid()
            if strategy == "vix_sp500":
                _vix_comparison()


def _market_page():
    files = data.local_files(1)
    raw = data.local_files(0)
    available = {**raw, **files}
    direct = {c: label for panel in presets.MARKET_PANELS for c, label in panel.choices}
    lookup = widgets._asset_labels(list(available))
    groups = {"个股": {}, "ETF": {}, "指数": {}}
    for code in available:
        if not code.isdigit():
            if code in direct:
                groups["指数"][code] = direct[code]
            continue
        label = lookup[code]
        if label.startswith("未命名标的"):
            continue
        kind = Instrument.from_code(code).asset_class
        if kind in (AssetClass.ETF, AssetClass.STOCK):
            groups["ETF" if kind is AssetClass.ETF else "个股"][code] = label
    groups = {k: v for k, v in groups.items() if v}
    if not groups:
        _empty("未找到可用行情。运行回测并缓存日线后可在这里查看。")
        return
    a, b, c, d = st.columns([1, 1.5, 1.9, 1])
    group = a.selectbox("类别", list(groups), key="desk_market_kind", persist_state="session")
    options = groups[group]
    code = b.selectbox("标的名称", list(options), format_func=options.get, key=f"desk_market_{group}",
                       persist_state="session")
    label = c.segmented_control("周期", [p.label for p in presets.MARKET_PERIODS],
                                default=presets.MARKET_PERIOD_DEFAULT,
                                required=True, width="stretch", key="desk_period", persist_state="session")
    overlay = d.selectbox("技术指标", presets.OVERLAYS, key="desk_overlay", persist_state="session")
    try:
        bars = data.local_bars(available[code])
        if bars is None or bars.empty:
            _empty("本地缓存没有可显示的日线。")
            return
        validate_bars(bars, adjusted=code in files)
        period = market.period_of(label)
        frame = market.resample(bars, period)
        quote = market.last_quote(frame)
        if not quote:
            _empty("没有可用行情")
            return
        view = market.PanelView(presets.MarketPanel(group, tuple(options.items())), code,
                                options[code], period, overlay, frame, None, None, int(code in files))
        with st.container(key="desk_card_market", gap="small"):
            adj = "前复权" if code in files else "不复权"
            unit = "点" if group == "指数" else "元"
            close = f"{quote.close:,.3f}" if group == "ETF" or round(quote.close, 2) != quote.close else quote.price_text
            st.html(f'<div class="q-market-head"><strong>{escape(options[code])}</strong>'
                    f'<span class="q-price {_tone(quote.change)}">{close} {unit}</span>'
                    f'<b class="{_tone(quote.change)}">{quote.change_text}</b>'
                    f'<span class="q-small">截至当日收盘 · 较上期</span>'
                    f'<span class="q-source">本地缓存 · {adj} · 截至 {bars.index[-1]:%Y-%m-%d}'
                    '　<span class="q-tag">非实时</span></span></div>')
            if (bars.low <= 0).any():
                st.caption("早期前复权数据含非正数，图中保留原值。涉及非正收盘价的涨跌幅以 — 显示。")
            views.render_market_panel(view)
            st.caption("滚轮缩放 · 拖动平移 · 双击重置　｜　蜡烛和量柱按收盘与开盘比较，涨跌幅按上期收盘计算。合成周期末根可能尚未结束。")
    except ERRORS as exc:
        st.warning(f"无法读取这份本地行情。{exc}")


def _paper_ledger(account):
    choice = st.segmented_control("模拟账本", ["持仓", "委托", "成交"], required=True,
                                  default="持仓", key="paper_ledger", label_visibility="collapsed")
    if account is None:
        _empty("无法读取模拟账本。")
        return
    if not account.initialized:
        _empty("模拟账户尚未创建，暂无账本。")
        return
    p = account.portfolio
    if choice == "持仓":
        labels = widgets._asset_labels(list(p.positions))
        rows = [{"标的": labels[c], "数量": pos.shares, "可用": pos.available_shares,
                 "成本价": pos.cost_basis, "估值价": pos.last_price,
                 "市值": pos.market_value, "浮动盈亏": pos.unrealized_pnl}
                for c, pos in p.positions.items() if pos.shares]
        _table(pd.DataFrame(rows), {"成本价": ".3f", "估值价": ".3f", "市值": ",.2f",
                                    "浮动盈亏": "+,.2f"}, signed=("浮动盈亏",))
    elif account.history:
        rows = pd.DataFrame(account.history[::-1])
        if choice == "成交":
            rows = rows[rows.status == "成交"].copy()
        rows["code"] = rows.code.map(widgets._asset_labels(rows.code.unique().tolist()))
        cols = {"date": "日期", "code": "标的", "side": "方向", "shares": "数量",
                "price": "价格", "status": "状态", "fees": "费用", "reason": "原因"}
        _table(rows[list(cols)].rename(columns=cols), {"价格": ".3f", "费用": ".2f"})
    else:
        _empty(f"暂无模拟{choice}记录。")


def _ticket(account):
    _label("模拟委托", "不连接券商")
    if account is None:
        st.warning("账户文件不可用，已停止模拟委托。")
        return
    if not account.initialized:
        st.caption("创建后将单独保存本地模拟账户，不会使用回测资金或持仓。")
        with st.form("paper_create"):
            cash = st.number_input("模拟初始资金（元）", min_value=0.0, max_value=1e9,
                                   value=None, step=10000.0, placeholder="请输入金额", key="paper_cash")
            if st.form_submit_button("创建本地模拟账户", width="stretch", type="primary"):
                if cash is None or not 0 < cash <= 1e9:
                    st.warning("请输入有效的模拟资金。")
                else:
                    account.initialize(cash)
                    st.rerun()
        return
    files = {code: path for code, path in data.local_files(0).items() if code.isdigit()}
    labels = widgets._asset_labels(list(files))
    options = [code for code in files if not labels[code].startswith("未命名标的")
               and Instrument.from_code(code).asset_class in (AssetClass.STOCK, AssetClass.ETF)]
    if not options:
        _empty("本地缺少可用的不复权证券日线，暂不能模拟委托。")
        return
    code = st.selectbox("模拟标的", options, format_func=labels.get, key="paper_symbol")
    day, bar, prev = data.paper_quote(files[code])
    st.caption(f"不复权收盘价 ¥{bar['close']:,.3f}　·　{day:%Y-%m-%d}")
    if account.last_session is not None and day < account.last_session:
        st.warning("行情早于模拟账户最近交易日，不能按该报价模拟。")
        return
    side = st.segmented_control("方向", ["买入", "卖出"], default="买入", required=True,
                                key="paper_side", width="stretch")
    amount = st.number_input("委托数量（股 / 份）", min_value=1, max_value=100_000_000,
                             value=None, step=100, key="paper_amount", placeholder="请输入数量")
    if amount:
        st.caption(f"预估金额 {_money(amount * bar['close'])}，未计费用与滑点。")
    st.caption("仅按上方历史收盘价在本地模拟撮合，结果写入模拟账本。")
    if st.button("提交模拟委托", disabled=not amount, key="paper_submit",
                 width="stretch", type="primary"):
        report = account.submit(code, Side.BUY if side == "买入" else Side.SELL,
                                int(amount), date=day, bar=bar, prev_close=prev)
        st.session_state[keys.PAPER_NOTE] = (
            "模拟成交，详见本地账本。" if report.fills else
            "模拟委托被拒绝，" + account.history[-1]["reason"])
        st.rerun()


def _trading(account):
    st.caption("本地模拟账户 · 实盘账户未连接，未接入券商。持仓按各标的上次模拟撮合时的价格估值。")
    if note := st.session_state.pop(keys.PAPER_NOTE, None):
        st.info(note)
    _metrics(account=account)
    left, right = st.columns([1.9, 1])
    with left, st.container(key="desk_card_account"):
        _label("模拟账本", "仅保存在本机")
        _paper_ledger(account)
    with right, st.container(key="desk_card_ticket"):
        try:
            _ticket(account)
        except ERRORS as exc:
            st.warning(f"模拟委托不可用。{exc}")


def shell():
    st.html(STYLE)
    st.sidebar.html(BRAND)
    section = widgets.render_navigation()
    if section != "总览":
        st.session_state.pop("desk_show_close", None)
    try:
        account = PaperAccount()
    except ERRORS as exc:
        account = None
        st.warning(f"无法读取本地模拟账户。{exc}")
    status = ("模拟账户不可用" if account is None else
              "模拟账户已创建" if account.initialized else "模拟账户未创建")
    heading = {"总览": "交易总览", "日报": "投资研究日报", "资产": "我的资产", "回测": "量化回测", "交易": "模拟交易",
               "生命周期": "策略生命周期管理", "再平衡": "资产配置与持仓再平衡", "策略": "策略库", "风控": "风险控制",
               "定投": "ETF 智能定投与长期财富规划", "行情": "市场行情", "估值": "ETF 估值、溢价风险与交易时机",
               "宏观": "全球宏观与跨市场风险", "研究": "市场环境与策略研究"}[section]
    st.html(f'<div class="q-top"><div class="q-label"><h1>{heading}</h1>'
            '<span class="q-tag accent">A 股 · 本地工作台</span></div>'
            f'<div class="q-account">{status}<span class="q-tag">'
            '<i class="q-dot"></i>实盘账户未连接</span></div></div>')
    st.sidebar.divider()
    return section, account


def render(section, account):
    if section == "日报":
        from . import daily_panel
        daily_panel.render()
    elif section == "资产":
        assets_panel.render()
    elif section == "再平衡":
        from . import rebalance_panel
        rebalance_panel.render()
    elif section == "定投":
        from . import savings_panel
        savings_panel.render()
    elif section == "行情":
        _market_page()
    elif section == "估值":
        from . import valuation_panel
        valuation_panel.render()
    elif section == "宏观":
        from . import macro_panel
        macro_panel.render()
    elif section == "研究":
        research_panel.render()
    elif section == "生命周期":
        from . import decision_panel
        decision_panel.manage()
    elif section == "策略":
        _strategy_page()
    elif section == "交易":
        _trading(account)
    elif section == "风控":
        _risk_page(_choose_snapshot())
    else:
        from . import decision_panel
        default = "收盘决策" if st.session_state.get("desk_show_close") else "决策驾驶舱"
        cockpit, daily, research = st.tabs(["决策驾驶舱", "收盘决策", "回测总览"], default=default)
        with cockpit:
            decision_panel.home()
        with daily:
            closing_panel.render()
        with research:
            _overview(_choose_snapshot(), account)
