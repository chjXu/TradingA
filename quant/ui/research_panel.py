"""研究页只读本地数据。实验与个人资产、冻结计划、模拟委托完全隔离。"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from .. import research as lab
from ..analytics import environment as market
from ..data import closing as quotes, treasury
from ..report.environment import bundle
from . import charts, close_day, closing_panel, presets, runner, study_day
from .dashboard import chart

VIEWS = ("市场环境", "策略有效性", "现金与国债", "优化与验证", "前向验证")


@st.cache_data(max_entries=6, show_spinner=False)
def _experiment(path, modified, size, root, bond_stamp, end, length, cash):
    snapshot = closing_panel._read_snapshot(path, modified, size)
    study = study_day.local_study(snapshot, root, cash=cash, end=end, length=length)
    return study, bundle(study)


def _table(frame, *, percentages=(), amounts=(), prices=()):
    config = {}
    for names, fmt in [(percentages, "percent"), (amounts, "%.2f"), (prices, "%.4f")]:
        for name in names:
            config[name] = st.column_config.NumberColumn(format=fmt)
    st.dataframe(frame, hide_index=True, width="stretch", column_config=config)


def _metrics(pairs):
    for col, (name, value) in zip(st.columns(len(pairs)), pairs):
        col.metric(name, value, border=True)


def _timeline(daily):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=.08,
                        row_heights=[.5, .5])
    for key, label, color in (("strong", "站上 60 日线", charts.COLORS[0]),
                              ("restricted", "溢价受限", charts.COLORS[2])):
        fig.add_trace(go.Scatter(x=daily.index, y=daily[key], name=label,
                                 line=dict(color=color, shape="hv", width=2),
                                 hovertemplate="%{y} 只<extra></extra>"), row=1, col=1)
    fig.add_trace(go.Scatter(x=daily.index, y=daily.vix, name="VIX",
                             line=dict(color=charts.COLORS[1], width=2),
                             hovertemplate="%{y:.2f}<extra></extra>"), row=2, col=1)
    for y, color in [(25, charts.COLORS[2]), (35, charts.GAIN)]:
        fig.add_hline(y=y, line_color=color, line_dash="dot", line_width=1,
                      row=2, col=1, annotation_text=str(y), annotation_position="top left")
    fig.update_yaxes(range=[-.25, len(close_day.CODES) + .25], dtick=1, row=1, col=1)
    fig.update_layout(hoversubplots="axis")
    return charts._style(fig, 360)


def _market(env):
    daily = env.daily
    last = daily.iloc[-1]
    today = env.funds.loc[last.name].sort_values("momentum", ascending=False, kind="stable")
    n = len(today)
    same = (daily.state == last.state)
    streak = int(same.iloc[::-1].cumprod().sum())
    with st.container(key="desk_card_research_market"):
        st.subheader(f"{last.state}　·　连续 {streak} 个交易日")
        _metrics([("站上 60 日均线", f"{last.strong} / {n}"),
                  (f"VIX · {last.vix_date:%m-%d}", f"{last.vix:.2f}"),
                  ("受限候选 / 入围", f"{last.blocked} / {last.candidates}"),
                  ("复核时市场仓位上限", f"{last.ceiling:.0%}")])
        st.caption(f"只衡量这 {n} 只跟踪基金。强弱上限 {last.breadth_cap:.0%} 与 VIX 上限 "
                   f"{last.vix_cap:.0%} 取低值。实际配置还受账户回撤、波动、集中度和溢价影响。"
                   "连续天数仅在所选窗口内计算。")
    st.subheader("动量与溢价")
    st.caption(f"截至 {last.name:%Y-%m-%d} 的收盘信号　·　溢价按 {last.premium_date:%Y-%m-%d} "
               "同日收盘价和单位净值计算，滞后 3 个交易日。候选按当日假设复核排名。")
    frame = pd.DataFrame({
        "基金": [presets.ASSET_DEFAULT_NAMES[c] for c in today.index],
        "代码": today.index, "收盘": today.close, "距 60 日线": today.close / today.ma60 - 1,
        "20 日涨跌": today.change20, "80 日动量": today.momentum,
        "候选": today.candidate.map({True: "入围", False: "—"}),
        "历史溢价": today.premium, "252 日分位": today.premium_rank,
        "复核约束": today.tier.map(dict(enumerate(market.PREMIUM))),
    })
    _table(frame, percentages=["距 60 日线", "20 日涨跌", "80 日动量", "历史溢价", "252 日分位"],
           prices=["收盘"])
    if last.candidates == 0:
        st.info("本日没有正动量候选。实际持仓变化取决于复核日与账户状态。")
    elif last.candidates == last.blocked:
        st.info("全部入围基金均触发溢价限制。若复核时空仓，这些候选都不能新开仓。")
    if len(daily) > 1:
        choice = st.segmented_control("历史变化", ["强弱与风险", "逐只溢价", "溢价分位"],
                                      default="强弱与风险", required=True, key="study_trend")
        if choice == "强弱与风险":
            chart(_timeline(daily))
        else:
            field = "premium" if choice == "逐只溢价" else "premium_rank"
            series = env.funds[field].unstack().rename(columns=presets.ASSET_DEFAULT_NAMES)
            fig = charts.line_chart(series)
            if field == "premium_rank":
                for y in [.8, .95]:
                    fig.add_hline(y=y, line_dash="dot", line_color=charts.COLORS[2])
            chart(fig)
            st.caption("横轴为境内观察日，每个点使用该日已滞后三个交易日的观测。")
    with st.expander("判定规则与数据覆盖"):
        st.write("高于 60 日均线的基金不超过 2 只时为偏弱，3 只为分化，4 至 5 只为偏强。"
                 "VIX 取境内交易日之前最近一次美股收盘，最多相隔 5 个自然日。"
                 "达到 25 和 35 时，仓位上限分别为 60% 和 30%。")
        st.write("按 80 日正动量取前 3 只。正溢价在过去 252 对观测中达到 80% 分位或溢价达到 20% 时禁加。"
                 "达到 95% 分位或溢价达到 30% 时，同时把目标上限减半。非正溢价不受限。")
        st.caption(env.note)
        _table(pd.DataFrame({"代码": today.index, "溢价日期": last.premium_date.date(),
                             "对应收盘": today.premium_price, "单位净值": today.premium_nav}),
               prices=["对应收盘", "单位净值"])
        st.download_button("导出每日环境", daily.to_csv().encode("utf-8-sig"),
                           "market.csv", "text/csv", on_click="ignore")


def _comparison(group, key):
    summary = group.summary.rename(columns={
        "total": "区间收益", "drawdown": "最大回撤", "exposure": "平均总仓位", "cost": "成本（元）",
        "fills": "成交", "rejected": "拒单", "turnover": "累计换手", "receivable": "期末应收（元）",
    }).rename_axis("实验组").reset_index()
    _table(summary, percentages=["区间收益", "最大回撤", "平均总仓位", "累计换手"],
           amounts=["成本（元）", "期末应收（元）"])
    mode = st.segmented_control("实验路径", ["累计收益", "回撤", "实际仓位"], default="累计收益",
                                required=True, key="study_line_" + key)
    if mode == "实际仓位":
        frame = pd.DataFrame({k: r.weights.sum(axis=1) for k, r in group.runs.items()})
    elif mode == "回撤":
        frame = group.nav / group.nav.cummax() - 1
    else:
        frame = group.nav - 1
    chart(charts.line_chart(frame, height=290))
    refused = pd.concat([r.rejections.assign(实验组=k) for k, r in group.runs.items()])
    with st.expander(f"复核信号与订单　·　{len(refused)} 笔拒单"):
        st.caption("下表为收盘策略的权益目标。信号日之后才尝试成交，期末未成交的信号不计入收益。")
        signals = group.signals.rename(columns={
            "reason": "原因", "drawdown": "策略回撤", "guard": "回撤与 VIX 上限", "exposure": "目标合计",
        }).sort_index(ascending=False)
        signals.insert(0, "日期", signals.index.date)
        _table(signals, percentages=signals.columns[2:])
        if not refused.empty:
            counts = refused.groupby(["实验组", "code", "reason"]).size().reset_index(name="次数")
            _table(counts.rename(columns={"code": "代码", "reason": "拒单原因"}))


def _effectiveness(study):
    group = study.strategy
    summary = group.summary
    left, right = st.columns([1.6, 1])
    control = left.segmented_control("将收盘策略与以下方案比较", list(group.runs)[1:],
                                     default=lab.HOLD, key="study_control", required=True)
    by = right.selectbox("按观察日分组", list(lab.GROUPS), format_func=lab.GROUPS.get,
                         key="study_group")
    current = study.environment.daily[by].iloc[-1]
    table = study.grouped(by, control)
    base, other = summary.loc[lab.BASE], summary.loc[control]
    samples = int(table.loc[current, "samples"]) if current in table.index else 0
    _metrics([("收盘策略收益", f"{base.total:+.2%}"),
              ("区间收益差（百分点）", f"{(base.total - other.total) * 100:+.2f}"),
              ("最大回撤差（百分点）", f"{(base.drawdown - other.drawdown) * 100:+.2f}"),
              ("策略平均仓位", f"{base.exposure:.2%}")])
    st.caption(f"与「{control}」同日起算，差值按收盘策略减对照组计算。回撤用负数表示，差值为正表示回撤较浅。")
    if (group.nav[lab.BASE] - group.nav[control]).abs().max() < 1e-12:
        st.info("两组净值逐日一致。这个窗口没有显示出该项差异对收益的影响。")
    st.subheader(f"当前为「{current}」　·　{samples} 次可核对的次日结果")
    if samples:
        row = table.loc[current]
        st.write(f"收盘策略有 **{int(row.exposed)} 次**实际持仓，平均次日收益为 **{row.strategy:+.3%}**，"
                 f"对照组为 **{row.control:+.3%}**，平均差 **{row.excess * 10000:+.2f} 基点**。"
                 f"其中 {int(row.ties)} 次两组持平。")
        if not row.exposed:
            st.caption("这些观察期间收盘策略始终持有现金，收益差只反映对照组的表现。")
    if samples < 20:
        st.info("同类观察不足 20 次，仅作样本提示。连续交易日的表现可能相关，不能据此判定策略长期有效。")
    table = table.reset_index()
    table["excess"] *= 10000
    _table(table.rename(columns={
        by: "环境", "samples": "次数", "exposed": "有持仓", "strategy": "策略日均", "control": "对照日均",
        "excess": "日均差（基点）", "beat": "跑赢占比", "ties": "持平", "worst": "策略最差单日",
    }), percentages=["策略日均", "对照日均", "跑赢占比", "策略最差单日"], amounts=["日均差（基点）"])
    st.caption("用当日收盘环境分组，统计到下一交易日收盘的账户收益，包含原持仓隔夜变化。"
               "两端任一收盘有仓位即算持仓。末日不参与，持平计入分母。1 基点等于 0.01 个百分点。")
    st.subheader("四组同区间回放")
    weights = "　".join(f"{c} {w:.0%}" for c, w in study.weights.items())
    st.caption(f"原权重持有组首日下单后不再调仓。{weights}。其余两组各取消一项限制，保留其他规则。")
    _comparison(group, "strategy")


def _defence(study):
    group = study.defence
    if group is None:
        st.info(study.defence_note)
        return
    days = group.nav.index
    st.subheader(f"共同区间　{days[0]:%Y-%m-%d} 至 {days[-1]:%Y-%m-%d}")
    st.caption(f"{len(days)} 个交易日　·　{treasury.NAME}（{treasury.CODE}）"
               f"分红公告已核对至 {treasury.DIVIDENDS_THROUGH}。两端按共同报价裁剪，三组重新起算。")
    st.write("三组沿用现金组的权益目标。「空仓配国债」只在权益目标为零时买入，"
             "「余款配国债」用未分配的目标权重买入。仅在产生调仓信号时调整，回撤熔断时均退回现金。")
    base = group.runs[lab.CASH]
    pairs, holdings, events = [], {}, []
    for name in (lab.EMPTY, lab.SPARE):
        run = group.runs[name]
        bond = run.weights.get(treasury.CODE, pd.Series(0., index=days))
        holdings[name] = bond
        pairs.extend([(f"{name} · 收益差", f"{(run.total_return - base.total_return)*100:+.2f}"),
                      (f"{name} · 持债天数", str(int(bond.gt(0).sum())))])
        if not run.dividends.empty:
            events.append(run.dividends.assign(实验组=name))
        if not bond.gt(0).any():
            st.info(f"「{name}」没有实际持有国债。请结合权益信号和整手限制解读。")
    _metrics(pairs)
    st.caption("收益差均相对保留现金组，单位为百分点。仓位包含国债，权益实际份额可能因整手、费用和各组净值而不同。")
    _comparison(group, "defence")
    st.subheader("实际国债仓位与分红")
    chart(charts.line_chart(pd.DataFrame(holdings), height=225))
    st.caption("按除息日前收盘份额确认应收，发放日转为可用现金。期末应收已计入净值。")
    if events:
        frame = pd.concat(events, ignore_index=True)
        frame["状态"] = frame.pay_date.gt(days[-1]).map({True: "期末应收", False: "已发放"})
        for c in ("ex_date", "pay_date"):
            frame[c] = frame[c].dt.date
        _table(frame.rename(columns={"code": "代码", "ex_date": "除息日", "pay_date": "发放日",
                                     "shares": "确权份额", "per_share": "每份红利", "amount": "金额"}),
               amounts=["金额"], prices=["每份红利"])
    else:
        st.caption("区间内没有持仓确权记录。")


def _page():
    root = runner.DEFAULT_CACHE_ROOT
    view = st.segmented_control("研究内容", VIEWS, default=None if "study_view" in st.session_state else VIEWS[0], required=True,
                                key="study_view", persist_state="session")
    if view == VIEWS[4]:
        from . import forward_panel
        forward_panel.render()
        return
    paths = quotes.available(root)
    if not paths:
        st.info("还没有可研究的收盘快照。请在「总览 → 收盘决策」更新五只 ETF 的收盘数据。无需创建账户。")
        return
    path = paths[0]
    if len(paths) > 1:
        selected = st.selectbox("收盘快照", ["最新", *[p.stem for p in paths]], key="study_snapshot")
        if selected != "最新":
            path = next(p for p in paths if p.stem == selected)
    stat = path.stat()
    source = (path, stat.st_mtime_ns, stat.st_size)
    snapshot = closing_panel._read_snapshot(*source)
    if view == VIEWS[3]:
        from . import optimization_panel
        optimization_panel.render(source, root)
        return
    history = market.observe(snapshot)
    dates = history.daily.index.strftime("%Y-%m-%d").tolist()[::-1]
    middle, right, _ = st.columns([1.15, 1, 2.6])
    end = middle.selectbox("观察截止日", dates, key=f"study_end_{path.stem}")
    available = len(dates) - dates.index(end)
    options = ["全部"] + [f"近 {n} 日" for n in (20, 60) if n < available]
    period = right.selectbox("交易日窗口", options, key="study_period")
    length = available if period == "全部" else int(period.split()[1])
    env = history.window(end, length)
    start = env.daily.index[0]
    st.caption(f"{start:%Y-%m-%d} 至 {end}　·　{length} 个连续交易日　·　"
               f"快照采集于 {snapshot.fetched}　·　按本版历史数据回看，可能包含事后修订。")
    if view == VIEWS[0]:
        _market(env)
        return
    if length < 2:
        st.info("请将截止日向后移，至少需要两个交易日才能计算次日收益。")
        return
    with st.container(horizontal=True, vertical_alignment="bottom"):
        cash = st.number_input("各组期初现金（元）", min_value=1., value=100_000., step=10_000.,
                               key="study_cash", width=210, persist_state="session")
        st.caption("独立实验账户　·　首日收盘复核，次日开盘撮合　·　含费用和滑点　·　现金不计息")
    bond_path = root / "d_fqt0" / f"{treasury.CODE}.csv"
    stamp = None
    if bond_path.is_file():
        info = bond_path.stat()
        stamp = (info.st_mtime_ns, info.st_size)
    with st.spinner("正在按同一窗口重放每组收盘信号与成交…"):
        study, data = _experiment(*source, root, stamp, end, length, cash)
    if view == VIEWS[1]:
        _effectiveness(study)
    else:
        _defence(study)
    st.caption("五只 ETF 使用不复权价格，未另计其现金分红。每个窗口均从现金重新开始，"
               "结果不写入个人账本、模拟账户或已封存计划。")
    st.download_button("下载研究包", data, f"研究_{start:%Y%m%d}_{end}.zip",
                       "application/zip", icon=":material/download:", on_click="ignore")


def render():
    try:
        _page()
    except close_day.ERRORS as exc:
        st.warning(f"本次研究未完成。{exc}")
