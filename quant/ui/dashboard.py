"""回测工作区。图表按当前选中的标签延迟生成。"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ..analytics.metrics import all_metrics
from ..analytics.research import attribution, cash_ledger, daily_report, monthly_returns
from ..analytics.summary import benchmark_metrics
from ..analytics.trades import round_trips
from ..data.cache import DEFAULT_CACHE_ROOT
from ..data import treasury
from ..data.vix import CBOE_URL
from ..report.tables import (checks_table, fills_table, format_value, metrics_table,
                             reason_summary, rejections_table)
from . import charts, presets
from .runner import RunOutcome, RunSpec
from .widgets import _asset_labels


def chart(fig):
    st.plotly_chart(fig, theme=None, width="stretch", config={"displaylogo": False,
                    "modeBarButtonsToRemove": ["lasso2d", "select2d"]})


def _labels(spec):
    return _asset_labels([*spec.trading_codes, *([spec.benchmark] if spec.benchmark else [])])


@st.cache_data(max_entries=128, show_spinner=False)
def _local_close(code: str, stamp: int) -> pd.Series:
    """只读本地价格供运行前预览，文件更新后自动失效。"""
    path = DEFAULT_CACHE_ROOT / "d_fqt1" / f"{code}.csv"
    data = pd.read_csv(path, usecols=["date", "close"], index_col="date", parse_dates=["date"])
    return data.close.sort_index()


def preview(spec: RunSpec, plan=None) -> None:
    labels = _labels(spec)
    heading = presets.STRATEGY_LABELS.get(spec.strategy, spec.strategy)
    if spec.params.get("premium_filter"):
        heading += " · 动态溢价分位"
    if spec.params.get("idle_bond"):
        heading += " · 清仓转十年国债"
    st.subheader(heading + (" · 滚动样本外验证" if plan else ""))
    if plan:
        st.caption(f"训练 {plan.train} 日 · 验证 {plan.test} 日 · "
                   f"每轮比较 {len(plan.candidates)} 个回看期，按训练评分选择下一段参数。")
    period = "请求区间 " if spec.params.get("idle_bond") else ""
    st.caption(f"{period}{spec.start} 至 {spec.end}　·　初始资金 ¥{spec.initial_cash:,.0f}　·　"
               f"{len(spec.trading_codes)} 只标的　·　基准 {labels.get(spec.benchmark, '无')}")
    if spec.strategy in (*presets.MOMENTUM_PROFILES, "managed_momentum"):
        st.caption(f"选择正动量第一名。按最近 20 个日收益率估计年化波动，"
                   f"目标 {spec.params.get('target_vol_pct', 12)}%，不加杠杆。选股日和每周首个交易日复核仓位。")
        if spec.params.get("market_filter", True):
            st.caption(f"站上 60 日均线的标的未过半时，仓位上限 {spec.params.get('weak_cap_pct', 0)}%。"
                       "过半但不足八成时上限 75%。无正动量时留现金。")
        if spec.params.get("premium_filter"):
            st.caption("溢价取不复权收盘价相对同日单位净值的偏离，延迟 3 个交易日使用。"
                       "需先积累 252 个有效历史观测。滚动验证共用原动量策略选出的参数，只改变仓位限制。")
        elif plan:
            st.caption("同时运行采用相同逐窗回看期的原版动量策略，比较样本外收益和最大回撤。")
    if spec.strategy == "trend_rotation":
        slots = spec.params.get("slots", 2)
        horizon = spec.params.get("lookback", 60)
        st.caption(f"收盘高于 120 日均线，20 日与 {horizon} 日涨幅均为正。按 {horizon} 日涨幅除以日波动率排序，"
                   f"相关系数低于 0.85 方可同时入选。最多 {slots} 只，单份目标 {1 / slots:.1%}。")
        if spec.warmup < 119:
            st.info("需 120 根收盘价才能产生信号。预热不足时先保留现金，可在「成交与绩效」设置 120 日预热。")
    if spec.strategy in presets.VIX_STRATEGIES:
        if spec.strategy in presets.VIX_THRESHOLD_STRATEGIES:
            entry = "起始日开盘建仓。此后" if spec.strategy == "vix_extreme" else ""
            buy, sell = ("恢复满仓", "减至半仓") if spec.params.get("keep_half") else ("建仓", "清仓")
            if spec.params.get("idle_bond"):
                buy, sell = "卖出国债并买回主标的", "卖出主标的并转入十年国债 ETF"
                if not (DEFAULT_CACHE_ROOT / "d_fqt0" / f"{treasury.CODE}.csv").is_file():
                    st.info("本机缺少十年国债 ETF 不复权日线。可载入包含国债的历史记录。")
            st.caption(f"{entry}只看此前已知的 VIX 单日收盘。达到 {spec.params['buy_threshold']} 时{buy}，"
                       f"降至 {spec.params['sell_threshold']} 时{sell}。两线之间不调仓，"
                       "不叠加均线和波动预算。期末持仓按收盘价计入净值。")
        else:
            st.caption("仅用境内决策日之前的美股收盘值。按 ETF 趋势和已启用的 VIX 限制取最低目标仓位，"
                       "剩余持现金。风险预算不代表最大回撤上限。")
        if not (DEFAULT_CACHE_ROOT.parent / "VIX_History.csv").is_file():
            st.info(f"本机缺少 VIX 日线。可沿用带 VIX 的历史档案，或把 [Cboe 日线]({CBOE_URL}) "
                    "保存到 data/cache/VIX_History.csv。")
        if spec.strategy == "vix_sp500" and spec.warmup < spec.params["trend_days"] - 1:
            st.caption("预热不足时先持有现金，直到 ETF 收盘价数量达到均线周期。")
    weights = spec.params.get("weights")
    if isinstance(weights, dict):
        total = sum(weights.values())
        weights = [weights[c] / total for c in spec.codes] if total else None
    if weights:
        capped = [min(w, spec.risk.max_weight) for w in weights]
        scale = min(1, spec.risk.max_exposure / sum(capped)) if sum(capped) else 1
        weights = [w * scale for w in capped]
    rows, quotes = [], {}
    for i, code in enumerate(spec.codes):
        row = {"标的": labels[code]}
        if weights:
            row["目标权重"] = 100 * weights[i]
            row["目标金额"] = spec.initial_cash * weights[i]
        path = DEFAULT_CACHE_ROOT / "d_fqt1" / f"{code}.csv"
        try:
            close = _local_close(code, path.stat().st_mtime_ns).loc[spec.start:spec.end]
            if not close.empty and close.min() > 0:
                quotes[code] = close
                row.update({"首日": str(close.index[0].date()), "末日": str(close.index[-1].date()),
                            "日线数": len(close)})
        except (ValueError, OSError, KeyError, TypeError):
            pass
        rows.append(row)
    if spec.params.get("idle_bond"):
        rows[0]["用途"] = "起始日买入"
        rows.append({"标的": labels[treasury.CODE], "用途": "主标的清仓后持有"})
    with st.container(border=True):
        st.markdown("**组合预览**" if weights else "**候选标的**")
        st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={
            "目标权重": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f%%"),
            "目标金额": st.column_config.NumberColumn(format="¥ %.2f"),
        })
        if weights:
            st.caption(f"初始目标仓位 {sum(weights):.1%}　·　预留现金 {max(0, 1-sum(weights)):.1%}　"
                       "·　实际成交受价格、手数与费用影响。")
    if len(quotes) == len(spec.codes) and quotes:
        close = pd.DataFrame(quotes).dropna()
        if len(close) > 1:
            with st.container(border=True):
                label = "主标的区间涨跌幅" if spec.params.get("idle_bond") else "标的区间涨跌幅"
                st.markdown(f"**{label}**　:gray-badge[本地行情预览]")
                basis = "主标的报价区间" if spec.params.get("idle_bond") else "按共同报价日对齐"
                st.caption(f"{basis}，{close.index[0]:%Y-%m-%d} 至 "
                           f"{close.index[-1]:%Y-%m-%d}。运行后显示含交易成本的策略结果。")
                chart(charts.line_chart((close / close.iloc[0] - 1).rename(columns=labels)))
            return
    st.caption("本地缺少完整的共同报价，运行回测时将按所选来源取数。")


def results(outcome: RunOutcome) -> None:
    r = outcome.result
    labels = _labels(outcome.spec)
    daily = daily_report(r)
    benchmark = labels.get(outcome.spec.benchmark, "无")
    title = presets.STRATEGY_LABELS.get(outcome.spec.strategy, r.strategy_name)
    premium = outcome.spec.params.get("premium_filter", False)
    if premium:
        title += " · 动态溢价分位"
    if outcome.spec.params.get("idle_bond"):
        title += " · 清仓转十年国债"
    if outcome.plan:
        title += " · 样本外表现"
    st.subheader(title)
    source = "本地快照" if outcome.spec.offline else "前复权日线"
    if outcome.spec.params.get("idle_bond"):
        source = "主标的前复权 · 国债本地不复权"
    st.caption(f"{r.start:%Y-%m-%d} 至 {r.end:%Y-%m-%d}　·　{len(r)} 个交易日　·　"
               f"基准 {benchmark}　·　期末资产 ¥{r.final_equity:,.2f}　·　{source}")
    if outcome.spec.params.get("idle_bond"):
        income = r.dividends.amount.sum() if not r.dividends.empty else 0.
        st.caption(f"主标的 {labels[outcome.spec.codes[0]]}　·　清仓期 {labels[treasury.CODE]}　·　"
                   f"累计确认红利 ¥{income:,.2f}（期末待到账 ¥{r.receivable.iloc[-1]:,.2f}）")
        if str(r.start.date()) > outcome.spec.start:
            st.caption(f"请求从 {outcome.spec.start} 开始，按实际行情从 {r.start:%Y-%m-%d} 起算。")
        if str(r.start.date()) < treasury.LISTED:
            st.caption(f"十年国债 ETF 于 {treasury.LISTED} 上市，上市前主标的空仓时持现金。")
    if outcome.spec.cost_preset == "zero" or outcome.spec.fill != "next_open":
        st.warning("本次使用简化成交假设，请在比较前核对成本与成交时点。")
    if str(r.end.date()) < outcome.spec.end:
        st.caption(f"请求截至 {outcome.spec.end}，末次可用行情为 {r.end:%Y-%m-%d}。")
    if any(row["test_period_bars"] < len(r) for row in r.manifest.data_coverage
           if row["code"] in outcome.spec.trading_codes):
        st.warning("部分标的存在行情缺口，持仓可能沿用较早的估值。详情见数据与审计。")
    if not r.n_fills:
        st.warning("本次没有成交，请检查行情覆盖、交易信号和委托状态。")
    if not r.risk_events.empty:
        stops = r.risk_events[r.risk_events.action == "回撤熔断"]
        if not stops.empty:
            st.warning(f"{stops.iloc[0].date:%Y-%m-%d} 触发回撤熔断，清仓结果见订单记录。")
    failed = [c.name for c in outcome.checks if c.ok is False]
    if failed:
        st.warning("自检需要复核 · " + "、".join(failed))
    bm = benchmark_metrics(r, rf=outcome.spec.rf)
    comparable = "benchmark" in daily and daily.benchmark.notna().all() and bm
    if outcome.spec.benchmark and not comparable:
        st.caption("基准未覆盖完整区间，省略全期差值。")
    for col, (name, key, kind) in zip(st.columns(4), [
            ("累计收益", "total_return", "pct"), ("年化收益", "annual_return", "pct"),
            ("最大回撤", "max_drawdown", "pct"), ("夏普比率", "sharpe", "ratio")]):
        value = outcome.metrics.get(key)
        delta = None
        if comparable and pd.notna(value) and pd.notna(bm.get(key)):
            diff = value - bm[key]
            delta = f"{diff * 100:+.2f} 个百分点" if kind == "pct" else f"{diff:+.2f}"
        col.metric(name, format_value(value, kind), delta=delta, border=True, delta_color="inverse",
                   delta_description="相对基准" if delta else None)
    sections = {"收益与回撤": _performance, "风险与归因": _risk, "订单与成交": _orders,
                "绩效指标": _statistics, "数据与审计": _audit}
    if outcome.spec.strategy in presets.VIX_STRATEGIES:
        sections = {"收益与回撤": _performance, "VIX 与仓位": _vix_signal, **sections}
    if premium:
        sections = {"收益与回撤": _performance, "溢价分位": _premium_signal, **sections}
    if outcome.validation:
        sections = {"收益与回撤": _performance, "滚动窗口": _windows, **sections}
        if outcome.validation.control is not None:
            sections = {("溢价过滤对照" if premium else "原版对照"): _control, **sections}
    tabs = st.tabs(list(sections), on_change="rerun", key=f"report_{r.manifest.run_id}")
    for tab, render in zip(tabs, sections.values()):
        if tab.open:
            with tab:
                render(outcome, daily, labels)


def _premium_signal(outcome, daily, labels):
    st.caption("每只 ETF 单独比较此前 252 个有效观测。图表横轴是境内决策日，净值与不复权收盘价"
               "来自至少 3 个交易日前的同一估值日。仅在选股日和每周首个交易日对动量第一名应用限制。")
    ranks, rows = {}, []
    for code in outcome.spec.codes:
        name = labels.get(code, code)
        bars = outcome.sample.source.get_bars(code).reindex(daily.index)
        ranks[name] = bars.premium_rank
        valid = bars.dropna(subset=["premium_rank"])
        if valid.empty:
            continue
        last = valid.iloc[-1]
        limit = "不限制"
        if last.premium > 0 and last.premium_rank >= .80:
            limit = "上限减半且不加仓" if last.premium_rank >= .95 else "暂停加仓"
        rows.append({"标的": name, "决策日": valid.index[-1].date(),
                     "估值日": pd.to_datetime(str(int(last.premium_date))).date(),
                     "收盘价": f"{last.premium_price:.3f}", "单位净值": f"{last.premium_nav:.4f}",
                     "溢价率": f"{last.premium:.2%}", "分位": f"{last.premium_rank:.1%}",
                     "若入选时的限制": limit})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    fig = charts.line_chart(pd.DataFrame(ranks), height=325)
    for cutoff in (.80, .95):
        fig.add_hline(y=cutoff, line_dash="dot", line_color="#94a3b8")
    fig.update_yaxes(range=[0, 1], tickformat=".0%")
    chart(fig)
    st.caption("正溢价达到第 80 分位暂停加仓，达到第 95 分位再将原目标仓位上限减半。折价不触发限制。")


def _vix_signal(outcome, daily, labels):
    code = outcome.spec.codes[0]
    bars = outcome.sample.source.get_bars(code).reindex(daily.index)
    threshold = outcome.spec.strategy in presets.VIX_THRESHOLD_STRATEGIES
    columns = ["vix_close"] if threshold else ["vix_close", "vix_mean20", "vix_peak3"]
    series = bars[columns].rename(columns={
        "vix_close": "已知 VIX 收盘", "vix_mean20": "20 日均值", "vix_peak3": "三日高值"})
    dates = pd.to_datetime(bars.vix_date, format="%Y%m%d").dt.strftime("%Y-%m-%d").fillna("主标的无报价")
    extreme = outcome.spec.strategy == "vix_extreme"
    st.caption(f"按境内决策日对齐 · 最后可见美东收盘日 {dates.iloc[-1]} · 本地历史快照。"
               + ("起始日开盘建仓，后续 VIX 信号在下一交易日开盘撮合。" if extreme else
                  "当日实际仓位包含此前委托的成交。当日新信号最早在下一交易日开盘成交。"))
    if threshold:
        series["再买入阈值" if extreme else "买入阈值"] = outcome.spec.params["buy_threshold"]
        series["卖出阈值"] = outcome.spec.params["sell_threshold"]
    fig = charts.line_chart(series, percent=False, height=275)
    if threshold:
        for line, color in zip(fig.data[1:], (charts.GAIN, charts.LOSS)):
            line.update(line=dict(color=color, dash="dash", width=1.5))
    chart(fig)
    # 整个区间未触发建仓时，账本没有这只 ETF 的持仓列。
    bond = outcome.spec.params.get("idle_bond")
    weights = outcome.result.weights.reindex(index=daily.index, columns=outcome.spec.trading_codes,
                                            fill_value=0.).fillna(0.)
    weights = weights.rename(columns=labels if bond else {code: "实际收盘仓位"})
    positions = charts.line_chart(weights, height=235)
    if extreme and not outcome.result.fills.empty:
        fills = outcome.result.fills
        for side, label, color, symbol in (("buy", "买入", charts.GAIN, "triangle-up"),
                                           ("sell", "卖出", charts.LOSS, "triangle-down")):
            points = fills.loc[(fills.code == code) & (fills.side == side)]
            if not points.empty:
                if bond:
                    label += "主标的"
                positions.add_scatter(
                    x=points.date, y=weights.loc[points.date].iloc[:, 0], name=label,
                    mode="markers", marker=dict(symbol=symbol, color=color, size=11),
                    text=points.reason, customdata=points.price,
                    hovertemplate=label + " ¥%{customdata:.4f}<br>%{text}<extra></extra>")
    chart(positions)
    series.insert(0, "美东收盘日", dates)
    if bond:
        series["主标的仓位"] = weights.iloc[:, 0].map("{:.2%}".format)
        series["国债仓位"] = weights.iloc[:, 1].map("{:.2%}".format)
    else:
        series["实际仓位"] = weights.iloc[:, 0].map("{:.2%}".format)
    series.index = series.index.strftime("%Y-%m-%d")
    st.dataframe(series.rename_axis("境内决策日").iloc[::-1], width="stretch", height=260)


def control_comparison(nav: pd.Series, control: pd.Series, rf: float, *, premium: bool = False):
    if not nav.index.equals(control.index):
        st.warning("对照组交易日与策略不一致，已跳过比较。")
        return
    st.markdown("**样本外对照 · 相同回看期**")
    if premium:
        st.caption("两组沿用原动量策略的逐窗选参、波动目标、市场过滤和费用。仅在验证期比较溢价限制的影响。")
        frame = pd.DataFrame({"原策略": control, "加入溢价过滤": nav})
    else:
        st.caption("两组共用动态版逐窗选出的回看期、成交规则和费用。原版按正动量满仓或空仓，"
                   "可在「滚动验证」中单独选择原版重新训练。")
        frame = pd.DataFrame({"动态仓位": nav, "原版动量": control})
    rows = []
    for label, series in frame.items():
        m = all_metrics(series, rf=rf)
        rows.append({"策略": label, "累计收益": m["total_return"], "最大回撤": m["max_drawdown"],
                     "年化波动": m["annual_volatility"], "夏普比率": m["sharpe"]})
    if premium:
        gain = rows[1]["累计收益"] - rows[0]["累计收益"]
        draw = rows[1]["最大回撤"] - rows[0]["最大回撤"]
        st.markdown(f"累计收益变化 **{gain * 100:+.2f} 个百分点**　·　"
                    f"最大回撤幅度变化 **{-draw * 100:+.2f} 个百分点**")
    st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={
        col: st.column_config.NumberColumn(format="percent") for col in ("累计收益", "最大回撤", "年化波动")
    })
    returns, drawdowns = st.columns(2)
    with returns:
        st.caption("累计收益")
        chart(charts.line_chart(frame - 1, height=270))
    with drawdowns:
        st.caption("历史回撤")
        chart(charts.line_chart(frame / frame.cummax() - 1, height=270))


def _control(outcome, daily, labels):
    control_comparison(daily.nav, outcome.validation.control.nav, outcome.spec.rf,
                       premium=outcome.spec.params.get("premium_filter", False))


def _performance(outcome, daily, labels):
    r = outcome.result
    left, right = st.columns([3, 2], vertical_alignment="center")
    left.markdown("**组合表现与历史回撤**")
    unit = right.segmented_control("纵轴", ["收益率", "资产金额"], default="收益率",
                                   label_visibility="collapsed", required=True)
    chart(charts.performance(daily, labels.get(outcome.spec.benchmark, "基准"),
                             amount=unit == "资产金额"))
    m = outcome.metrics
    if m.get("max_drawdown", 0) < 0:
        recovery = m["max_drawdown_recovery"]
        status = "截至期末尚未修复" if pd.isna(recovery) else f"{recovery:%Y-%m-%d} 修复"
        st.caption(f"最大回撤　{m['max_drawdown_peak']:%Y-%m-%d} 至 "
                   f"{m['max_drawdown_trough']:%Y-%m-%d}　·　{status}")
    with st.container(border=True):
        st.markdown("**月度收益**")
        monthly = monthly_returns(daily)
        chart(charts.heatmap(monthly, [f"{m}月" for m in monthly.columns],
                             monthly.index.astype(str).tolist()))
        st.caption("按交易日收益复合，首尾月份可能不完整。空白表示该月没有回测记录。")


def _risk(outcome, daily, labels):
    r = outcome.result
    a, b, c = st.columns(3)
    a.metric("平均持仓", f"{daily.exposure.mean():.1%}")
    b.metric("累计换手", f"{r.total_turnover:.2f} 倍")
    c.metric("显性费用与滑点", f"¥{r.total_costs:,.2f}")
    if not r.weights.empty and r.n_fills:
        positions = r.weights.rename(columns=labels)
        positions["现金"] = r.cash / r.equity
        if not r.dividends.empty:
            positions["应收红利"] = r.receivable / r.equity
        st.markdown("**持仓变化**")
        chart(charts.line_chart(positions, stacked=True, height=290))
        st.markdown("**标的损益贡献**")
        frame = attribution(r).rename(index=labels)
        st.dataframe(frame[["weight", "market_value", "fees", "slippage", "pnl", "contribution"]]
                     .rename_axis("标的").rename(columns={
                         "weight": "期末权重", "market_value": "期末市值", "fees": "费用",
                         "slippage": "滑点", "pnl": "净损益", "contribution": "收益贡献",
                     }), column_config={"期末权重": st.column_config.NumberColumn(format="percent"),
                                       "收益贡献": st.column_config.NumberColumn(format="percent")})
        st.caption("净损益含已清仓标的及已确认红利。收益贡献以初始资金为分母。")
    if daily.volatility.notna().any():
        st.markdown("**滚动年化波动率 · 60 个交易日**")
        chart(charts.line_chart(daily[["volatility"]].rename(columns={"volatility": "年化波动率"}),
                                height=230))
    limits = outcome.spec.risk
    stop = f"{limits.drawdown_stop:.0%}" if limits.drawdown_stop else "关闭"
    st.markdown("**风控记录**")
    st.caption(f"单标的目标上限 {limits.max_weight:.0%}　·　组合目标上限 {limits.max_exposure:.0%}"
               f"　·　回撤熔断 {stop}。实际仓位受价格和成交影响。")
    if r.risk_events.empty:
        st.caption("本次未触发风控。")
    else:
        events = r.risk_events.copy()
        events["code"] = events.code.map(labels).fillna("组合")
        events["date"] = events.date.dt.date
        st.dataframe(events.rename(columns={"code": "标的", "date": "日期", "action": "规则",
                     "before": "原目标或触发回撤", "after": "调整后目标"}), hide_index=True,
                     column_config={col: st.column_config.NumberColumn(format="percent")
                                    for col in ("原目标或触发回撤", "调整后目标")})



def _orders(outcome, daily, labels):
    r = outcome.result
    a, b, c = st.columns(3)
    a.metric("委托", len(r.orders))
    b.metric("成交", r.n_fills)
    c.metric("拒单", r.n_rejections)
    if r.orders.empty:
        st.caption("没有提交过委托。")
        return
    orders = r.orders.copy()
    codes = orders.code.unique().tolist()
    selected = st.multiselect("筛选标的", codes, format_func=labels.get, placeholder="全部标的")
    codes = selected or codes
    if not r.dividends.empty and treasury.CODE in codes:
        income = r.dividends.copy()
        income["code"] = income.code.map(labels)
        income["状态"] = income.pay_date.le(r.end).map({True: "已到账", False: "应收"})
        st.markdown("**国债 ETF 现金分红**")
        st.dataframe(income.rename(columns={
            "code": "标的", "ex_date": "除息日", "pay_date": "场内发放日",
            "shares": "登记份额", "per_share": "每份红利", "amount": "红利金额",
        }), hide_index=True)
        st.caption("红利已计入组合净值和标的损益。下方已平仓交易按成交价差和费用统计。")
    orders = orders[orders.code.isin(codes)].copy()
    orders["code"] = orders.code.map(labels)
    orders["side"] = orders.side.map({"buy": "买入", "sell": "卖出"})
    for field in ("submitted", "date"):
        orders[field] = pd.to_datetime(orders[field]).dt.date
    st.markdown("**委托明细**")
    st.dataframe(orders.rename(columns={
        "order_id": "委托号", "submitted": "提交日", "date": "处理日", "code": "标的",
        "side": "方向", "requested": "申请数量", "filled": "成交数量", "status": "状态",
        "detail": "说明", "reason": "下单依据",
    }), hide_index=True)
    for title, frame in (("成交明细", fills_table(r)), ("拒单明细", rejections_table(r))):
        rows = frame[frame["标的"].isin(codes)].copy()
        if not rows.empty:
            st.markdown(f"**{title}**")
            rows["标的"] = rows["标的"].map(labels)
            st.dataframe(rows, hide_index=True)
    trades = round_trips(r.fills)
    trades = trades[trades.code.isin(codes)].copy()
    if not trades.empty:
        st.markdown("**已平仓交易 · 先进先出**")
        trades["code"] = trades.code.map(labels)
        st.dataframe(trades.rename(columns={
            "code": "标的", "entry_date": "买入日", "exit_date": "卖出日",
            "entry_price": "买入价", "exit_price": "卖出价", "gross_pnl": "毛损益",
            "shares": "数量", "costs": "费用", "pnl": "净损益", "return_pct": "净收益率",
            "holding_days": "持有天数", "entry_reason": "买入依据", "exit_reason": "卖出依据",
        }), hide_index=True, column_config={"净收益率": st.column_config.NumberColumn(format="percent")})
    if not selected and r.n_rejections:
        st.dataframe(reason_summary(r), hide_index=True)


def _windows(outcome, daily, labels):
    folds = outcome.validation.folds.copy()
    trials = outcome.validation.trials
    plan = outcome.plan
    objective = {"total_return": "累计收益", "sharpe": "夏普比率", "calmar": "卡玛比率"}[plan.objective]
    st.markdown(f"**训练目标 · {objective}**")
    st.caption(f"每轮用前 {plan.train} 日选参数，用接下来至多 {plan.test} 日验证。"
               "回看期为收盘价数量。换窗保留持仓和挂单，新参数在下一次选股时生效。"
               "窗口回撤从上窗期末重新计算，全期回撤按连续净值计算。")
    grid = trials[trials.eligible].pivot(index="fold", columns="days", values="score")
    grid = grid.reindex(columns=plan.candidates)
    chart(charts.heatmap(grid, [f"{d} 日" for d in grid.columns], [f"第 {n} 窗" for n in grid.index],
                         percent=plan.objective == "total_return", centered=False))
    for field in ("train_start", "train_end", "test_start", "test_end"):
        folds[field] = folds[field].dt.date
    st.dataframe(folds.rename(columns={
        "fold": "窗口", "train_start": "训练开始", "train_end": "训练截止", "test_start": "验证开始",
        "test_end": "验证截止", "sessions": "验证天数", "days": "入选回看期",
        "score": "训练评分", "test_return": "样本外收益", "test_drawdown": "窗口最大回撤",
        "control_return": "同参数原版收益", "control_drawdown": "同参数原版回撤",
    }), hide_index=True, column_config={
        col: st.column_config.NumberColumn(format="percent")
        for col in ("样本外收益", "窗口最大回撤", "同参数原版收益", "同参数原版回撤")
    })
    with st.expander("全部候选参数"):
        st.caption("仅有成交且评分有效的参数参与排名，同分取回看期较短者。")
        st.dataframe(trials.rename(columns={
            "fold": "窗口", "days": "回看期", "score": "训练评分", "eligible": "参与排名",
            "train_return": "训练收益", "train_drawdown": "训练最大回撤",
            "train_fills": "训练成交笔数", "run_id": "训练编号",
        }), hide_index=True, column_config={
            col: st.column_config.NumberColumn(format="percent") for col in ("训练收益", "训练最大回撤")
        })


def _statistics(outcome, daily, labels):
    table = metrics_table(outcome.metrics)
    if "benchmark" in daily and daily.benchmark.notna().all():
        metrics = benchmark_metrics(outcome.result, rf=outcome.spec.rf)
        table["基准"] = metrics_table(metrics)["数值"]
    st.caption(f"年化无风险利率 {outcome.spec.rf:.2%}。基准相关指标使用重叠交易日。")
    st.dataframe(table.rename(columns={"数值": "策略"}), hide_index=True, height=580)


def _audit(outcome, daily, labels):
    r = outcome.result
    manifest = r.manifest
    st.caption(f"运行编号 {manifest.run_id}　·　行情指纹 {manifest.data_sha256[:12]}　·　"
               f"价格口径 {manifest.price_basis}")
    for notice in outcome.notices:
        st.info(notice)
    coverage = pd.DataFrame(manifest.data_coverage)
    coverage["code"] = coverage.code.map(labels)
    coverage["区间缺口"] = len(r) - coverage.test_period_bars
    st.markdown("**行情覆盖**")
    st.dataframe(coverage.rename(columns={
        "code": "标的", "bars": "日线数（含预热）", "test_period_bars": "回测日线",
        "zero_volume_bars": "零成交量", "first_bar": "首日", "last_bar": "末日",
    }), hide_index=True)
    st.markdown("**一致性检查**")
    st.dataframe(checks_table(outcome.checks), hide_index=True)
    with st.expander("逐日现金核对"):
        st.dataframe(cash_ledger(r).rename_axis("交易日").rename(columns={
            "opening": "期初现金", "flow": "成交净流入", "dividend": "红利到账",
            "closing": "期末现金", "difference": "差额",
        }))
    with st.expander("运行清单与版本"):
        st.json(manifest.to_dict(), expanded=False)
