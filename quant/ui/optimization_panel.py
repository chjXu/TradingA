"""研究工作台的滚动验证。只有明确运行时才做批量回放。"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .. import optimization as opt
from ..data import treasury
from ..data.optimization import extend_history
from ..report.optimization import bond_explanation, bundle
from . import charts, close_day, closing_panel
from .dashboard import chart
from .research_panel import _metrics, _table


def _stamp(path):
    if not path.is_file():
        return None
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


@st.cache_data(max_entries=4, show_spinner=False)
def _inputs(source, root, history_stamps, bond_stamp):
    snapshot = closing_panel._read_snapshot(*source)
    extended, note = extend_history(snapshot, root)
    raw = treasury.local_bars(root) if bond_stamp else None
    return opt.prepare(extended, bond=raw, notes=[note])


def _windows(result):
    mode = st.segmented_control("账户路径", ["累计收益", "回撤", "滚动组仓位"], default="累计收益",
                                required=True, key="opt_curve")
    frame = result.nav
    if mode == "滚动组仓位":
        run = result.runs[opt.ROLLING]
        bond = run.weights.get(treasury.CODE, pd.Series(0., index=frame.index))
        frame = pd.DataFrame({"权益 ETF": run.weights.sum(axis=1) - bond, "国债 ETF": bond,
                              "可用现金": run.cash / run.equity, "应收红利": run.receivable / run.equity})
    else:
        frame = frame / frame.cummax() - 1 if mode == "回撤" else frame - 1
    fig = charts.line_chart(frame, stacked=mode == "滚动组仓位", height=285)
    for day in result.folds.decision.iloc[1:]:
        fig.add_vline(x=day, line_dash="dot", line_color="#516274", line_width=1)
    chart(fig)
    st.caption("虚线标记下一轮训练截止日。账户全程连续，窗口切换不重置现金、回撤峰值和未结算权益。")
    folds = result.folds
    table = pd.DataFrame({
        "轮次": folds.fold, "训练截止": folds.decision.dt.date,
        "验证起点": folds.test_start.dt.date, "验证终点": folds.test_end.dt.date,
        "天数": folds.sessions, "训练选出": folds.selected, "滚动收益": folds.rolling_return,
        "原策略收益": folds.base_return, "差（百分点）": folds.excess*100,
        "滚动回撤": folds.rolling_drawdown, "原策略回撤": folds.base_drawdown,
    })
    _table(table, percentages=["滚动收益", "原策略收益", "滚动回撤", "原策略回撤"], amounts=["差（百分点）"])
    st.caption("各窗从前一交易日收盘计算，含跨窗隔夜损益。尾窗不足整期时仍计入净值，完整窗口统计将它排除。")


def _sensitivity(result):
    grid = result.grid
    st.caption("固定每种参数，从同一天独立回放。表格用于事后比较，不参与逐窗选参。"
               "放行比例只适用于中度溢价限制挡下的新增额度，国债比例按权益目标之外的余款计算。")
    if grid.bond.max():
        values = grid.pivot(index="release", columns="bond", values="total")
        matrix = (values - values.at[0, 0]) * 100
        fig = go.Figure(go.Heatmap(
            x=[f"余款配国债 {x}%" for x in matrix.columns],
            y=[f"放行 {y}%" for y in matrix.index], z=matrix.to_numpy(),
            colorscale=[[0, "#a64654"], [.5, "#293a4b"], [1, "#147c73"]], zmid=0,
            xgap=4, ygap=4, showscale=False, texttemplate="%{z:+.2f}",
            textfont=dict(size=16, color="#ffffff"), hovertemplate="%{y} · %{x}<br>收益差 %{z:+.3f} 个百分点<extra></extra>",
        ))
        fig.update_yaxes(autorange="reversed")
        st.write("**相对原策略的净收益差（百分点）**")
        chart(charts._style(fig, 230).update_layout(hovermode="closest"))
    _accounts(grid)


def _accounts(frame):
    table = frame[["candidate", "total", "drawdown", "equity_weight", "bond_weight", "cash_weight",
                   "turnover", "cost", "fills", "rejected"]].copy()
    table.columns = ["配置", "净收益", "最大回撤", "平均权益", "平均国债", "平均现金", "累计换手",
                     "成本（元）", "成交", "拒单"]
    _table(table, percentages=table.columns[1:7], amounts=["成本（元）"])


def _stress(result):
    st.write("**固定选参结果，提高每笔交易的滑点后重新撮合**")
    frame = result.stress.iloc[:, :8].copy()
    frame["excess"] *= 100
    frame.columns = ["滑点（基点）", "滚动收益", "原策略收益", "差（百分点）", "滚动回撤",
                     "原策略回撤", "滚动成本（元）", "原策略成本（元）"]
    _table(frame, percentages=["滚动收益", "原策略收益", "滚动回撤", "原策略回撤"],
           amounts=["差（百分点）", "滚动成本（元）", "原策略成本（元）"])
    st.write("**默认滑点下的损益来源**")
    st.caption(bond_explanation(result))
    contrib = result.contributions.reset_index()
    contrib.columns = ["代码", "滚动组（元）", "原策略（元）", "差额（元）", "收益差贡献"]
    _table(contrib, percentages=["收益差贡献"], amounts=contrib.columns[1:4])
    _accounts(result.summary.rename_axis("candidate").reset_index())
    st.caption("平均权益、国债和可用现金按样本外各日收盘计算。应收红利不计入可用现金。")


def _trials(result):
    fold = st.selectbox("查看训练轮次", result.folds.fold.tolist(), key="opt_fold")
    dates = result.folds.loc[result.folds.fold == fold].iloc[0]
    st.caption(f"仅使用 {dates.train_start:%Y-%m-%d} 至 {dates.decision:%Y-%m-%d} 的训练表现。"
               f"本轮合格候选 {dates.qualified} 个，选用「{dates.selected}」。")
    scores = result.trials[result.trials.fold == fold].copy()
    frame = scores[["candidate", "total", "drawdown", "score", "turnover", "fills", "reason", "chosen"]].copy()
    frame.columns = ["方案", "训练收益", "训练回撤", "得分", "换手", "成交", "筛选结果", "选中"]
    _table(frame, percentages=["训练收益", "训练回撤", "得分", "换手"])


def _results(result):
    row = result.stress.iloc[0]
    complete = result.complete
    wins = int((complete.excess > 1e-12).sum())
    st.subheader(f"{result.verdict}　·　样本外 {result.folds.sessions.sum()} 天")
    _metrics([("滚动组净收益", f"{row.rolling_return:+.2%}"),
              ("原收盘策略", f"{row.base_return:+.2%}"),
              ("收益差（百分点）", f"{row.excess*100:+.2f}"),
              ("跑赢的完整窗口", f"{wins} / {len(complete)}")])
    if result.folds.selected.nunique() == 1:
        st.write(f"每轮都选中「{result.folds.selected.iloc[0]}」。"
                 "这段样本未显示切换参数本身带来额外收益。")
    left, right = st.columns(2)
    with left:
        st.write("**观察条件**")
        for label, passed in result.checks.items():
            st.caption(("✓　" if passed else "未满足　") + label)
    with right:
        st.write("**结果对假设有多敏感**")
        if len(complete) > 1:
            st.write(f"去掉收益差最大的完整窗口后，剩余窗口连乘的收益差为 "
                     f"**{result.without_best*100:+.2f} 个百分点**。")
        st.write(f"滑点升至 10 个基点时，收益差为 **{result.stress.excess.iloc[-1]*100:+.2f} 个百分点**。")
        st.caption("窗口之间可能相关。通过观察条件不代表统计显著，正式策略保持原样。")
    view = st.segmented_control("验证明细", ["逐窗表现", "参数敏感性", "压力与归因", "训练明细"],
                                default="逐窗表现", required=True, key="opt_detail")
    {"逐窗表现": _windows, "参数敏感性": _sensitivity, "压力与归因": _stress,
     "训练明细": _trials}[view](result)
    st.download_button("下载验证简报与明细", bundle(result),
                       f"滚动验证_{result.folds.test_end.iloc[-1]:%Y%m%d}.zip", "application/zip",
                       icon=":material/download:", on_click="ignore")


def render(source, root):
    st.subheader("策略优化与稳健性验证")
    bond_stamp = _stamp(root / "d_fqt0" / f"{treasury.CODE}.csv")
    universe = st.segmented_control("候选范围", ["溢价与国债", "仅溢价"],
                                    default="溢价与国债" if bond_stamp else "仅溢价",
                                    required=True, key="opt_universe")
    if universe == "仅溢价":
        bond_stamp = None
    elif not bond_stamp:
        st.info("本地缺少 511260 不复权日线。可以选择「仅溢价」继续。")
        return
    stamps = tuple(_stamp(root.parent / "premium" / f"{c}.csv") for c in close_day.CODES)
    identity = (source, root, (*stamps, _stamp(root.parent / "VIX_History.csv")), bond_stamp)
    sample = _inputs(*identity)
    n = len(sample.days)
    st.caption(f"{sample.days[0]:%Y-%m-%d} 至 {sample.days[-1]:%Y-%m-%d}　·　{n} 个连续观察日　·　"
               f"{len(opt.candidates(sample.bonds))} 种配置　·　仅使用本地历史数据")
    left, center, right = st.columns(3)
    train = left.selectbox("滚动训练天数", [40, 60, 90, 120, 160], index=3 if n >= 150 else 1,
                           key="opt_train")
    test = center.selectbox("每期验证天数", [10, 20, 30, 40, 60], index=2, key="opt_test")
    cash = right.number_input("各组期初现金（元）", min_value=1., value=100_000., step=10_000.,
                              key="opt_cash")
    settings = opt.Settings(train, test, cash)
    token = (identity, settings, opt.VERSION)
    with st.expander("候选规则、评分与数据覆盖"):
        st.write("中度限制只指正溢价低于 20% 且分位在 80% 至 95% 之间（含 80%，不含 95%）。"
                 "对受限的新增权重，分别尝试放行 0%、25%、50%。更高溢价仍按原规则处理。"
                 "联合验证将余款的 0%、50%、100% 分配给国债，熔断时全部退回现金。")
        st.write("得分为训练净收益减最大回撤幅度。候选须有成交、净收益为正、回撤加深不超过 1 个百分点，"
                 "且得分比原策略高至少 0.25 个百分点。得分相同时优先低换手，再取较小参数。无合格候选则保留原策略。")
        st.write("训练末日收盘确定参数，按原周度节奏复核，最早次日开盘成交。采用不复权价格，"
                 "五只 ETF 未另计分红，现金不计息，国债按除息日确权。历史数据可能有修订。")
        st.caption(f"快照 {sample.snapshot}　·　" + "".join(sample.notes))
    if n < train + test:
        st.info(f"当前至少需要 {train+test} 日，还缺 {train+test-n} 日。可缩短窗口或补齐本地行情。")
        return
    full, tail = divmod(n-train, test)
    st.caption(f"预计 {full} 个完整窗口" + (f"和 1 个 {tail} 日尾窗" if tail else "") +
               "。训练和验证只在独立账户运行，不写入账本或收盘计划。")
    if st.button("运行滚动验证", type="primary", key="opt_run", icon=":material/play_arrow:"):
        bar = st.progress(0., "准备独立账户…")
        try:
            result = opt.validate(sample, settings, progress=lambda i, total:
                                  bar.progress(i / total, f"已完成 {i} / {total} 次回放"))
            st.session_state["opt_last"] = (token, result)
        finally:
            bar.empty()
    last = st.session_state.get("opt_last")
    if last and last[0] == token:
        _results(last[1])
    elif last:
        st.info("数据或实验设置已改变。请重新运行验证以查看对应结果。")
