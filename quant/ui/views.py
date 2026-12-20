"""研究结果与扫描明细。保留旧行情组件供独立调用。"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import streamlit as st

from ..data import names
from ..report.figures import kline_figure
from .market_plot import MA_COLORS, BOLL_COLORS, UP_COLOR, DOWN_COLOR, build as _market_chart, chart_html
from ..report.tables import format_value, marks_table
from . import browse, charts, keys, market, presets, sweep
from .browse import GAP_LABEL
from .dashboard import chart, results as render_results
from .runner import RunOutcome

LoadCell = Callable[["sweep.Cell"], None]


def render_failure(outcome: RunOutcome) -> None:
    failure = outcome.failure
    category = "程序内部错误 · " if failure.traceback_text else ""
    st.error(f"{category}{failure.stage} · {failure.title}")
    st.write(failure.detail)
    if failure.hint:
        st.info(failure.hint)
    if failure.traceback_text:
        with st.expander("错误详情"):
            st.code(failure.traceback_text, language="text")


def render_sweep_empty(axes: Sequence[sweep.SweepAxis]) -> None:
    rows, cols = (len(axis.values) for axis in axes)
    st.caption(f"将比较 {rows * cols} 组参数。所有组合使用同一份行情快照，账户分别计算。")


def render_sweep(result: sweep.SweepResult, *, metric_key: str, on_load: LoadCell) -> None:
    column = next(c for c in sweep.HEAT_METRICS if c.key == metric_key)
    grid = result.metric_grid(metric_key)
    valid = grid[np.isfinite(grid)]
    returns = result.metric_grid("total_return")
    returns = returns[np.isfinite(returns)]
    best = result.best_cell(metric_key, higher_is_better=column.higher_is_better)
    st.warning("样本内扫描使用同一段历史筛选参数并评分。请用独立区间或滚动验证复核结果。")
    a, b, c, d = st.columns(4)
    a.metric("运行成功", f"{len(result.cells) - result.n_failed} / {len(result.cells)}")
    b.metric("盈利组合占比", f"{(returns > 0).mean():.1%}" if len(returns) else "—")
    c.metric(f"{column.label}中位数", format_value(np.median(valid), column.kind) if len(valid) else "—")
    d.metric(f"样本内最佳{column.label}", format_value(best.metrics[metric_key], column.kind) if best else "—")
    y, x = result.axes
    st.caption(f"纵轴 · {y.label}　　横轴 · {x.label}　　空白表示缺少有效指标。")
    if result.n_failed or result.n_checks_failed:
        st.warning(f"{result.n_failed} 组运行失败，{result.n_checks_failed} 组未通过全部检查。")
    chart(charts.heatmap(np.where(np.isfinite(grid), grid, np.nan),
                         [x.spec.label_for(v) for v in x.values],
                         [y.spec.label_for(v) for v in y.values],
                         percent=column.kind in ("pct", "pct_abs"),
                         lower=not column.higher_is_better, centered=False))
    table = sweep.detail_table(result)
    st.markdown("**参数明细**")
    event = st.dataframe(table, hide_index=True, on_select="rerun",
                         selection_mode="single-row", key=keys.SWEEP_TABLE)
    selected = event.selection.rows
    left, right = st.columns(2)
    with left:
        if selected and selected[0] < len(result.cells):
            cell = result.cells[selected[0]]
            if cell.ok:
                # 固定按钮所对应的扫描行，点击重跑时表格选中状态可能已清空。
                st.button("载入单次回测", icon=":material/input:", on_click=on_load, args=(cell,))
            else:
                st.error(cell.outcome.failure_detail or cell.outcome.failure_title)
        else:
            st.caption("选择一行可载入该组参数。")
    right.download_button("下载扫描明细", lambda: sweep.export_csv(result),
                          "sweep.csv", "text/csv", on_click="ignore", icon=":material/download:")


# ------------------------------------------------------------------ 数据浏览

#: 图下面那句口径说明。三件事都要写出来，因为**图上都看不出来**：
#: 缺口是"日历减行情"推的（不是公告）、涨跌停按谁的规则判、均线数的是有行情
#: 的 bar（所以跨缺口不断开，看着像有数据）。
_BROWSE_CALIBER = (
    "口径：**数据缺口** = 交易日历上有、这份行情里没有（**成因未知**："
    "真停牌 / 还没上市 / 通道缺失——要确认得看交易所公告）；**涨跌停**按"
    "**标的自己的**交易规则判定（`Instrument` 由代码推出），旁边单列的是"
    "「回测里真拒单」的天数；**均线**按**有行情的 bar 数**算（与策略同口径），"
    "因此**跨缺口不会断开**：那段空白只能靠蜡烛的缺失和缺口标记来看。"
)


def render_browse_empty() -> None:
    """还没选标的（或所选都被取消了）时的空状态。"""
    st.title("数据浏览")
    with st.container(border=True):
        st.markdown("#### 选择标的查看数据质量")
        st.caption("图表会标出数据缺口、一字板、开盘贴板和零成交日期。")


def render_browse_blocked(message: str) -> None:
    """配置层面看不了（日期区间不合法、区间内没有交易日……）。

    侧栏未必看得出来哪里错了（`start > end` 在侧栏是合法的输入），
    所以这里必须把**原因**说出来，而不是只留一句"看不了"。
    """
    st.title("数据浏览")
    st.error(f"这一页现在画不出来：{message}")


def render_browse(data: "browse.BrowseData") -> None:
    """一只标的的 K 线 + 成交量 + 标记。"""
    st.title("数据浏览")

    # 摘要卡片始终显示计数（包括 0），将"没有事件"和"没有展示"区分开。
    st.caption(
        f"{_titled(data.code)} · {data.start:%Y-%m-%d} 至 {data.end:%Y-%m-%d} · "
        f"{data.n_sessions} 个交易日"
    )
    coverage = data.n_bars / data.n_sessions if data.n_sessions else None
    summary = st.columns(5)
    summary[0].metric(
        "行情覆盖", f"{data.n_bars:,} / {data.n_sessions:,}",
        delta="—" if coverage is None else f"{coverage:.1%}", delta_color="off",
    )
    summary[1].metric(
        GAP_LABEL, f"{len(data.suspended):,} 天",
        delta=f"{len(data.suspension_runs())} 段", delta_color="off",
    )
    summary[2].metric(
        "一字板", f"{len(data.one_word):,} 天",
        delta=f"回测拒单 {len(data.locked):,} 天", delta_color="off",
    )
    summary[3].metric("开盘贴板", f"{len(data.at_limit):,} 天")
    summary[4].metric("零成交", f"{len(data.zero_volume):,} 天")

    st.pyplot(_kline_figure(data), clear_figure=True)
    with st.expander("统计与标记口径"):
        st.caption(data.counts_text())
        st.caption(_BROWSE_CALIBER)
        for note in data.notes:
            st.caption(note)

    gap = GAP_LABEL
    with st.expander("标记明细", expanded=False):
        st.caption(f"{gap}按连续区间合并，其余标记按交易日列出。")
        st.dataframe(
            marks_table(data.mark_rows()), hide_index=True, width="stretch"
        )



def _titled(code: str) -> str:
    """图标题里的那只标的：**名字在前**，表里没有就只给代码。

    标题是浏览页唯一一处"我到底在看哪只"的地方，而代码记不住；但名字也**不能
    编**——表里没有（新上市 / 已退市 / 表太旧）时就只写代码，宁缺毋滥。
    """
    name = names.default_table().name_of(code)
    return f"{code} {name}" if name else code


def _kline_figure(data: "browse.BrowseData"):
    """`BrowseData` → `figures.kline_figure` 要的裸数组。

    ★ 适配放在这儿，**不放进 `quant/report/`**：`BrowseData` 住在
    `quant.ui`，而 `report` 反过来 import `ui` 是分层倒置——`views.py`
    import `report` 才是对的方向（同 `_heatmap_figure`）。

    ★ 标题**必须带标的代码**：`selectbox` 在选项集缩小时会**静默退回第一项**
    （实测），标题是唯一能让人看见"现在画的是另一只"的地方。
    """
    bars = data.bars
    return kline_figure(
        dates=data.grid.to_numpy(),
        x=data.x_of(bars.index),
        opens=bars["open"].to_numpy(),
        highs=bars["high"].to_numpy(),
        lows=bars["low"].to_numpy(),
        closes=bars["close"].to_numpy(),
        volumes=bars["volume"].to_numpy(),
        ma=dict(data.ma),
        marks=data.marks_for_chart(),
        mark_labels=data.mark_labels(),
        title=f"{_titled(data.code)} · {data.start:%Y-%m-%d} → {data.end:%Y-%m-%d}",
    )


# ------------------------------------------------------------------ 行情

#: 行情页的口径说明，收在页头的折叠说明里。
#:
#: ★ 2026-09-18 起口径是**逐只**挑的（`presets.MARKET_FQTS`：前复权优先，
#:   该标的没有复权序列才退不复权，理由全写在那个常量的 ★ 里）。页面不逐图
#:   标注口径，所以这里说明两档数据的含义。
#: ★ 退回不复权时，除权日的跳空来自分红 / 送股，不代表行情下跌。
MARKET_CALIBER = (
    "口径：**优先前复权**（除权日的跳空已经被填平）；通道里没有复权序列的标的"
    "退回**不复权**——那种标的的跳空是分红 / 送股，不是行情。指数没有除权除息，"
    "两档是同一份数据。回测那条路固定前复权，和这一页是分开的。"
)


def render_market_header() -> None:
    """行情工作区抬头；数据口径放进折叠说明，给行情图留出空间。"""
    st.markdown('<div class="q-page-eyebrow">MARKET DESK / 01</div>', unsafe_allow_html=True)
    st.title("行情")
    st.caption("指数与 ETF 行情 · 选择市场与周期，缩放并拖动查看历史走势")
    with st.expander("数据口径与限制"):
        st.caption(MARKET_CALIBER)


def render_market_title(panel: "presets.MarketPanel") -> None:
    """一个市场分区的标题。"""
    st.markdown(f"#### {panel.title}")


def render_market_panel(view: market.PanelView) -> None:
    """只在行情页使用独立的 Plotly 图，允许缩放后在本机重算两个纵轴。"""
    if not view.ok or view.frame.empty:
        st.info(view.error or "没有可显示的本地行情。")
        return
    st.iframe(chart_html(_market_chart(view)), height=542)
    if view.note:
        st.caption(view.note)
    if view.panel.note:
        st.caption(view.panel.note)
