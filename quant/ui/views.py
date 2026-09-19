"""右侧结果渲染。

**只跟 `RunOutcome` 打交道**，不碰引擎、不碰配置翻译——所以这个模块里
也没有一处 `if strategy == ...`。

## 过期结果是这一层最危险的东西

Streamlit 每次交互都会重跑整个脚本，而结果留在 `session_state` 里。
于是有个很难自己发现的状态：**用户改了左侧参数、还没点运行，右边
显示的是上一次的数字**。

两种误解都致命——以为改动生效了（照着错数字调参），或者以为改动
没生效（反复点运行、怀疑程序坏了）。所以 `render_results` 必须拿到
"当前配置的指纹"，和结果自带的指纹比一比，不一样就在最上面挂警示条。
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from ..analytics import summary as _summary
from ..data import names
from ..report.figures import (
    BOLL_COLORS,
    DOWN_COLOR,
    MA_COLORS,
    UP_COLOR,
    equity_drawdown_figure,
    heatmap_figure,
    kline_figure,
    weights_figure,
)
from ..report.tables import (
    checks_table,
    fills_table,
    format_value,
    marks_table,
    metrics_table,
    reason_summary,
    rejections_table,
    sweep_table,
    weights_table,
)
from . import browse, keys, market, presets, sweep
from .browse import GAP_LABEL
from .runner import RunOutcome

#: 行选载入的回调：收到被选中的那一格。
LoadCell = Callable[["sweep.Cell"], None]

__all__ = [
    "MARKET_CALIBER",
    "render_browse",
    "render_browse_blocked",
    "render_browse_empty",
    "render_empty",
    "render_failure",
    "render_market_header",
    "render_market_panel",
    "render_market_title",
    "render_quant_header",
    "render_results",
    "render_section_placeholder",
    "render_stale_warning",
    "render_sweep",
    "render_sweep_blocked",
    "render_sweep_empty",
]

#: 指标卡上先亮出来的几项。其余五十多个在"指标表"标签页里。
#: KPI 卡：`(标题, 指标键, 单位, 拿来对比的基准指标键)`。
#:
#: ★ 对比值是**同一个键**在基准自己身上的取值（`summary.benchmark_metrics`），
#: 卡片上写的是**差值**而不是基准的水平值。写水平值会让那张卡的绿箭头变成
#: 一条假消息：基准涨了 12%，箭头是绿的，但用户会读成"我的策略好"。
#: 写差值，箭头的方向才等于"比基准好还是差"。
#:
#: ★ 最大回撤 / 胜率 / 成交笔数**没有**对比：前两个的"好"是**越小越好**，
#: 而 `st.metric` 的箭头只认正负；成交笔数则根本没有基准可谈（基准不交易）。
#: 硬塞一个反色箭头只会让这一行里一半的箭头含义相反。
#:
#: ★ `trade_win_rate` 只在**有成交**时才存在（`summary.summarize`），没有成交
#: 就显示「—」——那是"算不出来"，不是"胜率 0%"。
_HEADLINE = (
    ("累计收益", "total_return", "pct", "total_return"),
    ("年化收益", "annual_return", "pct", "annual_return"),
    ("最大回撤", "max_drawdown", "pct", None),
    ("夏普比率", "sharpe", "ratio", "sharpe"),
    ("胜率", "trade_win_rate", "pct", None),
    ("成交笔数", "n_fills", "int", None),
)

#: 明细页最多铺多少行。**不是分页**——v1 只在会话里看，
#: 几千行一次性铺出去会让浏览器卡住，而滚动看一千行和看五万行没区别。
_ROW_LIMIT = 500


def render_quant_header() -> None:
    """「量化」那一格的主区抬头。

    ★ 和 `render_market_header` 是同一件事：主区得点出**自己在哪一格**，
    不然"还没做"和"坏了"在屏幕上是一个样子。`tests/test_ui_app.py` 里
    `at.main.title` 那条断言钉着的就是这个。

    ★ **两个模式都用它**（2026-09-19 起）：扫描那三个 `render_sweep*` 原来
    各自有一个 `st.title("参数扫描")`，现在归这一条抬头 + 主区顶上那排模式
    标签说——两个 h1 叠着就是两行同样的大字。

    ★ 所以它必须画在**配置区之前**（`app._quant_page` 的第一句）：抬头在
    "这一格是哪一格"，配置与结果都在它下面。
    """
    st.title("量化")


def render_section_placeholder(section: str, blurb: str) -> None:
    """一级导航那一格的**内容还没接上**时，主区写什么。

    ★ 必须点出**是哪一格**、以及它以后装什么（`blurb` 来自 `widgets`，别在这里
    再抄一份）。用户点「行情」看见一片空白，分不清是"还没做"还是"坏了"——
    而这两件事他该做的下一步完全不同。
    """
    st.title(section)
    st.info(f"**「{section}」还没接内容。**{blurb}")
    st.caption("一级导航里还有两格是壳，接一个开一个。")


def render_empty() -> None:
    """还没有任何结果时的首屏。

    ★ 抬头**不在这里**（`render_quant_header` 画）：它说的是"这一格是哪一格"，
    和"有没有结果"无关——写在这里，跑完一次之后抬头就没了。
    """
    st.info(
        "在上面那几张卡里选好标的与策略，点「▶ 运行回测」。\n\n"
        "**代码记不住就直接填名字**——代码框里写「贵州茅台」和写 600519 "
        "是一回事（侧栏的「刷新名称表」会拉一份全市场名单存到本地）。\n\n"
        "行情走腾讯 / 新浪的免费接口，抓到之后落到本地缓存：同一个区间"
        "跑第二遍不再联网。"
    )
    st.markdown(
        """
        第一次用建议按这个顺序看：

        1. **净值 vs 基准** —— 策略到底有没有跑赢？跑赢了是运气还是 beta？
        2. **回撤水下** —— 最难受的时候有多难受，多久才修复。
        3. **持仓权重** —— 它真的按你写的权重在持仓吗。
        4. **自检清单** —— 每一条都打勾才值得相信上面的数字。
        """
    )


# ------------------------------------------------------------------ 失败

def render_failure(outcome: RunOutcome) -> None:
    """把一次失败渲染成"用户做错了什么"，而不是一段调用栈。"""
    failure = outcome.failure
    assert failure is not None, "render_failure 只应该收到失败的结果"

    if failure.is_framework_bug:
        # 框架 bug 的措辞必须和用户错误**明显不同**——否则用户会去反复
        # 改自己的配置，而问题在代码里。
        st.error(f"🐞 框架内部错误（不是你配错了）· {failure.stage}")
        st.markdown(f"**{failure.title}**")
        st.markdown(failure.detail)
        st.markdown(f"**这个应该能修：**{failure.hint}")
        with st.expander("完整调用栈（反馈问题时请附上）"):
            st.code(failure.traceback_text or "（没有调用栈）", language="text")
        return

    st.error(f"配置有问题 · {failure.stage}")
    st.markdown(f"**{failure.title}**")
    st.markdown(failure.detail)
    st.info(f"**怎么改：**{failure.hint}")


# ------------------------------------------------------------------ 结果

def render_stale_warning(current_key: str, result_key: str | None) -> bool:
    """当前配置与展示中的结果是否对不上。返回 True 表示**已过期**。

    只在**用户确实动过控件之后**才提示，而且提示的是"你看的是旧的"，
    不是"你错了"——用户完全可能就是想先改完再一起跑。
    """
    if result_key is None or current_key == result_key:
        return False
    st.warning(
        "⚠️ 上面的配置已经改过了，**下面还是上一次运行的结果**。"
        "点「▶ 运行回测」才会用新配置重跑。"
    )
    return True


def render_results(outcome: RunOutcome) -> None:
    """渲染一次成功的回测。"""
    result = outcome.result
    assert result is not None and outcome.ok

    _render_headline(outcome)
    _render_notices(outcome.notices)
    _render_figures(outcome)
    _render_tabs(outcome)


def _render_headline(outcome: RunOutcome) -> None:
    st.subheader("结果总览")
    metrics = outcome.metrics
    result = outcome.result
    assert result is not None
    # 基准**自己**的那几个数（累计 / 年化 / 夏普），给卡片算"比基准高多少"。
    # 没设基准时是空字典，那一行 delta 自然全都不显示。
    bm = _summary.benchmark_metrics(result)

    # 净值恒等式没通过时**先说这件事**——它意味着下面所有数字都不可信，
    # 此时把收益大字报放在最上面是在误导。
    identity = outcome.check("净值恒等式")
    if identity is not None and identity.ok is False:
        st.error(
            f"**净值恒等式没通过，下面的数字不要采信。**{identity.detail}"
        )

    # 上一行没挡住的话，成本为 0 也值得先说——用户可能只是忘了改回来，
    # 而"零成本"下的收益会明显好看。
    if outcome.spec.cost_preset == "zero":
        st.warning(
            "本次使用的是**零成本**口径。高出来的部分不是策略能力，"
            "是没扣佣金、印花税和滑点。"
        )

    columns = st.columns(len(_HEADLINE))
    for column, (label, key, kind, vs) in zip(columns, _HEADLINE):
        column.metric(
            label, _metric_text(metrics.get(key), kind),
            delta=_delta_text(metrics.get(key), bm.get(vs) if vs else None, kind),
        )

    st.caption(
        f"{outcome.spec.strategy} · {outcome.spec.start} → {outcome.spec.end} · "
        f"初始资金 {outcome.spec.initial_cash:,.0f} 元 · "
        f"成本「{outcome.spec.cost_preset}」· 成交模式「{outcome.spec.fill}」"
    )


def _metric_text(value: Any, kind: str) -> str:
    """指标卡上的文字。

    ★ 走 `format_value` 而不是直接 `f"{value}"`：区间太短时 `sharpe` 是
    NaN，指标卡上就会大大地写一个 **nan**。那是"算不出来"，不是"很差"。
    """
    return format_value(value, kind)


def _delta_text(value: Any, base: Any, kind: str) -> str | None:
    """卡片下面那行"比基准高多少"。给不出来就返回 `None`（卡片上不显示）。

    ★ **两边都得是数才给**。任何一边是 NaN 就让这一行整个不显示：差值是
    `nan` 时 streamlit 会照画不误，而一个红色的 `+nan` 比没有更糟——它看着
    像个结论。
    """
    if value is None or base is None or value != value or base != base:
        return None
    diff = float(value) - float(base)
    if kind == "pct":
        return f"{diff:+.1%} vs 基准"
    return f"{diff:+.2f} vs 基准"


def _render_notices(notices: Sequence[str]) -> None:
    """runner 攒下来的提醒。目前主要是"基准是怎么来的"。"""
    for notice in notices:
        st.caption(f"ℹ️ {notice}")


def _render_figures(outcome: RunOutcome) -> None:
    result = outcome.result
    assert result is not None

    st.subheader("净值与回撤")
    st.caption(
        "曲线用**自然日**网格（非交易日沿用前一日），和基准对齐；"
        "指标表里的年化、波动、夏普只算**交易日**——把非交易日喂进去会"
        "把波动率稀释掉。"
    )
    # ★ 净值与回撤**画在一张图里**（共用一条时间轴），不再上下两张：
    #   回撤的形状就是净值的导数，分开看等于让读者自己在脑子里叠，而两屏
    #   之外的"哪一段对应哪一段"是记不住的。
    st.pyplot(equity_drawdown_figure(result), clear_figure=True)


def _render_tabs(outcome: RunOutcome) -> None:
    result = outcome.result
    assert result is not None

    # ★ 顺序是**使用频率**的顺序：先看指标、再看成交，权重是"某段时间在买
    #   什么"才翻，自检清单只在数字可疑时看。权重以前占着主区一整块，
    #   而它是一张"偶尔才需要"的图。
    tab_metrics, tab_fills, tab_weights, tab_checks = st.tabs(
        ["指标表", "成交明细", "持仓权重", "自检清单"])

    with tab_metrics:
        _render_metrics_tab(outcome)
    with tab_fills:
        _render_fills_tab(outcome)
    with tab_weights:
        _render_weights_tab(outcome)
    with tab_checks:
        _render_checks_tab(outcome)


def _render_weights_tab(outcome: RunOutcome) -> None:
    result = outcome.result
    assert result is not None

    st.pyplot(weights_figure(result), clear_figure=True)


def _render_metrics_tab(outcome: RunOutcome) -> None:
    st.caption(
        "「—」表示这个数**算不出来**（区间太短，或者没有可算的样本），"
        "不是 0。"
    )
    table = metrics_table(outcome.metrics)
    st.dataframe(table, hide_index=True)

    weights = weights_table(outcome.result)
    if not weights.empty:
        st.caption("期末持仓权重")
        st.dataframe(weights, hide_index=True)


def _render_fills_tab(outcome: RunOutcome) -> None:
    result = outcome.result
    assert result is not None

    n_fills, n_rejections = result.n_fills, result.n_rejections
    if n_fills + n_rejections:
        st.caption(
            f"成交 {n_fills} 笔，被拒 {n_rejections} 笔"
            f"（拒单率 {n_rejections / (n_fills + n_rejections):.1%}）。"
            "拒单不都是故障——「不足一手」是资金分配到零股上的正常结果。"
        )

    summary = reason_summary(result)
    if not summary.empty:
        # 先看分布再看明细：日频轮动的拒单率可以过半，主因决定了
        # 下面那张表值不值得逐行读。
        st.markdown("**被拒原因分布**")
        st.dataframe(summary, hide_index=True)

    st.markdown("**成交明细**")
    fills = fills_table(result, limit=_ROW_LIMIT)
    if fills.empty:
        st.info("本次回测没有任何成交。")
    else:
        if len(result.fills) > _ROW_LIMIT:
            st.caption(f"只显示最后 {_ROW_LIMIT} 笔（共 {len(result.fills)} 笔）。")
        st.dataframe(fills, hide_index=True)

    st.markdown("**被拒明细**")
    rejections = rejections_table(result, limit=_ROW_LIMIT)
    if rejections.empty:
        st.info("没有任何订单被拒。")
    else:
        st.dataframe(rejections, hide_index=True)


def _render_checks_tab(outcome: RunOutcome) -> None:
    st.caption(
        "「仅供参考」的那些**没有正确值**（换手率、拒单率、未平仓批次），"
        "报出来是为了让你判断结果该不该采信，不是判定通过与否。"
    )
    checked = [check for check in outcome.checks if check.ok is not None]
    passed = sum(1 for check in checked if check.ok)

    if checked and passed == len(checked):
        st.success(f"有判定的 {len(checked)} 条检查全部通过。")
    elif checked:
        st.error(f"有判定的 {len(checked)} 条里有 {len(checked) - passed} 条没过。")

    st.dataframe(checks_table(outcome.checks), hide_index=True)


# ------------------------------------------------------------------ 参数扫描

def render_sweep_blocked(messages: Sequence[str]) -> None:
    """扫描配置有错时的主区。

    错误本身已经在配置区那行 `st.warning` 里列出来了，这里只说明"为什么
    下面什么都没有"——空白的屏幕会让人以为程序卡住了。
    """
    st.error("扫描设置还不完整，上面标出的地方改一下。")
    if messages:
        st.caption(f"当前有 {len(messages)} 处问题。")


def render_sweep_empty(axes: Sequence["sweep.SweepAxis"]) -> None:
    """设置好了但还没跑。"""
    st.info(
        "在上面那张「扫描设置」卡里选好两个轴和各自的取值，点「▶ 开始扫描」。"
        "\n\n"
        f"当前网格：**{axes[0].label}** × **{axes[1].label}**"
        f" = {len(axes[0].values) * len(axes[1].values)} 格。"
    )
    st.markdown(
        """
        这个页面**不是**用来"调出最优参数"的。它回答的是另一个问题：
        **换一组参数，结论还成不成立？**

        一片平坦的网格（隔壁格子数字差不多）说明参数不敏感；
        一根孤立的尖峰说明那多半是拟合了这段历史的噪声。
        """
    )


def render_sweep(
    result: "sweep.SweepResult",
    *,
    metric_key: str,
    on_load: LoadCell,
) -> None:
    """渲染一次扫描。"""
    # ★ 警示在数字**之前**，不是下面一行小字。
    #
    # 顺序由 `test_the_warning_is_emitted_before_the_numbers` 钉住——它查的是
    # **本函数的源码**，因为 `AppTest` 按类型聚合元素、看不见跨类型的渲染序
    # （`at.main.children` 只有一个占位元素）。往下挪是最容易"顺手"犯的错，
    # 而挪下去之后那句话就从**拦阻**降级成了免责声明。
    st.warning(
        "这张图是**样本内**最优。在同一段历史上挑参数，挑到的多半是噪声——"
        "网格上的最高点不是一个可采信的结论。请看整片网格的形状，"
        "以及每一格自己的自检结论。"
    )

    _render_sweep_summary(result)
    _render_heatmap(result, metric_key)
    _render_sweep_table(result, on_load)


def _render_sweep_summary(result: "sweep.SweepResult") -> None:
    rows, cols = result.shape
    total = len(result.cells)
    st.caption(
        f"{rows} 行 × {cols} 列 = {total} 格 · "
        f"纵轴「{result.axes[0].label}」· 横轴「{result.axes[1].label}」"
    )

    if result.n_checks_failed:
        # 收益最高的那格自检没过，是这张图最值得看见的画面——所以它
        # 不能只体现在表里某个 ✗ 上。
        st.info(
            f"**{total} 格里有 {result.n_checks_failed} 格自检没全过。**"
            f"自检没过意味着那一格的数字连「自洽」都没做到，"
            f"看收益之前先看它。明细表最后一列有逐格结论。"
        )
    if result.n_failed:
        st.warning(
            f"{result.n_failed} 格没跑出来，在图上画成**灰色**。"
            f"灰色是「算不出来」，和「算出来了但很差」是两件事——"
            f"别把灰色当成好格子。"
        )


def _render_heatmap(result: "sweep.SweepResult", metric_key: str) -> None:
    column = next((c for c in sweep.HEAT_METRICS if c.key == metric_key),
                  sweep.HEAT_METRICS[0])
    best = result.best_cell(column.key, higher_is_better=column.higher_is_better)

    st.pyplot(_heatmap_figure(result, column, best), clear_figure=True)

    st.caption(
        "灰色格子 = 没跑出来或算不出这个指标。方框标出的是**样本内**该指标"
        "最高的一格——它是个观测结果，不是推荐。"
    )


def _heatmap_figure(result: "sweep.SweepResult", column, best):
    """`SweepResult` → `figures.heatmap_figure` 要的裸数组。

    ★ 适配放在这儿，**不放进 `quant/report/`**：`SweepResult` 住在
    `quant.ui`，而 `report` 反过来 import `ui` 是分层倒置——`views.py`
    import `report` 才是对的方向。
    """
    y_axis, x_axis = result.axes
    return heatmap_figure(
        result.metric_grid(column.key),
        row_labels=[y_axis.spec.label_for(v) for v in y_axis.values],
        col_labels=[x_axis.spec.label_for(v) for v in x_axis.values],
        metric_label=column.label,
        kind=column.kind,
        higher_is_better=column.higher_is_better,
        row_axis_label=f"{y_axis.label}（行）",
        col_axis_label=f"{x_axis.label}（列）",
        best=None if best is None else (best.row, best.col),
    )


def _render_sweep_table(result: "sweep.SweepResult", on_load: LoadCell) -> None:
    st.subheader("逐格明细")
    st.caption(
        "**点某一行就把那一格的参数载回单次回测**（模式会自动切过去），"
        "然后可以直接点运行看它的净值、成交和自检。\n\n"
        "行序就是网格序，和上面热力图的行列一一对应；**没有按任何指标"
        "排序**——按收益排好序再展示第一名，是变相鼓励过拟合。"
    )

    table = sweep_table(
        sweep.table_rows(result),
        axis_labels={axis.key: axis.label for axis in result.axes},
        columns=[column.as_table_column for column in sweep.TABLE_METRICS],
    )

    event = st.dataframe(
        table, hide_index=True, width="stretch",
        # `on_select="rerun"` 让选中行立刻触发一次重跑；`single-row` 是因为
        # 载入的目标是**一格**配置，多选没有意义。
        on_select="rerun", selection_mode="single-row",
        key=keys.SWEEP_TABLE,
    )

    selected = list(event.selection.rows)
    if not selected:
        return
    index = selected[0]
    if 0 <= index < len(result.cells):
        on_load(result.cells[index])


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
    """还没选标的（或所选都被取消了）时的右半屏。"""
    st.title("数据浏览")
    st.info(
        "在左边「1 · 标的」里选至少一个标的，这一页就会画出它的行情。\n\n"
        "它给的不是「这只票能不能买」，而是**回测用的那份数据长什么样**："
        "哪里停牌、哪里是一字板、哪天的成交量是 0。"
        "这些事在结果页里只以「拒单原因」的形式出现，而日频轮动的拒单里"
        "有一半以上是「不足一手」——真正的停牌和一字板全被淹在里面。"
    )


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

    # ★ 计数行**永远**打印，含 0。没有它的话，"一个标记都没有"和
    # "标记逻辑坏了"在屏幕上是同一个样子（`docs/semantics.md` §2.5）。
    st.caption(data.counts_text())

    for note in data.notes:
        st.caption(f"ℹ️ {note}")

    st.pyplot(_kline_figure(data), clear_figure=True)
    st.caption(_BROWSE_CALIBER)

    gap = GAP_LABEL
    with st.expander(f"标记明细 · {gap}按段、其余按天", expanded=False):
        st.caption(
            f"**{gap}合并成一段一行**（`区间` 是起→止，`交易日` 是段长），"
            "其余按天一行。逐行数出来的条数应该和上面那行计数对得上。"
        )
        st.dataframe(
            marks_table(data.mark_rows()), hide_index=True, width="stretch"
        )

    st.caption(
        "数据是**现场抓取的真实行情**（前复权）。这一页只是让数据的样子"
        "变得看得见，不是投资依据。"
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

#: 行情页的口径说明。**页头印一遍，页面上别处不再提**。
#:
#: ★ 2026-09-18 起口径是**逐只**挑的（`presets.MARKET_FQTS`：前复权优先，
#:   该标的没有复权序列才退不复权，理由全写在那个常量的 ★ 里），四格可能
#:   各不相同——但**格子里不逐格标注**：用户当天点名不要那一行（"不需要添加"），
#:   所以口径只在这句话里讲。★ 别"顺手"把它加回每一格下面。
#: ★ 于是这句必须把**两档的后果**都说到：退档那一格的跳空是分红 / 送股。
MARKET_CALIBER = (
    "口径：**优先前复权**（除权日的跳空已经被填平）；通道里没有复权序列的标的"
    "退回**不复权**——那种标的的跳空是分红 / 送股，不是行情。指数没有除权除息，"
    "两档是同一份数据。回测那条路固定前复权，和这一页是分开的。"
)


def render_market_header() -> None:
    """行情页的抬头：标题 + 口径 + 那句"不是投资依据"。"""
    st.title("行情")
    st.caption(MARKET_CALIBER)


def render_market_title(panel: "presets.MarketPanel") -> None:
    """一个区域的标题。**画在框外面**。

    ★ 和 `render_market_panel` 分成两个函数，是因为它们要落在**两个不同的
      块**里：标题在框上方，框里是下拉 + K 线。`app._market_page` 为此铺了
      两行列——上一行不带边框放标题，下一行 `border=True` 放框。两个函数
      各自只画自己的那一半，谁也不必知道版面怎么摆。
    """
    st.markdown(f"#### {panel.title}")


def render_market_readout(view: "market.PanelView") -> None:
    """一格顶上那行读数：叠在 K 线上的那几条线在**最后一根**上的值，带方向箭头。

    ★ **这一行是图上那几条线唯一的"哪条是哪条"**（2026-09-18 起）：plotly
      的图例被用户点名删掉了（它默认贴在图的右边，几条「—— MA5」占掉一格
      半屏宽里实实在在的一竖条）。所以这里的颜色**必须**和线一致，而且
      一条都不能漏——漏了那条线在页面上就没有名字了。
      ★ 同一天用户还点名删了另外两行，**都是故意的，别"修"回来**：①报价行
      （最新价 / 涨跌幅 / 开 高 低）②成交量均线那一行。三行删掉的理由是同
      一个——它们各占一行，占的是 K 线的高度。★ 报价那一套（`market.Quote` /
      `last_quote`）和量均线那一套（`volume_ma_readout` / `_volume`）**都留着、
      都有单测**，它们才是"口径"这件事的载体，删的只是页面上那两行字。
      ★ 于是成交量那三条线**只剩颜色这一个身份**（图例、读数行都没了）：
      它们引的是价格那张 `MA_COLORS`，同窗口同色——见 `_market_chart` 里
      那三条 trace 的 ★。

    ★ **读的是哪一组、颜色用哪张表，都跟着这一格叠的是哪一套**（`view.overlay`
      ，2026-09-18 加的均线 / 布林线二选一）：均线走 `MA_COLORS[w]`、布林线走
      `BOLL_COLORS[key]`，两处都是**直接下标**，和画图那一层同一个来源——
      各写一份色号的话，同一个 MA5 在读数里一个蓝、在图上另一个蓝。
      找不到颜色会当场 `KeyError`：那是"加了线没补颜色"，正该响。
      ★ 两张色表**用同一套键名**（窗口 / `upper`·`mid`·`lower`），所以下面
      那句 `colors[point.key]` 两边通用，不必在这里写两个分支。
      ★ **箭头和数值同一个颜色**（东财那一页就是这样）：它是这一格读数的
      一部分，不是另一个东西，另给一个灰会让 `MA60 3,9xx↓` 看着像两截。

    ★ 值取**最后一根**（"最新"）。跟着十字光标走的那种读数是另一件事，
      这一页还没有光标（README 的「还没做」里记着）。

    ★ 均线那五格（布林线是三格）**在窄框里会自己折行**（`.q-lines` 上那条
      `flex-wrap`，见 `app._CSS`）。东财那一页是两行（5/10/20 一行、30/60
      一行）——那是**手机屏幕窄的结果**，不是排版设计：这里四格并排时框有多宽
      取决于窗口，框够宽就一行排完。★ 别为了让它在宽屏上也是两行去写死换行：
      那一行高度是从 K 线上抠的。

    ★ **取不到数的那一格什么都不画**（`view.ok` 为假）：那一刻 `view.frame`
      是 `None`，往下走是 `TypeError`（**不是** `QuantError`，`market.build`
      那层兜不住），一格的失败会**把整页带走**——而这正是 ①「一格失败只写
      一句话，不带走另外三格」要防的事。那一格的说明由
      `render_market_panel` 印（它才是画错误信息的地方），这里只是**不画**。
      ★ 于是它现在不能假设"调用方只在 ok 的时候叫我"——那正是 2026-09-18
      挪位置时踩到的：读数从 `render_market_panel` 里搬到它外面，那个
      `if view.ok` 就留在了原地。
    """
    if not view.ok:
        return

    colors = (BOLL_COLORS if view.overlay == presets.OVERLAY_BOLL else MA_COLORS)
    cells = "".join(
        f'<span style="color:{colors[point.key]}">'
        f"{point.label} {point.text}{point.arrow}</span>"
        for point in market.overlay_readout(view.frame, view.overlay)
    )
    st.markdown(f'<div class="q-lines">{cells}</div>', unsafe_allow_html=True)


def render_market_panel(view: "market.PanelView") -> None:
    """一个区域：K 线；取不到就写清楚为什么。

    ★ 取不到时**照样写清代码和名字**。"这一格是空的"和"这一格是空的，因为
    513880 在腾讯没有前复权序列"是两件事，后者才能让人知道下一步干什么。

    ★ 区域自带的 `note`（见 `presets.MarketPanel`）印在这个区域下面，不是
    页面顶上：它是**这一格特有**的说明。★ **2026-09-18 起四个区域都不带**
    （最后一条——「日韩指数」画的是代理基金——被用户点名删了，事实去了
    `presets.MARKET_PANELS` 上面的 ★）；下面那次打印**留着**，删的只是那段字。

    ★ 这次取数自己的 `note`（`market.short_note`）也印在这里，但**只在图上
    真的画了东西时才印**：那句话说的是"图上的第一根是 X"，图上什么都没有的时候
    印它就成了一句自相矛盾的话。

    ★ **它不画那行读数**（2026-09-18 起）：读数挪到了框里第三行、跟着「均线 ▾」
      一起（`widgets.market_overlay_row` 返回的槽位里由 `app._market_page` 填）。
      理由是"读数跟着哪一套"这件事**和那个下拉是同一次选择的两面**，摆在控件
      旁边才看得出是一回事（东财那一页也是「均线 ▾」后面跟着数值）。
      ★ 于是这里**只剩图 + 说明**，一行读数都不画——别"顺手"把它加回来：
      加回来就是同一个读数印两遍。
    """
    if not view.ok:
        st.error(f"**{view.code} {view.name}**：{view.error}")
    else:
        # ★ `height="stretch"`（2026-09-18 起）：图的**高度跟着窗口走**，
        #   由 `app._CSS` 里那条 `[data-testid="stPlotlyChart"]` 规则定
        #   （`clamp(340px, 50vh - 22rem, 720px)`）。
        #   ★ 别再写回 `height=_MARKET_CHART_HEIGHT` 那种死数，也别把
        #   `height` 交给 plotly 的 `layout`——`layout.height` 是**像素**，
        #   服务端不知道窗口多高（这一页也就没法自适应了）。下面
        #   `_market_chart` 里那个 `height` 已经删掉，理由写在那里。
        st.plotly_chart(_market_chart(view), width="stretch", height="stretch",
                        config=_MARKET_CONFIG)
        if view.note:
            st.caption(view.note)

    if view.panel.note:
        st.caption(view.panel.note)


#: plotly 图的交互配置。
#:
#: ★ `scrollZoom`：滚轮缩放。**默认是关的**——plotly 的原生行为里滚轮是
#:   滚页面，而这一页要的是"滚轮缩放 K 线"，所以必须显式打开。
#: ★ `displaylogo`：右下角那个 plotly 水印，页面里不该有。
#:
#: ★ 拖动是**移动**（`dragmode="pan"`，在 `_market_chart` 里）而不是 plotly
#:   默认的框选缩放：用户说的"移动"就是按住拖走。框选缩放留在工具栏里，
#:   滚轮已经能缩放了，不需要让拖拽也变成缩放。
_MARKET_CONFIG = {"scrollZoom": True, "displaylogo": False}

#: 图高（像素）。★ 上下两块（K 线 + 成交量）加起来的高度：太高会把第二排
#: 挤出屏幕，四张图要能同屏对比才有意义；太矮则 K 线的形态挤没了。
#:
#: ★ **2026-09-18 起它不再是"画上去的高度"，只是那条 CSS 规则的地板**
#:   （`app._CSS` 里 `[data-testid="stPlotlyChart"]` 那条 `clamp()`）：真正的
#:   图高跟着**窗口高度**走（`st.plotly_chart(height="stretch")`），这个数
#:   只保证"再小的窗口也画这么高"。
#:   ★ 服务端**不知道窗口多高**——所以这个值只能交给 CSS，不能在 Python 里
#:   按 `session_state` 之类的东西去猜。谁要改图高，改的是那条 CSS。
#:   ★ 那个 `clamp()` 的中段（`50vh - 22rem`）是**照实测倒推**的，算式和
#:   实测数据都写在 `app._CSS` 那段注释里——两处记同一次测量只会走样，
#:   所以这里不抄一遍。
#:   ★ 这个数**不再是**"四格同屏"的保障：那条 CSS 已经保证"装得下就一定
#:   装得下"（整页 = 实测 645px 固定开销 + 2×图高）。地板这一档（视口高不到
#:   约 1384px）与改之前**逐像素一样**——最后一格底边 1325px，所以视口高
#:   ≥ 1325px 时仍然是一屏装得下，再高才让图把余量吃掉。
_MARKET_CHART_HEIGHT = 340

#: 成交量那一块占整张图的比例。★ K 线是主角：给成交量和 K 线一样高的话，
#: 图上的信息量翻倍但可读量减半（看 K 线的人先看形态，成交量是佐证）。
#: 0.22 大约是一格 75px——分得清放量缩量，又不至于抢走 K 线的地方。
_MARKET_VOLUME_SHARE = 0.22

#: 行情页横轴上那排日期的写法。★ **只在这一处用**（`_market_chart` 的 x）：
#: 分类轴的刻度标签就是类别名本身，所以这个格式直接决定了底下印什么。
#: 不带分隔符是照东方财富那一页——半屏宽的一格里并排 4 个日期，`2026-09-17`
#: 那两横占掉的地方是从 K 线上抠出来的。页面别处（图下面的 `short_note`、
#: 浏览页的区间标题）仍写 `2026-09-17`，那里是整句话，不差这两个字符。
#: ★ 日期**唯一**是这条的隐含前提：`%Y%m%d` 一天一个串，重复的话分类轴会把
#:   两根蜡烛合并成一个类别。日 / 周 / 月 / 年四档取的都是"那一格最后一根
#:   真实行情那天"（`market.resample`），所以天然唯一。
_MARKET_DATE_FORMAT = "%Y%m%d"


def _overlay_traces(view: "market.PanelView") -> list[tuple[str, Any, str]]:
    """K 线那格要叠哪几条线：`[(trace 名, 序列, 颜色), …]`。

    ★ **二选一**（`view.overlay`，用户 2026-09-18 选的）：均线那五条和布林线
      那三条**不同时画**——一起画就是十一条线挤在一格里，而图上只表现为
      "看着有点乱"，不报错。东财那一页也是「均线 ▾」下拉二选一。
    ★ 两侧都是"在**取回的一整帧**上算"（`market.moving_averages` /
      `market.bollinger_bands` 的 docstring），所以默认视野的第一根上就有值、
      预热的空点恰好是窗口那 `w-1` 个。
    ★ 颜色按**身份**下标取：均线是窗口（`MA_COLORS[w]`）、布林线是
      `upper / mid / lower`（`BOLL_COLORS[key]`）。两个表都**不 `.get(…, 灰)`**：
      加载了一条线却没决定颜色，宁可当场 `KeyError`——浏览页那边 `_draw_ma`
      退到灰的写法在这里是个坑，那根灰线看着像个正经图例，没人会去查。
    ★ 名字（`MA5` / `量MA5` / `BOLL-upper`）**不进图例也没有悬停浮层**，只给
      测试和"哪条是哪条"用——`hovermode=False` 之下页面上一个字都看不到它。
      两条同名的话测试就指不出是哪一条了。
    """
    frame = view.frame
    if view.overlay == presets.OVERLAY_BOLL:
        return [(f"BOLL-{key}", series, BOLL_COLORS[key])
                for key, series in market.bollinger_bands(frame).items()]
    return [(f"MA{window}", series, MA_COLORS[window])
            for window, series in market.moving_averages(frame).items()]


def _market_chart(view: "market.PanelView"):
    """`PanelView` → 一张**可缩放、可拖动**的 plotly K 线，下面挂成交量。

    ★ 为什么这一页不用 `figures.kline_figure`（浏览页那张 matplotlib 图）：
      静态 PNG 缩放不了。这一页要的是"先看最近一截，想看更多自己缩"，
      而 matplotlib 那张只能整段画完。代价是两张 K 线的画法各有一套，
      共同的那部分（**红涨绿跌**）靠 `report.figures` 的色号对齐。

    ★ 横轴是**等距的分类轴**（`type="category"`），不是日期轴——用户点名要的
      是券商 app 那个观感：蜡烛**肩并肩**，周末与长假不占位置。日期轴上
      "周五→周一"中间是**空的**（实测上证指数一年里有 45 处这样的 3 天空档，
      外加春节 9 天），于是整张图看着断断续续。
      ★ 代价要认下来：分类轴上**时间不再是等距的**——停牌三个月和停牌一天，
      在图上是同一个宽度。这一页问的是"它长什么样"，时间跨度由四个周期的
      选择表达（日 / 周 / 月 / 年各是一格一天 / 一周 / 一月 / 一年）；
      要判"哪一段有缺口"是**浏览页**的事，它那边的位置轴上缺口看得见。
      ★ x 传的是 **`%Y%m%d` 字符串**（`_MARKET_DATE_FORMAT`），不是
      `DatetimeIndex`：分类轴的刻度标签就是类别名本身，直接传时间戳的话标签
      会是 `2026-09-16T00:00:00.000000000` 那种一长串。
      ★ 格式是 **`20260917` 这样不带分隔符**的（东方财富那一页的写法）。四个
      日期并排在**半屏宽**的一格里，10 个字符的 `2026-09-17` 比 8 个字符的
      多占两成宽度——而这一排的每个字符都在跟 K 线抢地方。
      ★ 这个格式**只在这里用**：页面别处（图下面的 `short_note`、浏览页）
      仍然写 `2026-09-17`，那里是给人读的整句，不差这两个字符。
      ★ 合并成周 / 月 / 年线之后这一点照旧：一格还是那个周期的**最后一根
      真实行情**那天（`market.resample`），缩放和拖动都是同一套。

    ★ y 轴**不设固定区间**（`autorange`）：初始视野只是取回的那一段的一部分
      （日线是最近三个月 / 一年），若把 y 钉在初始视野的高低点上，缩回整段时
      上面那段就被裁掉了——**图上少一截而不报错**，这种最危险。代价是初次
      渲染时 y 的跨度是整段的，初始视野那段看着会扁一点；用户一缩放，y 就
      跟着可见窗口重算了。

    ★ 默认视野的长度**跟着周期走**（`view_window(frame, view.period)`），
      所以四种周期打开时的密度是接近的——日线三个月 ≈ 周线十五个月 ≈ 月线
      六十三个月 ≈ 60 来根。★ 年线那一档故意给到超过任何通道能提供的长度，
      于是它落到夹取上、变成"全部画出来"。

    ★ **没有 rangeslider**（图下面那条能拖的条）：那一块地方给了成交量。
      "移动"由 `dragmode="pan"` 承担（按住图拖走），"缩放"由滚轮承担——
      少了 rangeslider 并不少一项能力。
      ★ 它**必须显式写 `rangeslider.visible = False`**，光"不写"是关不掉的：
      plotly 前端会给**蜡烛图**自己配一条（plotly.js 的 candlestick / ohlc
      defaults 里各有一句 `layout._requestRangeslider[xaxis] = true`）。
      这个坑的假修复是断言"我们的 layout 里没有可见的 rangeslider"——我们
      一个字都没写时它照样通过（`tests/test_ui_app.py` 里那条现在钉的是
      显式的 `False`）。

    ★ 成交量**按当根 K 线的方向着色**（收 ≥ 开用涨色，否则用跌色），和上面
      那根蜡烛是同一个判据。成交量本身只有大小没有方向，单独一排灰柱子读不
      出"放量上涨还是放量下跌"——而那正是这一排要回答的问题。

    ★ 成交量那一块的 y **不给缩放**（`fixedrange`）：它和 K 线共用横轴，
      滚轮缩放时两条轴会一起被拉，成交量被拉成一条直线之后就没法看了。

    ★ **量均线叠在成交量那格**（`market.volume_moving_averages`，2026-09-18
      照着东方财富那一页加的），排在柱子**之后**（z 序，见下面的循环）。
      它算的也是**取回的那一整帧**，所以默认视野的第一根上就有值。
      ★ 窗口表是 `VOLUME_MA_WINDOWS`（5/10/20），**故意和价格那张分开**：
      改价均线不该把量均线一起改掉（理由写在那张表下面）。上限必须
      `<= max(MA_WINDOWS)`——`lookback_years` 的预热是按最长均线定的。
      ★ 颜色引**同一张** `MA_COLORS`：同窗口同色是**故意**的（和东财不一样，
      那一页价、量各一套色号；而且东财那几支是给深色底调的，本来也搬不过来）。
      ★ 这条现在是**这三条线的身份里唯一剩下的东西**：图例删了（2026-09-18），
      量均线那一行读数也删了（同一天，用户点名）——`render_market_volume_ma`
      已经不在了，能认出"哪条是 MA5"的只有"它和价格那格的 MA5 同色"。

    ★ **K 线那格叠的是均线或布林线，二选一**（`view.overlay`，用户 2026-09-18
      选的，照东财那一页那个「均线 ▾」下拉）——哪几条、什么颜色、z 序都在
      `_overlay_traces` 里，这里不重复。两条共同的规矩：都在**取回的一整帧**
      上算（默认视野的第一根上就有值），都**不进图例的"两根都给"那套**
      （它们不是涨跌语义，所以不按涨跌着色，也不需要 `line` + `fill` 两份）。
      ★ 窗口数的是**根数**，不随周期换算：年线上的 MA5 是"5 根年线"= 5 年。
      这是主流券商 app 的做法，也是 `browse.MA_WINDOWS` 那张表本来的意思。
    """
    frame = view.frame
    assert frame is not None                  # 调用方只在 `ok` 时进来
    assert len(frame) > 0
    # ★ 三条 trace **共用同一个 x**：分类轴的类别表是按"出现的先后"收集的，
    #   三条给不同的写法（时间戳 / 字符串）就会编出两份类别表，画出来错位。
    x = frame.index.strftime(_MARKET_DATE_FORMAT)

    volume_colors = [UP_COLOR if up else DOWN_COLOR
                     for up in (frame["close"] >= frame["open"])]

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        row_heights=[1.0 - _MARKET_VOLUME_SHARE, _MARKET_VOLUME_SHARE],
        vertical_spacing=0.02,
    )
    fig.add_trace(
        go.Candlestick(
            x=x,
            open=frame["open"], high=frame["high"],
            low=frame["low"], close=frame["close"],
            # ★ 两根都要给：`line.color` 是影线，`fillcolor` 是实体。只给一个
            #   的话另一半还是 plotly 出厂配色——**绿涨红跌**，正好反过来。
            increasing={"line": {"color": UP_COLOR}, "fillcolor": UP_COLOR},
            decreasing={"line": {"color": DOWN_COLOR}, "fillcolor": DOWN_COLOR},
            name=f"{view.code} {view.name}",
            showlegend=False,
        ),
        row=1, col=1,
    )
    # ★ 叠线紧跟在蜡烛后面加，**在成交量之前**：同一格里后面的 trace 画在
    #   上面，所以这个顺序让叠线**压在蜡烛之上**（反过来蜡烛会把细线盖掉）。
    #   ★ 这个顺序现在**只有测试和"谁盖谁"两件事依赖它**：图例已经删了
    #   （见下面 `showlegend` 那段），所以别再拿"图例顺序"当加在这里的理由。
    #   `tests/test_ui_app.py` 按 `traces[1:1 + len(MA_WINDOWS)]` 取均线，
    #   动了这里要一起动。
    #   ★ 叠的是哪几条、什么颜色，全在 `_overlay_traces` 里（均线 / 布林线
    #   二选一，那是用户 2026-09-18 选的）。
    #   ★ 叠线**不进**"两根都给"那一套：涨跌色是蜡烛的语义，均线和布林线
    #   都没有方向。
    for name, series, color in _overlay_traces(view):
        fig.add_trace(
            go.Scatter(
                x=x, y=series.values,
                mode="lines",
                line={"color": color, "width": 1.0},
                name=name,
                # ★ **不进图例**（2026-09-18 用户点名删掉的）。
                #   plotly 的图例默认贴在**图的右边**，五条 MA 就是那里
                #   一竖条「—— MA5 / —— MA10 / …」——一格只有半屏宽，这一竖
                #   条是从蜡烛身上切下来的。而且它和上面那行读数说的是同一件
                #   事，重复的那一份还更占地方。
                #   ★ `name` 照旧要给：它不进图例，但 `hovermode=False` 之下
                #   仍然没有别的地方会读它——留着是为了 trace 认得出来（测试
                #   和"哪条是哪条"都靠它），删了这里才是真的没有名字了。
                #   ★ 于是"哪条线是哪个窗口"**只剩上面那行读数一处**：
                #   `MA_COLORS[w]` 直接下标、五条一条都不能漏。
                showlegend=False,
            ),
            row=1, col=1,
        )

    fig.add_trace(
        go.Bar(
            x=x, y=frame["volume"],
            marker={"color": volume_colors},
            name="成交量",
            showlegend=False,
        ),
        row=2, col=1,
    )
    # ★ 量均线**必须排在成交量柱子之后**：同一格里后面的 trace 画在上面，
    #   排在柱子前面就是整条线被柱子盖住——数据全对，图上什么都看不见。
    #   （价格那几条均线的顺序同理，见上面；两处的理由都是 z 序，不是图例。）
    #   ★ 窗口表是 `market.VOLUME_MA_WINDOWS`（**和价格那张 `MA_WINDOWS` 是
    #   两张表**，理由在那张表下面）；算法同样是"在取回的整帧上 rolling"。
    #   ★ 颜色引的还是 `MA_COLORS`：同窗口两条线**故意**同色。★ 这条现在
    #   是这三条线**唯一的身份**——图例删了，量均线那一行读数也删了
    #   （都是 2026-09-18 用户点名），认得出"哪条是 MA5"就靠它和价格那格
    #   的 MA5 同色。改这里等于把三条线变成三条没有名字的线。
    #   ★ 名字带个「量」字，和价格那几条的 `MA5` 区分开——它不进图例、也没有
    #   悬停浮层，但测试靠它认 trace，两条同名的话就没法指哪条是哪条。
    for window, series in market.volume_moving_averages(frame).items():
        fig.add_trace(
            go.Scatter(
                x=x, y=series.values,
                mode="lines",
                line={"color": MA_COLORS[window], "width": 1.0},
                name=f"量MA{window}",
                showlegend=False,
            ),
            row=2, col=1,
        )

    # ★ 默认视野（约 60 根）。**两条横轴都写**，而且必须是同一个表达式：
    #   `shared_xaxes=True` 会把 `matches: "x2"` 挂在**上面**那条上（上面
    #   跟随下面），于是写在上面那条的 `range` 会被覆盖——覆盖之后**不报错**，
    #   只是"一打开就是一年"。写下面那条是跟着 `matches` 的方向走；上面那条
    #   再写一份，是防那个方向在别的版本里反过来。两处用同一个变量，
    #   所以不存在"两处不一致"这种失效方式。
    # ★ 分类轴上的 `range` 是**序号**（`market.view_indices`），不是日期。
    view_range = list(market.view_indices(frame, view.period))

    fig.update_layout(
        # ★ **这里不写 `height`**（2026-09-18 删的）：`layout.height` 是**死像素**，
        #   而这一页要的是"图跟着窗口高矮走"。图高由 CSS 定（`app._CSS` 的
        #   `.q-chart`），plotly 拿容器的高度自己算——所以这里必须留空，
        #   由 `st.plotly_chart(height="stretch")` 那条路走。
        #   ★ 别"补"回来：补上就是死数又赢了容器，页面上表现为"大屏上还是那么矮"，
        #   而不报错。`_MARKET_CHART_HEIGHT` 现在只是那条 CSS 的**地板**。
        # ★ 底下留 26px 给刻度日期。别压到 6：那排字高 20 上下，压没了不会报错，
        #   只是图上没有日期——而 K 线图没有日期基本等于没有用。
        # ★ **左边只留 8px**（原来是 46）：价格刻度改成画在**图里面**了
        #   （`ticklabelposition="inside"`，见下面 yaxis），左边那条空白
        #   就能还给蜡烛。四格并排时这 38px 是实打实的宽度。
        margin={"l": 8, "r": 8, "t": 6, "b": 26},
        dragmode="pan",
        # ★ **不弹悬停浮层**（`hovermode=False`）。
        #   原来这里是 `"x unified"`：鼠标扫过时在**被悬停那一格的顶部**弹一块
        #   汇总框（当天的开高低收 + 成交量）。落在成交量那格上时，那块框正好
        #   压在成交量上面——用户要的就是它别在。想要回悬停读数，把它改回
        #   `"x unified"`（汇总框）或 `"x"`（跟着光标的小标签，不占图顶）就行。
        hovermode=False,
        # ★ **不要图例**（`showlegend`）。plotly 默认把它贴在**图的右边**，
        #   五条均线就是那里一竖条——一格只有半屏宽，这一竖条是从蜡烛身上
        #   切下来的（用户 2026-09-18 点名删掉）。
        #   ★ **两条锁都要**：每条 trace 上写了 `showlegend=False`（见上面），
        #   这里再写一遍。理由是它们失效的方式不同——trace 上那条是**逐条**的，
        #   哪天加一条新 trace（比如以后要做的十字光标）忘了写，图例就自己
        #   回来了；`layout` 上这条是**总闸**，任何 trace 都翻不过来。
        #   和 rangeslider 那条同一个套路：能关掉它的地方全写上。
        #   ★ 于是"哪条线是哪个窗口"只剩图上方那行读数一处
        #   （`render_market_readout`）。
        showlegend=False,
        # ★ 刻度字压小：一格只有半屏宽，出厂字号会跟 K 线抢地方。
        font={"size": 11},
        # ★ 两条轴都**显式**写 `type="category"`，不把推断交给 plotly：不写的话
        #   轴的种类由前端看着数据决定（`%Y-%m-%d` 这种字符串在它眼里是日期），
        #   而那是**我们这边看不见、也测不出来**的一件事——图上只会悄悄地
        #   回到"周末占位置"那副样子。有测试钉着这两个 `type`。
        # ★ **必须显式关掉 rangeslider**（图下面那条能拖的滑块）。
        #   `layout` 里**不写**它是没用的：plotly 前端自己会给蜡烛图要一条
        #   ——plotly.js 里 candlestick / ohlc 的 defaults 各有一句
        #   `layout._requestRangeslider[axId] = true`，而 rangeslider 组件的
        #   `handleDefaults` 判据是"输入里有 rangeslider **或者** 被请求过"，
        #   于是那条滑块会自己冒出来。写进 `visible: False` 之后，同一处
        #   `coerce` 会照着输入走，前端才真的不画。
        #   ★ 这个坑的假修复长这样：`assert not layout["xaxis"].get(
        #   "rangeslider", {}).get("visible", False)` —— 我们一个字都没写时
        #   它是**通过**的。测试钉的必须是这个显式的 `False`。
        #   ★ "下面那条能拖的滑块"用户明确不要：移动由 `dragmode="pan"` 承担。
        #   也**两条轴都关**：滑块挂在哪个轴上由 trace 决定，哪天换个画法就
        #   换了一条轴。
        # ★ 底下的日期标签**只要 4 个**（对标东方财富那一页）。
        #   `nticks` 是**按当前视野**挑的，不是钉死哪四天——缩放 / 拖动之后
        #   前端重挑一遍，标出来的还是那一段里均摊的四个。写死 `tickvals`
        #   做不到这件事（它跟着数据走，不跟着视野走），所以别换。
        #   ★ 分类轴上 `nticks` 能生效**没在浏览器里实测过**（plotly 的 schema
        #   收这个值，实测的是这个）；万一哪天前端不理它，退路是
        #   `tickmode="array"` + 自己按视野算 4 个 `tickvals`，但那就得跟着
        #   缩放重算，所以先留着 `nticks`。
        xaxis={"range": view_range, "type": "category", "title": None,
               "rangeslider": {"visible": False}},
        xaxis2={"range": view_range, "type": "category", "title": None,
                "rangeslider": {"visible": False}, "nticks": 4},
        # ★ 价格刻度画在**图里面**（`ticklabelposition="inside"`），不占左边那
        #   条空白——券商 app 都是这么放的，四格并排时省下的宽度很实在。
        #   代价是刻度字会**压在蜡烛上**（最左边那几根），这是明知的选择。
        #   ★ K 线那格的 y 不设固定区间（`autorange`），理由见上面的 docstring。
        yaxis={"title": None, "autorange": True, "fixedrange": False,
               "ticklabelposition": "inside"},
        yaxis2={"title": None, "fixedrange": True, "tickformat": ".2s",
                "ticklabelposition": "inside"},
    )
    return fig
