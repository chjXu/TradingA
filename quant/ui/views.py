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

import streamlit as st

from ..analytics import summary as _summary
from ..data import names
from ..report.figures import (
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
from . import browse, keys, sweep
from .browse import GAP_LABEL
from .runner import RunOutcome

#: 行选载入的回调：收到被选中的那一格。
LoadCell = Callable[["sweep.Cell"], None]

__all__ = [
    "render_browse",
    "render_browse_blocked",
    "render_browse_empty",
    "render_empty",
    "render_failure",
    "render_results",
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


def render_empty() -> None:
    """还没有任何结果时的首屏。"""
    st.title("量化回测")
    st.info(
        "在左边选好标的与策略，点「▶ 运行回测」。\n\n"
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
        "⚠️ 左侧配置已经改过了，**下面还是上一次运行的结果**。"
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
    """扫描配置有错时的右半屏。

    侧栏已经把每条错误都列出来了，这里只说明"为什么右边什么都没有"——
    空白屏幕会让人以为程序卡住了。
    """
    st.title("参数扫描")
    st.error("扫描设置还不完整，左边标红的地方改一下。")
    if messages:
        st.caption(f"当前有 {len(messages)} 处问题。")


def render_sweep_empty(axes: Sequence["sweep.SweepAxis"]) -> None:
    """设置好了但还没跑。"""
    st.title("参数扫描")
    st.info(
        "左边选好两个轴和各自的取值，点「▶ 运行回测」。\n\n"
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
    st.title("参数扫描")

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
