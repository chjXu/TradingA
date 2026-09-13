"""把算好的数字排成表。**不 import streamlit。**

排版是纯函数，所以可以单测：给定一个指标字典，返回一张表；某个键缺失时
渲染成「—」而不是抛 `KeyError`。

最后这条听起来是小事，其实不是：`analytics.summarize` 在净值长度 `<= 1`
时**刻意不加** `all_metrics`，所以区间只有一天时 `sharpe`、`calmar` 这些键
根本不存在。界面那一格应当是「—」（"算不出来"），而不是让整页崩掉。
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import pandas as pd

from ..analytics.summary import Check

__all__ = [
    "MISSING",
    "FAILURE_COLUMN",
    "CHECKS_COLUMN",
    "MARK_COLUMNS",
    "checks_table",
    "fills_table",
    "format_value",
    "marks_table",
    "metrics_table",
    "reason_summary",
    "rejections_table",
    "sweep_table",
    "weights_table",
]

#: 缺失或算不出来的那一格。
MISSING = "—"


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and value != value:      # NaN
        return True
    if value is pd.NaT or value is pd.NA:
        return True
    # pandas 的缺失哨兵不止上面两个（`np.datetime64("NaT")`、nullable 标量…）。
    # `pd.isna` 才是权威判据，但它对**列表/数组**返回的是数组而不是布尔。
    # 用"有没有长度"区分二者——不要用 `isinstance(verdict, bool)`：
    # numpy 的 `np.bool_` **不继承** Python 的 `bool`，那个判断会漏掉
    # 它，于是 `np.datetime64("NaT")` 这类仍然落到 `str(value)` 分支。
    try:
        verdict = pd.isna(value)
    except (TypeError, ValueError):
        return False
    if hasattr(verdict, "__len__"):
        return False
    return bool(verdict)


#: 数值型格式：先 `float()` 再套格式串。
_NUMERIC_FORMATS = {
    "pct": "{:+.2%}",       # 带正负号——收益列靠它区分涨跌
    "pct_abs": "{:.2%}",    # 波动/胜率/回撤这类天然非负的量，不加号
    "num": "{:,.2f}",
    "ratio": "{:.3f}",
    "int": "{:,.0f}",
}


def format_value(value: Any, kind: str = "text") -> str:
    """按类型格式化一个值。缺失一律返回「—」。

    ★ 数值型**先 `float()` 再套格式串**，转换失败就退回 `str()`。
    这一步不是防御性编程，是挡一个真实且安静的坑：`_METRIC_LAYOUT` 里把一个
    日期列标成了 `num`（或者将来某个指标改成了时间类型）时，`f"{ts:,.2f}"`
    **不报错**——`datetime.__format__` 认不得 `,.2f`，会把格式串**原样
    返回**，于是界面上出现一格字面量 `',.2f'`。看着像排版没错，实际是
    数据没显示。宁可显示原始值，也不要显示一个看起来格式正确的假值。
    """
    if _is_missing(value):
        return MISSING

    if kind in _NUMERIC_FORMATS:
        try:
            return _NUMERIC_FORMATS[kind].format(float(value))
        except (TypeError, ValueError):
            return str(value)

    if kind == "date":
        try:
            return f"{pd.Timestamp(value):%Y-%m-%d}"
        except (TypeError, ValueError):
            return MISSING

    return str(value)


#: 指标表的骨架：`(分组, 显示名, 键, 格式)`。
#:
#: 刻意写死而不是"把字典里的键全列出来"——`summarize` 会返回五十多个键，
#: 全列出来等于没有重点，而其中有十几个是中间量（`n_periods`、
#: `trade_n_open_lots`、`trade_open_shares`…）读者根本不需要看。
_METRIC_LAYOUT: tuple[tuple[str, str, str, str], ...] = (
    ("收益", "期末净值", "final_equity", "num"),
    ("收益", "累计收益", "total_return", "pct"),
    ("收益", "年化收益", "annual_return", "pct"),
    ("收益", "年化波动", "annual_volatility", "pct_abs"),
    ("收益", "日胜率", "win_rate", "pct_abs"),
    ("收益", "最好的一天", "best_day", "pct"),
    ("收益", "最差的一天", "worst_day", "pct"),

    ("风险", "最大回撤", "max_drawdown", "pct"),
    ("风险", "回撤谷底", "max_drawdown_trough", "date"),
    ("风险", "回撤修复", "max_drawdown_recovery", "date"),
    ("风险", "夏普比率", "sharpe", "ratio"),
    ("风险", "索提诺比率", "sortino", "ratio"),
    ("风险", "卡玛比率", "calmar", "ratio"),
    ("风险", "VaR 95%", "var_95", "pct"),
    ("风险", "CVaR 95%", "cvar_95", "pct"),

    ("交易", "成交笔数", "n_fills", "int"),
    ("交易", "被拒笔数", "n_rejections", "int"),
    ("交易", "累计换手", "turnover", "num"),
    ("交易", "累计成本", "total_costs", "num"),
    ("交易", "　其中费用", "total_fees", "num"),
    ("交易", "　其中滑点", "total_slippage", "num"),
    ("交易", "平仓笔数", "trade_n_trades", "int"),
    ("交易", "平仓胜率", "trade_win_rate", "pct_abs"),
    ("交易", "盈亏比", "trade_profit_factor", "ratio"),
    ("交易", "单笔期望", "trade_expectancy", "num"),
    ("交易", "平均持有天数", "trade_avg_holding_days", "num"),

    ("基准", "年化阿尔法", "alpha", "pct"),
    ("基准", "贝塔", "beta", "ratio"),
    ("基准", "信息比率", "information_ratio", "ratio"),
    ("基准", "跟踪误差", "tracking_error", "pct_abs"),
    ("基准", "上行捕获", "up_capture", "ratio"),
    ("基准", "下行捕获", "down_capture", "ratio"),
    ("基准", "相关系数", "correlation", "ratio"),
)


def metrics_table(data: Mapping[str, Any]) -> pd.DataFrame:
    """指标字典 → 一张两列（项目 / 数值）的表。

    `group` 只用于界面分栏，返回的帧里保留它，方便调用方按需切分。
    """
    rows = [
        {"分组": group, "项目": label, "数值": format_value(data.get(key), kind)}
        for group, label, key, kind in _METRIC_LAYOUT
    ]
    return pd.DataFrame(rows, columns=["分组", "项目", "数值"])


def checks_table(checks: Iterable[Check]) -> pd.DataFrame:
    """自检清单 → 一张表。

    ★ 「结论」那一列区分**三种**状态，不是两种：通过（✓）、失败（✗）、
    以及"只报告不判定"（·）。最后一类不是装饰——换手率、拒单率、
    未平仓批次没有"正确值"，但它们不报出来读者就无法判断结果该不该采信。
    """
    rows = [
        {
            "结论": check.symbol,
            "状态": {True: "通过", False: "失败", None: "仅供参考"}[check.ok],
            "检查项": check.name,
            "详情": check.detail,
        }
        for check in checks
    ]
    return pd.DataFrame(rows, columns=["结论", "状态", "检查项", "详情"])


def _side_label(side: Any) -> str:
    return {"buy": "买入", "sell": "卖出"}.get(str(side), str(side))


def fills_table(result, limit: int | None = None) -> pd.DataFrame:
    """成交明细 → 一张表。

    `slippage` 单独成列而不是并进成本：它已经**含在成交价里**了
    （`Fill.price` 是扣完滑点的价），所以"成本"那一列只算显性费用，
    免得看的人以为要再加一遍。
    """
    frame = result.fills
    if frame is None or frame.empty:
        return pd.DataFrame(columns=[
            "日期", "标的", "方向", "股数", "成交价", "金额",
            "佣金", "印花税", "过户费", "滑点", "依据"])

    out = pd.DataFrame({
        "日期": pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d"),
        "标的": frame["code"],
        "方向": frame["side"].map(_side_label),
        "股数": frame["shares"].astype("int64"),
        "成交价": frame["price"].round(4),
        "金额": frame["gross"].round(2),
        "佣金": frame["commission"].round(2),
        "印花税": frame["stamp_duty"].round(2),
        "过户费": frame["transfer_fee"].round(2),
        "滑点": frame["slippage"].round(2),
        "依据": frame.get("reason", ""),
    })
    return out.tail(limit) if limit else out


def rejections_table(result, limit: int | None = None) -> pd.DataFrame:
    """被拒的订单，**按原因归类后**排在前面。

    `diagnostics["rejection_reasons"]` 已经按频次排好了。这个计数值得看：
    日频轮动策略的拒单率可以到六成，其中绝大多数是"不足一手"这类噪声，
    真正的信号（跌停卖不掉、资金不足）会淹没在里面。先看分布，再看明细。
    """
    frame = result.rejections
    if frame is None or frame.empty:
        return pd.DataFrame(columns=["日期", "标的", "方向", "原因"])

    out = pd.DataFrame({
        "日期": pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d"),
        "标的": frame["code"],
        "方向": frame["side"].map(_side_label),
        "原因": frame["reason"],
    })
    return out.tail(limit) if limit else out


def reason_summary(result) -> pd.DataFrame:
    """拒单原因 → 张数。"""
    reasons: Mapping[str, int] = result.diagnostics.get("rejection_reasons", {})
    if not reasons:
        return pd.DataFrame(columns=["原因", "笔数"])
    return pd.DataFrame(
        [{"原因": reason, "笔数": count} for reason, count in reasons.items()]
    )


#: 标记明细的列。**顺序写死**：界面上的顺序就是读者拿它核对上面那行计数的
#: 顺序，交给 dict 的插入序会随调用方生成行的顺序悄悄变。
MARK_COLUMNS: tuple[str, ...] = ("类别", "区间", "交易日", "说明")


def marks_table(rows: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """数据浏览的标记明细 → 一张表。

    行由 `quant.ui.browse.BrowseData.mark_rows()` 生成：**停牌按段一行**
    （`区间` 是"起 → 止"，`交易日` 是段长），其余按天一行。这个口径属于那
    一边（`quant.report` 反过来 import `quant.ui` 是分层倒置），这里只管
    排版与列序。

    空输入返回**带列的空表**：`st.dataframe` 拿到完全没有列的表会渲染成
    一片空白，而那和"这段数据一个标记都没有"在屏幕上是同一个样子。
    """
    return pd.DataFrame(
        [{col: format_value(row.get(col)) for col in MARK_COLUMNS}
         for row in rows],
        columns=list(MARK_COLUMNS),
    )


def weights_table(result) -> pd.DataFrame:
    """每个标的的期初 / 期末权重。"""
    weights = result.weights
    if weights is None or weights.empty:
        return pd.DataFrame(columns=["标的", "期初权重", "期末权重"])

    return pd.DataFrame({
        "标的": list(weights.columns),
        "期初权重": [format_value(weights[c].iloc[0], "pct_abs") for c in weights.columns],
        "期末权重": [format_value(weights[c].iloc[-1], "pct_abs") for c in weights.columns],
    })


# ------------------------------------------------------------------ 参数扫描

#: 失败原因那一列。格子记录里放的就是这个键。
FAILURE_COLUMN = "失败原因"

#: 自检那一列，渲染成 `"5/5"`，没全过时加个 ✗。
#:
#: ★ 每格都必须带上它**自己**的自检结论。收益最高的那一格自检没过，是这张
#: 表最值得看见的画面——只留收益数字就等于把它藏起来了。
CHECKS_COLUMN = "自检"


def sweep_table(
    cells: Sequence[Mapping[str, Any]],
    *,
    axis_labels: Mapping[str, str],
    columns: Sequence[tuple[str, str, str]],
) -> pd.DataFrame:
    """参数扫描的明细表：一格一行。

    ## 输入契约

    `cells` 里每项是**一格的扁平记录**：

    * 轴取值 —— 键就是 `axis_labels` 里的那些键，值**已经是显示文本**
      （`SweepAxis.spec.label_for` 转好的）。放在这里转，是因为"`daily`
      该显示成每日"这件事属于轴的定义（`quant.ui.sweep`），不属于排版；
      而 `quant.report` 反过来 import `quant.ui` 是分层倒置。
    * 指标 —— 键值直接来自指标字典。
    * `checks_passed` / `checks_total` —— 这一格的自检。
    * 可选的 `FAILURE_COLUMN` —— 失败标题；成功格为空。

    `columns` 是 `(键, 显示名, 格式)`，格式走 `format_value` 的既有种类。

    ## 列顺序

    **轴在前，指标在后，不按任何指标排序。** 按收益排好序再展示第一名是
    变相鼓励过拟合——而这张表的用法是"看看整片网格长什么样"。

    `失败原因` 这一列**只在有格子失败时才出现**，而且紧跟在轴后面：全成功
    时它是一整列「—」（纯噪声），有失败时它又必须立刻看得见——一行全是
    「—」的指标配上屏幕最右边一个原因，等于没有原因。
    """
    axis_names = list(axis_labels)
    any_failure = any(cell.get(FAILURE_COLUMN) for cell in cells)

    rows = []
    for cell in cells:
        row = {axis_labels[key]: format_value(cell.get(key)) for key in axis_names}
        if any_failure:
            row[FAILURE_COLUMN] = format_value(cell.get(FAILURE_COLUMN))
        for key, label, kind in columns:
            row[label] = format_value(cell.get(key), kind)
        row[CHECKS_COLUMN] = _checks_cell(cell)
        rows.append(row)

    order = [axis_labels[key] for key in axis_names]
    if any_failure:
        order.append(FAILURE_COLUMN)
    order += [label for _key, label, _kind in columns]
    order.append(CHECKS_COLUMN)
    return pd.DataFrame(rows, columns=order)


def _checks_cell(cell: Mapping[str, Any]) -> str:
    """一格的自检渲染成 `"5/5"`，没全过时加个 ✗。"""
    passed = cell.get("checks_passed")
    total = cell.get("checks_total")
    if _is_missing(passed) or _is_missing(total) or not total:
        return MISSING
    mark = "" if passed == total else " ✗"
    return f"{int(passed)}/{int(total)}{mark}"
