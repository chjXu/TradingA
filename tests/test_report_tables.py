"""呈现层测试：纯函数排版。

这一层的价值全在"**键缺失时怎么办**"。`summarize` 返回的指标字典**不是
固定形状**的：净值长度 `<= 1` 时它刻意**不加** `all_metrics`，于是
`sharpe`、`trade_win_rate` 这些键根本不存在。界面那一格应当是「—」
（"算不出来"），而不是让整页崩掉。

所以这里的断言分两类：

* **格式化**是纯函数，直接喂各种值（None / NaN / NaT / 负数 / 缺失日期）；
* **键覆盖**用一次真实回测来钉——`_METRIC_LAYOUT` 里写错一个键名
  （比如把 `var_95` 写成 `var_95_pct`）的后果不是报错，而是那一格
  **永远显示「—」**，看起来跟"这个策略算不出来"一模一样。单靠读代码
  发现不了，必须拿真实结果对一遍。
"""

from __future__ import annotations

import math

import pandas as pd
import pytest

from quant.report.tables import (
    MISSING,
    FAILURE_COLUMN,
    _METRIC_LAYOUT,
    checks_table,
    fills_table,
    format_value,
    metrics_table,
    reason_summary,
    rejections_table,
    weights_table,
)
from quant.ui.browse import GAP_LABEL
from quant.ui.presets import DEFAULT_BENCHMARK, REAL_CODE_PRESETS
from quant.ui.runner import RunSpec, run

# ★ 真回测只认 6 位代码（`runner._check_codes` → `is_quote_code`），中文简称
#   在侧栏就被拦下了。这里以前写的是"沪深300ETF"那种简称——它属于**旧世界**：
#   那时数据源是合成器，标的只是一串自选的名字，不经过行情通道，所以什么
#   字符串都行。现在这四条 fixture 跑的是真引擎（见 `_offline_quotes`），
#   标的必须是真通道能取的那种代码。
CODES = tuple(REAL_CODE_PRESETS)
BENCHMARK = DEFAULT_BENCHMARK


class _Result:
    """只带 `fills` / `weights` / `diagnostics` 的空壳。

    用来构造真实回测**产生不出来**的退化输入（完全没有列的空帧）。
    真跑一个"零成交"的回测需要凑一堆条件，而这里要验的只是排版层
    对空输入的反应——用桩更直接，也更稳定。
    """

    def __init__(self, *, fills=None, weights=None, diagnostics=None):
        self.fills = pd.DataFrame() if fills is None else fills
        self.weights = pd.DataFrame() if weights is None else weights
        self.diagnostics = {} if diagnostics is None else diagnostics


def _spec(**overrides) -> RunSpec:
    spec = RunSpec(
        strategy="buy_and_hold",
        codes=CODES,
        params={"weights": {code: 1.0 for code in CODES}},
        start="2022-01-01",
        end="2024-06-30",
        benchmark=BENCHMARK,
    )
    return spec if not overrides else RunSpec(**{**spec.__dict__, **overrides})


@pytest.fixture(scope="module", autouse=True)
def _offline_quotes(offline_quotes):
    """★ 这个模块**所有**真回测都跑在离线行情上（合成源 + 落盘缓存）。

    autouse 而不是让每条测试自己声明：漏掉一条的症状是那条测试**悄悄联网**
    ——本机有网，它会绿，只是慢几十秒；等到没网的环境才红，红得莫名其妙。

    ★ 必须有它，而这些 fixture 又都是 module 作用域（同一个回测给十几条
    用例复用），所以用的是 `conftest.offline_quotes` 那个模块级版本——
    function 作用域的 `offline_real` 喂不进 module 作用域的 fixture。
    """
    return offline_quotes


@pytest.fixture(scope="module")
def outcome():
    result = run(_spec())
    assert result.ok, result.failure.detail if not result.ok else ""
    return result


@pytest.fixture(scope="module")
def churn_outcome():
    """一个**会调仓**的回测：`diversification` 每月再平衡。

    `buy_and_hold` 在这里不能用——它只买一次：
    3 笔成交、全部是 `buy`、**零拒单**。用它测成交明细等于在测
    "只有买入、没有卖出、没有拒单"这一种最特殊的情况，
    而界面上真正难看的表格（方向、拒单原因、限价）一个都覆盖不到。
    """
    result = run(_spec(
        strategy="diversification",
        params={"weights": [1 / 3, 1 / 3, 1 / 3], "cycle": "monthly"},
        benchmark=None,
    ))
    assert result.ok
    return result


@pytest.fixture(scope="module")
def short_outcome():
    """只有一个净值的回测——`all_metrics` 被跳过的那条路径。

    `_preflight` 要求 `start < end`，所以取不到"只有一天"；但取两天
    （2024-01-02 周二 → 01-03 周三）时 `n_periods == 1`，走的正是
    `summarize` 里那个分支。这条路径**真的能被用户点出来**，不是假想。
    """
    result = run(_spec(
        codes=(CODES[0],), params={"weights": {CODES[0]: 1.0}},
        start="2024-01-02", end="2024-01-03", benchmark=None,
    ))
    assert result.ok
    return result


# ----------------------------------------------------------------- 格式化

class TestFormatValue:

    @pytest.mark.parametrize("value", [None, float("nan"), pd.NaT, pd.NA, math.nan])
    def test_every_flavour_of_missing_becomes_a_dash(self, value):
        """`None` / `NaN` / `NaT` / `pd.NA` 都要落到「—」。

        四种都列出来是因为它们由**不同的子系统**产生：指标算出 NaN
        （波动率为 0 时夏普）、时间字段没有（从未回撤到谷底）、
        pandas 的缺失哨兵、以及 JSON 往返回来的 None。少处理一种，
        界面上就是一行 `NaT` 或 `nan`。
        """
        assert format_value(value, "num") == MISSING

    def test_pct_carries_an_explicit_sign(self):
        """收益列的正负号必须显式带上。

        `f"{0.05:.2%}"` 给的是 `5.00%`，"涨了还是跌了"要靠颜色或位置去猜。
        这是**收益/亏损**的列，`+` 是信息不是装饰。
        """
        assert format_value(0.0512, "pct") == "+5.12%"
        assert format_value(-0.0512, "pct") == "-5.12%"

    def test_pct_abs_does_not(self):
        """波动、胜率、回撤这类**天然非负**的量不加号——每一行都顶着 `+`
        反而看不出哪个是真的收益。"""
        assert format_value(0.0512, "pct_abs") == "5.12%"
        assert format_value(-0.0512, "pct_abs") == "-5.12%"

    def test_thousands_separators_on_money(self):
        assert format_value(1234567.891, "num") == "1,234,567.89"

    def test_ratio_keeps_three_decimals(self):
        assert format_value(1.23456, "ratio") == "1.235"

    def test_int_truncates_to_whole_and_separates(self):
        assert format_value(12345, "int") == "12,345"

    def test_date_is_rendered_day_granularity(self):
        assert format_value(pd.Timestamp("2024-03-05 15:00:00"), "date") == "2024-03-05"

    def test_an_unparseable_date_is_missing_not_an_exception(self):
        """`max_drawdown_trough` 在"从未回撤"时是个字符串或空值，
        硬转 `Timestamp` 会抛。宁可显示「—」。"""
        assert format_value("不是日期", "date") == MISSING

    def test_unknown_kind_falls_back_to_str(self):
        """未知格式不抛异常——排版层不是校验层，多一列总比整页崩了强。"""
        assert format_value("原样", "no_such_kind") == "原样"

    # ------------------------------------------------------------------
    # 下面两条挡的是同一类事：**排版层被喂了错的 kind**。
    #
    # `_METRIC_LAYOUT` 是手写的四元组表，把一个日期列标成 `num` 是很容易
    # 犯的错。而它的后果不是报错，是**看起来很对**：见下。

    def test_a_timestamp_in_a_numeric_column_does_not_leak_the_format_spec(self):
        """★ 真实踩过的坑：`f"{pd.Timestamp(...):,.2f}"` **不报错**。

        `datetime.__format__` 认不得 `,.2f`，会把格式串**原样返回**，
        于是界面上出现一格字面量 `",.2f"`——看着像排版没错，实际是
        数据整个没显示。这比抛异常危险得多，因为没人会去查一个
        "看起来正常"的格子。

        现在先 `float()` 再套格式；转不动就退回 `str()`，至少显示的是
        真值（哪怕没格式化）。
        """
        assert format_value(pd.Timestamp("2024-03-05"), "num") == "2024-03-05 00:00:00"

    def test_a_string_in_a_numeric_column_does_not_raise(self):
        """同理：文本落到数值列上应当原样显示，而不是让整页崩掉。"""
        assert format_value("算不出来", "num") == "算不出来"
        assert format_value("", "int") == ""

    def test_numeric_strings_are_still_formatted_as_numbers(self):
        """退回不能太激进：`"1234567.891"` 是能转的，就该按数字排。

        `object` 列的 DataFrame 里数字常常是字符串（比如从 CSV 读回来），
        直接 `str()` 会让一列里有的带千分位、有的不带。
        """
        assert format_value("1234567.891", "num") == "1,234,567.89"


# ----------------------------------------------------------------- 指标表

class TestMetricsLayout:

    def test_layout_keys_are_unique(self):
        """同一个键出现两次会让界面上出现两行同名指标，值还可能不一样
        （一行读到了、一行没读到），读者无从判断哪个是真的。"""
        keys = [key for _, _, key, _ in _METRIC_LAYOUT]
        assert len(keys) == len(set(keys))

    def test_every_layout_key_exists_in_a_real_result(self, outcome):
        """★ **这条是防"永远显示「—」"的唯一防线。**

        键名写错不会报错——`data.get(key)` 返回 None，`format_value`
        返回「—」，界面上就是一行"-"，和"这个策略真的算不出来"长得
        一模一样。改指标名（`all_metrics` 加前缀之类的重构）时会踩到。
        """
        missing = {key for _, _, key, _ in _METRIC_LAYOUT} - set(outcome.metrics)
        assert missing == set(), f"这些键在真实结果里不存在（会被渲染成 {MISSING}）：{missing}"

    def test_the_layout_deliberately_omits_internal_quantities(self, outcome):
        """布局是**写死**的，不是"把字典里的键全列出来"。

        这条钉住这个意图：`n_periods`、`trade_open_shares` 这类中间量
        刻意不上界面。如果哪天有人改成"自动列全部键"，这里会红。
        """
        shown = {key for _, _, key, _ in _METRIC_LAYOUT}
        assert "n_periods" not in shown
        assert "trade_open_shares" not in shown
        assert len(shown) < len(outcome.metrics)

    def test_row_count_matches_layout_so_no_row_is_dropped(self, outcome):
        """每一条布局项都要出一行——按分组筛选或透视时行数对不上会很难查。"""
        assert len(metrics_table(outcome.metrics)) == len(_METRIC_LAYOUT)

    def test_columns_and_groups_are_stable(self, outcome):
        table = metrics_table(outcome.metrics)
        assert list(table.columns) == ["分组", "项目", "数值"]
        # 分组按布局里首次出现的顺序排列，不按字母——读者按"收益→风险→交易"
        # 的顺序看，和布局声明的顺序一致。
        assert list(dict.fromkeys(table["分组"])) == ["收益", "风险", "交易", "基准"]

    def test_no_value_is_left_unformatted(self, outcome):
        """值列必须全是字符串，不能混进 float——`st.dataframe` 会按列推断
        类型，混装会让整列右对齐失效、小数位数各显示各的。"""
        assert metrics_table(outcome.metrics)["数值"].map(type).eq(str).all()


class TestDegenerateMetrics:

    def test_a_one_period_result_really_does_degrade(self, short_outcome):
        """先确认前提：短区间真的会退化。

        ★ 这里原来断言的是 `"trade_win_rate" not in metrics`，理由是"`n_periods
        <= 1` 时 `summarize` 整块跳过了交易那部分"。**那个理由从来不对**：
        `trade_*` 那一族键的有无只看 `result.fills` 空不空（见
        `summary.summarize`），和 `n_periods` 无关。它当时能过，是因为旧
        fixture 那只标的（一个中文简称，走的是合成器的自选清单）在这两天里
        **一笔都没成交**——而那是数据凑巧，不是这两条规则的关系。

        换到真代码（`600519`）之后成交发生了，于是键**在、值是 NaN**：
        两天的窗口里买入当天买、卖出要等下一次调仓，所以这一笔从头到尾
        没平仓。三种"算不出来"必须分清楚：

        * `sharpe`：键在，值 NaN——波动率算不出来；
        * `trade_win_rate`：键在，值 NaN——一笔都没平仓（`n_open_lots == 1`）；
        * 带基准的那些键（`alpha` / `beta` / `tracking_error`…）：
          **键直接不存在**——`benchmark=None` 时整块跳过，见
          `test_every_absent_key_lands_on_a_dash_row`。

        如果哪天改成"永远给全键、缺的填 NaN"，第一条断言就会退化成在测
        一件不会发生的事，所以前提钉在这里。
        """
        assert short_outcome.metrics["n_periods"] == 1
        assert "sharpe" in short_outcome.metrics
        assert short_outcome.metrics["sharpe"] != short_outcome.metrics["sharpe"]

        assert short_outcome.metrics["trade_n_trades"] == 0
        assert short_outcome.metrics["trade_n_open_lots"] == 1
        assert "trade_win_rate" in short_outcome.metrics
        assert (short_outcome.metrics["trade_win_rate"]
                != short_outcome.metrics["trade_win_rate"])

    def test_missing_keys_render_as_dash_instead_of_raising(self, short_outcome):
        """★ 计划里那条验证：算不出来的指标渲染成「—」，不是 `KeyError`。

        两格「—」的成因并不相同（一个是波动率算不出来，一个是这一笔
        从头到尾没平仓），但屏幕上必须是**同一个样子**——读者只需要知道
        "这个算不出来"，不需要区分是哪种算不出来。
        """
        table = metrics_table(short_outcome.metrics)

        def value_of(label: str) -> str:
            return table.loc[table["项目"] == label, "数值"].item()

        assert value_of("夏普比率") == MISSING        # 键在，值是 NaN（波动率为 0）
        assert value_of("平仓胜率") == MISSING        # 键在，值是 NaN（没平过仓）

    def test_every_absent_key_lands_on_a_dash_row(self, outcome, short_outcome):
        """缺的键**全部**要落成「—」，不能有漏网的。

        按"两个结果差在哪些键"来算，而不是手写一份清单——手写的清单
        会随着 `all_metrics` 演化而失效，而这条断言自动跟着走。
        （`short_outcome` 是 `benchmark=None` 的，所以缺的正是
        `alpha` / `beta` / `tracking_error` 那一族。）
        """
        absent = set(outcome.metrics) - set(short_outcome.metrics)
        assert absent, "前提失效：短区间没有缺任何键"

        table = metrics_table(short_outcome.metrics)
        layout = {key: label for _, label, key, _ in _METRIC_LAYOUT}
        for key in absent & set(layout):
            row = table.loc[table["项目"] == layout[key], "数值"].item()
            assert row == MISSING, f"{key}（{layout[key]}）没缺键却渲染成 {row!r}"

    def test_present_keys_still_render_their_value(self, short_outcome):
        """缺键不能连累没缺的——`final_equity` 在短区间里是有的。

        断言落在"能解析成一个和初始资金同量级的数"上，而不是字面量：
        具体净值取决于合成行情，钉死了每次改行情都要来改测试。
        """
        table = metrics_table(short_outcome.metrics)
        row = table.loc[table["项目"] == "期末净值", "数值"].item()
        assert row != MISSING
        assert 0.5e6 < float(row.replace(",", "")) < 1.5e6


# ----------------------------------------------------------------- 自检清单

class TestChecksTable:

    def test_three_states_are_distinguished(self, outcome):
        """★ 「结论」是**三态**，不是两态。

        `ok=None` 表示"只报告，不判定"——换手率、拒单率、未平仓批次
        没有"正确值"。把它们算成"失败"会让清单每天都红一片，
        算成"通过"又是撒谎。所以映射表必须是三项。
        """
        table = checks_table(outcome.checks)
        assert set(table["状态"]) <= {"通过", "失败", "仅供参考"}
        assert list(table.columns) == ["结论", "状态", "检查项", "详情"]

    def test_a_real_run_exercises_the_report_only_state(self, outcome):
        """真跑一次就必须出现「仅供参考」。

        如果三条状态里有一条在真实数据下从不出现，那它就是死代码，
        而"三态"这个设计也就退化成了两态。
        """
        table = checks_table(outcome.checks)
        assert "仅供参考" in set(table["状态"])

    def test_report_only_is_not_confused_with_failure(self, outcome):
        """逐条比对：`ok is None` 的必须是「仅供参考」，不能被算成「失败」。"""
        by_name = {check.name: check for check in outcome.checks}
        table = checks_table(outcome.checks).set_index("检查项")
        for name, check in by_name.items():
            expected = {True: "通过", False: "失败", None: "仅供参考"}[check.ok]
            assert table.loc[name, "状态"] == expected, name

    def test_the_symbol_column_matches_the_symbol_property(self, outcome):
        """「结论」列直接取 `Check.symbol`，不再自己映射一遍——

        两处各写一份 `{True: "✓"}` 迟早会漂移（改了一处忘了另一处），
        而「✓ 通过」和「· 仅供参考」在屏幕上差别很小，漂了也不容易发现。
        """
        table = checks_table(outcome.checks)
        assert list(table["结论"]) == [check.symbol for check in outcome.checks]

    def test_degenerate_result_produces_a_list_not_an_empty_frame(self, short_outcome):
        """短区间也要出自检清单——正因为结果可疑，才更需要看它。"""
        table = checks_table(short_outcome.checks)
        assert len(table) > 0


# ----------------------------------------------------------------- 成交与拒单

class TestFillsTable:

    def test_slippage_is_its_own_column_not_folded_into_cost(self, churn_outcome):
        """★ 滑点**已经含在成交价里**（`Fill.price` 是扣完滑点的价）。

        把它并进佣金列，看的人会以为要再加一遍；并进"金额"列更是直接
        重复计算。所以它单独一列。
        """
        table = fills_table(churn_outcome.result)
        assert "滑点" in table.columns
        for column in ("佣金", "印花税", "过户费"):
            assert column in table.columns
        # 显性费用三列 != 滑点列，说明确实是分开的两笔
        explicit = churn_outcome.result.fills["commission"].sum()
        assert explicit > 0

    def test_columns_are_chinese_and_ordered_for_reading(self, churn_outcome):
        assert list(fills_table(churn_outcome.result).columns) == [
            "日期", "标的", "方向", "股数", "成交价", "金额",
            "佣金", "印花税", "过户费", "滑点", "依据",
        ]

    def test_side_is_translated_and_both_directions_appear(self, churn_outcome):
        """调仓必然有买有卖。

        这条的前提是 fixture 真的在调仓——`buy_and_hold` 只有买入，
        拿它测方向列等于没测。真出现"只有一边"时，多半是再平衡逻辑
        坏了，而那种情况下这一格会先红。
        """
        table = fills_table(churn_outcome.result)
        assert set(table["方向"]) == {"买入", "卖出"}

    def test_shares_are_whole_numbers(self, churn_outcome):
        """A 股按整手成交，股数必须是整数——显示成 `100.0` 会让人以为
        引擎接受了零股。"""
        table = fills_table(churn_outcome.result)
        assert table["股数"].map(lambda v: float(v).is_integer()).all()

    def test_limit_keeps_the_most_recent_fills(self, churn_outcome):
        """`limit` 取的是**尾部**，不是头部。

        看成交明细是为了排查"最后这几次调仓干了什么"，开头那几笔
        买入几乎总是同一套"按权重买入、持有至今"。取头等于什么都不给。
        """
        full = fills_table(churn_outcome.result)
        assert len(full) > 10, "前提失效：成交太少，取尾部和取头部无法区分"

        limited = fills_table(churn_outcome.result, limit=5)
        assert len(limited) == 5
        assert list(limited["日期"]) == list(full["日期"].tail(5))

    def test_a_result_without_fills_still_gets_the_full_column_set(self, churn_outcome):
        """★ 空表也要有列名。

        `st.dataframe(pd.DataFrame())` 渲染出的是一片空白，读者无法
        区分"没有成交"与"这个功能坏了"。给全列名，界面就能显示
        "0 行 × 11 列"。

        用一个**完全没有列**的空帧来构造，这是最坏情况——`frame["side"]`
        在这种帧上会抛 `KeyError`。
        """
        table = fills_table(_Result(fills=pd.DataFrame()))
        assert table.empty
        assert list(table.columns) == list(fills_table(churn_outcome.result).columns)


class TestRejectionsTable:

    def test_columns(self, churn_outcome):
        table = rejections_table(churn_outcome.result)
        assert list(table.columns) == ["日期", "标的", "方向", "原因"]

    def test_reasons_are_not_empty_strings(self, churn_outcome):
        """拒单必须带原因。空原因会让"为什么没成交"彻底无从查起，
        而拒单率在日频轮动里可以过半。"""
        table = rejections_table(churn_outcome.result)
        assert len(table) > 0, "前提失效：这次回测没有拒单"
        assert (table["原因"].str.strip() != "").all()

    def test_reason_summary_agrees_with_the_diagnostics(self, churn_outcome):
        """★ 汇总表的数字必须和 `diagnostics` 一致。

        两处都从 `rejection_reasons` 出，但一处求和一处取原值——
        如果哪天有人给明细表加了 `limit`，汇总就不该跟着被截断。
        """
        expected = churn_outcome.result.diagnostics["rejection_reasons"]
        table = reason_summary(churn_outcome.result)
        assert dict(zip(table["原因"], table["笔数"])) == dict(expected)

    def test_reason_summary_totals_match_the_table_length(self, churn_outcome):
        """汇总的笔数之和 == 明细行数。对不上说明有一边漏了。"""
        total = int(reason_summary(churn_outcome.result)["笔数"].sum())
        assert total == len(rejections_table(churn_outcome.result))

    def test_rejection_reasons_are_ordered_by_frequency(self, churn_outcome):
        """已经按频次排好了——所以界面直接渲染即可，不必再排一次。

        这条把"顺手再 sort 一遍"这种改动钉住：`rejection_reasons`
        的顺序是有信息的（第一位就是主因）。
        """
        counts = list(reason_summary(churn_outcome.result)["笔数"])
        assert len(counts) > 1, "前提失效：只有一种原因，排序断言是空的"
        assert counts == sorted(counts, reverse=True)

    def test_an_empty_summary_gets_columns_not_an_exception(self):
        """一条拒单都没有时，汇总表要有列名（界面拿来占位）。"""
        table = reason_summary(_Result())
        assert list(table.columns) == ["原因", "笔数"]
        assert table.empty


class TestWeightsTable:

    def test_one_row_per_instrument(self, outcome):
        assert len(weights_table(outcome.result)) == len(outcome.result.weights.columns)

    def test_labels_stay_paired_with_their_own_values(self):
        """★ 这一层唯一真正危险的事：**标的和权重看错位**。

        与 `quant/ui/schema.py` 里"顺序即语义"是同一条规矩。
        用列序**刻意乱序**、且每列值唯一的桩来验——如果实现改成
        "先按字母排标的、再依次取列"，配对就会错开，而真实数据的
        列序恰好是字母序，**看不出任何异常**。
        """
        weights = pd.DataFrame(
            {"ZZZ": [1.0, 0.30], "AAA": [2.0, 0.20], "MMM": [3.0, 0.10]},
            index=pd.to_datetime(["2024-01-02", "2024-01-03"]),
        )
        table = weights_table(_Result(weights=weights))
        assert list(table["标的"]) == ["ZZZ", "AAA", "MMM"]
        assert list(table["期初权重"]) == ["100.00%", "200.00%", "300.00%"]
        assert list(table["期末权重"]) == ["30.00%", "20.00%", "10.00%"]

    def test_start_and_end_weights_come_from_the_first_and_last_row(self):
        """期初取第一行、期末取最后一行——不是最大/最小值。

        取 max/min 看着"更有代表性"，但那是另一件事（区间内的极值），
        而且和旁边那列"期初"的标签对不上。
        """
        weights = pd.DataFrame(
            {"AAA": [0.10, 0.90, 0.20]},
            index=pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
        )
        table = weights_table(_Result(weights=weights))
        assert list(table["期初权重"]) == ["10.00%"]
        assert list(table["期末权重"]) == ["20.00%"]

    def test_engine_column_order_is_alphabetical(self, outcome):
        """信息型：**引擎**把权重列按字母排过序（`_weights_frame` 里的
        `sort_index(axis=1)`），所以界面上看到的顺序是字母序，不是用户
        在左侧选择的顺序。

        这里不是断言"应该这样"，而是把这个事实钉住：将来有人问
        "为什么我选的是纳指在前、表格里沪深在在前"，答案在这。
        真要改成按用户顺序，改的是 `recorder.py`，不是这张表。
        """
        columns = list(outcome.result.weights.columns)
        assert columns == sorted(columns)
        assert list(weights_table(outcome.result)["标的"]) == columns

    def test_weights_are_rendered_as_percentages(self, outcome):
        table = weights_table(outcome.result)
        assert table["期初权重"].str.endswith("%").all()
        assert table["期末权重"].str.endswith("%").all()

    def test_no_weights_gives_columns_not_an_exception(self):
        """从未建仓的结果（成交全被拒）没有权重可显示。

        与成交表同理：空表要有列名，"没有持仓"和"这个页面坏了"在
        屏幕上必须能区分开。
        """
        table = weights_table(_Result())
        assert list(table.columns) == ["标的", "期初权重", "期末权重"]
        assert table.empty


# ---------------------------------------------------------------- 扫描明细表

#: 真实扫描用不起（一格一秒），所以用注入的 `run_one` 造网格。
#: 需要的只是 `SweepResult` 的形状，不是它里面那些数字的来源。
def _grid_run(values: dict[int, float], *, fail_on: int | None = None,
              checks: tuple[int, int] = (5, 5)):
    """造一个 `run_one`：返回按 `days` 查表的指标。"""
    from quant.ui.sweep import CellOutcome

    def run_one(spec: RunSpec) -> CellOutcome:
        days = spec.params["days"]
        if days == fail_on:
            return CellOutcome(ok=False, failure_title="这个区间取不到行情",
                               failure_detail="…")
        return CellOutcome(ok=True, metrics={"sharpe": values[days]},
                           checks_passed=checks[0], checks_total=checks[1])

    return run_one


def _sweep_result(*, fail_on: int | None = None, checks=(5, 5)):
    """4 格网格：`days` × `cycle`，行列都够验顺序。"""
    from quant.ui import sweep
    from quant.ui.schema import default_params

    base = RunSpec(strategy="momentum", codes=CODES,
                   params=default_params("momentum", list(CODES)),
                   start="2023-01-01", end="2023-12-31", benchmark=None)
    specs = {s.key: s for s in sweep.axis_specs("momentum")}
    axes = (
        sweep.SweepAxis(spec=specs["days"], values=(5, 10)),
        sweep.SweepAxis(spec=specs["cycle"], values=("daily", "weekly")),
    )
    values = {5: 1.0, 10: 2.0}
    return sweep.run_sweep(base, axes, _grid_run(values, fail_on=fail_on,
                                                checks=checks))


def _columns():
    from quant.ui import sweep
    return [column.as_table_column for column in sweep.TABLE_METRICS]


def _table(result):
    from quant.report.tables import sweep_table
    from quant.ui import sweep

    return sweep_table(
        sweep.table_rows(result),
        axis_labels={axis.key: axis.label for axis in result.axes},
        columns=_columns(),
    )


class TestSweepTable:

    def test_axis_columns_come_first_then_the_metrics(self):
        """★ 列名从 `AxisSpec.label` 取，不写死中文——改文案不该让测试红。"""
        result = _sweep_result()
        table = _table(result)
        columns = list(table.columns)

        assert columns[:2] == [axis.label for axis in result.axes]
        assert columns[-1] == "自检"
        assert "夏普比率" in columns
        assert len(columns) == 2 + len(_columns()) + 1

    def test_the_row_order_is_the_grid_order(self):
        """★ 表里第 n 行必须和热力图第 `divmod(n, n_cols)` 格是同一格。

        按某个指标排好序再展示第一名，是变相鼓励过拟合——所以这里断言的是
        **行序就是输入序**，而且第一列确实按行主序走。
        """
        table = _table(_sweep_result())
        assert list(table.iloc[:, 0]) == ["5", "5", "10", "10"]
        assert list(table.iloc[:, 1]) == ["每日", "每周", "每日", "每周"]

    def test_the_axis_column_shows_the_short_label(self):
        """和热力图的刻度一致：`daily` 在两处都要写「每日」。"""
        table = _table(_sweep_result())
        assert "daily" not in set(table.iloc[:, 1])
        assert "每日" in set(table.iloc[:, 1])

    def test_the_metrics_match_the_heatmap_grid(self):
        """★ 表里的数字和图上那一格必须是同一个数。

        这是"两边各转各的"唯一能发现的检查点——热力图收的是
        `metric_grid()`，表收的是 `table_rows()`，两条路都从 `cells` 出发，
        但顺序一旦错开，两边看着都自洽。
        """
        result = _sweep_result()
        table = _table(result)
        grid = result.metric_grid("sharpe")

        column = list(table.columns).index("夏普比率")
        n_cols = result.shape[1]
        for index, text in enumerate(table.iloc[:, column]):
            row, col = divmod(index, n_cols)
            assert text == format_value(grid[row, col], "ratio")

    def test_a_failed_cell_renders_every_metric_as_missing(self):
        """★ 失败格的指标一律「—」，**不是 0**。

        填 0 的话，在「最大回撤」这类指标上失败格看起来是最好的一格。
        """
        table = _table(_sweep_result(fail_on=10))
        failed = table[table.iloc[:, 0] == "10"]

        assert len(failed) == 2
        for label in ("夏普比率", "累计收益", "最大回撤"):
            assert set(failed[label]) == {MISSING}

    def test_a_failed_cell_says_why(self):
        table = _table(_sweep_result(fail_on=10))
        failed = table[table.iloc[:, 0] == "10"]
        assert set(failed[FAILURE_COLUMN]) == {"这个区间取不到行情"}

    def test_the_failure_column_is_absent_when_nothing_failed(self):
        """★ 全成功时"失败原因"是一整列「—」，纯噪声。

        而它在有失败时必须**紧跟在轴后面**出现：一行全是「—」的指标配着
        屏幕最右边一个原因，等于没有原因。
        """
        table = _table(_sweep_result())
        assert FAILURE_COLUMN not in table.columns

        with_failure = _table(_sweep_result(fail_on=10))
        assert list(with_failure.columns).index(FAILURE_COLUMN) == 2

    def test_the_checks_column_marks_the_cells_that_failed_a_check(self):
        """★ 收益最高的那格自检没过，是这张表最值得看见的画面。"""
        table = _table(_sweep_result(checks=(4, 5)))
        assert set(table["自检"]) == {"4/5 ✗"}

        clean = _table(_sweep_result())
        assert set(clean["自检"]) == {"5/5"}

    def test_a_failed_cell_has_no_check_verdict(self):
        """没能跑完的格子没有自检结论——写「0/0」会被读成"全部失败"。"""
        table = _table(_sweep_result(fail_on=10))
        failed = table[table.iloc[:, 0] == "10"]
        assert set(failed["自检"]) == {MISSING}

    def test_a_missing_metric_key_is_missing_not_a_keyerror(self):
        """区间太短时 `sharpe` 根本不在指标字典里——表要照常排版。"""
        from quant.report.tables import sweep_table

        table = sweep_table(
            [{"days": "5", "cycle": "每日", "checks_passed": 1, "checks_total": 1}],
            axis_labels={"days": "回看天数", "cycle": "调仓周期"},
            columns=[("sharpe", "夏普比率", "ratio")],
        )
        assert table.iloc[0]["夏普比率"] == MISSING

    def test_an_empty_sweep_still_has_columns(self):
        """空表要有列名——"没有格子"和"这个页面坏了"在屏幕上必须能区分。"""
        from quant.report.tables import sweep_table

        table = sweep_table([], axis_labels={"days": "回看天数"},
                            columns=[("sharpe", "夏普比率", "ratio")])
        assert list(table.columns) == ["回看天数", "夏普比率", "自检"]
        assert table.empty

    def test_every_carried_metric_has_a_display_name(self):
        """★ 白名单里有、`TABLE_METRICS` 里没有 → 那一列**永远不会出现**。

        这种漏不会报错，只会静默少一列；而"少了一列"和"这个策略算不出来"
        在屏幕上长得一样。
        """
        from quant.ui import sweep

        labels = {column.key: column.label for column in sweep.TABLE_METRICS}
        assert set(labels) == set(sweep._CARRIED)
        assert all(label for label in labels.values())


# ---------------------------------------------------------------- 标记明细

@pytest.fixture(scope="module")
def browse_data():
    """一份真的浏览数据。

    标记明细的**口径**在 `quant.ui.browse` 那边（缺口按段合并、其余按天），
    这里要验的是排版层与它的**对账**：计数行说「数据缺口 29 天（3 段）」，
    明细表就必须是 3 行、共 29 天。
    """
    from quant.ui.browse import build_browse

    spec = RunSpec(
        strategy="buy_and_hold",
        codes=CODES,
        params={"weights": {code: 1.0 for code in CODES}},
        start="2022-01-01",
        end="2024-12-31",
        benchmark=BENCHMARK,
    )
    frames = [build_browse(spec, code) for code in (*CODES, BENCHMARK)]
    # 挑标记最多的那只：没有标记的窗口什么都验不出来。
    return max(frames, key=lambda d: (len(d.suspended), len(d.one_word)))


class TestMarksTable:

    def test_the_column_order_is_fixed(self):
        """★ 列序写死，不跟 dict 的插入序走。

        行的键序由 `browse.mark_rows()` 决定，改了那边的拼装顺序不该让
        这边的列跟着重排——读者核对上下两处时眼睛是沿着列走的。
        """
        from quant.report.tables import MARK_COLUMNS, marks_table

        rows = [{"说明": "x", "交易日": 1, "区间": "2022-01-04", "类别": "零成交"}]
        assert list(marks_table(rows).columns) == list(MARK_COLUMNS)

    def test_a_gap_row_keeps_its_span_and_length(self):
        from quant.report.tables import marks_table

        frame = marks_table([{
            "类别": GAP_LABEL, "区间": "2022-01-04 → 2022-01-14",
            "交易日": 7, "说明": "整段没有行情（按交易日历判定）",
        }])
        assert len(frame) == 1
        assert frame.loc[0, "交易日"] == "7"
        assert "→" in frame.loc[0, "区间"]

    def test_an_empty_input_keeps_the_columns(self):
        """空表要有列名——"一个标记都没有"和"这个页面坏了"必须能区分。"""
        from quant.report.tables import MARK_COLUMNS, marks_table

        frame = marks_table([])
        assert list(frame.columns) == list(MARK_COLUMNS)
        assert frame.empty

    def test_a_missing_key_renders_as_missing(self):
        """少一个键时是「—」而不是 `NaN`——`NaN` 在表格里显示成空白，
        与"这个标记没有说明"没法区分。"""
        from quant.report.tables import marks_table

        frame = marks_table([{"类别": GAP_LABEL}])
        assert frame.loc[0, "说明"] == MISSING
        assert frame.loc[0, "区间"] == MISSING

    def test_every_mark_shows_up_exactly_once(self, browse_data):
        """★ 计数行与明细表**对账**（这也是人工验收里的那一条）。

        `counts_text()` 说「数据缺口 29 天（3 段）」，这张表就必须是 3 行、
        共 29 天。两边各算一遍的话，改了一边忘另一边，屏幕上会出现"缺口 29
        天"配一张空表，而两边都不报错。
        """
        from quant.report.tables import marks_table

        data = browse_data
        frame = marks_table(data.mark_rows())

        assert len(data.suspended), "这份数据一个缺口标记都没有，验不出什么"
        assert len(frame) == (len(data.suspension_runs()) + len(data.one_word)
                              + len(data.at_limit) + len(data.zero_volume))

        suspension = frame[frame["类别"] == GAP_LABEL]
        assert len(suspension) == len(data.suspension_runs())
        # 段数对得上还不够——段长全丢了也是"3 行"，但那已经是另一份数据了。
        assert sum(int(days) for days in suspension["交易日"]) == len(data.suspended)

        for label, dates in (("一字板", data.one_word),
                             ("开盘贴板", data.at_limit),
                             ("零成交", data.zero_volume)):
            assert (frame["类别"] == label).sum() == len(dates), label

