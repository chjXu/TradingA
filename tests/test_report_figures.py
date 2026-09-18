"""呈现层测试：字体、字形覆盖、图表构造。

**不做图像比对。** 截图比对改一次配色就全红，而它真正想抓的问题
（字体缺字形、坐标轴画错、用了 pyplot）没有一个是"像素对不对"。
这里改用的是 charmap 探测 + 结构性断言：

* "会不会出方框" → 直接问字体文件缺哪些字形（`style.missing_glyphs`），
  **不需要渲染**就能判定；
* "字体链顺序对不对" → 真画一张图，捕获 matplotlib 的缺字告警；
* "线画的是哪条序列" → 断言 x 轴数据长度，而不是看它像不像。
"""

from __future__ import annotations

import io
import re
import warnings
from dataclasses import replace

import matplotlib as mpl
import numpy as np
import pandas as pd
import pytest
from matplotlib import dates as mdates
from matplotlib import rcParams
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from quant.backtest.engine import BacktestEngine
from quant.data.synthetic import SyntheticConfig, SyntheticSource
from quant.report import figures, style
from quant.strategy.momentum import MomentumStrategy

#: 基准必须**不在**策略交易的标的里，否则引擎会（正确地）拒绝。
#: 合成数据源只生成传给它的 codes，所以这里显式把它加进数据源——
#: 这正是 `quant.ui.runner` 要做的事。
CODES = ["沪深300ETF", "纳指科技ETF", "黄金ETF基金"]
BENCHMARK = "中证500ETF"


def _source(codes=None, **overrides) -> SyntheticSource:
    return SyntheticSource(
        list(codes or CODES), "2021-01-01", "2024-12-31",
        SyntheticConfig(seed=20240101, **overrides),
    )


@pytest.fixture(scope="module")
def result_with_benchmark():
    source = _source([*CODES, BENCHMARK])
    return BacktestEngine(
        source, MomentumStrategy(CODES, days=20), benchmark=BENCHMARK,
    ).run()


@pytest.fixture(scope="module")
def result_without_benchmark():
    return BacktestEngine(_source(), MomentumStrategy(CODES, days=20)).run()


def _render(fig: Figure) -> list[str]:
    """把图真渲染一遍，返回 matplotlib 打出的缺字告警。"""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig.savefig(io.BytesIO(), format="png")
    return [str(w.message) for w in caught if "missing from font" in str(w.message)]


# ----------------------------------------------------------------- 样式

class TestStyle:

    def test_negative_signs_use_ascii_hyphen(self):
        """★ `axes.unicode_minus` 是**有牙的**，不是仪式性设置。

        实测 `SimHei` 与 `SimSun` 的 charmap 里没有 U+2212（见
        `test_some_cjk_fonts_lack_the_unicode_minus`）。旧代码把字体设成
        SimHei 却没关这一项，于是负号全渲染成方框——而回撤图全靠负号表达。
        """
        style.apply_style()
        assert rcParams["axes.unicode_minus"] is False

    def test_font_family_is_sans_serif(self):
        """不设 `font.family`，`font.sans-serif` 那一行根本不生效。"""
        style.apply_style()
        assert rcParams["font.family"] == ["sans-serif"]

    def test_latin_font_is_the_last_resort(self):
        """中文字体必须在**前**，DejaVu 兜底放最后。

        顺序写反的后果是中文字符全部退化成方框——而 rcParams 本身
        看起来完全正常，所以只能靠"真的渲染一遍"来抓（见下面的
        `test_rendering_chinese_emits_no_glyph_warning`）。
        """
        style.apply_style()
        chain = rcParams["font.sans-serif"]
        assert chain[-1] == style.LATIN_FALLBACK

    def test_selected_font_exists_and_covers_every_required_glyph(self):
        """真正有牙的一条：不是断言"设了某个字符串"，而是断言选中的
        字体**文件真的存在**，且**真的含**我们会在图上写的每一个字。"""
        chosen = style.apply_style()
        if chosen is None:
            pytest.skip("本机没有任何候选中文字体")

        path = style.font_file(chosen)
        assert path is not None, f"{chosen} 在 ttflist 里却 findfont 不到"
        assert "DejaVu" not in path, "静默退化到了默认字体——ttflist 判断有误"

        missing = style.missing_glyphs(path, style.REQUIRED_GLYPHS)
        assert missing == [], f"{chosen} 缺这些字形，图上会变方框：{missing}"

    def test_resolve_does_not_use_findfont_with_a_generic_family(self):
        """信息型测试：钉住"判断字体装没装"的正确做法。

        `findfont(FontProperties(family="sans-serif"))` 在本机抛
        `ValueError: ParseException: Expected end of text, found '-'`——
        fontconfig 把字体名里的 `-` 当成了分隔符。`resolve_cjk_font` 用
        `fontManager.ttflist` 的名字集合，因此不会踩到它。
        """
        assert style.resolve_cjk_font(("No Such Font 12345",)) is None

    def test_some_cjk_fonts_lack_the_unicode_minus(self):
        """把"为什么需要 `unicode_minus=False`"的证据钉在测试里。

        哪天有人觉得这一行是多余的仪式想删掉，会先看到这条测试的理由。
        本机没装这类字体时跳过，不假装它在验证什么。
        """
        lacking = [
            name for name in ("SimHei", "SimSun")
            if (path := style.font_file(name)) is not None
            and style.missing_glyphs(path, chr(0x2212))
        ]
        if not lacking:
            pytest.skip("本机没有缺 U+2212 的中文字体")
        assert lacking, "SimHei/SimSun 应该缺 U+2212"


# ----------------------------------------------------------------- 图表构造

class TestFigureConstruction:

    @pytest.mark.parametrize("builder", [
        figures.equity_figure, figures.drawdown_figure, figures.weights_figure,
    ])
    def test_returns_a_figure_with_axes(self, builder, result_with_benchmark):
        fig = builder(result_with_benchmark)
        assert isinstance(fig, Figure)
        assert len(fig.axes) == 1

    @pytest.mark.parametrize("builder", [
        figures.equity_figure, figures.drawdown_figure, figures.weights_figure,
    ])
    def test_rendering_chinese_emits_no_glyph_warning(self, builder, result_with_benchmark):
        """唯一能覆盖"字体链顺序写反了"的断言：真画、真渲染、真捕获告警。

        matplotlib 缺字形时**只在 stderr 告警，图上不报错**，所以这条
        不写就完全没有东西能发现它。
        """
        assert _render(builder(result_with_benchmark)) == []

    def test_equity_line_is_the_natural_day_grid_not_the_trading_day_grid(
        self, result_with_benchmark,
    ):
        """★ 抓最容易犯的那个错：拿 `equity` 去画图。

        基准对齐到的是 `equity_natural`，两条线必须在同一个网格上，
        否则交易日序列会在周末与节假日处与基准错位。
        """
        result = result_with_benchmark
        assert len(result.equity_natural) > len(result.equity), "夹具本身不满足前提"

        # 按标签取，不要按下标：坐标轴上还有一条 1.0 的水平参考线。
        ax = figures.equity_figure(result).axes[0]
        line = next(ln for ln in ax.get_lines()
                    if ln.get_label() == result.strategy_name)
        assert len(line.get_xdata()) == len(result.equity_natural)

    def test_benchmark_is_drawn_when_present(self, result_with_benchmark):
        assert result_with_benchmark.benchmark is not None
        ax = figures.equity_figure(result_with_benchmark).axes[0]
        labels = [line.get_label() for line in ax.get_lines()]
        assert "基准" in labels

    def test_no_benchmark_line_when_absent(self, result_without_benchmark):
        ax = figures.equity_figure(result_without_benchmark).axes[0]
        assert "基准" not in [line.get_label() for line in ax.get_lines()]

    def test_log_scale_is_opt_in(self, result_with_benchmark):
        assert figures.equity_figure(result_with_benchmark).axes[0].get_yscale() == "linear"
        assert figures.equity_figure(
            result_with_benchmark, log_y=True).axes[0].get_yscale() == "log"

    def test_drawdown_is_non_positive_and_matches_the_reported_depth(
        self, result_with_benchmark,
    ):
        """水下图必须全部 ≤ 0，且标注的深度要和指标表里的**是同一个数**。

        这里同时验证了一个不显然的结论：净值补满自然日不会改变回撤。
        `equity_natural` 只是把交易日重复到周末，而 `cummax` 的值只可能在
        交易日被刷新，所以逐日回撤在两个网格的交易日上完全相同。
        """
        from quant.analytics.metrics import drawdown_series, max_drawdown

        result = result_with_benchmark
        dd = drawdown_series(result.equity_natural / result.initial_cash)
        assert dd.max() <= 1e-12

        from_natural = max_drawdown(result.equity_natural / result.initial_cash)
        from_trading = max_drawdown(result.equity / result.initial_cash)
        assert from_natural.depth == pytest.approx(from_trading.depth, abs=1e-12)
        assert from_natural.trough == from_trading.trough


class TestEquityDrawdownFigure:
    """净值 + 回撤**叠在一张图**里时的那几条不变量。

    ★ 这张图存在的全部理由是"共用一条时间轴"，所以第一条断言就是**它真的
      共用了**——两张轴各自算刻度的话，同一根竖线在两半上会指向不同的日子，
      而那正是分成两张图时的问题，等于白叠。
    """

    def test_one_shared_time_axis(self, result_with_benchmark):
        fig = figures.equity_drawdown_figure(result_with_benchmark)
        ax_nav, ax_dd = fig.axes

        assert ax_nav.get_shared_x_axes().joined(ax_nav, ax_dd)
        assert ax_nav.get_xlim() == ax_dd.get_xlim()
        # 上面那张**不画**日期标签（共享轴上的第二排日期只是噪声）。
        # ★ 刻度标签要**先触发一次布局**才会生成，所以这里显式
        #   `draw_without_rendering()`——否则 `get_xticklabels()` 返回空表，
        #   下面那条 `any(...)` 会因为"没有标签"而不是"标签被藏了"通过。
        #
        # ★ 顺便把"绘制时不许有告警"也钉住：这张图带了自定义 GridSpec 参数，
        #   本项目的 `figure.autolayout` 会对它跑一遍注定失败的 tight_layout，
        #   每次绘制打一条 UserWarning（理由与代价见
        #   `figures.equity_drawdown_figure`）。自动布局已被显式关掉，所以
        #   这里 `error` 是能立住的断言——把那行 `set_layout_engine` 删掉，
        #   这条立刻转红。
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            fig.draw_without_rendering()
        assert not any(t.get_visible() for t in ax_nav.get_xticklabels())
        assert any(t.get_visible() for t in ax_dd.get_xticklabels())

    def test_the_top_half_is_the_equity_line_and_is_the_taller_one(
        self, result_with_benchmark,
    ):
        """上半张画的是净值（还是那条自然日网格的线），而且**比下半张高**。"""
        result = result_with_benchmark
        fig = figures.equity_drawdown_figure(result)
        ax_nav, ax_dd = fig.axes

        line = next(ln for ln in ax_nav.get_lines()
                    if ln.get_label() == result.strategy_name)
        assert len(line.get_xdata()) == len(result.equity_natural)

        box_nav = ax_nav.get_position()
        box_dd = ax_dd.get_position()
        assert box_nav.height > box_dd.height

    def test_the_bottom_half_is_the_drawdown_under_the_same_number(
        self, result_with_benchmark,
    ):
        """下半张全是 ≤0 的回撤，标注的深度就是指标表里那个数。"""
        from quant.analytics.metrics import drawdown_series

        result = result_with_benchmark
        dd = drawdown_series(result.equity_natural / result.initial_cash)

        _, ax_dd = figures.equity_drawdown_figure(result).axes
        # 按**点数**认那条线：同一个轴里还有 0 基准线（2 个点）、最大回撤的
        # 标记（1 个点）和修复日的竖线（2 个点）。不按 `get_label()` 认——
        # 没写 label 的艺术家拿到的是 `_child<N>` 这种顺序相关的名字。
        drawn = [ln for ln in ax_dd.get_lines()
                 if len(ln.get_xdata()) == len(dd)]
        assert len(drawn) == 1, [(ln.get_label(), len(ln.get_xdata()))
                                 for ln in ax_dd.get_lines()]
        assert max(drawn[0].get_ydata()) <= 1e-12
        assert min(drawn[0].get_ydata()) == pytest.approx(dd.min(), abs=1e-12)

    def test_a_title_can_be_passed_in(self, result_with_benchmark):
        """浏览页要往标题里写标的和日期，所以标题得能从外面给。"""
        fig = figures.equity_drawdown_figure(result_with_benchmark, title="标题")
        assert fig.axes[0].get_title() == "标题"


class TestWeightsFigure:

    def test_wide_portfolios_are_merged(self, result_without_benchmark):
        """超过 `MAX_WEIGHT_SERIES` 列时并入"其他"，图例不该有 12 条。"""
        codes = [f"C{i:02d}" for i in range(12)]
        weights = pd.DataFrame(
            {c: [1 / 12] * 3 for c in codes},
            index=result_without_benchmark.weights.index[:3],
        )
        result = replace(result_without_benchmark, weights=weights)

        fig = figures.weights_figure(result)
        labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
        assert len(labels) <= figures.MAX_WEIGHT_SERIES
        assert "其他" in labels

    def test_narrow_portfolios_are_left_alone(self, result_with_benchmark):
        fig = figures.weights_figure(result_with_benchmark)
        labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
        assert "其他" not in labels


# ----------------------------------------------------------------- 边界

def _empty_result(result):
    """把一份真实结果掏空成"零长度"的，用来验证各图不炸。

    合成数据很难造出空区间（引擎自己会拒绝），但短区间是**真实会发生**的：
    用户把起始日填成了结束日。视图层不该因此崩掉。
    """
    empty = result.equity.iloc[:0]
    return replace(
        result, equity=empty, equity_natural=empty, cash=empty,
        market_value=empty, turnover=empty, fees=empty, slippage=empty,
        weights=result.weights.iloc[:0],
    )


class TestDegenerateInputs:

    @pytest.mark.parametrize("builder", [
        figures.equity_figure, figures.drawdown_figure, figures.weights_figure,
    ])
    def test_empty_result_does_not_crash(self, builder, result_with_benchmark):
        fig = builder(_empty_result(result_with_benchmark))
        assert isinstance(fig, Figure)
        assert _render(fig) == []

    def test_single_day_result_does_not_crash(self, result_with_benchmark):
        """一天的回测算不出年化/夏普，画图也不该炸。"""
        one = result_with_benchmark.equity.iloc[:1]
        result = replace(
            result_with_benchmark, equity=one,
            equity_natural=result_with_benchmark.equity_natural.iloc[:1],
        )
        for builder in (figures.equity_figure, figures.drawdown_figure,
                        figures.weights_figure):
            assert isinstance(builder(result), Figure)


# ---------------------------------------------------------------- 热力图

def _grid(rows: int, cols: int, filler=0.5) -> np.ndarray:
    return np.full((rows, cols), filler, dtype=float)


def _labels(n: int) -> list[str]:
    return [f"第{i}档" for i in range(n)]


def _heatmap(grid: np.ndarray, **kwargs) -> Figure:
    """带默认刻度的热力图——参数太少的话每个用例都要重复一遍。"""
    kwargs.setdefault("row_labels", _labels(grid.shape[0]))
    kwargs.setdefault("col_labels", _labels(grid.shape[1]))
    kwargs.setdefault("metric_label", "夏普比率")
    kwargs.setdefault("kind", "ratio")
    return figures.heatmap_figure(grid, **kwargs)


def _bad_colour(cmap) -> tuple:
    """色图的"坏值"颜色，转成可比较的元组。

    `get_bad()` 返回的是数组，直接 `==` 会得到逐元素布尔数组，再放进
    `assert` 就是 `ValueError: truth value ... is ambiguous`。
    """
    return tuple(cmap.get_bad())


class TestHeatmapFigure:

    def test_returns_a_figure_with_a_colorbar(self):
        fig = _heatmap(np.array([[0.1, 0.2], [0.3, 0.4]]))
        assert isinstance(fig, Figure)
        # 主图 + colorbar。
        assert len(fig.axes) == 2

    def test_rendering_chinese_emits_no_glyph_warning(self):
        """同 `TestFigureConstruction`：缺字只在 stderr 告警，图上不报错。"""
        assert _render(_heatmap(np.array([[0.1, 0.2], [0.3, 0.4]]))) == []

    def test_a_single_cell_grid_does_not_crash(self):
        """★ 两轴各取一个值 = 1 格。含义是"这一维不扫"，合法且必须能画。"""
        fig = _heatmap(np.array([[0.42]]), row_labels=["5"], col_labels=["每日"])
        assert len(fig.axes) == 2
        assert _render(fig) == []

    @pytest.mark.parametrize("shape", [(1, 5), (5, 1)])
    def test_a_single_row_or_column_does_not_crash(self, shape):
        fig = _heatmap(_grid(*shape))
        assert len(fig.axes) == 2
        assert _render(fig) == []

    def test_an_all_nan_grid_does_not_crash(self):
        """★ 每一格都挂掉是可能发生的（比如标的全停牌）。

        这时 `finite.min()` 拿不到值，色阶无从定起——不特判的话用户看到的
        是一屏 traceback，而不是一张全灰的图加一句说明。
        """
        fig = _heatmap(np.full((2, 3), np.nan))
        assert len(fig.axes) == 2
        assert _render(fig) == []

    def test_a_constant_grid_does_not_crash(self):
        """所有格子数值相同时色阶退化成一点，`imshow` 会画出全同色。"""
        assert _render(_heatmap(_grid(3, 3, filler=0.7))) == []

    def test_nan_cells_are_drawn_in_the_bad_colour(self):
        """★ "算不出来"必须在图上和"很差"分开。

        填 0 的话，在「最大回撤」这类指标上失败格看起来是**最好**的一格。
        """
        fig = _heatmap(np.array([[1.0, np.nan], [0.0, -1.0]]))
        image = fig.axes[0].images[0]
        array = image.get_array()

        # ★ 注意 `imshow` 把 NaN 存成 **masked**，不是 NaN 本身。
        # 所以断言要认 masked——认 NaN 的话会在一个正确的实现上失败，
        # 然后很容易顺手把实现改成 `fillna(0)` 去"修好"它。
        assert np.ma.is_masked(array[0, 1]), "NaN 必须留在数据里（imshow 记成 masked）"
        assert np.isnan(array.data[0, 1])
        assert _bad_colour(image.cmap) == to_rgba(figures._BAD_COLOR)

    def test_nan_survives_as_the_aggregate_input(self):
        """★ 失败格在汇总里也不能被当成一个数。

        这条是上面那条的"数据侧"版本：`np.mean` 会把 NaN 传染给整列，
        `np.nanmean` 才是对的——而**绝不能**用 `fillna(0)` 那种做法凑合。
        """
        grid = np.array([[1.0, np.nan]])
        assert np.isnan(np.mean(grid))
        assert np.nanmean(grid) == 1.0

    def test_the_colour_direction_reverses_without_touching_the_data(self):
        """★ 今天只有年化波动是"越小越好"。

        反色只能改色图，**不能**改数据——两种做法在图上看着一样，但改了
        数据的话格子里印的数字就和 colorbar 对不上了。
        """
        grid = np.array([[0.1, 0.9]])
        normal = _heatmap(grid)
        flipped = _heatmap(grid, higher_is_better=False)

        for fig in (normal, flipped):
            assert np.array_equal(fig.axes[0].images[0].get_array().data, grid)

        # 同一个数值在两张图上取到不同的颜色 —— 色阶确实反了。
        assert (tuple(normal.axes[0].images[0].cmap(0.0))
                != tuple(flipped.axes[0].images[0].cmap(0.0)))

    def test_the_colorbar_says_which_direction_is_better(self):
        """★ 反色的图不写明方向，读者会按默认方向读——结论正好反过来。"""
        up = _heatmap(np.array([[1.0]]))
        down = _heatmap(np.array([[1.0]]), higher_is_better=False)

        assert "越大越好" in up.axes[1].get_ylabel()
        assert "越小越好" in down.axes[1].get_ylabel()

    def test_the_bad_colour_survives_the_reversal(self):
        """反色不能把灰色失败格一起反掉。

        `reversed()` 是一条独立的代码路径；它漏掉 `bad` 的话失败格会变成
        某个鲜艳的颜色——看着像"极值"，而失败格恰恰没有值。
        """
        fig = _heatmap(np.array([[np.nan]]), higher_is_better=False)
        assert _bad_colour(fig.axes[0].images[0].cmap) == to_rgba(figures._BAD_COLOR)

    def test_cells_are_annotated_up_to_the_threshold_and_not_beyond(self):
        """★ 36 格是"看得清"和"糊成一团"的分界，由这条测试钉住。"""
        side = int(figures.MAX_ANNOTATED_CELLS ** 0.5)      # 6×6 = 36
        assert len(_heatmap(_grid(side, side)).axes[0].texts) == side * side

        beyond = _heatmap(_grid(side + 1, side + 1))        # 49 格
        assert len(beyond.axes[0].texts) == 0

    def test_a_nan_cell_gets_no_text(self):
        """格子里写个 `—` 和写个数字是两回事，但更好的是**什么都不写**。

        `—` 会被读成"这个值很小"，留空才读得出"这里没有值"。
        """
        fig = _heatmap(np.array([[1.0, np.nan]]))
        assert len(fig.axes[0].texts) == 1

    @pytest.mark.parametrize("kind,expected", [
        ("pct", "+12.34%"),
        ("pct_abs", "12.34%"),
        ("ratio", "0.123"),
        ("num", "0.12"),
        ("int", "0"),
    ])
    def test_the_annotation_format_matches_the_metric_kind(self, kind, expected):
        """格内数字和明细表共用 `format_value`，否则同一个数在两处长得不一样。"""
        fig = _heatmap(np.array([[0.1234]]), kind=kind)
        assert fig.axes[0].texts[0].get_text() == expected

    def test_the_best_cell_is_boxed(self):
        """★ 只画框、**不写**"最优参数"。

        写"最优"是把样本内最优说成结论；画个框只是指出"这一格最高"。
        """
        fig = _heatmap(np.array([[0.1, 0.9], [0.2, 0.3]]), best=(0, 1))
        boxes = [p for p in fig.axes[0].patches if isinstance(p, Rectangle)]

        assert len(boxes) == 2, "方框要画两层，否则在某些底色上看不见"
        for box in boxes:
            assert (box.get_x(), box.get_y()) == (0.5, -0.5)

    def test_no_box_when_there_is_no_best_cell(self):
        """全 NaN 时没有最佳格——不许把框画在随便哪一格上。"""
        fig = _heatmap(np.full((2, 2), np.nan), best=None)
        assert [p for p in fig.axes[0].patches if isinstance(p, Rectangle)] == []

    def test_an_out_of_range_best_cell_is_ignored(self):
        fig = _heatmap(np.array([[0.1]]), best=(5, 5))
        assert [p for p in fig.axes[0].patches if isinstance(p, Rectangle)] == []

    def test_the_ticks_are_the_labels_in_the_order_given(self):
        """★ 顺序即结论。

        自动排序会把 `每日, 每周, 每月` 变成另一个故事，而图上看不出它排过序。
        """
        fig = _heatmap(
            _grid(2, 3),
            row_labels=["5", "10"],
            col_labels=["每日", "每周", "每月"],
        )
        ax = fig.axes[0]

        assert [t.get_text() for t in ax.get_xticklabels()] == ["每日", "每周", "每月"]
        assert [t.get_text() for t in ax.get_yticklabels()] == ["5", "10"]

    def test_the_axis_labels_name_the_dimensions(self):
        fig = _heatmap(
            _grid(2, 2),
            row_axis_label="回看天数（行）",
            col_axis_label="调仓周期（列）",
        )
        assert fig.axes[0].get_xlabel() == "调仓周期（列）"
        assert fig.axes[0].get_ylabel() == "回看天数（行）"

    def test_the_time_axis_styling_is_not_applied(self):
        """★ `_style_axis` 配的是 `AutoDateLocator`。

        热力图的刻度是分类的，套上去会被 `AutoDateLocator` 覆盖掉——
        图还是画得出来，只是刻度变成了一串 1970 年的日期。
        """
        fig = _heatmap(_grid(2, 2), col_labels=["甲", "乙"])
        assert not isinstance(fig.axes[0].xaxis.get_major_locator(),
                              mdates.AutoDateLocator)

    def test_an_empty_grid_does_not_crash(self):
        fig = _heatmap(np.empty((0, 0)))
        assert isinstance(fig, Figure)
        assert _render(fig) == []

    def test_the_global_colormap_is_not_mutated(self):
        """★ `set_bad` 会改到**全局**色图。

        没有 `with_extremes` 的话，画完这一张之后，同一个进程里所有用
        viridis 的图都会跟着变——包括热力图以外的。这条测试是这个进程里
        唯一能发现它的地方，而"别处的图悄悄变色"没人会去查。
        """
        before = _bad_colour(mpl.colormaps.get_cmap("viridis"))
        _heatmap(np.array([[1.0, np.nan]]))
        assert _bad_colour(mpl.colormaps.get_cmap("viridis")) == before


# ------------------------------------------------------------------- K 线

#: K 线测试的格子数。故意留出缺口——整页的立足点就是"缺口占一个格子、
#: 但没有蜡烛"，用一个没有缺口的输入去测等于什么都没测。
KLINE_SLOTS = 60

#: 停牌日（格子下标）。**有行情的 bar 不在这里面。**
KLINE_GAPS = (10, 11, 12, 30)

#: 零成交、一字板（拒单）、一字板（可成交）各挑一天。
KLINE_ZERO_VOLUME = 20
KLINE_LOCKED = 45
KLINE_OPEN_WORD = 46


def _kline_input() -> dict:
    """一份有缺口的行情，转成 `kline_figure` 的参数。"""
    rng = np.random.default_rng(7)
    x = np.array([s for s in range(KLINE_SLOTS) if s not in KLINE_GAPS],
                 dtype=float)
    dates = np.asarray(pd.bdate_range("2022-01-03", periods=KLINE_SLOTS))

    close = 100 + np.cumsum(rng.normal(0.0, 1.0, len(x)))
    opens = close + rng.normal(0.0, 0.4, len(x))
    highs = np.maximum(opens, close) + 0.3
    lows = np.minimum(opens, close) - 0.3
    volumes = rng.integers(10_000, 100_000, len(x)).astype(float)

    for slot in (KLINE_LOCKED, KLINE_OPEN_WORD):
        i = int(np.searchsorted(x, slot))
        opens[i] = highs[i] = lows[i] = close[i]   # 一字板：四价相同
    volumes[int(np.searchsorted(x, KLINE_ZERO_VOLUME))] = 0.0

    return dict(
        dates=dates, x=x, opens=opens, highs=highs, lows=lows, closes=close,
        volumes=volumes,
        ma={w: pd.Series(close).rolling(w).mean().to_numpy() for w in (5, 10, 20)},
        marks={
            "suspended": KLINE_GAPS,
            "one_word_locked": (KLINE_LOCKED,),
            "one_word_open": (KLINE_OPEN_WORD,),
            "at_limit": (KLINE_LOCKED, KLINE_OPEN_WORD, 8),
            "zero_volume": (KLINE_ZERO_VOLUME,),
        },
        title="纳指科技ETF · 2022-01-03 → 2022-03-25",
    )


def _kline(**overrides):
    return figures.kline_figure(**_kline_input() | overrides)


def _kline_warnings(**kwargs) -> list[str]:
    """构造 + 渲染一遍，返回**全部**告警的文字。

    ★ 比只找缺字告警严：`set_xlim(-0.5, -0.5)` 的 `singular` 是
    UserWarning，全 NaN 的 `set_ylim` 是直接抛。这些只在"真的画一遍"
    的路径上才出现。
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        figures.kline_figure(**kwargs).savefig(io.BytesIO(), format="png")
    return [f"{w.category.__name__}: {w.message}" for w in caught
            # 一台没装中文字体的机器会从 `style.apply_style` 拿到这条——
            # 那是环境问题，不是这张图的问题（`TestStyle` 里另有专门的一条）。
            if "没有找到任何中文字体" not in str(w.message)]


def _candles(fig) -> dict:
    """格子下标 → 那根蜡烛的矩形，靠中心反推格子。

    `ax.patches` 里只有蜡烛（成交量的柱子在另一根轴上）。
    """
    return {int(round(p.get_x() + p.get_width() / 2)): p
            for p in fig.axes[0].patches}


class TestKlineFigure:

    def test_returns_a_price_panel_and_a_volume_panel(self):
        fig = _kline()
        assert isinstance(fig, Figure)
        assert len(fig.axes) == 2

    def test_rendering_chinese_emits_no_glyph_warning(self):
        assert _render(_kline()) == []

    def test_no_warnings_on_a_normal_input(self):
        assert _kline_warnings(**_kline_input()) == []

    # ------------------------------------------------------------ 位置轴

    def test_the_x_axis_is_a_position_axis_not_a_date_axis(self):
        """★ 整页的立足点。日期轴上每个周末都留空白，停牌与周末不可分。

        位置轴上格子 = 交易日，所以：x 轴范围就是"格子 0 ~ 格子 n-1"，
        每根蜡烛落在**它自己的格子下标**上（不是 0,1,2,… 的序号），
        且停牌那几个格子上**没有蜡烛**——空档是一眼可见的空白。
        """
        fig = _kline()
        assert fig.axes[0].get_xlim() == (-0.5, KLINE_SLOTS - 0.5)

        candles = _candles(fig)
        assert sorted(candles) == [s for s in range(KLINE_SLOTS)
                                   if s not in KLINE_GAPS]
        assert not set(KLINE_GAPS) & set(candles)

    def test_the_volume_panel_shares_the_position_axis(self):
        fig = _kline()
        assert fig.axes[0].get_xlim() == fig.axes[1].get_xlim()

    def test_the_two_panels_are_not_the_same_axis_object(self):
        """★ 实测：`fig.subplots(2, 1, sharex=True)` 之下两根轴**不是**同一个
        xaxis 对象，但刻度是共享的。谁把 `sharex` 去掉，下面那条
        "上面那根没有刻度标签"会立刻红——这里把原因记下来。
        """
        ax, axv = _kline().axes
        assert ax.xaxis is not axv.xaxis

    # -------------------------------------------------------------- 刻度

    def test_month_ticks_are_fixed_not_autodated(self):
        """★ 防"顺手复用 `_style_axis`"：它装的是 `AutoDateLocator`，
        对位置轴是错的（会把刻度算成一串与数据无关的日期）。
        """
        axv = _kline().axes[1]
        assert not isinstance(axv.xaxis.get_major_locator(),
                              mdates.AutoDateLocator)
        labels = [t.get_text() for t in axv.get_xticklabels()]
        assert labels and len(labels) <= 10
        assert all(re.fullmatch(r"\d{4}-\d{2}", text) for text in labels)

    def test_the_upper_panel_has_no_tick_labels(self):
        """★ 实测：`sharex=True` 给上面那根轴的标签列表是**空的**
        （`add_subplot(211)` 拼出来的则是两根都印日期）。

        上面那根真印上日期的话，图还是画得出来，只是两张图中间多出一排
        谁也说不清属于哪根轴的月份——而没有任何东西会报错。
        """
        ax, axv = _kline().axes
        assert ax.get_xticklabels() == []
        assert len(axv.get_xticklabels()) > 0

    # -------------------------------------------------------- 蜡烛与影线

    def test_one_wick_per_bar(self):
        """影线数 == **有行情的** bar 数：停牌日不占数据。"""
        kwargs = _kline_input()
        ax = figures.kline_figure(**kwargs).axes[0]
        segments = [seg for collection in ax.collections
                    for seg in collection.get_segments()]
        assert len(segments) == len(kwargs["x"])

    def test_candles_are_red_up_and_green_down(self):
        """★ A 股惯例。用西方惯例会主动误导读者——而图上没有任何东西
        会提示"这里的红绿是反的"。

        断言的是**红通道 vs 绿通道**（而不是某个十六进制字面量）：
        改配色不该让这条测试变红，改**方向**才该。
        """
        dates = np.asarray(pd.bdate_range("2022-01-03", periods=2))
        fig = figures.kline_figure(
            dates=dates, x=[0, 1],
            opens=[10.0, 12.0], highs=[11.5, 12.5], lows=[9.5, 9.5],
            closes=[11.0, 10.0],                    # 第一根涨、第二根跌
            volumes=[1.0, 1.0],
        )
        candles = _candles(fig)
        up = to_rgba(candles[0].get_facecolor())
        down = to_rgba(candles[1].get_facecolor())
        assert up[0] > up[1], "涨的蜡烛不是红的"
        assert down[1] > down[0], "跌的蜡烛不是绿的"

    def test_both_colours_are_readable_on_white(self):
        """★ 涨跌色画在**白底**上，所以得在白底上看得见。

        这条是 2026-09-17 换跌色时加的。用户拿东方财富 App 的 K 线页当参照，
        而那一页是**深色底**（实测背景 `#080808`），它的跌色是亮青绿
        `#58e0d8`——在白底上的对比度只有 **1.61**，几乎看不见。做法是保色相、
        压暗到原来的对比度：`#0d8a80`（4.23，旧的海绿是 4.25）。

        没有这条下限的话，下次有人"照着那个 app 再调一下"就会把亮青绿直接搬
        过来，而页面看着只是**浅了一点**，不报错、也不难看，只是看不清。

        阈值 4.0 取 WCAG AA 对**正文**的要求（3.0 是"大字"那一档）——这两根
        颜色画的是影线、细柱和小号数字，按正文算。
        """

        def luminance(hex_text: str) -> float:
            channels = [int(hex_text[i:i + 2], 16) / 255 for i in (1, 3, 5)]
            linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
                      for c in channels]
            return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

        def on_white(hex_text: str) -> float:      # 白的相对亮度就是 1.0
            return 1.05 / (luminance(hex_text) + 0.05)

        for name, colour in (("涨", figures.UP_COLOR), ("跌", figures.DOWN_COLOR)):
            ratio = on_white(colour)
            assert ratio >= 4.0, \
                f"{name}色 {colour} 在白底上只有 {ratio:.2f}:1，太浅了"

        # ★ 均线**一起**钉（2026-09-18 加那两条的时候扩到这里来的）。
        #   理由和涨跌色一模一样，而且这次是**真的踩到了**：东财那五条均线的
        #   色号一个都不能搬——它的 MA5 / MA60 是纯白（1.00）、MA10 是亮黄
        #   `#ffd700`（1.40）、MA30 是亮绿 `#00c000`（2.46）、MA20 是洋红
        #   `#ff00ff`（3.14），全是给深色底调的。
        #   ★ 顺手查出来一个**已经上线了的**毛病：MA10 原来那支橙 `#e08214`
        #   只有 **2.85**，连 WCAG 对"图形"的下限 3.0 都够不着。它一直在图上，
        #   只是一条细线糊在白色里——不报错，看着"就是有点淡"。压暗成
        #   `#b86808`（色相 32.4° → 32.7°，几乎没动），现在是 4.18。
        #   ★ 所以这条断言不是形式主义：它是这两个数字的来历。
        for window, colour in sorted(figures.MA_COLORS.items()):
            ratio = on_white(colour)
            assert ratio >= 4.0, \
                f"MA{window} 的 {colour} 在白底上只有 {ratio:.2f}:1，太浅了"

        # ★ 布林线那两条轨也一起钉（2026-09-18 加布林线时扩到这里来的）。
        #   它的色号是**我们自己挑的**，不是从东财搬的——那一页同样是深色底
        #   （`#080808`），颜色搬不过来（和上面均线那五条、跌色同一条路）。
        #   中轨那一支是 `MA_COLORS[20]`，已经被上面那圈钉过一遍了；这里**再**
        #   钉一次不是重复：它哪天被人从 `BOLL_COLORS` 里改成另一支靛蓝，
        #   症状就是"布林线的中轨和均线的 MA20 不是一个颜色"，而两根线永远不会
        #   同时出现在一格里（二选一），没人会对得出来。
        for key, colour in sorted(figures.BOLL_COLORS.items()):
            ratio = on_white(colour)
            assert ratio >= 4.0, \
                f"布林线{key} 的 {colour} 在白底上只有 {ratio:.2f}:1，太浅了"

    def test_a_doji_is_drawn_as_a_flat_line_not_dropped(self):
        """一字板四价相同 → 实体高度 0。高度 0 的矩形配上边线就是一条横线，
        所以这里**不做**特殊分支；但要钉住"它确实还在图上"。"""
        dates = np.asarray(pd.bdate_range("2022-01-03", periods=1))
        fig = figures.kline_figure(dates=dates, x=[0], opens=[10.0],
                                   highs=[10.0], lows=[10.0], closes=[10.0],
                                   volumes=[0.0])
        patch = _candles(fig)[0]
        assert patch.get_height() == 0.0
        assert patch.get_linewidth() > 0, "高度 0 又没有边线 = 这根蜡烛看不见"

    # -------------------------------------------------------------- 均线

    def test_the_moving_averages_are_drawn_in_window_order(self):
        ax = _kline().axes[0]
        labels = [line.get_label() for line in ax.get_lines()
                  if line.get_label().startswith("MA")]
        assert labels == ["MA5", "MA10", "MA20"]

    def test_the_moving_average_is_aligned_with_the_bars(self):
        """均线与 `x` 等长、逐点对齐——对错了就是"线比蜡烛多几根"，
        而图上看着仍然像一条正常的均线。"""
        kwargs = _kline_input()
        ax = figures.kline_figure(**kwargs).axes[0]
        line = next(line for line in ax.get_lines() if line.get_label() == "MA5")
        assert list(line.get_xdata()) == list(kwargs["x"])
        assert np.allclose(line.get_ydata(), kwargs["ma"][5], equal_nan=True)

    def test_nan_in_the_moving_average_breaks_the_line(self):
        kwargs = _kline_input()
        ma = np.array(kwargs["ma"][5], dtype=float)
        ma[3] = np.nan
        ax = figures.kline_figure(**(kwargs | {"ma": {5: ma}})).axes[0]
        line = next(line for line in ax.get_lines() if line.get_label() == "MA5")
        assert np.isnan(line.get_ydata()[3])

    # -------------------------------------------------------------- 标记

    @pytest.mark.parametrize("mark_style", figures.MARK_STYLES,
                             ids=lambda s: s.key)
    def test_each_mark_is_drawn_at_the_positions_passed(self, mark_style):
        """★ 按**图例文字**找回那条线，所以这条同时钉住了两件事：
        标记画在传入的格子上，以及图例里那行字对应的就是它。
        """
        kwargs = _kline_input()
        fig = figures.kline_figure(**kwargs)
        target = fig.axes[0] if mark_style.panel == "price" else fig.axes[1]
        line = next(line for line in target.get_lines()
                    if line.get_label() == mark_style.label)
        assert list(line.get_xdata()) == list(kwargs["marks"][mark_style.key])

    def test_the_legend_names_every_mark(self):
        ax = _kline().axes[0]
        labels = [text.get_text() for text in ax.get_legend().get_texts()]
        assert {style.label for style in figures.MARK_STYLES} <= set(labels)

    def test_the_marks_are_positioned_by_axes_fraction(self):
        """★ 标记的 y 是**轴分数**（`get_xaxis_transform()`），不是价格。

        用价格定位的话，价格量纲一变（比如换成一只 3 元的 ETF）标记就被
        挤出画布——画得出来、图例也在，只是什么也看不见。
        """
        ax = _kline().axes[0]
        line = next(line for line in ax.get_lines() if line.get_label() == "停牌")
        assert line.get_transform() is not ax.transData
        y = np.asarray(line.get_ydata(), dtype=float)
        assert np.all((0.0 <= y) & (y <= 1.0))

    def test_the_mark_lanes_do_not_overlap_the_candles(self):
        """底部四条泳道都在最低那根蜡烛**下面**——标记压在蜡烛上正是让
        它退化成噪声的那种小事。"""
        kwargs = _kline_input()
        ax = figures.kline_figure(**kwargs).axes[0]
        bottom, top = ax.get_ylim()
        lowest_candle = float(np.min(kwargs["lows"]))
        for style in figures.MARK_STYLES:
            if style.panel != "price":
                continue
            y = bottom + style.lane * (top - bottom)
            assert y <= lowest_candle, f"{style.label} 的泳道压在蜡烛上"

    def test_the_mark_keys_match_the_browse_page(self):
        """★ 拼错一个字母 = 那类标记**静默消失**。

        跨模块的键对齐：`quant/ui/browse.py` 产的键必须与这里认识的键
        逐字相同。少了这条，"one_word_locked" 写成 "one_word_lock" 之后，
        图上少一类标记，而两个模块各自的测试全都是绿的。
        """
        from quant.ui import browse

        empty = pd.DatetimeIndex([])
        data = browse.BrowseData(
            code="A", start=pd.Timestamp("2022-01-03"),
            end=pd.Timestamp("2022-01-04"),
            grid=pd.DatetimeIndex([pd.Timestamp("2022-01-03")]),
            bars=pd.DataFrame(columns=["open", "high", "low", "close", "volume"]),
            ma={}, prev_close=pd.Series(dtype=float),
            suspended=empty, zero_volume=empty, one_word=empty, locked=empty,
            at_limit=empty, listed_late=False,
        )
        assert set(data.marks_for_chart()) == {s.key for s in figures.MARK_STYLES}

    # ------------------------------------------------------------ 退化输入

    def test_an_empty_window_does_not_crash_or_warn(self):
        """整段停牌（0 根 bar）是**真会发生**的：`set_xlim(-0.5, -0.5)` 会
        `UserWarning: identical low and high xlims ... singular`。"""
        kwargs = dict(dates=np.asarray(pd.bdate_range("2022-01-03", periods=5)),
                      x=[], opens=[], highs=[], lows=[], closes=[], volumes=[],
                      title="空窗口")
        assert isinstance(figures.kline_figure(**kwargs), Figure)
        assert _kline_warnings(**kwargs) == []

    def test_an_empty_window_still_shows_the_month_ticks(self):
        """★ 0 根 bar 但格子还在：x 轴范围仍然要按格子设。

        不设的话自动缩放给出 `(0.0, 4.0)`，图上是一段莫名的空白。
        """
        dates = np.asarray(pd.bdate_range("2022-01-03", periods=5))
        fig = figures.kline_figure(dates=dates, x=[], opens=[], highs=[],
                                   lows=[], closes=[], volumes=[])
        assert fig.axes[0].get_xlim() == (-0.5, 4.5)
        assert [t.get_text() for t in fig.axes[1].get_xticklabels()]

    def test_a_window_with_no_sessions_does_not_crash_or_warn(self):
        kwargs = dict(dates=np.array([], dtype="datetime64[ns]"), x=[],
                      opens=[], highs=[], lows=[], closes=[], volumes=[])
        assert isinstance(figures.kline_figure(**kwargs), Figure)
        assert _kline_warnings(**kwargs) == []

    def test_an_all_nan_window_does_not_crash_or_warn(self):
        """★ `set_ylim(nan, nan)` 直接 `ValueError: Axis limits cannot be
        NaN or Inf`，而 `np.nanmin([])` 也抛。全 NaN 的窗口会真的走到这里。"""
        kwargs = dict(dates=np.asarray(pd.bdate_range("2022-01-03", periods=3)),
                      x=[0, 1, 2], opens=[np.nan] * 3, highs=[np.nan] * 3,
                      lows=[np.nan] * 3, closes=[np.nan] * 3,
                      volumes=[np.nan] * 3, ma={5: [np.nan] * 3})
        assert isinstance(figures.kline_figure(**kwargs), Figure)
        assert _kline_warnings(**kwargs) == []

    def test_a_single_bar_does_not_crash_or_warn(self):
        kwargs = dict(dates=np.asarray(pd.bdate_range("2022-01-03", periods=1)),
                      x=[0], opens=[10.0], highs=[10.0], lows=[10.0],
                      closes=[10.0], volumes=[0.0])
        assert isinstance(figures.kline_figure(**kwargs), Figure)
        assert _kline_warnings(**kwargs) == []

    # -------------------------------------------------------------- 守卫

    def test_an_unknown_mark_key_raises(self):
        """未知的键唯一的下场是"静默不画"。宁可在这里红。"""
        with pytest.raises(ValueError, match="未知的标记类别"):
            _kline(marks={"one_word_locked": (45,), "one_word_lock": (46,)})

    def test_a_mark_outside_the_grid_raises(self):
        with pytest.raises(ValueError, match="格子之外"):
            _kline(marks={"suspended": (KLINE_SLOTS,)})

    def test_a_bar_outside_the_grid_raises(self):
        """把一根 bar 挪到格子外（长度不变，只改位置）——否则先撞上的是
        长度检查，这条就变成了在测另一个东西。"""
        kwargs = _kline_input()
        out = np.array(kwargs["x"], dtype=float)
        out[-1] = KLINE_SLOTS
        with pytest.raises(ValueError, match="格子之外"):
            figures.kline_figure(**(kwargs | {"x": out}))

    def test_a_ragged_series_raises(self):
        with pytest.raises(ValueError, match="closes"):
            _kline(closes=[1.0, 2.0])

    def test_unsorted_dates_raise(self):
        """不递增的话月份刻度会错位——而刻度看起来永远是对的。"""
        kwargs = _kline_input()
        with pytest.raises(ValueError, match="严格递增"):
            figures.kline_figure(**(kwargs | {"dates": kwargs["dates"][::-1]}))
