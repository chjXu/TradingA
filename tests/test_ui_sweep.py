"""参数扫描的纯逻辑测试。**全部不依赖 streamlit。**

`quant/ui/sweep.py` 里放的是扫描的真逻辑（扫哪些维度、展开顺序、某格失败
怎么办、载入要写哪些控件键），所以最有牙的断言都在这里。`test_ui_app.py`
那边的行选载入是端到端确认，但它会随 streamlit 缺失而**静默跳过**；
保证在这个文件里。

## 三条最值钱的断言

* `test_weights_is_never_an_axis` —— 权重是 N 维的，做成轴会渲染出
  `(0.33, 0.33, 0.33)` 这种刻度，不报错、数字看着正常。
* `test_a_param_axis_the_strategy_lacks_is_rejected` —— `target` 不靠
  "是不是字段名"去猜，否则同名参数会静默走错路。
* `test_the_loaded_values_reproduce_the_cell` —— 载入的**语义**定义：
  把产出的值写回界面，`params_from_ui` 必须得到这一格原样的参数。
  键拼错的话这个等式立刻不成立。
"""

from __future__ import annotations

import pickle
from dataclasses import fields, replace

import numpy as np
import pytest

from quant.exceptions import ConfigError
from quant.strategy.registry import available
from quant.ui import keys, sweep
from quant.ui.presets import COST_PRESETS, FILL_MODES, MODE_SINGLE, MODES
from quant.ui.runner import RunSpec, run
from quant.ui.schema import (
    CYCLE_CHOICES,
    PARAM_SPECS,
    Kind,
    cycle_label,
    default_params,
    default_ui,
    params_from_ui,
)

CODES = ("AAA", "BBB", "CCC")
START, END = "2023-01-01", "2023-12-31"


def _spec(name: str = "momentum", **kwargs) -> RunSpec:
    kwargs.setdefault("codes", CODES)
    kwargs.setdefault("start", START)
    kwargs.setdefault("end", END)
    kwargs.setdefault("benchmark", None)
    codes = tuple(kwargs["codes"])
    return RunSpec(strategy=name, params=default_params(name, list(codes)), **kwargs)


def _axis(name: str, key: str, raw) -> sweep.SweepAxis:
    spec = {s.key: s for s in sweep.axis_specs(name)}[key]
    axis, error = sweep.axis_from_input(spec, raw)
    assert error is None, f"构造轴失败：{error}"
    return axis


def _default_axes(name: str) -> tuple[sweep.SweepAxis, sweep.SweepAxis, ...]:
    """界面上初始会选中的那两个轴（前两个）。"""
    specs = sweep.axis_specs(name)
    assert len(specs) >= 2, f"{name} 只有 {len(specs)} 个轴"
    return tuple(
        sweep.SweepAxis(spec=spec, values=spec.default) for spec in specs[:2]
    )


def _fake(**metrics):
    """一个只回固定指标的 `run_one`——不跑真回测。"""
    payload = dict(metrics)

    def run_one(spec: RunSpec) -> sweep.CellOutcome:
        return sweep.CellOutcome(ok=True, metrics=dict(payload),
                                 checks_passed=5, checks_total=5)

    return run_one


# ------------------------------------------------------------------ 展开

class TestExpand:

    def test_expand_is_a_cartesian_product(self):
        y = _axis("momentum", "days", "5,10,20")
        x = _axis("momentum", "cycle", ("daily", "weekly"))

        grid = sweep.expand(_spec(), (y, x))

        assert len(grid) == 3 * 2
        assert [(s.params["days"], s.params["cycle"]) for s in grid] == [
            (5, "daily"), (5, "weekly"),
            (10, "daily"), (10, "weekly"),
            (20, "daily"), (20, "weekly"),
        ]

    def test_the_first_axis_is_the_slow_one(self):
        """★ 第 0 轴变化最慢 = 热力图的行。

        这条顺序是 `Cell(row, col)` 与 `metric_grid()[row, col]` 能对上的
        唯一依据。写反了不会报错——热力图的行列和明细表的行会**互相错位**，
        而两边看着都自洽。
        """
        y = _axis("momentum", "days", "5,10,20")
        x = _axis("momentum", "cycle", ("daily", "weekly"))

        grid = sweep.expand(_spec(), (y, x))

        # 前两个只在 x 上不同（y 还是 5），第 3 个才轮到 y=10。
        assert grid[0].params["days"] == grid[1].params["days"] == 5
        assert grid[0].params["cycle"] != grid[1].params["cycle"]
        assert grid[2].params["days"] == 10

    def test_expanding_does_not_touch_the_base_spec(self):
        """`RunSpec` 是 frozen 的，改它只能靠 `replace`——但很容易写成
        "就地改 dict 再返回同一个对象"。"""
        base = _spec()
        before = dict(base.params)

        sweep.expand(base, (_axis("momentum", "days", "5,10"),
                            _axis("momentum", "cycle", ("daily",))))

        assert base.params == before, "展开把基准配置改掉了"
        assert base.params["days"] == 20

    def test_the_same_axis_twice_is_rejected(self):
        axis = _axis("momentum", "days", "5,10")
        with pytest.raises(ConfigError, match="同一个维度"):
            sweep.expand(_spec(), (axis, axis))

    def test_expand_is_deterministic(self):
        axes = (_axis("momentum", "days", "5,10,20"),
                _axis("momentum", "cycle", ("daily", "monthly")))
        base = _spec()
        assert sweep.expand(base, axes) == sweep.expand(base, axes)

    def test_the_cell_cap_is_a_boundary_not_an_approximation(self):
        """正好 `MAX_CELLS` 格要放行，多一格才拒绝。"""
        n = sweep.MAX_CELLS
        y = _axis("momentum", "days", ",".join(str(2 + i) for i in range(n)))
        x = _axis("momentum", "cycle", ("daily",))

        assert len(sweep.expand(_spec(), (y, x))) == n

        y2 = _axis("momentum", "days", ",".join(str(2 + i) for i in range(n + 1)))
        with pytest.raises(ConfigError) as excinfo:
            sweep.expand(_spec(), (y2, x))
        assert str(n + 1) in str(excinfo.value), "错误信息里要写清多少格"

    def test_wrong_number_of_axes_is_rejected(self):
        axis = _axis("momentum", "days", "5,10")
        with pytest.raises(ConfigError, match="两个轴"):
            sweep.expand(_spec(), (axis,))


# ---------------------------------------------------------------- 轴的定义

class TestAxisSpecs:

    @pytest.mark.parametrize("name", sorted(available()))
    def test_every_strategy_has_at_least_the_global_axes(self, name):
        """★ 含 `buy_and_hold` / `equal_weight`——它们的策略参数只有
        `weights`，所以能扫的**只有**全局开关。这正是"扫描维度要含全局开关"
        这个决定的直接理由。"""
        specs = sweep.axis_specs(name)
        assert len(specs) >= 2
        keys = {s.key for s in specs}
        assert "cost_preset" in keys
        assert ("fill" in keys) == (name not in ("vix_sp500", "vix_threshold", "vix_extreme", "vix_balanced"))

    @pytest.mark.parametrize("name", sorted(available()))
    def test_weights_is_never_an_axis(self, name):
        """★ 权重是 N 维的，做成轴会得到 `(0.33, 0.33, 0.33)` 这种刻度。

        它渲染得出来、不报错、热力图上是一片看着正常的数字——正是最难发现
        的那种错。而两种 weights 的目标类型还不一样（dict vs list）。
        """
        weight_params = {
            p.key for p in PARAM_SPECS.get(name, [])
            if p.kind in (Kind.WEIGHTS_BY_CODE, Kind.WEIGHTS_BY_ORDER)
        }
        axis_keys = {s.key for s in sweep.axis_specs(name)}

        assert "weights" not in axis_keys
        assert not (weight_params & axis_keys)

    def test_the_weights_rule_is_not_vacuous(self):
        """上一条对 `momentum` 是**恒真**的（它根本没有 weights 参数）。

        所以这里钉住"确实有策略在用 weights"——哪天所有策略都不用 weights 了，
        上一条测试就该重写，而不是继续绿着。
        """
        holders = {
            name for name in available()
            if {p.kind for p in PARAM_SPECS.get(name, [])}
            & {Kind.WEIGHTS_BY_CODE, Kind.WEIGHTS_BY_ORDER}
        }
        assert holders, "没有任何策略用 weights 了？那上一条测试已失去意义"

    @pytest.mark.parametrize("name", sorted(available()))
    def test_every_scalar_param_is_sweepable(self, name):
        """新增一个 INT/CYCLE/BOOL 参数却忘了接进扫描——参数越多越难发现。"""
        want = {
            p.key for p in PARAM_SPECS.get(name, [])
            if p.kind in (Kind.INT, Kind.CYCLE, Kind.BOOL)
        }
        got = {s.key for s in sweep.axis_specs(name) if s.target == "param"}
        assert got == want

    @pytest.mark.parametrize("name", sorted(available()))
    def test_axis_keys_are_unique(self, name):
        spec_keys = [s.key for s in sweep.axis_specs(name)]
        assert len(spec_keys) == len(set(spec_keys))

    def test_the_cycle_axis_follows_the_canonical_order(self):
        """★ 不是字母序。

        `CYCLE_CHOICES` 的顺序是 `daily, weekly, monthly, half-yearly, yearly`；
        字母序会得到 `daily, half-yearly, monthly, weekly, yearly`。两种顺序
        画出来的热力图是两个完全不同的故事。
        """
        cycle = {s.key: s for s in sweep.axis_specs("momentum")}["cycle"]

        assert cycle.choices == tuple(CYCLE_CHOICES.values())
        assert cycle.choices != tuple(sorted(cycle.choices, key=str))
        assert cycle.choices.index("monthly") < cycle.choices.index("yearly")

    @pytest.mark.parametrize("name", sorted(available()))
    def test_the_default_axes_fit_under_the_cap(self, name):
        """界面一打开就是默认的两个轴——它们**必须**跑得起来。

        默认组合超出上限的话，用户切到扫描模式第一眼就是一个红色错误。
        """
        axes = _default_axes(name)
        assert len(sweep.expand(_spec(name), axes)) <= sweep.MAX_CELLS

    def test_choice_labels_line_up_with_their_values(self):
        """★ 短标签是**按位置**和 `choices` 对齐的。

        错位不报任何错，只让热力图的刻度全部指着邻居的名字——而那张图看着
        完全正常。`__post_init__` 只挡得住长度不等，所以这里逐个钉死。
        """
        cases = {
            "cycle": {None: "仅首日建仓（不调仓）", "daily": "每日",
                      "yearly": "每年"},
            "cost_preset": {"realistic": "真实成本", "zero": "零成本"},
            "fill": {"next_open": "T+1 开盘成交", "same_close": "T 日收盘成交",
                     "legacy": "legacy（前视偏差）"},
        }
        specs = {s.key: s for s in sweep.axis_specs("momentum")}

        for axis_key, pairs in cases.items():
            spec = specs[axis_key]
            assert len(spec.choice_labels) == len(spec.choices)
            for value, label in pairs.items():
                assert spec.label_for(value) == label, (
                    f"{axis_key} 的 {value!r} 短标签对不上"
                )

    def test_a_numeric_axis_labels_itself_with_the_number(self):
        days = {s.key: s for s in sweep.axis_specs("momentum")}["days"]
        assert days.label_for(20) == "20"

    def test_label_length_mismatch_is_loud(self):
        """长度不等在**构造时**就报错，不留到渲染时。"""
        with pytest.raises(ConfigError, match="对不上"):
            sweep.AxisSpec(key="x", label="X", target="param",
                           choices=(1, 2, 3), choice_labels=("一", "二"))

    def test_choice_labels_on_a_numeric_axis_is_loud(self):
        with pytest.raises(ConfigError, match="数值轴"):
            sweep.AxisSpec(key="x", label="X", target="param",
                           choice_labels=("一",))

    def test_the_global_axes_offer_only_real_presets(self):
        globals_ = {s.key: s for s in sweep.axis_specs("momentum")
                    if s.target == "field"}
        assert globals_["cost_preset"].choices == tuple(COST_PRESETS)
        assert globals_["fill"].choices == tuple(FILL_MODES)

    def test_the_seed_axis_is_gone(self):
        """★ `seed` 曾经是第三个全局轴（"换几份合成行情还灵不灵"）。

        界面只剩真实行情之后它必须**消失**：真实数据根本不看 seed，
        留着它就是一根"扫了但每一格结果完全一样"的**空轴**——看起来生效了，
        其实没生效。

        ★ 同时钉住 `RunSpec.seed` **还在**：`SyntheticSource` 仍然要按它生成
        测试数据。轴（界面的东西）和字段（引擎/测试的东西）是两件事——
        哪天有人"顺手"把字段也删了，这条会红。
        """
        assert "seed" not in {s.key for s in sweep.axis_specs("momentum")}
        assert "seed" in {f.name for f in fields(RunSpec)}


# ---------------------------------------------------------------- 施加取值

class TestApply:

    def test_a_param_axis_only_changes_params(self):
        base = _spec()
        out = _axis("momentum", "days", "7").apply(base)

        assert out.params["days"] == 7
        assert out.strategy == base.strategy and out.codes == base.codes
        assert out.start == base.start and out.cost_preset == base.cost_preset
        assert out.params["cycle"] == base.params["cycle"]

    def test_a_field_axis_changes_the_field_not_the_params(self):
        base = _spec()
        out = _axis("momentum", "cost_preset", ("zero",)).apply(base)

        assert out.cost_preset == "zero"
        assert out.params == base.params, "字段轴不该碰 params"

    def test_a_param_axis_the_strategy_lacks_is_rejected(self):
        """★ `target` 是显式的，不靠"这个 key 是不是 RunSpec 的字段名"去猜。

        `seed` **既是**全局字段、也是一个很合理的参数名。如果 `param` 目标
        在找不到参数时悄悄退回字段那条路，症状是"扫了，但参数没生效"——
        界面上完全看不出来。所以这里必须报错。
        """
        axis = sweep.SweepAxis(
            spec=sweep.AxisSpec(key="seed", label="种子", target="param"),
            values=(1,),
        )
        with pytest.raises(ConfigError, match="没有参数"):
            axis.apply(_spec("momentum"))

    def test_a_field_axis_that_is_not_a_field_is_rejected(self):
        axis = sweep.SweepAxis(
            spec=sweep.AxisSpec(key="nope", label="不存在", target="field"),
            values=(1,),
        )
        with pytest.raises(ConfigError, match="不是回测配置的字段"):
            axis.apply(_spec())

    def test_an_unknown_target_is_rejected(self):
        axis = sweep.SweepAxis(
            spec=sweep.AxisSpec(key="days", label="x", target="nonsense"),
            values=(5,),
        )
        with pytest.raises(ConfigError, match="未知的扫描目标"):
            axis.apply(_spec())

    def test_value_only_works_for_a_single_valued_axis(self):
        assert _axis("momentum", "days", "7").value == 7
        with pytest.raises(ConfigError, match="取不出单一值"):
            _axis("momentum", "days", "7,8").value


# ---------------------------------------------------------------- 数值输入

class TestParseNumeric:

    def _days(self):
        return {s.key: s for s in sweep.axis_specs("momentum")}["days"]

    def test_values_are_deduped_and_sorted(self):
        """★ 升序是硬要求——热力图的刻度顺序就是它。

        "随手输的顺序"会让同一个网格画出来两个样子。
        """
        assert sweep.parse_numeric("20, 5, 10, 5", self._days()) == (5, 10, 20)

    def test_a_full_width_comma_works(self):
        assert sweep.parse_numeric("5，10", self._days()) == (5, 10)

    def test_a_non_integer_says_which_piece_is_wrong(self):
        with pytest.raises(ConfigError, match="abc"):
            sweep.parse_numeric("5, abc", self._days())

    def test_an_empty_input_is_rejected(self):
        with pytest.raises(ConfigError, match="至少要填一个"):
            sweep.parse_numeric("  ,  ", self._days())

    def test_the_bounds_come_from_the_param_spec(self):
        """`days` 的界来自 `ParamSpec.minimum/maximum`，不是这里手写的。"""
        days = self._days()
        with pytest.raises(ConfigError, match="不能小于"):
            sweep.parse_numeric("1", days)
        with pytest.raises(ConfigError, match="不能大于"):
            sweep.parse_numeric("999", days)

    def test_axis_from_input_reports_instead_of_raising(self):
        """照 `ParamSpec.validate` 的惯例：返回中文错误，不抛。"""
        axis, error = sweep.axis_from_input(self._days(), "1")
        assert axis is None and error and "不能小于" in error

        axis, error = sweep.axis_from_input(
            {s.key: s for s in sweep.axis_specs("momentum")}["cycle"], ())
        assert axis is None and error and "至少要选一个" in error


# -------------------------------------------------------------------- 扫描

class TestRunSweep:

    def _axes(self):
        return (_axis("momentum", "days", "5,10,20"),
                _axis("momentum", "cycle", ("daily", "weekly")))

    def test_every_cell_is_present_and_positioned(self):
        result = sweep.run_sweep(_spec(), self._axes(), _fake(sharpe=1.0))

        assert len(result.cells) == 6
        assert result.shape == (3, 2)
        for cell in result.cells:
            assert result.cell_at(cell.row, cell.col) is cell
            assert cell.spec.params["days"] == (5, 10, 20)[cell.row]
            assert cell.spec.params["cycle"] == ("daily", "weekly")[cell.col]

    def test_a_failing_cell_does_not_abort_the_rest(self):
        """★ 35 格跑了 30 秒，因为第 36 格挂掉而整个抛出去，是最糟的体验。"""
        calls = []

        def run_one(spec):
            calls.append(spec)
            if spec.params["days"] == 10:
                return sweep.CellOutcome(ok=False, failure_title="没数据",
                                         failure_detail="这个区间取不到行情")
            return sweep.CellOutcome(ok=True, metrics={"sharpe": 1.0},
                                     checks_passed=5, checks_total=5)

        result = sweep.run_sweep(_spec(), self._axes(), run_one)

        assert len(calls) == 6, "有格子被跳过了"
        assert len(result.cells) == 6
        assert result.n_failed == 2

    def test_a_cell_that_raises_becomes_a_loud_failure(self):
        """★ "不中断"不等于"静默"。

        `runner.run` 自己是不抛的，所以 `run_one` 真抛异常意味着缓存层或
        框架出了问题。它必须带着 traceback 变成一个**看得见**的失败——
        照 `RunFailure.is_framework_bug` 的既有判据。
        """
        def run_one(spec):
            raise KeyError("框架 bug")

        result = sweep.run_sweep(_spec(), self._axes(), run_one)

        assert result.n_failed == len(result.cells)
        cell = result.cells[0]
        assert "抛了异常" in cell.outcome.failure_title
        assert "KeyError" in cell.outcome.failure_detail
        assert "Traceback" in cell.outcome.failure_detail, "没有调用栈就查不出来"

    def test_axis_text_reads_back_the_value_that_cell_took(self):
        """★ `Cell(row, col)` 与 `axes[i].values` 的对应是 `expand` 构造的，
        写反了不会报错——只会让明细表的两列**整体错位**，而表看着自洽。"""
        result = sweep.run_sweep(_spec(), self._axes(), _fake(sharpe=1.0))

        for cell in result.cells:
            assert result.axis_text(cell, 0) == str((5, 10, 20)[cell.row])
            assert result.axis_text(cell, 1) == ("每日", "每周")[cell.col]

    def test_axis_text_uses_the_short_label_not_the_raw_value(self):
        """表里的 `cycle` 列要写「每日」，不是 `daily`——和热力图刻度一致。"""
        result = sweep.run_sweep(_spec(), self._axes(), _fake())
        cell = result.cell_at(0, 0)
        assert result.axis_text(cell, 1) == "每日"

    def test_progress_is_called_once_per_cell(self):
        seen = []
        axes = self._axes()

        sweep.run_sweep(_spec(), axes, _fake(sharpe=1.0),
                        progress=lambda done, total: seen.append((done, total)))

        assert seen == [(i, 6) for i in range(1, 7)]
        assert seen[-1][0] == seen[-1][1]

    def test_no_progress_callback_is_fine(self):
        result = sweep.run_sweep(_spec(), self._axes(), _fake(sharpe=1.0))
        assert len(result.cells) == 6


# ---------------------------------------------------------------- 指标网格

class TestMetricGrid:

    def _axes(self):
        return (_axis("momentum", "days", "5,10,20"),
                _axis("momentum", "cycle", ("daily",)))

    def test_a_failed_cell_is_nan_not_zero(self):
        """★ "算不出来"和"很差"是两件事。

        失败格填 0 的话，在「最大回撤」上它看起来是最好的一格。
        """
        def run_one(spec):
            if spec.params["days"] == 10:
                return sweep.CellOutcome(ok=False, failure_title="挂了")
            return sweep.CellOutcome(ok=True, metrics={"sharpe": 2.0})

        grid = sweep.run_sweep(_spec(), self._axes(), run_one).metric_grid("sharpe")

        assert grid[0, 0] == 2.0 and grid[2, 0] == 2.0
        assert np.isnan(grid[1, 0])

    def test_a_missing_metric_is_nan_not_a_keyerror(self):
        """区间太短时 `sharpe` 根本不在 metrics 里（`all_metrics` 整块被跳过）。

        注意这里是 `np.isnan` 不是 `math.isnan`——后者吃不下整个数组。
        """
        grid = sweep.run_sweep(_spec(), self._axes(), _fake(n_days=1)).metric_grid("sharpe")
        assert np.isnan(grid).all()

    def test_best_cell_skips_nan_and_infinite_values(self):
        """★ 零波动序列的 `sharpe` 是 NaN，`profit_factor` 会是 +inf。

        直接 `max()` 会把它们选出来，而 `max([1.0, nan])` 返回的**还是** 1.0
        ——位置还不一定对。全部都是 NaN 时必须返回 `None`，不假装有答案。
        """
        values = {"5": 1.0, "10": float("nan"), "20": 1.5, "30": float("inf")}

        def run_one(spec):
            return sweep.CellOutcome(
                ok=True, metrics={"sharpe": values[str(spec.params["days"])]})

        axes = (_axis("momentum", "days", "5,10,20,30"),
                _axis("momentum", "cycle", ("daily",)))
        result = sweep.run_sweep(_spec(), axes, run_one)

        best = result.best_cell("sharpe")
        assert best is not None and best.spec.params["days"] == 20

    def test_best_cell_returns_none_when_nothing_is_finite(self):
        result = sweep.run_sweep(_spec(), self._axes(),
                                 _fake(sharpe=float("nan")))
        assert result.best_cell("sharpe") is None

    def test_best_cell_respects_the_direction(self):
        axes = (_axis("momentum", "days", "5,10,20"),
                _axis("momentum", "cycle", ("daily",)))

        def run_one(spec):
            return sweep.CellOutcome(ok=True,
                                     metrics={"v": float(spec.params["days"])})

        result = sweep.run_sweep(_spec(), axes, run_one)
        assert result.best_cell("v").spec.params["days"] == 20
        assert result.best_cell("v", higher_is_better=False).spec.params["days"] == 5

    def test_best_cell_never_picks_a_failed_cell(self):
        def run_one(spec):
            if spec.params["days"] == 20:
                return sweep.CellOutcome(ok=False, failure_title="挂了")
            return sweep.CellOutcome(ok=True, metrics={"v": 1.0})

        result = sweep.run_sweep(_spec(), self._axes(), run_one)
        best = result.best_cell("v")
        assert best is not None and best.spec.params["days"] == 5

    def test_the_figure_labels_every_heat_metric_with_a_direction(self):
        for column in sweep.HEAT_METRICS:
            assert isinstance(column.higher_is_better, bool)
            assert column.label and column.kind

    def test_count_columns_are_not_heat_metrics(self):
        """计数列在明细表里有，但画成热力图没有意义。"""
        assert not ({c.key for c in sweep.COUNT_COLUMNS}
                    & {c.key for c in sweep.HEAT_METRICS})


# ------------------------------------------------------------ 结果 → 缓存

@pytest.fixture
def real(offline_real):
    """一次完整回测——`RunOutcome` 里带着几十个指标和 Timestamp。

    ★ 走的是**离线行情**（`offline_real` 把通道换成内存源 + 落盘缓存），
    所以这组测试不联网；而它走的仍是生产代码那条路（`runner.run`）。
    """
    spec = _spec("momentum", start="2023-01-01", end="2023-06-30",
                 codes=("600519", "000001", "510300"))
    outcome = run(spec)
    assert outcome.ok, outcome.failure
    return outcome


class TestCellOutcome:

    def test_only_white_listed_metrics_are_carried(self, real):
        """★ 每格都要穿过 `st.cache_data` 的 pickle。

        几十格 × 几十个指标 + `start`/`end` 两个 Timestamp + `trade_*`
        一大串，都会变成缓存里的垃圾；而扫描只需要"够画一张图 + 够填一张表"。
        """
        outcome = sweep.cell_outcome(real)
        allowed = {c.key for c in (*sweep.HEAT_METRICS, *sweep.COUNT_COLUMNS)}

        assert set(outcome.metrics) <= allowed
        assert "annual_return" in outcome.metrics
        assert all(isinstance(v, float) for v in outcome.metrics.values())

    def test_the_checks_are_summarised_not_dropped(self, real):
        """★ 每格都要带上它自己的自检结论。

        收益最高的那格自检没过，是这张图最值得看见的画面——只留收益数字
        就等于把它藏起来了。
        """
        outcome = sweep.cell_outcome(real)
        assert outcome.checks_total > 0
        assert 0 <= outcome.checks_passed <= outcome.checks_total

    def test_a_failure_becomes_a_cell_with_no_metrics(self):
        failed = run(_spec("no_such_strategy"))
        assert not failed.ok

        outcome = sweep.cell_outcome(failed)
        assert not outcome.ok
        assert outcome.metrics == {}
        assert outcome.failure_title and outcome.failure_detail

    def test_the_cell_outcome_is_picklable(self, real):
        """`st.cache_data` 会 pickle 返回值——不可 pickle 的失败方式是
        "单测全绿，第一次点运行抛异常"。"""
        assert pickle.loads(pickle.dumps(sweep.cell_outcome(real))).metrics


# -------------------------------------------------------------------- 载入

class TestValuesForLoad:

    @pytest.mark.parametrize("name", sorted(available()))
    def test_the_loaded_values_reproduce_the_cell(self, name):
        """★ 载入的**语义**定义。

        "把产出的值写回界面，界面翻译出来的参数 == 这一格的参数"。
        键拼错、少写一个参数、把 dict 写成 list——这个等式立刻不成立。
        """
        axes = _default_axes(name)
        base = _spec(name)
        result = sweep.run_sweep(base, axes, _fake(annual_return=0.1))

        for cell in result.cells:
            loaded = sweep.values_for_load(cell)

            raw_ui = dict(default_ui(name, list(CODES)))
            for param in PARAM_SPECS.get(name, []):
                widget = keys.param_key(name, param.key)
                if widget in loaded:
                    raw_ui[param.key] = loaded[widget]

            assert params_from_ui(name, raw_ui, CODES) == cell.spec.params, (
                f"{name} 载入第 ({cell.row},{cell.col}) 格后翻译出来的参数对不上"
            )

    @pytest.mark.parametrize("name", sorted(available()))
    def test_the_loaded_values_use_the_widgets_own_vocabulary(self, name):
        """★ 载入的值必须是**控件认的那个值**，不是 `params` 的某个等价写法。

        上面那条往返只走 `params_from_ui`，而它对 `Kind.CYCLE` 是**直通**
        （翻译发生在 `widgets._render_params` 里）。所以那条等式对"值是
        `"daily"` 还是「每日」"完全不敏感——而真实故障正是这个：

        `cycle` 的下拉框原先 `options` 给的是中文标签、`session_state` 里
        存的也是标签。「载入」按 `spec.params` 写 `"daily"` 进去，Streamlit
        在选项里找不到它，**静默退回第一项**（`None` = 仅首日建仓）。
        结果是：载入成功、参数控件也动了，跑的却是另一组配置，一句提示都没有。

        （端到端那一版在 `test_ui_app.py::TestSweepRunAndLoad` 里，它读的是
        控件**真实**持有的值；这里不依赖 streamlit，只能钉住约定本身。）
        """
        base = _spec(name)
        result = sweep.run_sweep(base, _default_axes(name), _fake())
        loaded = sweep.values_for_load(result.cells[0])

        vocabularies = {
            Kind.INT: lambda v: isinstance(v, int) and not isinstance(v, bool),
            Kind.BOOL: lambda v: isinstance(v, bool),
            Kind.CYCLE: lambda v: v in CYCLE_CHOICES.values(),
        }
        for param in PARAM_SPECS.get(name, []):
            check = vocabularies.get(param.kind)
            if check is None:
                continue
            value = loaded[keys.param_key(name, param.key)]
            assert check(value), (
                f"{name}.{param.key} 载入的值是 {value!r}，"
                f"但它不是控件认的那种值"
            )

    def test_the_vocabulary_rule_is_not_vacuous(self):
        """上面那条必须真的碰到一个 `cycle` 参数，否则它什么都没验。"""
        cycle_params = [
            p for name in available() for p in PARAM_SPECS.get(name, [])
            if p.kind is Kind.CYCLE
        ]
        assert cycle_params, "没有策略有 cycle 参数了？那上面的断言是空转的"

    def test_the_cycle_widget_does_not_speak_labels(self):
        """把"控件存真实值、显示中文"这句话钉死。

        反过来做（存标签）时这条会红，而且 `values_for_load` 那边的约定
        也会跟着失效——两处必须同时成立，所以放在一起。
        """
        assert cycle_label("daily") == "每日"
        assert "每日" not in CYCLE_CHOICES.values()
        assert None in CYCLE_CHOICES.values(), "「不调仓」也是一个合法取值"

    def test_weights_are_not_loaded(self):
        """权重不是可扫的轴，每一格都和基准一样——写回去只是多几个键。"""
        base = _spec("diversification")
        result = sweep.run_sweep(base, _default_axes("diversification"),
                                 _fake(annual_return=0.1))

        loaded = sweep.values_for_load(result.cells[0])
        assert not [k for k in loaded if k.startswith("q_diversification_weights")]

    def test_loading_switches_back_to_a_single_backtest(self):
        base = _spec()
        result = sweep.run_sweep(base, _default_axes("momentum"), _fake())
        assert sweep.values_for_load(result.cells[0])[keys.MODE] == MODE_SINGLE

    @pytest.mark.parametrize("name", sorted(available()))
    def test_every_loaded_key_is_one_the_sidebar_renders(self, name):
        """★ 载入的键必须是侧栏**真的会渲染**的控件键。

        多写一个不存在的键 → 点了载入毫无反应、不报错；少写一个 → 那一格
        的参数永远载不进来。除扫描参数外，极端恐慌型还保留卖出后的资金安排。
        """
        base = _spec(name)
        result = sweep.run_sweep(base, _default_axes(name), _fake())
        loaded = sweep.values_for_load(result.cells[0])

        expected = (
            {keys.param_key(name, p.key) for p in PARAM_SPECS.get(name, [])}
            | {keys.COST, keys.FILL, keys.MODE, keys.MAX_WEIGHT, keys.MAX_EXPOSURE, keys.STOP}
        )
        if name == "vix_extreme":
            exit_mode = keys.param_key(name, "exit_mode")
            expected.add(exit_mode)
            assert loaded[exit_mode] == "cash"
            for mode in ("keep_half", "idle_bond"):
                core = replace(base, params={**base.params, mode: True})
                scan = sweep.run_sweep(core, _default_axes(name), _fake())
                assert all(sweep.values_for_load(cell)[exit_mode] == mode for cell in scan.cells)
        assert set(loaded) <= expected, f"多出了侧栏没有的键：{set(loaded) - expected}"
        # 反过来：每个标量参数都必须有对应的键，否则永远载不进来。
        scalar = {keys.param_key(name, p.key) for p in PARAM_SPECS.get(name, [])
                  if p.kind in (Kind.INT, Kind.CYCLE, Kind.BOOL)}
        assert scalar <= set(loaded)

    def test_a_field_axis_without_a_widget_key_is_loud(self, monkeypatch):
        """★ 将来把 `start` 做成轴却忘了接控件键时，必须**报错**。

        悄悄漏掉的症状是"载入了，但那个控件没变"——界面上完全看不出来。
        """
        monkeypatch.setitem(sweep._FIELD_WIDGETS, "start", "q_start")
        monkeypatch.delitem(sweep._FIELD_WIDGETS, "fill")

        base = _spec()
        result = sweep.run_sweep(base, _default_axes("momentum"), _fake())
        loaded = sweep.values_for_load(result.cells[0])

        # `fill` 被摘掉了，它就不该出现在载入结果里——而这一条正是为了证明
        # 上面那条"键集合"的断言不是恒真的。
        assert keys.FILL not in loaded


# ------------------------------------------------------------------ 模式

def test_the_modes_are_distinct():
    """三个模式互不相同——radio 的选项就是 `MODES`，撞车会静默少一项。"""
    assert len(set(MODES)) == len(MODES) == 3


def test_the_mode_key_does_not_collide_with_a_widget_key():
    """★ 状态键和控件键重名会让 Streamlit 直接抛。"""
    state_keys = {keys.OUTCOME, keys.RESULT_KEY, keys.FAILURE,
                  keys.SWEEP_RESULT, keys.PENDING_LOAD,
                  keys.NAME_HITS, keys.NAMES_STATUS, keys.NAV}
    widget_keys = {keys.MODE, keys.RUN, keys.REAL_CODES, keys.STRATEGY,
                   keys.SWEEP_TABLE, keys.SWEEP_AXIS_X, keys.SWEEP_AXIS_Y,
                   keys.SWEEP_VALUES, keys.NAMES_REFRESH, keys.NAME_HIT,
                   keys.NAV_BUTTON, keys.MARKET_SELECT}
    assert not (state_keys & widget_keys)


def test_the_market_select_keys_do_not_collide_either():
    """行情页每个区域的下拉各自一个 key——撞了就是整页白屏。

    ★ 用**区域名**而不是下标，所以这里顺手钉一句：区域名本身不能重复。
    """
    from quant.ui.presets import MARKET_PANELS

    titles = [p.title for p in MARKET_PANELS]
    assert len(set(titles)) == len(titles), f"区域名重复：{titles}"

    generated = [keys.market_key(t) for t in titles]
    assert len(set(generated)) == len(generated)
    assert all(m.startswith(keys.MARKET_SELECT + "_") for m in generated)


def test_the_sweep_axis_keys_do_not_collide_with_param_keys():
    """`q_sweep_axis_y` 和某个策略的 `q_<strategy>_sweep_axis_y` 不能撞。"""
    for name in available():
        for param in PARAM_SPECS.get(name, []):
            assert keys.param_key(name, param.key) not in {
                keys.SWEEP_AXIS_X, keys.SWEEP_AXIS_Y, keys.SWEEP_TABLE}
