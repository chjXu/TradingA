"""参数扫描：轴定义 → 笛卡尔积 → 逐格跑 → 汇总。

**纯 Python，不 import streamlit**——和 `runner.py` 同一条铁律。所以"扫哪些
维度、展开顺序、某格失败怎么办、载入要写哪些控件键"这些真逻辑全部可以单测，
剩下给 `app.py` 的只有"pop、写、rerun"三行胶水。

## 这个模块为什么叫 sweep 而不是 optimizer

`RunSpec` 住在 `quant.ui.runner`。一个顶层 `quant/optimizer/` 反过来 import
`quant.ui` 是**分层倒置**；而且"笛卡尔积 + 汇总"叫 optimizer 是把名字用大了
——这里没有任何搜索、没有目标函数、没有迭代。等真做参数搜索（贝叶斯、坐标
下降）时再建那个包。

## 一句话说清它和单次回测的关系

**一格就是一个 `RunSpec`。** 所以扫描不需要新的缓存层、不需要新的配置翻译
路径——`expand()` 吐出一串 `RunSpec`，每个都喂给同一个 `runner.run()`。

## 诚实性是设计约束，不是文案

参数扫描是第一个能让人**自己发现自己在过拟合**的工具，也最容易被当成
"调到最优参数"的机器。所以：

* `best_cell()` 的措辞是"样本内指标最高的一格"，且**跳过失败格与 NaN**。
* `SweepResult` 不提供"按指标排序"——排序展示第一名是变相鼓励过拟合。
* 每格都带上它自己的自检结论（`checks_passed`/`checks_total`）：收益最高的
  那格自检没过，是这张图最值得看见的画面。
"""

from __future__ import annotations

import dataclasses
import json
import math
import traceback
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Literal, Sequence

import numpy as np

from ..exceptions import ConfigError
from ..report.tables import FAILURE_COLUMN, sweep_table
from . import keys
from .presets import COST_PRESETS, FILL_MODES, MODE_SINGLE, VIX_STRATEGIES, vix_exit_mode
from .runner import RunOutcome, RunSpec
from .schema import CYCLE_CHOICES, PARAM_SPECS, Kind

__all__ = [
    "MAX_CELLS",
    "MetricColumn",
    "HEAT_METRICS",
    "COUNT_COLUMNS",
    "AxisSpec",
    "SweepAxis",
    "axis_specs",
    "axis_from_input",
    "parse_numeric",
    "check_axes",
    "expand",
    "CellOutcome",
    "Cell",
    "SweepResult",
    "cell_outcome",
    "run_sweep",
    "table_rows",
    "detail_table",
    "export_csv",
    "values_for_load",
]

#: 一次扫描的格数上限。
#:
#: 来自实测：单格回测约 1 秒（原合成数据下 `momentum` 1.35 秒 /
#: `diversification` 0.97 秒）。64 格 ≈ 1 分钟，是"愿意等"的上限。
#: 再往上用户会开始怀疑程序卡死。
#:
#: ★ 真实行情**不改变这个判断**：行情按"代码 + 区间"落盘缓存、与扫描参数
#: 无关，所以只有第一格会联网，其余全读盘。刻意**不**写成
#: `MAX_CELLS / SECONDS_PER_RUN` 那种耦合——实测值会随机器变，而这里要的
#: 是一个"人愿意等多久"的产品判断。
MAX_CELLS = 64



# ------------------------------------------------------------------ 指标白名单

@dataclass(frozen=True)
class MetricColumn:
    """热力图/明细表里能看的指标。

    ★ 定义**只此一处**。图和表都从这里取 `label`/`kind`，所以"图上写着年化、
    表里却是夏普"这类错位不可能发生；`higher_is_better` 也只有一份，
    颜色方向不会和图例对不上。
    """

    key: str
    label: str
    #: `quant.report.tables.format_value` 的格式种类。
    kind: str
    #: 越大越好？决定热力图的颜色方向与 colorbar 的说明文字。
    higher_is_better: bool = True

    @property
    def as_table_column(self) -> tuple[str, str, str]:
        """`(键, 显示名, 格式)` —— `tables.sweep_table` 要的形状。"""
        return (self.key, self.label, self.kind)


#: 可以画成热力图的指标。
#:
#: 注意 `max_drawdown` 是**负数**的 depth（`Drawdown.depth`），所以"越大越好"
#: 同样成立（-24% > -50%），不需要反向。
HEAT_METRICS: tuple[MetricColumn, ...] = (
    MetricColumn("total_return", "累计收益", "pct"),
    MetricColumn("annual_return", "年化收益", "pct"),
    MetricColumn("annual_volatility", "年化波动", "pct_abs", higher_is_better=False),
    MetricColumn("sharpe", "夏普比率", "ratio"),
    MetricColumn("sortino", "索提诺比率", "ratio"),
    MetricColumn("calmar", "卡玛比率", "ratio"),
    MetricColumn("max_drawdown", "最大回撤", "pct"),
    MetricColumn("win_rate", "当日胜率", "pct_abs"),
)

#: 明细表里额外带的计数列（不是指标，不能画热力图）。
COUNT_COLUMNS: tuple[MetricColumn, ...] = (
    MetricColumn("n_fills", "成交笔数", "int"),
    MetricColumn("n_rejections", "被拒笔数", "int"),
)

#: 明细表里显示的全部指标列，顺序即列顺序。
TABLE_METRICS: tuple[MetricColumn, ...] = (*HEAT_METRICS, *COUNT_COLUMNS)

#: 每格**带上**的指标键。白名单之外的（`start`/`end` 这类 Timestamp、
#: `trade_*` 那一大串）一律不带——它们要穿过 `st.cache_data` 的 pickle，
#: 而扫描只需要"够画一张图 + 够填一张表"。
_CARRIED = frozenset(m.key for m in (*HEAT_METRICS, *COUNT_COLUMNS))


# ---------------------------------------------------------------------- 轴定义

@dataclass(frozen=True)
class AxisSpec:
    """一个**可以扫**的维度（轴的定义，还没有选定取值）。"""

    key: str
    label: str
    target: Literal["param", "field", "risk"]
    help: str = ""
    #: 分类轴的候选值（顺序即热力图刻度顺序）；`None` 表示数值轴。
    choices: tuple[Any, ...] | None = None
    #: 每个候选值的**短**显示名，与 `choices` 一一对应。
    #:
    #: 为什么要单独一份：`COST_PRESETS`/`FILL_MODES` 的显示文案是整句话
    #: （"真实成本（佣金 2.5bp / 最低 5 元、印花税 5bp 仅卖出、过户费 0.1bp、
    #: 滑点 2bp、整手 100 股、ETF 免印花）"），做成多选框的标签会糊满整屏，
    #: 更不用说当热力图的刻度。所以轴自己带一份短的，和 `label`/`help`
    #: 一样属于"这个轴怎么被展示"的一部分。
    choice_labels: tuple[str, ...] | None = None
    #: 界面上初始的取值。长度 1 的含义是"这一维先不扫"。
    default: tuple[Any, ...] = ()
    #: 数值轴的范围（来自 `ParamSpec`），用来给用户的输入报错。
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        """★ 长度对不上就在构造时炸掉。

        短标签是**按位置**和 `choices` 对齐的，错位不会报任何错，只会让
        热力图的刻度全部指着邻居的名字——而那张图看着完全正常。
        """
        if self.choice_labels is None:
            return
        if self.choices is None:
            raise ConfigError(f"轴「{self.label}」是数值轴，不该有 choice_labels。")
        if len(self.choice_labels) != len(self.choices):
            raise ConfigError(
                f"轴「{self.label}」有 {len(self.choices)} 个候选值，"
                f"但给了 {len(self.choice_labels)} 个短标签——对不上。"
            )

    @property
    def numeric(self) -> bool:
        return self.choices is None

    def label_for(self, value: Any) -> str:
        """某个取值在界面与热力图刻度上的短名字。

        数值轴直接用数字本身；分类轴查 `choice_labels`，查不到就退回
        `str(value)`（好过抛异常——图上少一个好看的刻度不该让整张图挂掉）。
        """
        if self.choices is None or self.choice_labels is None:
            return str(value)
        try:
            return self.choice_labels[self.choices.index(value)]
        except ValueError:
            return str(value)


@dataclass(frozen=True)
class SweepAxis:
    """一个**已经选好取值**的轴。"""

    spec: AxisSpec
    values: tuple[Any, ...]

    @property
    def key(self) -> str:
        return self.spec.key

    @property
    def label(self) -> str:
        return self.spec.label

    @property
    def target(self) -> str:
        return self.spec.target

    def apply(self, spec: RunSpec) -> RunSpec:
        """把本轴的取值覆盖到一份配置上，返回**新的** `RunSpec`。

        ★ `target` 是**显式**的，不靠"这个 key 是不是 RunSpec 的字段名"去猜。
        猜的失败方式很隐蔽：一个和字段同名的策略参数会静默走错那条路，然后
        以两种方式之一烂掉——要么参数根本没生效（界面上看不出来），要么
        `params` 里多出一个引擎不认识的键，被 `build()` 包成 `ConfigError`。

        而且校验是**按目标各自做**的，比"不在字段里就算参数"精确：
        `param` 要求这个键真的在该策略的 `PARAM_SPECS` 里（打错字立刻报错，
        而一个真叫 `seed` 的策略参数仍然能正常扫）；`field` 要求它真的是
        `RunSpec` 的字段。
        """
        if self.target == "param":
            known = {p.key for p in PARAM_SPECS.get(spec.strategy, [])}
            if self.key not in known:
                raise ConfigError(
                    f"策略「{spec.strategy}」没有参数「{self.key}」——"
                    f"扫描轴的定义写错了。可选：{'、'.join(sorted(known)) or '（无）'}"
                )
            return replace(spec, params={**spec.params, self.key: self.value})

        if self.target == "risk":
            if self.key not in ("max_weight", "max_exposure", "drawdown_stop"):
                raise ConfigError(f"未知风控维度 {self.key!r}")
            return replace(spec, risk=replace(spec.risk, **{self.key: self.value / 100}))

        if self.target == "field":
            if self.key not in _RUNSPEC_FIELDS:
                raise ConfigError(
                    f"「{self.key}」不是回测配置的字段——扫描轴的定义写错了。"
                )
            return replace(spec, **{self.key: self.value})

        raise ConfigError(f"未知的扫描目标 {self.target!r}（只支持 param / field / risk）")

    @property
    def value(self) -> Any:
        """本轴的取值——只在长度恰为 1 时可用。"""
        if len(self.values) != 1:
            raise ConfigError(
                f"轴「{self.label}」有 {len(self.values)} 个取值，取不出单一值。"
            )
        return self.values[0]


_RUNSPEC_FIELDS = frozenset(f.name for f in dataclasses.fields(RunSpec))


#: 数值轴的初始取值。
#:
#: `days` 给 5 个点是因为"回看多久"本来就是连续量，扫它就是本功能的主场景；
#: 没列出的数值轴退回它自己的 `ParamSpec.default`（长度 1 = 先不扫）。
_NUMERIC_DEFAULTS: dict[str, tuple[int, ...]] = {
    "days": (5, 10, 20, 30, 60),
    "target_vol_pct": (12, 16, 20, 24),
    "weak_cap_pct": (0, 10, 20, 30, 40, 50),
    "lookback": (40, 60, 80),
    "trend_days": (60, 120, 200),
    "vix_budget_pct": (0, 10, 15, 20),
    "buy_threshold": (30, 35, 40),
    "sell_threshold": (12, 15, 18),
    "slots": (1, 2, 3),
}

#: 分类轴的初始取值。
#:
#: `cycle` 只给三个常用周期：`half-yearly`/`yearly` 在短区间里接近买入持有，
#: 默认扫它们会白白多跑几格。`cost_preset` 给两个是刻意的——零成本 vs 真实
#: 成本的对比恰好能让人看见"零成本下的高收益不是策略能力"。
_CHOICE_DEFAULTS: dict[str, tuple[Any, ...]] = {
    "cycle": ("daily", "weekly", "monthly"),
    "hold_cash_when_negative": (True, False),
    "cost_preset": ("realistic", "zero"),
    "fill": ("next_open",),
}

#: 全局轴。
#:
#: ★ 这里**没有** `seed`。它曾经是第三个全局轴，但界面只剩真实行情之后，
#: 真实数据根本不看 `seed`——留着它就会变成一根"扫了但每一格结果完全一样"
#: 的**空轴**，而这个项目最忌讳的就是"看起来生效了其实没生效"。
#: （`RunSpec.seed` 字段本身还在，见那边的注释：`SyntheticSource` 要用。）
_GLOBAL_AXES: tuple[AxisSpec, ...] = (
    AxisSpec("max_weight", "单标的上限（%）", "risk", minimum=1, maximum=100,
             default=(20, 25, 30, 35, 100), help="超出上限的部分保留为现金。"),
    AxisSpec("drawdown_stop", "回撤熔断（%）", "risk", minimum=0, maximum=100,
             default=(0, 10, 15, 20), help="0 表示关闭，触发后停止开仓。"),
    AxisSpec("max_exposure", "组合上限（%）", "risk", minimum=1, maximum=100,
             default=(60, 80, 100)),
    AxisSpec(
        key="cost_preset", label="成本预设", target="field",
        choices=tuple(COST_PRESETS),
        choice_labels=("真实成本", "零成本"),
        default=_CHOICE_DEFAULTS["cost_preset"],
        help="零成本 vs 真实成本的对比：差出来的那部分不是策略能力。",
    ),
    AxisSpec(
        key="fill", label="成交模式", target="field",
        choices=tuple(FILL_MODES),
        choice_labels=("T+1 开盘成交", "T 日收盘成交", "legacy（前视偏差）"),
        default=_CHOICE_DEFAULTS["fill"],
        help="`legacy` 含前视偏差，只用来看「比旧代码好了多少」。",
    ),
)


def axis_specs(strategy: str) -> tuple[AxisSpec, ...]:
    """权重向量保持固定，可扫描标量策略参数、风险阈值、成本和撮合模式。"""
    out: list[AxisSpec] = []
    for param in PARAM_SPECS.get(strategy, []):
        if param.kind in (Kind.WEIGHTS_BY_CODE, Kind.WEIGHTS_BY_ORDER):
            continue
        if param.kind is Kind.INT:
            out.append(AxisSpec(
                key=param.key, label=param.label, target="param",
                help=param.help,
                default=_NUMERIC_DEFAULTS.get(param.key, (_as_int(param.default),)),
                minimum=param.minimum, maximum=param.maximum,
            ))
        elif param.kind is Kind.CYCLE:
            out.append(AxisSpec(
                key=param.key, label=param.label, target="param",
                choices=tuple(CYCLE_CHOICES.values()), help=param.help,
                # `CYCLE_CHOICES` 是 `{短名: 取值}`，键正好就是我们要的短标签。
                choice_labels=tuple(CYCLE_CHOICES),
                default=_CHOICE_DEFAULTS.get(param.key, (param.default,)),
            ))
        elif param.kind is Kind.BOOL:
            out.append(AxisSpec(
                key=param.key, label=param.label, target="param",
                choices=(True, False), help=param.help,
                choice_labels=("是", "否"),
                default=_CHOICE_DEFAULTS.get(param.key, (bool(param.default),)),
            ))
    return (*out, *(a for a in _GLOBAL_AXES if strategy not in VIX_STRATEGIES or a.key != "fill"))


def _as_int(value: Any) -> int:
    return int(value) if value is not None else 0


# ------------------------------------------------------------------ 用户输入

def parse_numeric(text: str, spec: AxisSpec) -> tuple[int, ...]:
    """把 `"5, 10, 20"` 解析成 `(5, 10, 20)`：去重、升序、查范围。

    升序是硬要求——热力图的刻度顺序就是这里的顺序，而"随手输的顺序"
    会让同一个网格画出来两个样子。
    """
    pieces = [chunk.strip() for chunk in str(text).replace("，", ",").split(",")]
    pieces = [piece for piece in pieces if piece]

    if not pieces:
        raise ConfigError(f"「{spec.label}」至少要填一个取值。")

    values: list[int] = []
    for piece in pieces:
        try:
            number = int(piece)
        except ValueError:
            raise ConfigError(
                f"「{spec.label}」的取值「{piece}」不是整数。"
                f"用逗号分隔，例如：5, 10, 20"
            ) from None
        if spec.minimum is not None and number < spec.minimum:
            raise ConfigError(f"「{spec.label}」的取值不能小于 {spec.minimum:g}（收到 {number}）。")
        if spec.maximum is not None and number > spec.maximum:
            raise ConfigError(f"「{spec.label}」的取值不能大于 {spec.maximum:g}（收到 {number}）。")
        values.append(number)
    return tuple(sorted(set(values)))


def axis_from_input(spec: AxisSpec, raw: Any) -> tuple[SweepAxis | None, str | None]:
    """界面输入 → 轴。返回 `(轴, None)` 或 `(None, 中文错误)`。

    照 `schema.ParamSpec.validate` 的既有惯例：错误返回而不是抛异常，
    调用方把它并进错误列表、禁用运行按钮。
    """
    if spec.numeric:
        try:
            values = parse_numeric(raw, spec)
        except ConfigError as exc:
            return None, str(exc)
    else:
        values = tuple(raw or ())
        if not values:
            return None, f"「{spec.label}」至少要选一个取值。"
    return SweepAxis(spec=spec, values=tuple(values)), None


# -------------------------------------------------------------------- 展开

def check_axes(axes: Sequence[SweepAxis]) -> str | None:
    """这两个轴能不能扫？返回中文错误，或 `None` 表示可以。

    ★ **侧栏和 `expand` 共用这一份判据。** 校验必须发生在用户刚改完取值的
    那一刻（侧栏），而 `expand` 是在**运行途中**才调用的。两边各写一份的话
    先是文案会漂，然后是条件会漂——某天一边加了新限制、另一边仍然放行，
    于是用户点了运行才看到一屏 traceback，而 64 格的选择早就做完了。
    """
    if len(axes) != 2:
        return f"参数扫描要正好两个轴，收到 {len(axes)} 个。"

    y_axis, x_axis = axes
    if y_axis.key == x_axis.key:
        return (
            f"两个轴不能是同一个维度（都是「{y_axis.label}」）——"
            f"那样只会得到一条对角线。换一个轴。"
        )

    total = len(y_axis.values) * len(x_axis.values)
    if total > MAX_CELLS:
        return (
            f"网格太大：{len(y_axis.values)} × {len(x_axis.values)} = {total} 格，"
            f"上限 {MAX_CELLS} 格。每格要跑一次完整回测（约 1 秒），"
            f"{total} 格要等好几分钟。把某一轴的取值减少一些。"
        )
    return None


def expand(base: RunSpec, axes: Sequence[SweepAxis]) -> tuple[RunSpec, ...]:
    """两轴的笛卡尔积，**行主序，第 0 轴变化最慢**。

    顺序是构造出来的，不是"正好对上"：`Cell(row, col)` 与
    `metric_grid()[row, col]` 都从同一个 `divmod(index, n_cols)` 来，
    所以热力图的行列和明细表的行**不可能错位**。
    """
    error = check_axes(axes)
    if error is not None:
        raise ConfigError(error)

    y_axis, x_axis = axes
    return tuple(
        replace(x_axis, values=(x_value,)).apply(
            replace(y_axis, values=(y_value,)).apply(base)
        )
        for y_value in y_axis.values
        for x_value in x_axis.values
    )


# ---------------------------------------------------------------------- 结果

@dataclass(frozen=True)
class CellOutcome:
    """一格的结果。**只放标量**——它要穿过 `st.cache_data` 的 pickle。

    ★ 绝不放 `RunOutcome`/`BacktestResult`：那里面有 726 行的净值与权重
    DataFrame，几十格就是几百 MB，而且会把单次回测那条缓存挤掉。
    """

    ok: bool
    metrics: dict = field(default_factory=dict)
    checks_passed: int = 0
    checks_total: int = 0
    failure_title: str = ""
    failure_detail: str = ""
    run_id: str = ""
    start: str = ""
    end: str = ""
    stopped: str = ""


@dataclass(frozen=True)
class Cell:
    row: int
    col: int
    spec: RunSpec
    outcome: CellOutcome

    @property
    def ok(self) -> bool:
        return self.outcome.ok

    @property
    def metrics(self) -> dict:
        return self.outcome.metrics


@dataclass(frozen=True)
class SweepResult:
    base: RunSpec
    axes: tuple[SweepAxis, SweepAxis]
    cells: tuple[Cell, ...]

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.axes[0].values), len(self.axes[1].values))

    @property
    def n_failed(self) -> int:
        return sum(1 for cell in self.cells if not cell.ok)

    @property
    def n_checks_failed(self) -> int:
        """自检没全过的格数——**收益最高的那格没过，才是这张图最该看见的东西**。"""
        return sum(
            1 for cell in self.cells
            if cell.ok and cell.outcome.checks_passed < cell.outcome.checks_total
        )

    def cell_at(self, row: int, col: int) -> Cell:
        n_cols = self.shape[1]
        return self.cells[row * n_cols + col]

    def axis_text(self, cell: Cell, index: int) -> str:
        """第 `index` 个轴在这一格上取的**显示文本**。

        从 `Cell.row`/`Cell.col` 反查轴取值，而不是去读 `cell.spec`：行列索引
        与 `axes[i].values` 的对应关系是 `expand` 构造出来的（行主序、第 0 轴
        最慢），而 `spec` 那边要分 `params` 还是字段两条路——查一遍索引就够了。

        显示文本走 `AxisSpec.label_for`，于是明细表的轴列和热力图的刻度用的是
        同一个转换：`daily` 在两处都是「每日」。各转各的话，表里写着
        `daily`、图上写着「每日」，对不上的时候没人会去怀疑是两套转换。
        """
        axis = self.axes[index]
        position = cell.row if index == 0 else cell.col
        return axis.spec.label_for(axis.values[position])

    def metric_grid(self, metric: str) -> np.ndarray:
        """指标画成二维数组。失败格与算不出来的格都是 `NaN`。

        `NaN` 在图上画成灰色（`cmap.set_bad`），与"算出来了但很差"区分开——
        "算不出来"和"很差"是两件事。
        """
        rows, cols = self.shape
        grid = np.full((rows, cols), np.nan, dtype=float)
        for cell in self.cells:
            value = cell.metrics.get(metric)
            if value is None:
                continue
            try:
                grid[cell.row, cell.col] = float(value)
            except (TypeError, ValueError):
                continue
        return grid

    def best_cell(self, metric: str, *, higher_is_better: bool = True) -> Cell | None:
        """样本内该指标最好的一格。**跳过失败格，也跳过 NaN 与 ±inf。**

        ★ 这不是"最优参数"。`math.isfinite` 那一关是必须的：零波动序列的
        `sharpe` 是 `NaN`，`profit_factor` 会是 `+inf`——直接 `max()` 会把
        它们选出来，而 `max([1.0, nan])` 返回的还是 `1.0`（位置还不一定对）。
        全部都是 NaN 时返回 `None`，不假装有答案。
        """
        best: Cell | None = None
        best_value = 0.0
        for cell in self.cells:
            if not cell.ok:
                continue
            value = cell.metrics.get(metric)
            if value is None:
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(number):
                continue
            if best is None or (
                number > best_value if higher_is_better else number < best_value
            ):
                best, best_value = cell, number
        return best


def cell_outcome(outcome: RunOutcome) -> CellOutcome:
    """`RunOutcome` → 能进缓存的轻量记录。"""
    if not outcome.ok:
        failure = outcome.failure
        return CellOutcome(
            ok=False,
            failure_title=(failure.title if failure is not None else "未知失败"),
            failure_detail=(failure.detail if failure is not None else ""),
        )

    metrics: dict = {}
    for key, value in outcome.metrics.items():
        if key not in _CARRIED:
            continue
        try:
            metrics[key] = float(value)
        except (TypeError, ValueError):
            continue

    checked = [check for check in outcome.checks if check.ok is not None]
    result = outcome.result
    stopped = ""
    if result is not None and not result.risk_events.empty:
        stops = result.risk_events[result.risk_events.action == "回撤熔断"]
        if not stops.empty:
            stopped = str(stops.iloc[0].date.date())
    return CellOutcome(
        ok=True, metrics=metrics,
        start=str(result.start.date()) if result is not None else "",
        end=str(result.end.date()) if result is not None else "",
        stopped=stopped,
        run_id=(outcome.result.manifest.run_id
                if outcome.result is not None and outcome.result.manifest else ""),
        checks_passed=sum(1 for check in checked if check.ok),
        checks_total=len(checked),
    )


def run_sweep(
    base: RunSpec,
    axes: tuple[SweepAxis, SweepAxis],
    run_one: Callable[[RunSpec], CellOutcome],
    *,
    progress: Callable[[int, int], None] | None = None,
) -> SweepResult:
    """逐格跑。

    ★ **一格失败不拖垮其余格**：35 格跑了 30 秒却因为第 36 格的
    `KeyError` 整个抛出去、用户只看到一屏 traceback，是最糟的体验。

    但"不中断"**不等于"静默"**：`run_one` 真抛异常时（`runner.run` 本身不抛，
    所以这意味着缓存层或框架出了问题），异常照 `RunFailure.is_framework_bug`
    的既有判据**带上 traceback** —— 于是它在明细表里是「🐞 框架内部错误」，
    而不是被吞成一条看不出所以然的空行。
    """
    specs = expand(base, axes)
    n_cols = len(axes[1].values)
    cells: list[Cell] = []

    for index, spec in enumerate(specs):
        try:
            outcome = run_one(spec)
        except Exception:                                  # noqa: BLE001
            outcome = CellOutcome(
                ok=False, failure_title="扫描这一格时抛了异常",
                failure_detail=traceback.format_exc(),
            )
        row, col = divmod(index, n_cols)
        cells.append(Cell(row=row, col=col, spec=spec, outcome=outcome))
        if progress is not None:
            progress(index + 1, len(specs))

    return SweepResult(base=base, axes=axes, cells=tuple(cells))


# ---------------------------------------------------------------------- 载入

#: 全局字段 → 它的控件 key。**只列真的会当轴的**。
#:
#: 不在这里的字段（`start`/`end`/`warmup`…）将来若被做成轴，
#: `values_for_load` 会**报错**而不是悄悄漏掉——因为漏掉的症状是
#: "载入了，但那个控件没变"，而界面上完全看不出来。
_FIELD_WIDGETS: dict[str, str] = {
    "cost_preset": keys.COST,
    "fill": keys.FILL,
}


def table_rows(result: SweepResult) -> list[dict[str, Any]]:
    """`SweepResult` → 明细表的扁平记录，喂给 `tables.sweep_table`。

    键的契约见 `quant.report.tables.sweep_table` 的文档。

    放在这里而不是 `views.py`：它拼的是轴取值、`FAILURE_COLUMN` 这些**结构**
    上的东西，和渲染无关；而且这样测试能直接调它，不必把 streamlit 拖进来
    ——否则这条"表里的数字和图上一致"的断言会随着 streamlit 缺失静默跳过。

    **不排序。** 行序就是网格序（行主序），于是表里第 n 行与热力图第
    `divmod(n, n_cols)` 格是同一格。按某个指标排好序再展示第一名，是变相
    鼓励过拟合——这张表的用法是"看整片网格长什么样"。
    """
    rows: list[dict[str, Any]] = []
    for cell in result.cells:
        record: dict[str, Any] = {
            axis.key: result.axis_text(cell, index)
            for index, axis in enumerate(result.axes)
        }
        record.update(cell.outcome.metrics)
        record["checks_passed"] = cell.outcome.checks_passed
        record["checks_total"] = cell.outcome.checks_total
        # 成功格写空串（`format_value` 会渲染成「—」）而不是 `None`：
        # "没有失败原因"和"这一格没跑出结果，原因不明"是两件事。
        record[FAILURE_COLUMN] = "" if cell.ok else cell.outcome.failure_title
        rows.append(record)
    return rows


def detail_table(result: SweepResult):
    table = sweep_table(table_rows(result),
                        axis_labels={axis.key: axis.label for axis in result.axes},
                        columns=[c.as_table_column for c in TABLE_METRICS])
    table["熔断日"] = [cell.outcome.stopped or "—" for cell in result.cells]
    table["实际开始"] = [cell.outcome.start for cell in result.cells]
    table["实际截止"] = [cell.outcome.end for cell in result.cells]
    table["运行编号"] = [cell.outcome.run_id for cell in result.cells]
    return table


def export_csv(result: SweepResult) -> bytes:
    table = detail_table(result)
    table["配置"] = [json.dumps(cell.spec.to_payload(), ensure_ascii=False) for cell in result.cells]
    return table.to_csv(index=False).encode("utf-8-sig")


def values_for_load(cell: Cell) -> dict[str, Any]:
    """这一格的配置 → `{控件键: 值}`，可以直接倒进 `st.session_state`。

    ★ 键必须**和 `widgets.py` 完全一致**，否则症状是"点了载入，左边参数
    没动"，而且不抛异常。两边共用 `keys.py` 的拼法，所以它不可能漂。

    权重**不载入**：它不是可扫的轴（见 `axis_specs`），所以每一格的权重都
    和基准配置一样，写回去只是多几个键。长度 1 的轴同理——它本来就等于基准值。

    返回里带上 `keys.MODE`，于是载入会**顺便切回单次回测**：用户点某一格
    想看细节，下一步就该是那个界面。
    """
    spec = cell.spec
    values: dict[str, Any] = {
        keys.MODE: MODE_SINGLE, keys.MAX_WEIGHT: round(spec.risk.max_weight * 100),
        keys.MAX_EXPOSURE: round(spec.risk.max_exposure * 100),
        keys.STOP: round(spec.risk.drawdown_stop * 100),
    }

    for param in PARAM_SPECS.get(spec.strategy, []):
        if param.kind in (Kind.WEIGHTS_BY_CODE, Kind.WEIGHTS_BY_ORDER):
            continue
        # 缺键就是框架 bug（`PARAM_SPECS` 与策略实现脱节），不该被吞。
        values[keys.param_key(spec.strategy, param.key)] = spec.params[param.key]
    if spec.strategy == "vix_extreme":
        values[keys.param_key(spec.strategy, "exit_mode")] = vix_exit_mode(spec.params)

    for name, widget in _FIELD_WIDGETS.items():
        values[widget] = getattr(spec, name)

    return values
