"""策略参数的 schema：把"界面能渲染什么"与"`build()` 要什么"分开。

## 为什么需要这一层

四个已注册策略里，真正互不兼容的只有 `weights` 这**一个键**的目标类型：

===========================  ==========================================
策略                          要的 `weights`
===========================  ==========================================
`buy_and_hold` / `equal_weight`  `dict[code, float]`，**会自动归一化**
`diversification`             `list[float]`，**顺序即语义**，不归一化
`momentum`                    **没有这个参数**，传了会被 `build()` 拒绝
===========================  ==========================================

用同一个"参数字典"控件渲染，用户看到的是同一个界面，跑出来的却是两种东西。
所以翻译规则必须**按策略声明**，不能靠界面猜，也不能靠 `if strategy == ...`。

关键设计：**两种 weights 的控件长得一模一样**（每个标的一个数字框），
只在 `to_spec` 这一步分叉。这一个决定消掉了界面里所有的策略分支——
`widgets.py`、`views.py`、`app.py` 里没有任何一处需要知道策略名。

## 新增一个策略要改什么

在 `PARAM_SPECS` 里加一条即可，用现有的五种 `Kind`。`runner.py`、
`widgets.py`、`views.py`、`app.py` **一行都不用动**。

如果新策略的参数形状是全新的（比如 `stop_loss: tuple[float, float]`），
就在 `Kind` 里加一个枚举值、在 `widgets.render_params` 里加一个 `elif`
分支（约五行）。`tests/test_ui_schema.py::test_every_registered_strategy_has_schema`
会在你忘了加 schema 时报错。
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Callable, Mapping, Sequence

from ..strategy.periodic_rebalance import CYCLES
from ..data import treasury
from .presets import ASSET_DEFAULT_WEIGHTS, MOMENTUM_PROFILES, VIX_PROFILES, VIX_THRESHOLD_STRATEGIES

__all__ = [
    "CYCLE_CHOICES",
    "CYCLE_LABELS",
    "Kind",
    "PARAM_SPECS",
    "ParamSpec",
    "default_params",
    "default_spec",
    "default_ui",
    "params_from_ui",
    "spec_from_ui",
    "validate_params",
]


class Kind(str, Enum):
    """控件形状。决定 `widgets.render_params` 渲染成什么。"""

    #: 每个标的一个数字框 → `dict[code, float]`（会归一化的策略用）
    WEIGHTS_BY_CODE = "weights_by_code"
    #: 每个标的一个数字框 → `list[float]`，**顺序与 codes 一致**（位置即语义）
    WEIGHTS_BY_ORDER = "weights_by_order"
    INT = "int"
    CYCLE = "cycle"
    BOOL = "bool"


_CYCLE_LABELS: dict[str, str] = {
    "daily": "每日",
    "weekly": "每周",
    "monthly": "每月",
    "half-yearly": "每半年",
    "yearly": "每年",
}

#: 显示名 → 真实值。从 `CYCLES` 派生，避免两处清单各改各的、慢慢漂移。
CYCLE_CHOICES: dict[str, Any] = {
    "仅首日建仓（不调仓）": None,
    **{_CYCLE_LABELS[key]: key for key in CYCLES},
}

#: 真实值 → 显示名。**由 `CYCLE_CHOICES` 反查**（不是再抄一遍 `_CYCLE_LABELS`），
#: 所以它和 `CYCLE_CHOICES` 不可能各改各的。
#:
#: ★ 它的存在只为一件事：`cycle` 的下拉框**存的是真实值、显示的是中文**
#: （`options=list(CYCLE_CHOICES.values())` + `format_func=cycle_label`）。
#: 反过来做（`options=` 用标签、存标签）会让控件持有的值和 `spec.params`
#: 里的值**不是同一个词汇**——那样「载入」把 `"daily"` 写进去，Streamlit
#: 在选项里找不到它，**静默退回第一项**（`None` = 仅首日建仓），于是载入
#: 看着成功、跑的却是另一组参数。
CYCLE_LABELS: dict[Any, str] = {value: label for label, value in CYCLE_CHOICES.items()}


def cycle_label(value: Any) -> str:
    """`cycle` 取值的中文名（`selectbox` 的 `format_func`）。

    查不到时退回 `str(value)` 而不是抛异常：这个函数只用来**显示**，
    一个不好看的刻度不该让整块面板挂掉。
    """
    return CYCLE_LABELS.get(value, str(value))


@dataclass(frozen=True)
class ParamSpec:
    """一个策略参数在界面上的形状，以及它怎么变成 `build()` 要的值。"""

    key: str
    label: str
    kind: Kind
    #: 标量参数的初值；weights 类给的是 `codes -> {code: 初值}` 的函数。
    default: Any = None
    help: str = ""
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None
    #: `(界面值, codes) -> spec 里的值`
    to_spec: Callable[[Any, Sequence[str]], Any] | None = None
    #: `(界面值, codes) -> 中文错误`；返回 None 表示合法
    validate: Callable[[Any, Sequence[str]], str | None] | None = None
    #: `(codes, 界面值) -> 动态提示`，例如"合计 1.00，归一化后每只 33.3%"
    hint: Callable[[Sequence[str], Any], str] | None = None


# ----------------------------------------------------------------- 两种 weights

def _per_code(codes: Sequence[str], value: float) -> dict[str, float]:
    return {code: float(value) for code in codes}


def _weight_values(ui: Any, codes: Sequence[str]) -> list[float]:
    """从**界面原始值**里按 `codes` 顺序取值。缺的当 0——界面状态在改标的时是脏的。

    ★ 界面原始值里的 weights **永远是 `dict[code, float]`**，两种 `Kind` 都一样。
    分叉只发生在 `to_spec`。所以这里拿到 list 说明调用方把**翻译后**的值
    当成了原始值传进来——那是两套不同的形状，混用会静默算错。宁可在这里
    明确报错，也不要让 `AttributeError: 'list' object has no attribute 'get'`
    从一个内层函数里冒出来。
    """
    if ui is None:
        ui = {}
    if not isinstance(ui, Mapping):
        raise TypeError(
            f"weights 的界面原始值应当是 dict[code, float]，收到 {type(ui).__name__}。"
            "（翻译后的值（dict 或 list）不是界面原始值——见 schema 模块文档）"
        )
    return [float(ui.get(code, 0.0)) for code in codes]


def _by_code_to_spec(ui: Any, codes: Sequence[str]) -> dict[str, float]:
    """→ `dict[code, float]`。

    ★ 必须补齐 `codes` 里的**每一个**标的：`BuyAndHold._normalize` 对缺失
    标的直接抛 `ValueError("这些标的没有给权重")`。用户刚加了一个标的、
    还没来得及给它填权重时，界面状态里就没有这个键。
    """
    return {code: float((ui or {}).get(code, 0.0)) for code in codes}


def _by_code_validate(ui: Any, codes: Sequence[str]) -> str | None:
    values = _weight_values(ui, codes)
    if any(value < 0 for value in values):
        return "权重不能为负。"
    if sum(values) <= 0:
        return "权重之和必须为正，否则没有任何可买标的。"
    # 刻意**不**校验"和是不是 1"：BuyAndHold 自己会归一化，
    # 写 1/1/1 与写 0.33×3 应该得到同一个结果。在这里报错就是把
    # 合法的输入拦下来。
    return None


def _by_order_to_spec(ui: Any, codes: Sequence[str]) -> list[float]:
    """→ `list[float]`，**顺序与 `codes` 严格一致**。

    `Diversification._resolve_weights` 用 `zip(codes, weights)` 配对，所以
    任何"按值排序"或"按字母排序"的规范化都会静默地把标的的权重换位——
    回测照跑，数字全错。
    """
    return _weight_values(ui, codes)


def _by_order_validate(ui: Any, codes: Sequence[str]) -> str | None:
    values = _weight_values(ui, codes)
    if any(value < 0 for value in values):
        return "目标权重不能为负。"
    total = sum(values)
    if total > 1.0 + 1e-9:
        return (f"目标权重之和 {total:.2%} 超过 100%，账户会被打穿。"
                "差额部分自动留作现金，不需要凑满 100%。")
    return None


# ----------------------------------------------------------------- 参数表

def _sum_hint(codes: Sequence[str], ui: Any) -> str:
    weights = _weight_values(ui, codes)
    total = sum(weights)
    if total <= 0:
        return "请设置至少一只标的的权重"
    return f"相对权重合计 {total:.4g} · 归一化后最大仓位 {max(weights) / total:.1%}"


def _cash_hint(codes: Sequence[str], ui: Any) -> str:
    total = sum(_weight_values(ui, codes))
    return f"合计 {total:.2%}（其中 {max(0.0, 1.0 - total):.2%} 自动留作现金）"


PARAM_SPECS: dict[str, list[ParamSpec]] = {
    "buy_and_hold": [
        ParamSpec(
            key="weights",
            label="目标权重",
            kind=Kind.WEIGHTS_BY_CODE,
            # ★ 默认 1.0/只，与 diversification 的 1/N **刻意不同**：
            #   BuyAndHold 会归一化，和为 N 完全合法。
            default=lambda codes: _per_code(codes, 1.0),
            help="每只标的的相对权重，会按比例归一化——填 1/1/1 与填 0.33×3 等价。",
            to_spec=_by_code_to_spec,
            validate=_by_code_validate,
            hint=_sum_hint,
        ),
    ],
    "equal_weight": [
        # `EqualWeight` 就是 `BuyAndHold`（同一个类），参数形状完全一致。
        # 保留权重控件是因为"改了就退化成 buy_and_hold"这件事不值得拦。
        ParamSpec(
            key="weights",
            label="目标权重",
            kind=Kind.WEIGHTS_BY_CODE,
            default=lambda codes: _per_code(codes, 1.0),
            help="等权买入持有。改动权重会让它退化成 buy_and_hold。",
            to_spec=_by_code_to_spec,
            validate=_by_code_validate,
            hint=_sum_hint,
        ),
    ],
    "diversification": [
        ParamSpec(
            key="weights",
            label="目标权重（占当前净值）",
            kind=Kind.WEIGHTS_BY_ORDER,
            # ★ 默认 1/N，与 buy_and_hold 的 1.0/只**刻意不同**：
            #   Diversification **不做归一化**，默认全填 1 会因为
            #   sum > 1 直接 ConfigError，界面一打开就是红的。
            default=lambda codes: _per_code(codes, 1.0 / max(1, len(codes))),
            help=("每只标的占当前净值的比例，**按标的顺序**一一对应。"
                  "合计可以小于 100%，差额自动留作现金；超过 100% 会被拒绝。"),
            to_spec=_by_order_to_spec,
            validate=_by_order_validate,
            hint=_cash_hint,
        ),
        ParamSpec(
            key="cycle",
            label="调仓周期",
            kind=Kind.CYCLE,
            default="monthly",
            help="在该周期的**首个交易日**再平衡（不是自然日，元旦之类的休市日会被跳过）。",
        ),
    ],
    "trend_rotation": [
        ParamSpec(key="lookback", label="动量与波动回看期", kind=Kind.INT, default=60,
                  minimum=21, maximum=119, step=1,
                  help="按该区间的收益率除以日收益标准差排序。60 日收益使用 61 个收盘价。"),
        ParamSpec(key="slots", label="持仓名额", kind=Kind.INT, default=2,
                  minimum=1, maximum=10, step=1,
                  help="每只入选标的分配一个名额，目标权重为 1 / 名额数，空缺保留现金。"),
        ParamSpec(key="cycle", label="调仓周期", kind=Kind.CYCLE, default="monthly",
                  help="回测首日及各周期首个交易日收盘决策。默认按下一交易日开盘撮合。"),
    ],
    "vix_threshold": [
        ParamSpec(key="buy_threshold", label="VIX 上阈值（买入）", kind=Kind.INT, default=35,
                  minimum=2, maximum=200, step=1, help="已知的 VIX 收盘值大于或等于此值时，目标为满仓。"),
        ParamSpec(key="sell_threshold", label="VIX 下阈值（卖出）", kind=Kind.INT, default=15,
                  minimum=1, maximum=199, step=1, help="已知的 VIX 收盘值小于或等于此值时，按所选规则卖出。"),
    ],
    "vix_sp500": [
        ParamSpec(key="trend_days", label="趋势均线（交易日）", kind=Kind.INT, default=120,
                  minimum=20, maximum=250, step=5, help="ETF 收盘价高于均线时，趋势仓位上限为 100%。"),
        ParamSpec(key="weak_cap_pct", label="均线下方仓位上限（%）", kind=Kind.INT, default=40,
                  minimum=0, maximum=100, step=5, help="收盘价等于或低于均线时生效。"),
        ParamSpec(key="vix_budget_pct", label="VIX 风险预算（%）", kind=Kind.INT, default=10,
                  minimum=0, maximum=50, step=1, help="预算除以 VIX 近 20 个美股交易日收盘均值。0 关闭此限制。"),
        ParamSpec(key="peak_guard", label="附加 VIX 三日高值分档", kind=Kind.BOOL, default=False,
                  help="最近三个美股交易日最高收盘值达到 20、25、30 时，目标仓位分别不超过 70%、40%、20%。"),
    ],
    "managed_momentum": [
        ParamSpec(key="days", label="动量回看收盘价数量", kind=Kind.INT, default=61,
                  minimum=2, maximum=250, step=1, help="61 个收盘价对应 60 日涨幅。"),
        ParamSpec(key="target_vol_pct", label="年化目标波动率（%）", kind=Kind.INT, default=12,
                  minimum=1, maximum=100, step=1, help="使用最近 20 个日收益率估计波动，不加杠杆。"),
        ParamSpec(key="cycle", label="选股周期", kind=Kind.CYCLE, default="monthly",
                  help="按周期选择动量第一名，每周首个交易日另行复核仓位。"),
        ParamSpec(key="market_filter", label="市场环境过滤", kind=Kind.BOOL, default=True,
                  help="站上 60 日均线的标的未过半时按弱市上限控制，过半但不足八成时上限为 75%。"),
        ParamSpec(key="weak_cap_pct", label="弱市仓位上限（%）", kind=Kind.INT, default=0,
                  minimum=0, maximum=75, step=5, help="仅开启市场环境过滤时有效。0 表示弱市空仓。"),
    ],
    "momentum": [
        # ★ 没有 weights。加进去会被 build() 包成 ConfigError——
        #   MomentumStrategy.__init__ 不接受这个参数。
        ParamSpec(
            key="days",
            label="动量回看天数",
            kind=Kind.INT,
            default=20,
            minimum=2,
            maximum=250,
            step=1,
            help="用 close[-1] / close[-days] - 1 算动量（严格说是 days-1 日收益）。",
        ),
        ParamSpec(
            key="cycle",
            label="调仓周期",
            kind=Kind.CYCLE,
            default="daily",
            help="每个周期满仓持有动量最强的一只。",
        ),
        ParamSpec(
            key="hold_cash_when_negative",
            label="全线无正动量时持有现金",
            kind=Kind.BOOL,
            default=True,
            help="关掉之后保持上一次的持仓不动。",
        ),
    ],
}


# 命名方案只开放回看期和选股周期。扫描时也不能改写固定的风险参数。
for _profile in MOMENTUM_PROFILES:
    PARAM_SPECS[_profile] = [p for p in PARAM_SPECS["managed_momentum"] if p.key in ("days", "cycle")]
for _profile, _cls in VIX_PROFILES.items():
    PARAM_SPECS[_profile] = [replace(p, default=_cls.thresholds()[p.key])
                             for p in PARAM_SPECS["vix_threshold"]]


# ----------------------------------------------------------------- 派生

def default_ui(name: str, codes: Sequence[str]) -> dict:
    """某个策略的**界面原始值**默认值。

    与 `default_params` 的区别是本模块最容易搞混的一点，所以写成两个函数：

    * `default_ui` → 界面要的形状。weights **永远是 `dict[code, float]`**，
      两种 `Kind` 一样。
    * `default_params` → `build()` 要的形状。weights 是 dict **或** list。
      命名策略还会补入各自固定的参数，供历史记录复现。

    界面上"恢复默认"按钮取前者，`RunSpec.params` 存后者。`validate_params`
    收的是前者。
    """
    ui: dict = {}
    for spec in PARAM_SPECS.get(name, []):
        ui[spec.key] = spec.default(codes) if callable(spec.default) else spec.default
    if (name in ("buy_and_hold", "diversification")
            and set(codes) == set(ASSET_DEFAULT_WEIGHTS)):
        ui["weights"] = {code: ASSET_DEFAULT_WEIGHTS[code] for code in codes}
    return ui


def params_from_ui(name: str, raw_ui: Mapping[str, Any], codes: Sequence[str]) -> dict:
    """**界面原始值** → 翻译后的 `params`（**不含 `name`/`codes`**）。

    单独有这个函数是因为 `RunSpec.params` 明确**不接受** `name`/`codes`
    （它们是 `build()` 的框架字段，塞进去会被 `__post_init__` 拒绝），
    而 `RunSpec` 的构造方需要正好是这一部分。让调用方自己从 `spec_from_ui`
    的结果里 filter 掉那两个键，等于把这条约束抄了两份。

    界面上缺某个键时用 `spec.default` 兜底——用户刚加了标的还没填权重时
    状态里就是缺键。
    """
    params: dict = MOMENTUM_PROFILES[name].risk_params() if name in MOMENTUM_PROFILES else {}
    # 该开关决定是否加载额外行情，不能作为共享同一份快照的扫描轴。
    if name in (*MOMENTUM_PROFILES, "managed_momentum") and raw_ui.get("premium_filter"):
        params["premium_filter"] = True
    if name == "vix_extreme":
        for key in ("keep_half", "idle_bond"):
            if raw_ui.get(key):
                params[key] = True
    for spec in PARAM_SPECS.get(name, []):
        value = raw_ui.get(spec.key, spec.default)
        params[spec.key] = spec.to_spec(value, codes) if spec.to_spec else value
    return params


def default_params(name: str, codes: Sequence[str]) -> dict:
    """某个策略在给定标的下的默认参数（**已翻译**成 `build()` 要的形状）。"""
    return params_from_ui(name, default_ui(name, codes), codes)


def spec_from_ui(name: str, raw_ui: Mapping[str, Any], codes: Sequence[str]) -> dict:
    """**界面原始值** → 一份可以直接喂给 `registry.build()` 的配置字典。

    这是 `widgets.py` 要走的那条路：控件给出原始值，这里统一翻译。
    与 `default_spec` 的区别只在于参数从哪来。
    """
    return {"name": name, "codes": list(codes), **params_from_ui(name, raw_ui, codes)}


def default_spec(name: str, codes: Sequence[str]) -> dict:
    """一份可以直接喂给 `strategy.registry.build()` 的配置字典。"""
    return {"name": name, "codes": list(codes), **default_params(name, codes)}


def validate_params(
    name: str, raw_ui: Mapping[str, Any], codes: Sequence[str]
) -> list[str]:
    """校验**界面原始值**（不是翻译后的值），返回中文错误列表。

    界面上用它来决定"运行"按钮是否禁用——用户应当在**点击之前**就看到
    错误，而不是点下去再收到一张错误卡片。
    """
    errors: list[str] = []

    if not codes:
        errors.append("至少要选一个标的。")

    if name not in PARAM_SPECS:
        # 走到这里说明注册表里有策略但没写 schema，是框架 bug 而不是用户错误。
        errors.append(f"策略 {name!r} 还没有界面参数定义（schema 缺失，属于框架 bug）。")
        return errors

    if name in VIX_THRESHOLD_STRATEGIES:
        if raw_ui.get("idle_bond") and treasury.CODE in codes:
            errors.append("主标的与空仓期的十年国债 ETF 不能相同。")
        buy, sell = raw_ui.get("buy_threshold"), raw_ui.get("sell_threshold")
        if type(buy) is int and type(sell) is int and buy <= sell:
            errors.append("VIX 买入阈值须高于卖出阈值。")

    for spec in PARAM_SPECS[name]:
        raw = raw_ui.get(spec.key)

        if spec.validate:
            message = spec.validate(raw, codes)
            if message:
                errors.append(f"{spec.label}：{message}")

        if spec.kind is Kind.INT and isinstance(raw, (int, float)):
            if spec.minimum is not None and raw < spec.minimum:
                errors.append(
                    f"{spec.label}：至少 {spec.minimum:g}（当前 {raw:g}），"
                    "否则算不出区间收益。"
                )
            if spec.maximum is not None and raw > spec.maximum:
                errors.append(
                    f"{spec.label}：最多 {spec.maximum:g}（当前 {raw:g}）。"
                )

    return errors
