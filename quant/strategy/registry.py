"""策略注册表：让 TOML 配置能按名字构造策略。

存在的理由很实际：参数扫描要对同一个策略跑几百次，每次的差别只有几个数字。
把策略写死在代码里，扫描脚本就得为每种组合改一次代码；有了注册表，
配置里写 `name = "momentum"` 就够了。

用法：

    >>> from quant.strategy.registry import register, build
    >>> from quant.strategy.registry import available
    >>> "momentum" in available()
    True
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

from ..exceptions import ConfigError
from .base import Strategy

__all__ = ["register", "build", "available", "get", "REGISTRY"]

#: 名字 → 策略类。
REGISTRY: dict[str, type[Strategy]] = {}

#: 名字 → 一行的说明，供 `--list-strategies` 与文档使用。
DESCRIPTIONS: dict[str, str] = {}


def register(name: str, description: str = "") -> Callable[[type], type]:
    """把一个策略类登记到注册表。可用作装饰器。

    >>> @register("demo", "只用于演示")
    ... class Demo(Strategy):
    ...     def on_bar(self, ctx): return []
    >>> build({"name": "demo", "codes": ["A"]}).codes
    ('A',)
    """

    def decorator(cls: type) -> type:
        if name in REGISTRY and REGISTRY[name] is not cls:
            raise ConfigError(f"策略名 {name!r} 已被 {REGISTRY[name].__name__} 占用")
        REGISTRY[name] = cls
        DESCRIPTIONS[name] = description or (cls.__doc__ or "").strip().split("\n")[0]
        return cls

    return decorator


def get(name: str) -> type[Strategy]:
    try:
        return REGISTRY[name]
    except KeyError:
        raise ConfigError(
            f"未注册的策略 {name!r}，现有：{sorted(REGISTRY)}"
        ) from None


def build(spec: Mapping[str, Any]) -> Strategy:
    """从配置字典构造策略。

    >>> build({"name": "buy_and_hold", "codes": ["A", "B"]}).codes
    ('A', 'B')

    约定：`name` 与 `codes` 是框架字段，其余键一律作为关键字参数转交给策略
    构造函数。这样加参数不需要动注册表。
    """
    if "name" not in spec:
        raise ConfigError(f"策略配置缺少 'name' 字段：{dict(spec)}")
    codes: Sequence[str] | None = spec.get("codes")
    if not codes:
        raise ConfigError(f"策略 {spec['name']!r} 没有配置 codes")

    params = {key: value for key, value in spec.items()
              if key not in ("name", "codes")}
    cls = get(str(spec["name"]))
    try:
        return cls(list(codes), **params)
    except TypeError as exc:
        raise ConfigError(f"构造 {spec['name']} 的参数不对：{exc}") from exc


def available() -> dict[str, str]:
    """已注册的策略及其一行说明。"""
    return {name: DESCRIPTIONS.get(name, "") for name in sorted(REGISTRY)}


# --------------------------------------------------------------- 内置策略登记
# 放在模块末尾：`register` 必须先定义好，而且这些导入会把子模块拉进来，
# 放在顶部会与 `strategy/__init__` 形成循环。

def _register_builtins() -> None:
    from .buy_and_hold import BuyAndHold, EqualWeight
    from .diversification import Diversification
    from .momentum import MOMENTUM_PROFILES, ManagedMomentum, MomentumStrategy
    from .trend_rotation import TrendRotation
    from .vix_sp500 import KEY, THRESHOLD_KEY, VIX_PROFILES, VixSP500, VixThreshold

    register("buy_and_hold", "满仓买入并持有，只在首日建仓")(BuyAndHold)
    register("equal_weight", "等权买入并持有")(EqualWeight)
    register("momentum", "动量轮动：每周期满仓持有动量最强的标的")(MomentumStrategy)
    register("managed_momentum", "动态仓位动量轮动，按波动率和市场宽度控制仓位")(ManagedMomentum)
    for key, cls in MOMENTUM_PROFILES.items():
        register(key, f"{cls.name}动量轮动，波动目标 {cls.target_pct}%，弱市仓位上限 40%")(cls)
    register("diversification", "固定权重再平衡")(Diversification)
    register("trend_rotation", "趋势分散轮动，按风险调整动量排序并限制持仓相关性")(TrendRotation)
    register(KEY, "标普 500 ETF 趋势与 VIX 风险控制")(VixSP500)
    register(THRESHOLD_KEY, "VIX 收盘达到高阈值建仓，回落到低阈值清仓")(VixThreshold)
    for key, cls in VIX_PROFILES.items():
        register(key, f"{cls.name} · 默认 VIX 收盘 ≥ {cls.buy} 建仓，≤ {cls.sell} 清仓")(cls)


_register_builtins()
