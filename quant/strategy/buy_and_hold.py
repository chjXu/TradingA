"""买入持有。P3 的验收基准，也是报告里对照用的下界。

选它当基准不是因为有用，是因为**它可手算**：等权买入持有 N 个标的，
净值应当等于这 N 个标的的等权收益减去建仓成本。任何一处记账出错
（费用漏算、股数取整错、净值推进错）都会让等式立刻不成立。

旧代码没有这样一个"显然正确"的对照物，所以 `Diversification` 的
`yearly` 调仓失效两年、`MomentumStrategy.backtest()` 从未跑通，
都是靠人读代码发现的。
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

from ..backtest.order import Order
from .base import MarketSlice, Strategy

__all__ = ["BuyAndHold", "EqualWeight"]


class BuyAndHold(Strategy):
    """第一个交易日按目标权重建仓，之后不再动。

    参数
    ----
    weights : 可选，{标的: 权重}。不给则等权，权重和按 1.0 归一。
    """

    name = "买入持有"

    def __init__(self, codes: Sequence[str],
                 weights: Mapping[str, float] | None = None) -> None:
        super().__init__(codes, weights=dict(weights) if weights else None)
        self._targets = self._normalize(weights)
        self._built = False

    def _normalize(self, weights: Mapping[str, float] | None) -> dict[str, float]:
        if not weights:
            share = 1.0 / len(self.codes)
            return {code: share for code in self.codes}
        missing = [c for c in self.codes if c not in weights]
        if missing:
            raise ValueError(f"这些标的没有给权重：{missing}")
        if any(not math.isfinite(weights[c]) or weights[c] < 0 for c in self.codes):
            raise ValueError("权重必须是非负有限数")
        total = sum(weights[c] for c in self.codes)
        if total <= 0:
            raise ValueError("权重之和必须为正")
        # 归一化：用户写 1/1/1 和写 0.33/0.33/0.33 应该得到同一个结果。
        return {code: weights[code] / total for code in self.codes}

    def on_start(self, ctx) -> None:
        self._built = False

    def on_bar(self, ctx: MarketSlice) -> list[Order]:
        # 只在**所有**标的都有价格时才建仓。旧的 Diversification 在标的
        # 尚未上市时也会下单，然后靠"取不到价格就跳过"把错误吞掉。
        active = [code for code, weight in self._targets.items() if weight > 0]
        if self._built or len(ctx.prices(active)) < len(active):
            return []

        # 判断依据是**实际持仓**，不是"有没有下过单"。建仓单可能被一字板
        # 或停牌拒掉，靠一个布尔标志记住"下过了"就等于永久放弃那条腿。
        # 用持仓反查，被拒的单下一日自动重试。
        missing = [code for code in active if ctx.shares(code) == 0]
        self._built = not missing
        return [Order.target_weight(code, self._targets[code], reason="建仓")
                for code in missing]

    @property
    def targets(self) -> dict[str, float]:
        return dict(self._targets)


#: 等权买入持有的别名，读起来更直白。
EqualWeight = BuyAndHold
