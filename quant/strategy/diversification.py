"""固定权重再平衡（"多元化投资"）。

移植旧 `lib/core/diversification.py`，**修掉缺陷 ③ 和 ④**。

## 缺陷 ③：`cycle='yearly'` 从未生效

旧实现按**自然日**判断调仓日（`date.month == 1 and date.day == 1`）。
元旦必然休市，当天取不到价格，整个 `if not row.empty` 分支被跳过，
调仓被静默吞掉。实测（`scripts/legacy_probe.py`）：

    cycle         旧实现总收益率
    None              22.67%     ← 买入持有
    yearly            22.67%     ← 与买入持有**逐位相同**
    daily              0.00%     ← 另一个独立缺陷

新实现用 `RebalanceRule`，语义是"该周期的**首个交易日**"。

## 缺陷 ④：字典键被污染

旧实现 L66 写的是 `for code in enumerate(self.code_list)`，把 `(索引, 名称)`
元组当成了 key。它没有立刻炸掉，只是因为 L46 在取数循环里已经用字符串
key 填过一遍 `prev_code_close_price[code] = 0.0`，把后面按名称的查找接住了。
两处 `code_money[i]`（L111/L118）同样是错的索引。

新实现用**目标权重**下单，压根不再有"按名字查一个浮动市值字典"这回事——
这类错误在结构上就不可能发生，而不是"这次写对了"。

## 一个不该被复刻的事实：`cycle='daily'` 恒为 0%

旧实现调仓分支写的是 `code_money[code] = total_money * pct`，收益分支才是
`code_money[code] *= (1 + yield_rate)`。`daily` 让调仓分支每天都命中，
收益分支永远走不到。只要 `sum(percent_list) == 1`，总市值就是不动点，
净值是一条水平直线。**这是坏掉，不是保守**，新实现不复刻它。

## 权重口径

目标权重是**当前净值**的占比（`Order.target_weight` 的语义），与旧实现
调仓分支的 `total_money * pct` 一致；首日建仓时 `total_money` 就是初始资金，
所以两条路径在**调仓日**上口径相同。非调仓日两边都只是持有，净值随价格漂移。
换句话说：**除了调仓日的选取，新旧在数学上应当完全一致**——这正是对账的抓手。
"""

from __future__ import annotations

from typing import Mapping, Sequence

from ..backtest.order import Order
from ..exceptions import ConfigError
from .base import MarketSlice, Strategy
from .periodic_rebalance import RebalanceRule

__all__ = ["Diversification"]


class Diversification(Strategy):
    """按固定权重持有若干标的，每个周期再平衡回目标比例。

    >>> from quant.data.synthetic import SyntheticSource
    >>> from quant.backtest import BacktestEngine
    >>> src = SyntheticSource(["A", "B"], "2022-01-01", "2023-12-31", seed=7)
    >>> engine = BacktestEngine(src, Diversification(["A", "B"], [0.5, 0.5],
    ...                                              cycle="monthly"))
    >>> result = engine.run()                       # doctest: +SKIP
    """

    name = "固定权重再平衡"

    def __init__(
        self,
        codes: Sequence[str],
        weights: Sequence[float] | None = None,
        *,
        cycle: str | None = "monthly",
    ) -> None:
        super().__init__(codes, cycle=cycle,
                         weights=None if weights is None else list(weights))
        self.weights = self._resolve_weights(codes, weights)
        self.rule = RebalanceRule(cycle)

    @staticmethod
    def _resolve_weights(
        codes: Sequence[str], weights: Sequence[float] | None
    ) -> dict[str, float]:
        """把 `weights` 规整成 `{code: 目标权重}`，并当场校验。

        旧实现只在 `len(percent_list) != len(code_list)` 时报错，其余一概不管：
        传负数、传 1.5、总和超过 1，都会一路跑到回测里变成负仓位或超买。
        """
        if weights is None:
            share = 1.0 / len(codes)
            return {code: share for code in codes}
        if len(weights) != len(codes):
            raise ConfigError(
                f"weights 长度 {len(weights)} 与 codes 长度 {len(codes)} 不一致"
            )
        resolved: dict[str, float] = {}
        for code, weight in zip(codes, weights):
            value = float(weight)
            if value < 0:
                raise ConfigError(f"{code} 的目标权重为负：{value}")
            resolved[code] = value
        total = sum(resolved.values())
        if total > 1.0 + 1e-9:
            raise ConfigError(
                f"目标权重之和 {total:.4f} 超过 1，账户会被打穿；"
                "差额部分自动留作现金，不需要凑满 1"
            )
        return resolved

    # ------------------------------------------------------------ 决策

    def on_bar(self, ctx: MarketSlice) -> list[Order]:
        if not self.rule.due(ctx.date, ctx.prev_date, ctx.calendar):
            return []
        return [Order.target_weight(code, weight, reason="再平衡")
                for code, weight in self.weights.items()]

    def describe(self) -> str:
        parts = ", ".join(f"{code} {weight:.0%}"
                          for code, weight in self.weights.items())
        return f"{self.name}({parts}; {self.rule.describe()})"
