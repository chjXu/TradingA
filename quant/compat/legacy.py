"""复刻旧实现的有意错误，**仅供对账**。

## 为什么要把 bug 写进代码

因为"新的比旧的赚得多"是一个需要解释的现象。没有一套能开关的旧语义，
就没有任何办法把差异**归因**到具体某一处修改上——只能笼统地说"修了很多
东西"，而那种说法在结果不如预期时毫无用武之地。

所以这里把旧行为做成显式的、可开关的、有名字的开关。打开它们，新引擎应当
复现旧结果；逐个关掉，每一步的差额就能被单独测量。

## 这里**不**复刻什么

`compat` 复刻的是旧实现的**语义选择**（哪天调仓、选哪只、什么时点成交），
不是它的**崩溃**。有两条被刻意排除：

* `cycle='daily'` 恒为 0%（旧实现调仓分支吃掉了收益分支）——这是坏掉，
  不是一种策略口径，复刻它只会得到一个恒等于初始资金的常数。
* `Diversification` 的元组键污染（缺陷 ④）——它在旧代码里被另一处初始化
  意外接住了，没有产生可见行为，复刻它等于复刻一个空操作。

判断标准是：**能解释新旧差异的才复刻**。复刻一个不产生行为的东西，
只会让"兼容模式"这个概念变得不可信。

## 用法

    >>> kwargs = legacy_engine_kwargs()
    >>> sorted(kwargs)
    ['cost', 'fill', 'rules']

    >>> from quant.compat import LegacyMomentumStrategy
    >>> LegacyMomentumStrategy(["A", "B", "C"], days=20).name
    '动量轮动（旧语义）'
"""

from __future__ import annotations

from typing import Mapping, Sequence

import pandas as pd

from ..backtest.broker import TradingRules
from ..portfolio.cost import CostModel
from ..strategy.base import MarketSlice
from ..strategy.diversification import Diversification
from ..strategy.momentum import MomentumStrategy
from ..strategy.periodic_rebalance import RebalanceRule

__all__ = [
    "LEGACY_COST",
    "LEGACY_RULES",
    "LegacyCycleRule",
    "LegacyDiversification",
    "LegacyMomentumStrategy",
    "legacy_engine_kwargs",
]

#: 旧实现完全没有成本模型。
LEGACY_COST = CostModel(
    commission_rate=0.0,
    commission_min=0.0,
    stamp_duty_rate=0.0,
    stamp_duty_rate_before_cut=0.0,
    transfer_fee_rate=0.0,
    slippage_bps=0.0,
)

#: 旧实现完全不建模交易约束：不整手、不判涨跌停、不停牌、无 T+1。
#: 关掉 `enforce_lots` 还有一个副作用——新旧股数才可能逐位对齐，
#: 否则光是取整差异就会盖过要找的偏差。
LEGACY_RULES = TradingRules(
    t_plus_1=False,
    reject_on_limit=False,
    reject_zero_volume=False,
    enforce_lots=False,
    allow_partial_fill=True,
)


def legacy_engine_kwargs() -> dict:
    """构造一个"复刻旧语义"的引擎参数字典。

    `fill='legacy'` 复刻旧实现最要命的那处时点错误：**用当日收盘价算信号，
    却假设按当日开盘价成交**。当日开盘发生在收盘之前，这个价格在决策时刻
    根本不存在，物理上不可执行。它被保留下来只因为对账需要。
    """
    return {"cost": LEGACY_COST, "rules": LEGACY_RULES, "fill": "legacy"}


class LegacyCycleRule(RebalanceRule):
    """复刻缺陷 ③：按**自然日**判断调仓日。

    旧实现的条件是"自然日恰好是 1 号 / 周一"。因为 1 月 1 日必然休市，
    `cycle='yearly'` 实际上从不调仓，净值与买入持有逐位相同
    （见 `docs/semantics.md` 的实测表）。

    这个类**不检查 `date` 是不是交易日**——旧实现也不检查，正是这一点
    让"周期首日休市"变成了"整个周期不调仓"。
    """

    def _is_period_start(self, ts: pd.Timestamp, calendar) -> bool:
        del calendar                            # 旧实现根本不看交易日历
        if self.cycle == "weekly":
            return ts.weekday() == 0            # 自然日恰好是周一
        if self.cycle == "monthly":
            return ts.day == 1
        if self.cycle == "yearly":
            return ts.month == 1 and ts.day == 1
        if self.cycle == "half-yearly":
            return ts.month in (1, 7) and ts.day == 1
        return False                            # 'daily' 由 due() 直接放行

    def due(self, date, prev_date=None, calendar=None) -> bool:
        if prev_date is None:
            return True
        if self.cycle is None:
            return False
        if self.cycle == "daily":
            # 旧实现的 daily 是"每天都调仓"，但那个分支会吃掉收益计算，
            # 净效果是一条水平直线。这里保留"每天调仓"的语义，
            # 不复刻那条恒 0% 的支路——见模块开头的说明。
            return True
        return self._is_period_start(pd.Timestamp(date).normalize(), calendar)


class LegacyMomentumStrategy(MomentumStrategy):
    """复刻缺陷 ②：选**迭代顺序里最后一只**，而不是动量第一名。

    旧实现把 `monmentum_rates = {}` 写在 `for code, df in data.items()`
    循环体内，每只标的都清空一次，于是"排序取第一"退化成"取最后一个
    遍历到的"。实测与正确的动量第一名只有 57.0% 的交易日一致，
    而有 71.9% 的交易日选中 `code_list` 里最后那一只
    （见 `scripts/legacy_probe.py`）。

    还有一处一并复刻：只有当**最后那只**动量为正时才持仓，否则清仓——
    这正是旧实现 `sorted_monmentum[0]` 的实际取值。
    """

    name = "动量轮动（旧语义）"

    def __init__(self, codes: Sequence[str], days: int = 20, **kwargs) -> None:
        kwargs.setdefault("cycle", "daily")
        super().__init__(codes, days, **kwargs)
        self.rule = LegacyCycleRule(self.rule.cycle)

    def _pick(self, scores: Mapping[str, float], ctx: MarketSlice) -> str | None:
        """迭代顺序里最后一只动量为正的标的。"""
        for code in reversed(ctx.codes):
            if scores.get(code, 0.0) > 0:
                return code
        return None


class LegacyDiversification(Diversification):
    """复刻缺陷 ③：按自然日判断调仓日。

    `cycle='yearly'` 在这套语义下**从不调仓**，净值与买入持有逐位相同——
    这正是 `docs/semantics.md` 里那个 22.67% == 22.67% 的来源。
    对账时要的就是这条曲线，所以旧行为必须能原样重建出来。
    """

    name = "固定权重再平衡（旧语义）"

    def __init__(self, codes: Sequence[str], weights=None, *,
                 cycle: str | None = "yearly") -> None:
        super().__init__(codes, weights, cycle=cycle)
        self.rule = LegacyCycleRule(cycle)
