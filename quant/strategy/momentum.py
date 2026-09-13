"""动量轮动策略。

移植旧 `lib/core/momentum_strategy.py`，**修掉它的两处缺陷**。

## 缺陷 ① 的实情

方案原本判断 `if date not in df.index`（L129，拿字符串比 `DatetimeIndex`）
恒为 True，导致 `continue` 一路走到底、`selected_code` 从未赋值、L196 抛
`NameError`。**这条在本机复现不出来**：pandas 3.0.5 会把 ISO 格式的字符串
解析后正确比对，实测 `'2020-01-06' in df.index` 返回 True。
所以新实现不去"修一个不存在的错误"，但因为整个循环被重写，那个字符串比较
自然也不存在了——新代码里日期一律是 `pd.Timestamp`。

## 缺陷 ②（真实且可量化）

旧实现 L136 把 `monmentum_rates = {}` 写在 `for code, df in data.items()`
**循环体内**，每只标的都清空一次。于是 L179 排序时字典里永远只有一个元素，
`sorted(...)[0][0]` 就是当前遍历到的那一只。`selected_code` 因此退化为
"迭代顺序里最后一只动量为正的标的"。

`scripts/legacy_probe.py` 在同一份确定性行情上量过：

    与正确的动量第一名一致的交易日：130 / 228 = 57.0%
    选中 code_list 里**最后**一只的交易日：164 / 228 = 71.9%

新实现在**一个**字典里累加全部标的的分数（`_score`），再取最大值，
这是本策略存在的全部意义。

## 与旧实现保持一致的细节

动量口径取 `close[-1] / close[-days] - 1`，与旧实现
`(price_cur - price_20) / price_20 * 100` 相同——`price_20` 是
`close.loc[:date].iloc[-days]`。**这不是 days 日收益，是 days-1 日收益**，
照抄是为了新旧可比；要改成真正的 days 日收益得两边一起改。
"""

from __future__ import annotations

from typing import Mapping, Sequence

from ..backtest.order import Order
from .base import MarketSlice, Strategy
from .periodic_rebalance import RebalanceRule

__all__ = ["MomentumStrategy"]


class MomentumStrategy(Strategy):
    """每 `cycle` 调仓一次，满仓持有动量最强的标的；没有正动量就空仓。

    >>> from quant.data.synthetic import SyntheticSource
    >>> from quant.backtest import BacktestEngine
    >>> src = SyntheticSource(["A", "B", "C"], "2022-01-01", "2023-12-31", seed=7)
    >>> engine = BacktestEngine(src, MomentumStrategy(["A", "B", "C"], days=20))
    >>> result = engine.run()                       # doctest: +SKIP
    """

    name = "动量轮动"

    def __init__(
        self,
        codes: Sequence[str],
        days: int = 20,
        *,
        cycle: str | None = "daily",
        hold_cash_when_negative: bool = True,
    ) -> None:
        if days < 2:
            raise ValueError(f"days 至少要 2，否则算不出区间收益（收到 {days}）")
        super().__init__(codes, days=days, cycle=cycle)
        self.days = int(days)
        self.rule = RebalanceRule(cycle)
        self.hold_cash_when_negative = bool(hold_cash_when_negative)

    # ------------------------------------------------------------ 决策

    def on_bar(self, ctx: MarketSlice) -> list[Order]:
        if not self.rule.due(ctx.date, ctx.prev_date, ctx.calendar):
            return []

        scores = self._score(ctx)
        best = self._pick(scores, ctx)
        if best is None:
            # 全线没有正动量：清仓持有现金。
            if not self.hold_cash_when_negative:
                return []
            return [Order.clear(code) for code in ctx.held]

        return ([Order.target_weight(best, 1.0, reason=f"动量 {scores[best]:+.2%}")]
                + [Order.clear(code) for code in ctx.held if code != best])

    def _score(self, ctx: MarketSlice) -> dict[str, float]:
        """全部标的的动量分数。

        **一个字典累加所有标的**——缺陷 ② 就是在这里被修掉的。旧实现把字典
        建在循环体内，每只标的清空一次，于是"排序取第一"退化成"取最后一个"。
        """
        scores: dict[str, float] = {}
        for code in ctx.codes:
            series = ctx.close(code)
            # 需要 days 个点才能取到 iloc[-days]。
            if len(series) < self.days:
                continue
            past = float(series.iloc[-self.days])
            if past <= 0:
                continue
            scores[code] = float(series.iloc[-1]) / past - 1.0
        return scores

    def _pick(self, scores: Mapping[str, float], ctx: MarketSlice) -> str | None:
        """从分数里选出要满仓的那一只。没有正动量时返回 None。

        单独抽成一个方法，是为了让 `compat.legacy` 能覆写它去复刻缺陷 ②——
        对账需要旧行为还活着，但**不能**让它活在主干路径上。

        并列时取 `codes` 里靠前的那一只：`max` 返回**第一个**最大值，
        而 `scores` 是按 `ctx.codes` 的顺序插入的。参考实现用的是
        `score > best`（同样保留先出现的），两边因此逐点一致——
        并列本来是任意的，但两边**必须任意得一样**，否则对拍会在
        恰好并列的那一天报出假阳性。
        """
        if not scores:
            return None
        best = max(scores, key=scores.__getitem__)
        return best if scores[best] > 0 else None

    def describe(self) -> str:
        return (f"{self.name}({len(self.codes)} 只标的, {self.days} 日动量, "
                f"{self.rule.describe()})")
