"""动量轮动策略。

移植自旧实现（旧代码已随 P10′ 删除），**修掉它的两处缺陷**。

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

在同一份确定性行情上量过（数字见 `docs/semantics.md`）：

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

import numpy as np
import pandas as pd

from ..analytics.returns import PERIODS_PER_YEAR
from ..backtest.order import Order
from .base import MarketSlice, RunContext, Strategy
from .periodic_rebalance import RebalanceRule

__all__ = ["MomentumStrategy", "ManagedMomentum", "GrowthMomentum", "StableMomentum",
           "MOMENTUM_PROFILES", "ScheduledMomentum", "ScheduledManagedMomentum"]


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
        super().__init__(codes, days=days, cycle=cycle,
                         hold_cash_when_negative=bool(hold_cash_when_negative))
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
            series = ctx.close(code, n=self.days)
            if series.empty or series.index[-1] != ctx.date:
                continue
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


class ManagedMomentum(MomentumStrategy):
    """原动量排名，按持仓波动率和标的池趋势调整风险，剩余资金留现金。"""

    name = "动态仓位动量轮动"
    vol_days = 20
    trend_days = 60

    def __init__(self, codes: Sequence[str], days: int = 61, *, cycle: str | None = "monthly",
                 target_vol_pct: int = 12, market_filter: bool = True,
                 weak_cap_pct: int = 0, premium_filter: bool = False) -> None:
        if type(premium_filter) is not bool:
            raise ValueError("溢价分位过滤须为布尔值。")
        if type(target_vol_pct) is not int or not 1 <= target_vol_pct <= 100:
            raise ValueError("年化目标波动率须为 1 到 100 的整数百分比。")
        if not isinstance(market_filter, bool):
            raise ValueError("市场环境过滤须为布尔值。")
        if type(weak_cap_pct) is not int or not 0 <= weak_cap_pct <= 75:
            raise ValueError("弱市仓位上限须为 0 到 75 的整数百分比。")
        super().__init__(codes, days, cycle=cycle)
        self.params.pop("hold_cash_when_negative")
        self.params.update(target_vol_pct=target_vol_pct, market_filter=market_filter,
                           weak_cap_pct=weak_cap_pct)
        self.premium_filter = premium_filter
        if premium_filter:
            self.params["premium_filter"] = True
        self.target_vol = target_vol_pct / 100
        self.weak_cap = weak_cap_pct / 100
        self.market_filter = market_filter
        self.review = RebalanceRule("weekly")
        self.leader: str | None = None

    def on_start(self, ctx: RunContext) -> None:
        self.leader = None

    def _exposure(self, ctx: MarketSlice, leader: str) -> tuple[float, str]:
        # 历史报价并集包括预热段。缺口不能当成单日涨跌，停牌不计为强势。
        panel = pd.DataFrame({c: ctx.close(c, n=self.trend_days) for c in ctx.codes})
        panel = panel.sort_index()
        if panel.empty or panel.index[-1] != ctx.date:
            return 0., "缺少当日报价"
        active = set()
        for code in ctx.codes:
            bar = ctx.bar(code)
            if bar is not None and np.isfinite(bar["volume"]) and bar["volume"] > 0:
                active.add(code)
        prices = panel[leader].tail(self.vol_days + 1).to_numpy(dtype=float)
        if (leader not in active or len(prices) != self.vol_days + 1 or
                not np.isfinite(prices).all() or (prices <= 0).any()):
            return 0., "波动率窗口缺少有效报价"
        vol = (prices[1:] / prices[:-1] - 1).std(ddof=1) * np.sqrt(PERIODS_PER_YEAR)
        if not np.isfinite(vol) or vol <= 1e-10:
            return 0., "无法估计波动率"
        cap = 1.
        detail = ""
        if self.market_filter:
            if len(panel) < self.trend_days:
                return 0., "市场趋势预热不足"
            # 均线按各自最近 60 根有效收盘价计算，历史停牌不能抹掉复牌后的趋势。
            # 波动率仍要求报价连续，两者不能共用同一缺失值判定。
            valid = (np.isfinite(panel) & (panel > 0)).sum() == self.trend_days
            strong = (panel.iloc[-1] > panel.mean()) & valid & panel.columns.isin(active)
            count = int(strong.sum())
            breadth = count / len(ctx.codes)
            detail = f" · 站上均线 {count}/{len(ctx.codes)}"
            if breadth <= .5:
                cap = self.weak_cap
                detail += f" · 弱市上限 {cap:.0%}"
            elif breadth < .8:
                cap = .75
        weight = min(cap, self.target_vol / vol)
        return float(weight), f"年化波动 {vol:.1%}{detail} · 目标仓位 {weight:.1%}"

    @staticmethod
    def _premium_limit(ctx: MarketSlice, leader: str, weight: float) -> tuple[float, str]:
        bar = ctx.bar(leader)
        premium, rank = bar.get("premium", np.nan), bar.get("premium_rank", np.nan)
        if not np.isfinite(premium) or not 0 <= rank <= 1:
            raise ValueError("缺少有效的溢价或历史分位。")
        detail = f" · 滞后溢价 {premium:.2%} · 分位 {rank:.1%}"
        if premium <= 0 or rank < .80:
            return weight, detail
        # 限制的是原决策的目标，不对已有仓位逐周重复折半。新标的也不得开仓。
        cap = weight * .5 if rank >= .95 else weight
        current = ctx.weight(leader) if ctx.is_held(leader) else 0.
        return min(current, cap), detail + (" · 目标上限减半" if rank >= .95 else " · 暂停加仓")

    def on_bar(self, ctx: MarketSlice) -> list[Order]:
        # 月内只调整风险，不能把周度仓位复核变成重新选股。
        if self.rule.due(ctx.date, ctx.prev_date, ctx.calendar):
            self.leader = self._pick(self._score(ctx), ctx)
        elif not self.review.due(ctx.date, ctx.prev_date, ctx.calendar):
            return []
        if self.leader is None:
            return [Order.clear(c, reason="无正动量") for c in ctx.held]
        weight, reason = self._exposure(ctx, self.leader)
        if self.premium_filter and weight:
            weight, detail = self._premium_limit(ctx, self.leader, weight)
            reason = f"{reason}{detail} · 最终目标 {weight:.1%}"
            if weight and ctx.is_held(self.leader) and weight == ctx.weight(self.leader):
                return [Order.clear(c, reason="动量换仓") for c in ctx.held if c != self.leader]
        if not weight:
            return [Order.clear(c, reason=reason) for c in ctx.held]
        return ([Order.target_weight(self.leader, weight, reason=reason)]
                + [Order.clear(c, reason="动量换仓") for c in ctx.held if c != self.leader])


class _ProfileMomentum(ManagedMomentum):
    """命名方案固定波动目标、弱市上限和过滤开关，选股周期与回看期仍可研究。"""

    target_pct: int

    @classmethod
    def risk_params(cls) -> dict:
        return dict(target_vol_pct=cls.target_pct, weak_cap_pct=40, market_filter=True)

    @classmethod
    def check_params(cls, params: Mapping) -> None:
        for key, fixed in cls.risk_params().items():
            value = params.get(key, fixed)
            if type(value) is not type(fixed) or value != fixed:
                raise ValueError(f"{cls.name}的风险参数固定，如需修改请使用动态仓位动量轮动。")

    def __init__(self, codes: Sequence[str], days: int = 61, *, cycle: str | None = "monthly",
                 **params) -> None:
        self.check_params(params)
        super().__init__(codes, days, cycle=cycle, **{**self.risk_params(), **params})


class GrowthMomentum(_ProfileMomentum):
    name = "收益型"
    target_pct = 20


class StableMomentum(_ProfileMomentum):
    name = "稳健型"
    target_pct = 16


MOMENTUM_PROFILES = {"momentum_growth": GrowthMomentum, "momentum_stable": StableMomentum}


class _Schedule:
    """在验证窗口的首个收盘更新回看期，持仓、挂单及风险状态连续。"""

    def __init__(self, codes, *, schedule: dict[str, int], research: dict, **kwargs) -> None:
        super().__init__(codes, days=next(iter(schedule.values())), **kwargs)
        self.schedule = dict(schedule)
        self.params.update(schedule=self.schedule, research=research)

    def on_bar(self, ctx: MarketSlice) -> list[Order]:
        self.days = self.schedule.get(ctx.date.date().isoformat(), self.days)
        return super().on_bar(ctx)


class ScheduledMomentum(_Schedule, MomentumStrategy):
    """按训练窗口更新原版动量回看期。"""


class ScheduledManagedMomentum(_Schedule, ManagedMomentum):
    """按训练窗口更新动量周期，跨窗口保留月内选出的标的。"""
