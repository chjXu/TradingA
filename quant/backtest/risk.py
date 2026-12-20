"""策略目标进入订单定形前的组合限制。每次运行单独维护高水位。"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

import pandas as pd

from ..exceptions import ConfigError
from ..portfolio.portfolio import PortfolioView
from .order import Order


@dataclass(frozen=True)
class RiskLimits:
    max_weight: float = 1.0
    max_exposure: float = 1.0
    drawdown_stop: float = 0.0

    def __post_init__(self) -> None:
        if not (0 < self.max_weight <= 1 and 0 < self.max_exposure <= 1):
            raise ConfigError("单标的与组合目标上限必须大于 0 且不超过 100%。")
        if not 0 <= self.drawdown_stop <= 1:
            raise ConfigError("回撤熔断阈值须在 0 到 100% 之间。")


class RiskManager:
    """限制调仓时的目标。回撤触发后持续尝试卖出，不允许再次开仓。"""

    def __init__(self, limits: RiskLimits, initial_cash: float) -> None:
        self.limits = limits
        self.peak = initial_cash
        self.stopped_at: pd.Timestamp | None = None
        self.events: list[dict] = []

    def apply(self, date: pd.Timestamp, portfolio: PortfolioView,
              orders: Sequence[Order]) -> list[Order]:
        limits = self.limits
        self.peak = max(self.peak, portfolio.equity)
        drawdown = 1 - portfolio.equity / self.peak
        if limits.drawdown_stop and drawdown >= limits.drawdown_stop - 1e-12:
            if self.stopped_at is None:
                self.stopped_at = date
                self.events.append(dict(date=date, code="", action="回撤熔断",
                                        before=drawdown, after=0.0))
        if self.stopped_at is not None:
            return [Order.clear(code, reason="回撤熔断") for code in portfolio.held_codes]

        if not orders or (limits.max_weight == 1 and limits.max_exposure == 1):
            return list(orders)
        codes = {order.code for order in orders}
        if len(codes) != len(orders) or any(not o.is_target_weight for o in orders):
            raise ConfigError("启用仓位限制时，策略每次只能为每只标的提交一个目标权重。")

        # 建仓重试时只会重新提交未成交的标的，已有持仓也占用额度。
        held = sum(w for code, w in portfolio.weights.items() if code not in codes)
        remaining = max(0.0, limits.max_exposure - held)
        capped = [min(o.target_weight, limits.max_weight) for o in orders]
        total = sum(capped)
        scale = remaining / total if total > remaining else 1.0
        adjusted = []
        for order, weight in zip(orders, capped):
            target = weight * scale
            if order.target_weight - target > 1e-12:
                reasons = []
                if weight < order.target_weight:
                    reasons.append("单标的上限")
                if scale < 1:
                    reasons.append("组合上限")
                self.events.append(dict(date=date, code=order.code, action="、".join(reasons),
                                        before=order.target_weight, after=target))
            adjusted.append(replace(order, target_weight=target))
        return adjusted
