"""单标的持仓。

`frozen_shares` 实现 A 股的 T+1：当日买入的股票当日不可卖。
旧代码完全没有这个概念——它在"换股"时直接假设当天就能卖掉昨天的持仓，
对于 T+1 的境内 ETF 来说这是不可能的。
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["Position"]


@dataclass
class Position:
    """一只标的的持仓状态。

    `cost_basis` 是**每股含费成本**：买入时的佣金、过户费都摊进成本，
    这样平仓时的已实现盈亏才是真实的净盈亏。
    """

    code: str
    shares: int = 0
    cost_basis: float = 0.0
    last_price: float = 0.0
    #: 当日买入、尚未解冻的股数（T+1）。
    frozen_shares: int = 0

    # ------------------------------------------------------------ 估值

    @property
    def is_empty(self) -> bool:
        return self.shares <= 0

    @property
    def market_value(self) -> float:
        return self.shares * self.last_price

    @property
    def cost_value(self) -> float:
        return self.shares * self.cost_basis

    @property
    def unrealized_pnl(self) -> float:
        return self.market_value - self.cost_value

    @property
    def return_pct(self) -> float:
        if self.cost_value <= 0:
            return 0.0
        return self.unrealized_pnl / self.cost_value * 100.0

    # ------------------------------------------------------------ T+1

    @property
    def available_shares(self) -> int:
        """可卖股数。当日买入的部分在 `settle()` 之前不可卖。"""
        return max(0, self.shares - self.frozen_shares)

    def freeze(self, shares: int) -> None:
        self.frozen_shares = min(self.shares, self.frozen_shares + shares)

    def settle(self) -> None:
        """日终结算：解冻当日买入的股票。"""
        self.frozen_shares = 0

    # ------------------------------------------------------------ 变更

    def add(self, shares: int, price: float, fees: float = 0.0, freeze: bool = False) -> None:
        """买入：按含费成本更新加权成本。"""
        if shares <= 0:
            return
        total_cost = self.shares * self.cost_basis + shares * price + fees
        self.shares += shares
        self.cost_basis = total_cost / self.shares
        self.last_price = price
        if freeze:
            self.freeze(shares)

    def reduce(self, shares: int, price: float, fees: float = 0.0) -> float:
        """卖出：返回已实现盈亏（已扣除卖出费用）。

        成本基础保持不变——卖出不改变剩余股份的每股成本。
        """
        if shares <= 0:
            return 0.0
        shares = min(shares, self.shares)
        realized = shares * (price - self.cost_basis) - fees
        self.shares -= shares
        self.last_price = price
        if self.shares == 0:
            # 清仓后重置成本基础，避免下次建仓时被历史成本污染。
            self.cost_basis = 0.0
            self.frozen_shares = 0
        else:
            self.frozen_shares = min(self.frozen_shares, self.shares)
        return realized

    def mark(self, price: float) -> None:
        """按最新价重估。"""
        if price > 0:
            self.last_price = price

    def __repr__(self) -> str:
        return (f"Position({self.code}, shares={self.shares}, "
                f"available={self.available_shares}, basis={self.cost_basis:.4f}, "
                f"mv={self.market_value:.2f})")
