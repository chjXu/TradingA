"""订单与成交的数据结构。

这里有个刻意的设计选择：**策略下的是目标权重，不是股数。**

旧代码用 40 行三分支（空仓 / 换股 / 继续持有）来手动处理仓位，
每次改动都要重新推一遍"该买多少股"。换成目标权重后，这三种情况统一成
"目标权重从 X 变成 Y"，策略只需要表达意图，股数、整手、资金约束
全部由 `sizer` 和 `broker` 承担。

`Order` 因此有两种形态：
- `Order.target_weight(code, 0.3)` —— 策略常用形态，成交前才换算成股数；
- `Order.buy/sell(code, shares)` —— 显式股数，测试与手工调仓用。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from ..portfolio.cost import CostBreakdown

__all__ = ["Side", "OrderKind", "Order", "Fill", "Rejection", "ExecutionReport"]


class Side(Enum):
    BUY = "buy"
    SELL = "sell"

    @property
    def is_buy(self) -> bool:
        return self is Side.BUY

    @property
    def is_sell(self) -> bool:
        return self is Side.SELL

    @property
    def sign(self) -> int:
        """买入 +1、卖出 -1，用于统一处理现金流向。"""
        return 1 if self.is_buy else -1

    @property
    def label(self) -> str:
        return "买入" if self.is_buy else "卖出"


class OrderKind(Enum):
    SHARES = "shares"                # 显式股数
    TARGET_WEIGHT = "target_weight"  # 目标权重，成交前换算


@dataclass(frozen=True)
class Order:
    """策略产生的下单意图。不可变——挂单期间被就地改写是 bug 的温床。"""

    code: str
    kind: OrderKind = OrderKind.TARGET_WEIGHT
    side: Side | None = None
    shares: int = 0
    target_weight: float = 0.0
    reason: str = ""

    def __post_init__(self) -> None:
        if not self.code:
            raise ValueError("订单必须指定 code")
        if self.kind is OrderKind.SHARES:
            if self.side is None:
                raise ValueError(f"显式股数订单必须指定方向：{self.code}")
            if self.shares < 0:
                raise ValueError(f"股数不能为负：{self.code} {self.shares}")
        else:
            if self.side is not None:
                raise ValueError(
                    f"目标权重订单的方向由当前持仓决定，不能预设：{self.code}"
                )
            if not 0.0 <= self.target_weight <= 1.0:
                raise ValueError(
                    f"目标权重须在 [0, 1] 内：{self.code} {self.target_weight}"
                )

    # ------------------------------------------------------------ 构造

    @classmethod
    def buy(cls, code: str, shares: int, reason: str = "") -> "Order":
        return cls(code=code, kind=OrderKind.SHARES, side=Side.BUY,
                   shares=int(shares), reason=reason)

    @classmethod
    def sell(cls, code: str, shares: int, reason: str = "") -> "Order":
        return cls(code=code, kind=OrderKind.SHARES, side=Side.SELL,
                   shares=int(shares), reason=reason)

    @classmethod
    def target_weight(cls, code: str, weight: float, reason: str = "") -> "Order":
        return cls(code=code, kind=OrderKind.TARGET_WEIGHT,
                   target_weight=float(weight), reason=reason)

    @classmethod
    def clear(cls, code: str, reason: str = "清仓") -> "Order":
        """清仓就是目标权重归零。"""
        return cls.target_weight(code, 0.0, reason=reason)

    # ------------------------------------------------------------ 属性

    @property
    def is_target_weight(self) -> bool:
        return self.kind is OrderKind.TARGET_WEIGHT

    def with_shares(self, side: Side, shares: int) -> "Order":
        """把目标权重订单定形为具体股数的订单（由 sizer 调用）。"""
        return Order(code=self.code, kind=OrderKind.SHARES, side=side,
                     shares=int(shares), reason=self.reason)

    def __repr__(self) -> str:
        if self.is_target_weight:
            return f"Order({self.code} → 权重 {self.target_weight:.2%})"
        return f"Order({self.side.label} {self.code} {self.shares} 股)"


@dataclass(frozen=True)
class Fill:
    """一笔成交。成本明细留在里面，便于事后归因。"""

    date: pd.Timestamp
    code: str
    side: Side
    shares: int
    price: float          # 实际成交价（含滑点）
    ref_price: float      # 撮合参考价（不含滑点），用于核算滑点成本
    gross: float          # 成交金额 = price × shares
    cost: "CostBreakdown"
    reason: str = ""

    @property
    def cash_flow(self) -> float:
        """现金流向：买入为负、卖出为正，均已扣除显性费用。"""
        if self.side.is_buy:
            return -(self.gross + self.cost.explicit_total)
        return self.gross - self.cost.explicit_total

    @property
    def total_cost(self) -> float:
        return self.cost.total

    def __repr__(self) -> str:
        return (f"Fill({self.date:%Y-%m-%d} {self.side.label} {self.code} "
                f"{self.shares}@{self.price:.4f} 费用 {self.cost.explicit_total:.2f})")


@dataclass(frozen=True)
class Rejection:
    """被拒的订单。**拒单必须留痕**——静默吞掉是旧代码最要命的行为。"""

    date: pd.Timestamp
    code: str
    side: Side | None
    shares: int
    reason: str

    def __repr__(self) -> str:
        direction = self.side.label if self.side else "?"
        return f"Rejection({self.date:%Y-%m-%d} {direction} {self.code} {self.shares} 股：{self.reason})"


@dataclass
class ExecutionReport:
    """一个撮合批次的完整结果。"""

    date: pd.Timestamp
    fills: list[Fill] = field(default_factory=list)
    rejections: list[Rejection] = field(default_factory=list)

    @property
    def filled_codes(self) -> tuple[str, ...]:
        return tuple(f.code for f in self.fills)

    @property
    def bought_value(self) -> float:
        return sum(f.gross for f in self.fills if f.side.is_buy)

    @property
    def sold_value(self) -> float:
        return sum(f.gross for f in self.fills if f.side.is_sell)

    @property
    def total_cost(self) -> float:
        return sum(f.cost.total for f in self.fills)

    def of(self, code: str) -> list[Fill]:
        return [f for f in self.fills if f.code == code]

    def was_rejected(self, code: str) -> bool:
        return any(r.code == code for r in self.rejections)

    def rejection_for(self, code: str) -> str | None:
        for r in self.rejections:
            if r.code == code:
                return r.reason
        return None

    def __len__(self) -> int:
        return len(self.fills)

    def __repr__(self) -> str:
        return (f"ExecutionReport({self.date:%Y-%m-%d}: "
                f"{len(self.fills)} 笔成交、{len(self.rejections)} 笔拒单)")
