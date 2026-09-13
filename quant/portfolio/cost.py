"""交易成本模型。

旧代码的回测**完全没有成本**：净值曲线直接由收益率连乘得到，
手续费、印花税、滑点、整手一概不存在。这让所有历史结果系统性偏乐观，
而且乐观的幅度随换手率线性放大——日频轮动的策略被高估得最厉害。

A 股的实际成本由四项构成，且**都是随时间变化的**：

============  ==========  ========  ==========================================
项目          费率        方向      说明
============  ==========  ========  ==========================================
佣金          万 2.5      双边      单笔最低 5 元
印花税        0.05%       仅卖出    2023-08-28 起由 0.1% 减半
过户费        0.001%      双边      2022-04-29 起沪深统一
滑点          2 个基点   双边      不是费用，是成交价的偏移
============  ==========  ========  ==========================================

两条必须注意的事：

1. **印花税在 2023-08-28 减半**。本仓库的回测区间（2020–2025）正好横跨这次调整，
   用固定费率会让 2023 年之前的成本少算一半。这里按日期取费率。
2. **ETF 免征印花税**。本仓库两个策略交易的几乎全是 ETF，把股票口径套上去
   会凭空多出一倍成本——这不是精度问题，是口径错误。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pandas as pd

from ..data.instrument import Instrument
from ..utils import normalize_date

if TYPE_CHECKING:                       # 避免与 backtest.order 形成循环导入
    from ..backtest.order import Side

__all__ = ["CostModel", "CostBreakdown", "ZERO_COST"]

# 印花税减半的生效日（财政部、税务总局公告 2023 年第 39 号）。
STAMP_DUTY_CUT_DATE = pd.Timestamp("2023-08-28")
# 沪深过户费统一下调至 0.001% 的生效日（中国结算公告）。
TRANSFER_FEE_CUT_DATE = pd.Timestamp("2022-04-29")


@dataclass(frozen=True)
class CostBreakdown:
    """一笔成交的成本明细。"""

    commission: float = 0.0
    stamp_duty: float = 0.0
    transfer_fee: float = 0.0
    slippage: float = 0.0

    @property
    def total(self) -> float:
        return self.commission + self.stamp_duty + self.transfer_fee + self.slippage

    @property
    def explicit_total(self) -> float:
        """显性费用，不含滑点。对账时通常看这个。"""
        return self.commission + self.stamp_duty + self.transfer_fee

    def to_dict(self) -> dict[str, float]:
        return {
            "commission": self.commission,
            "stamp_duty": self.stamp_duty,
            "transfer_fee": self.transfer_fee,
            "slippage": self.slippage,
            "total": self.total,
        }

    def __add__(self, other: "CostBreakdown") -> "CostBreakdown":
        return CostBreakdown(
            self.commission + other.commission,
            self.stamp_duty + other.stamp_duty,
            self.transfer_fee + other.transfer_fee,
            self.slippage + other.slippage,
        )


@dataclass(frozen=True)
class CostModel:
    """A 股交易成本模型。全部字段可覆写，`ZERO_COST` 用于新旧对账。"""

    commission_rate: float = 2.5e-4
    commission_min: float = 5.0
    stamp_duty_rate: float = 5e-4           # 2023-08-28 之后
    stamp_duty_rate_before_cut: float = 1e-3  # 2023-08-28 之前
    transfer_fee_rate: float = 1e-5
    slippage_bps: float = 2.0
    lot_size: int = 100
    etf_stamp_duty_exempt: bool = True

    # ------------------------------------------------------------ 费率

    def stamp_duty_rate_on(self, date) -> float:
        """按成交日取印花税率——2023-08-28 减半，区间横跨调整时必须分段。"""
        ts = normalize_date(date)
        return self.stamp_duty_rate if ts >= STAMP_DUTY_CUT_DATE else self.stamp_duty_rate_before_cut

    def slippage_rate(self) -> float:
        return self.slippage_bps / 10_000.0

    # ------------------------------------------------------------ 成交价

    def fill_price(self, price: float, side: "Side") -> float:
        """把滑点折进成交价。买入抬高、卖出压低，都是不利方向。"""
        rate = self.slippage_rate()
        return price * (1.0 + rate) if side.is_buy else price * (1.0 - rate)

    # ------------------------------------------------------------ 费用

    def fees(
        self,
        gross: float,
        side: "Side",
        instrument: Instrument | None = None,
        date=None,
    ) -> CostBreakdown:
        """计算一笔成交的显性费用（不含滑点，滑点已经折进成交价）。

        参数
        ----
        gross : 成交金额（成交价 × 股数），取正值
        side : 买卖方向
        instrument : 标的类型，决定是否免印花税
        date : 成交日，决定印花税率
        """
        notional = abs(float(gross))
        if notional <= 0:
            return CostBreakdown()

        commission = max(notional * self.commission_rate, self.commission_min) \
            if self.commission_rate > 0 else 0.0

        stamp_duty = 0.0
        if side.is_sell and self._pays_stamp_duty(instrument):
            rate = self.stamp_duty_rate_on(date) if date is not None else self.stamp_duty_rate
            stamp_duty = notional * rate

        transfer_fee = notional * self.transfer_fee_rate

        return CostBreakdown(
            commission=commission,
            stamp_duty=stamp_duty,
            transfer_fee=transfer_fee,
        )

    def _pays_stamp_duty(self, instrument: Instrument | None) -> bool:
        if instrument is None:
            return True                      # 认不出来时按股票口径，宁可高估
        if self.etf_stamp_duty_exempt and instrument.stamp_duty_exempt:
            return False
        return True

    # ------------------------------------------------------------ 整手

    def round_lots(self, shares: float) -> int:
        """按整手向下取整。买入必须整手；卖出时另见 `floor_sell_shares`。"""
        if self.lot_size <= 1:
            return int(shares)
        return int(shares // self.lot_size) * self.lot_size

    def floor_sell_shares(self, shares: float) -> int:
        """卖出取整规则：不足一手的零股允许一次性卖掉。

        这是真实规则——持仓不满 100 股时必须能清仓，否则会永远留个尾巴。
        """
        shares = int(shares)
        if self.lot_size <= 1 or shares <= 0:
            return shares
        if shares < self.lot_size:
            return shares
        return (shares // self.lot_size) * self.lot_size


#: 零成本模型：仅用于新旧实现的对账。正常回测不要用它。
ZERO_COST = CostModel(
    commission_rate=0.0,
    commission_min=0.0,
    stamp_duty_rate=0.0,
    stamp_duty_rate_before_cut=0.0,
    transfer_fee_rate=0.0,
    slippage_bps=0.0,
    lot_size=1,
)
