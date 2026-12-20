"""仓位换算：目标权重 → 具体股数。

旧代码把这件事手写在策略里，`diversification.py` 的 `code_money[i]` 就是这么来的
（`i` 来自外层循环，于是索引串了位）。这类算术不该由策略作者承担。

换算要考虑四件事，缺一件就会算错：

1. **卖在前、买在后**。卖出释放的现金才能用于买入，顺序反了会假报"资金不足"。
2. **整手**。买入按 100 股向下取整；卖出时不足一手的零股必须能一次清掉，
   否则账户会永远留个 70 股的尾巴。
3. **费用**。买入要预留佣金和过户费，按目标金额全额下单会差一点点。
4. **资金不足时按比例缩**，而不是让最后一笔单把账户打穿。

成交价在 T+1 开盘才确定，所以这里算的是**最佳估计**；真正的资金约束
由 `Broker` 在撮合时再校验一次。
"""

from __future__ import annotations

from typing import Mapping, Sequence

import pandas as pd

from ..data.instrument import Instrument
from ..portfolio.cost import CostModel
from ..portfolio.portfolio import Portfolio, PortfolioView
from .order import Order, OrderKind, Side

__all__ = ["resolve_orders", "shares_for_weight", "estimate_buy_outlay"]


def estimate_buy_outlay(value: float, cost: CostModel) -> float:
    """买入 `value` 元市值大约要占用多少现金（含费用与滑点）。"""
    rate = cost.commission_rate + cost.transfer_fee_rate + cost.slippage_rate()
    # 佣金有 5 元最低值，小额买入时它才是主导项。
    return value * (1.0 + rate) + cost.commission_min


def shares_for_weight(
    weight: float,
    equity: float,
    price: float,
    cost: CostModel,
    side: Side,
    *,
    cap_shares: int | None = None,
) -> int:
    """目标权重对应的**持仓股数**（不是本次要交易的股数）。

    这个区分很关键。目标权重 20% 说的是"最终持有 2,000 股"，
    而当手里已经有 5,000 股时，要**卖出 3,000 股**而不是 2,000 股。
    把"目标仓位"当成"交易数量"会让加仓一路超配、减仓一路欠减。

    `cap_shares` 用于卖出时封顶到可卖股数。
    """
    if price <= 0 or equity <= 0:
        return 0
    shares = cost.round_lots(max(0.0, float(weight)) * equity / price)
    if cap_shares is not None:
        shares = min(shares, cap_shares)
    return int(shares)


def _resolve_one(
    order: Order,
    *,
    view: PortfolioView,
    prices: Mapping[str, float],
    cost: CostModel,
    next_session: bool = False,
) -> tuple[Order, float] | None:
    """把单个订单定形为股数。

    返回 `(定形后的订单, 名义金额)`；若这笔单**本来就无事可做**（目标权重与
    当前权重一致）则返回 `None`——静默丢弃是对的，因为它不是被拒，是没需求。

    注意区分"无事可做"与"算下来不足一手"：后者会带着 0 股流向 broker，
    在那里留下一条拒单记录。仓位太小买不起是**信息**，不该被吞掉。
    """
    price = float(prices.get(order.code, 0.0))

    held = view.shares(order.code)
    # 收盘提交给次日的委托会经过结算。成交时 broker 再核验实际可卖数量。
    available = held if next_session else view.available_shares(order.code)
    if not order.is_target_weight:
        shares = int(order.shares)
        if order.side.is_sell:
            shares = min(shares, available)
        return order.with_shares(order.side, shares), shares * price

    if order.target_weight == 0:
        # 清仓数量与当前价格无关。停牌日也能提交次日卖单，但不预支卖出款。
        if not held:
            return None
        return order.with_shares(Side.SELL, available), available * price
    if price <= 0:
        return order.with_shares(Side.BUY, 0), 0.0

    delta_value = order.target_weight * view.equity - held * price

    if abs(delta_value) < max(1.0, view.equity * 1e-9):
        return None                       # 已经在对的位置上，不需要下单

    if delta_value < 0:
        level = shares_for_weight(order.target_weight, view.equity, price, cost, Side.SELL)
        shares = min(cost.floor_sell_shares(max(0, held - level)), available)
        return order.with_shares(Side.SELL, shares), shares * price

    level = shares_for_weight(order.target_weight, view.equity, price, cost, Side.BUY)
    shares = cost.round_lots(max(0, level - held))
    return order.with_shares(Side.BUY, shares), shares * price


def resolve_orders(
    orders: Sequence[Order],
    *,
    portfolio: Portfolio | PortfolioView,
    prices: Mapping[str, float],
    cost: CostModel | None = None,
    instruments: Mapping[str, Instrument] | None = None,
    enforce_cash: bool = True,
    next_session: bool = False,
) -> list[Order]:
    """把策略的意图换算成一串可直接撮合的股数订单。

    返回的列表**已排序**：先全部卖出（按代码排序，保证可复现），再全部买入
    （金额从大到小，让资金不足时小单被牺牲而不是大单）。
    """
    del instruments                          # 预留：将来可按标的做最小变动单位
    cost = cost or CostModel()
    view = portfolio.view() if isinstance(portfolio, Portfolio) else portfolio

    resolved: list[tuple[Order, float]] = []
    for order in orders:
        item = _resolve_one(order, view=view, prices=prices, cost=cost, next_session=next_session)
        if item is not None:
            resolved.append(item)

    sells = [(o, v) for o, v in resolved if o.side is Side.SELL]
    buys = [(o, v) for o, v in resolved if o.side is Side.BUY]

    sells.sort(key=lambda pair: pair[0].code)

    # 卖出净回款按费率打个折，宁可低估可用资金，也不要撮合时才发现不够。
    sell_rate = cost.commission_rate + cost.stamp_duty_rate + cost.transfer_fee_rate
    proceeds = sum(v * (1.0 - sell_rate) for _, v in sells if v > 0)
    budget = view.available_cash + proceeds

    if enforce_cash:
        buys = _fit_budget(buys, budget, cost)

    buys.sort(key=lambda pair: (-pair[1], pair[0].code))

    return [o for o, _ in sells] + [o for o, _ in buys]


def _fit_budget(
    buys: list[tuple[Order, float]],
    budget: float,
    cost: CostModel,
) -> list[tuple[Order, float]]:
    """买入总额超出可用资金时按比例缩减，并重新向下取整到整手。"""
    needed = sum(estimate_buy_outlay(v, cost) for _, v in buys if v > 0)
    if needed <= budget or needed <= 0:
        return buys

    scale = max(0.0, budget) / needed
    fitted: list[tuple[Order, float]] = []
    for order, value in buys:
        if value <= 0:
            fitted.append((order, 0.0))
            continue
        price = value / max(order.shares, 1)
        shares = cost.round_lots(order.shares * scale)
        fitted.append((order.with_shares(Side.BUY, shares), shares * price))
    return fitted
