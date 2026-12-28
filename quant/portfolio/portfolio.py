"""组合账户：现金、持仓、净值核算。

引擎每个交易日都会跑一次 `check_invariant()`。旧代码没有任何这类校验，
所以 `Diversification` 里"把市值重置成一个价格"的错误能一路跑到出图——
一个 5 位数的价格和 6 位数的市值混在一条曲线上，肉眼根本看不出来。

不变量核对的是**两条独立记账路径**（现金的逐笔增减 vs. 成交流水累加），
而不是 `equity == cash + Σ market_value` 那种同义反复。

`reserved_cash` 处理的是另一个旧代码没有的情况：订单在 T 日产生、T+1 日成交，
中间这段时间钱必须先被占住，否则同一笔现金会被多个买单重复使用。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from .position import Position

__all__ = ["Portfolio", "PortfolioView", "HoldingView"]


@dataclass(frozen=True)
class HoldingView:
    """给策略看的只读持仓快照。"""

    code: str
    shares: int
    available_shares: int
    last_price: float
    market_value: float
    weight: float


@dataclass(frozen=True)
class PortfolioView:
    """给策略看的只读账户快照。

    刻意只暴露"现在有什么"，不暴露"怎么改"——改由引擎统一执行，
    策略不该直接动账户。
    """

    cash: float
    equity: float
    holdings: Mapping[str, HoldingView]
    reserved_cash: float = 0.0

    @property
    def available_cash(self) -> float:
        """可动用现金（扣除已为挂单预留的部分）。"""
        return self.cash - self.reserved_cash

    @property
    def market_value(self) -> float:
        return sum(h.market_value for h in self.holdings.values())

    @property
    def held_codes(self) -> tuple[str, ...]:
        return tuple(sorted(self.holdings))

    def is_held(self, code: str) -> bool:
        return code in self.holdings

    def shares(self, code: str) -> int:
        holding = self.holdings.get(code)
        return holding.shares if holding else 0

    def available_shares(self, code: str) -> int:
        holding = self.holdings.get(code)
        return holding.available_shares if holding else 0

    def weight(self, code: str) -> float:
        holding = self.holdings.get(code)
        return holding.weight if holding else 0.0

    @property
    def weights(self) -> dict[str, float]:
        return {code: h.weight for code, h in self.holdings.items()}

    def __repr__(self) -> str:
        return (f"PortfolioView(equity={self.equity:,.0f}, cash={self.cash:,.0f}, "
                f"held={list(self.held_codes)})")


@dataclass
class Portfolio:
    """账户状态。由引擎持有并驱动，策略只能通过 `view()` 看到只读快照。"""

    initial_cash: float
    positions: dict[str, Position] = field(default_factory=dict)
    cash: float = 0.0
    reserved_cash: float = 0.0
    #: 累计已实现盈亏，用于交易统计。
    realized_pnl: float = 0.0
    #: 累计显性费用，用于成本拖累的合理性检查。
    total_fees: float = 0.0
    #: 成交流水对现金的累计影响。`cash == initial_cash + net_cash_flow`
    #: 是真正的不变量——它比对的是两条独立的记账路径。
    net_cash_flow: float = 0.0
    #: 除息日确认的应收红利，发放前计入权益但不可用于交易。
    receivable: float = 0.0

    def __post_init__(self) -> None:
        if self.initial_cash <= 0:
            raise ValueError("初始资金必须为正")
        self.cash = float(self.initial_cash)

    # ------------------------------------------------------------ 估值

    @property
    def market_value(self) -> float:
        return sum(p.market_value for p in self.positions.values())

    @property
    def equity(self) -> float:
        """总净值 = 现金 + 持仓市值 + 应收红利。

        注意用的是**全部现金**（含已冻结部分）——冻结只是防止重复下单，
        钱还在账户里。
        """
        return self.cash + self.market_value + self.receivable

    def accrue_dividend(self, code: str, per_share: float) -> float:
        amount = self.position(code).shares * per_share
        self.receivable += amount
        self.realized_pnl += amount
        return amount

    def pay_dividend(self, amount: float) -> None:
        self.receivable -= amount
        self.cash += amount
        self.net_cash_flow += amount

    @property
    def available_cash(self) -> float:
        """可动用的现金（扣除已为挂单预留的部分）。"""
        return self.cash - self.reserved_cash

    # ------------------------------------------------------------ 持仓访问

    def position(self, code: str) -> Position:
        """取持仓对象；不存在时返回一个空的 `Position`（不写入字典）。"""
        pos = self.positions.get(code)
        return pos if pos is not None else Position(code=code)

    def _ensure(self, code: str) -> Position:
        if code not in self.positions:
            self.positions[code] = Position(code=code)
        return self.positions[code]

    def available_shares(self, code: str) -> int:
        return self.position(code).available_shares

    # ------------------------------------------------------------ 资金预留

    def reserve(self, amount: float) -> None:
        """为挂单预留现金，**上限是当前可用现金**。

        这个上限不是保守，是语义修正。满仓换股时买单的一部分是由**同一批**
        卖单的回款支付的，而那笔钱此刻还没到账——它不是现金，不该被"预留"。
        不加限制地累加会记出 `reserved > cash` 这种账面，看着像 bug，
        实际是把未来的钱当成了现在的钱。真正该被预留的只有现金那一部分。

        逐笔处理时 `available_cash` 会随之前订单的预留而缩小，
        所以同一批里的多笔买单自然是排队占用，不会重复计算同一笔钱。
        """
        self.reserved_cash += min(max(0.0, amount), max(0.0, self.available_cash))

    def release(self, amount: float) -> None:
        self.reserved_cash = max(0.0, self.reserved_cash - max(0.0, amount))

    def clear_reservations(self) -> None:
        self.reserved_cash = 0.0

    # ------------------------------------------------------------ 成交入账

    def apply_buy(self, code: str, shares: int, price: float,
                  fees: float = 0.0, freeze: bool = False) -> float:
        """记一笔买入，返回现金流出总额（含费用）。"""
        if shares <= 0:
            return 0.0
        outflow = shares * price + fees
        if outflow > self.cash + 1e-6:
            raise ValueError(
                f"买入 {code} 需要 {outflow:,.2f}，但账户只有 {self.cash:,.2f}"
            )
        self._ensure(code).add(shares, price, fees=fees, freeze=freeze)
        self.cash -= outflow
        self.net_cash_flow -= outflow
        self.total_fees += fees
        return outflow

    def apply_sell(self, code: str, shares: int, price: float, fees: float = 0.0) -> float:
        """记一笔卖出，返回现金流入净额（已扣费用）与已实现盈亏。"""
        if shares <= 0:
            return 0.0
        pos = self._ensure(code)
        realized = pos.reduce(shares, price, fees=fees)
        inflow = shares * price - fees
        self.cash += inflow
        self.net_cash_flow += inflow
        self.total_fees += fees
        self.realized_pnl += realized
        if pos.is_empty:
            self.positions.pop(code, None)
        return realized

    # ------------------------------------------------------------ 盯市与结算

    def mark(self, prices: Mapping[str, float]) -> None:
        """按最新价重估持仓。"""
        for code, pos in self.positions.items():
            price = prices.get(code)
            if price is not None and price > 0:
                pos.mark(float(price))

    def settle(self) -> None:
        """日终结算：解冻当日买入的股份（T+1）。"""
        for pos in self.positions.values():
            pos.settle()

    # ------------------------------------------------------------ 视图

    def view(self) -> PortfolioView:
        equity = self.equity
        holdings = {}
        for code, pos in self.positions.items():
            if pos.is_empty:
                continue
            holdings[code] = HoldingView(
                code=code,
                shares=pos.shares,
                available_shares=pos.available_shares,
                last_price=pos.last_price,
                market_value=pos.market_value,
                weight=(pos.market_value / equity) if equity > 0 else 0.0,
            )
        return PortfolioView(cash=self.cash, equity=equity, holdings=holdings,
                             reserved_cash=self.reserved_cash)

    # ------------------------------------------------------------ 不变量

    def check_invariant(self, tolerance: float = 1e-6) -> None:
        """校验账户不变量。引擎每个交易日调用，失败即中止回测。

        注意**不要**写成 `equity == cash + Σ market_value` 那种检查——
        两边都由同一个 `market_value` 算出来，恒真，永远抓不到东西。
        真正有价值的是下面这两条对**独立记账路径**的核对：

        1. `cash == initial_cash + net_cash_flow`
           现金由成交流水累加得出，与逐笔增减的 `cash` 是两条路径。
           漏记一笔费用、重复扣一次手续费、预留金泄漏进现金，都会在这里暴露。
           这是本方法唯一一条**不会被构造方式保证**的检查。
        2. `cash >= 0` 且 `reserved_cash >= 0`
           账户不能被打穿。`apply_buy` 自己也会拦，这里是第二道。

        曾经还有一条 `reserved_cash <= cash`，**已删除**。原因值得记下来：
        `reserve()` 现在把预留额截断到可用现金，所以那条检查恒真；
        而截断之前它又会被"满仓换股"合法地违反（买单由同批卖单的回款支付）。
        两种情况都不该留在代码里——恒真的检查会让人误以为有防护，
        就像当初那条 `equity == cash + Σ market_value`。
        预留金真正的检查在引擎收尾：回测结束时必须归零（见 `BacktestEngine.run`）。
        """
        ledger = self.initial_cash + self.net_cash_flow
        if abs(self.cash - ledger) > tolerance * max(1.0, abs(ledger)):
            raise AssertionError(
                f"现金与流水不符：cash={self.cash:.6f}，"
                f"initial+流水={ledger:.6f}，差额 {self.cash - ledger:+.6f}"
            )
        if self.cash < -tolerance:
            raise AssertionError(f"现金为负：{self.cash:.6f}")
        if self.reserved_cash < -tolerance:
            raise AssertionError(f"预留金为负：{self.reserved_cash:.6f}")
        for code, pos in self.positions.items():
            if pos.shares < 0:
                raise AssertionError(f"{code} 持仓股数为负：{pos.shares}")
            if pos.last_price < 0:
                raise AssertionError(f"{code} 价格为负：{pos.last_price}")
            if pos.frozen_shares > pos.shares:
                raise AssertionError(
                    f"{code} 冻结股数超过持仓：{pos.frozen_shares} > {pos.shares}"
                )

    def __repr__(self) -> str:
        return (f"Portfolio(equity={self.equity:,.2f}, cash={self.cash:,.2f}, "
                f"positions={len(self.positions)})")
