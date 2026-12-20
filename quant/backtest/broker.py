"""撮合：把订单变成成交，并在这里集中所有 A 股交易约束。

旧代码没有这一层，约束就只能靠策略作者记得。实际结果是五个约束一个都没实现：
成本、整手、涨跌停、停牌、T+1、资金不足全部缺席，于是回测出来的收益
系统性高于可实现收益，且**偏离幅度随换手率线性放大**。

约束清单（每一项都有对应测试）：

===================  ==========================================================
约束                 不建模的后果
===================  ==========================================================
成本                 收益虚高；日频轮动策略被高估得最狠
整手（100 股）       会出现 37 股这种买不到的持仓
涨跌停 / 一字板      假设跌停也能卖掉，把最坏的一天算成了正常日
停牌 / 零成交        停牌期间凭空完成换仓
T+1                  当日买入当日卖出，境内品种根本做不到
资金不足             账户被打穿成负现金
===================  ==========================================================

**拒单不静默**：每一条被拒的订单都会进 `ExecutionReport.rejections`。
旧代码是靠 `continue` 和 `if/else` 静默吞掉分支的——缺陷 ③ 的 `yearly` 调仓
失效两年都没人发现，就是因为没有留痕。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import pandas as pd

from ..data.instrument import Instrument
from ..portfolio.cost import CostBreakdown, CostModel
from ..portfolio.portfolio import Portfolio
from .order import ExecutionReport, Fill, Order, Rejection, Side
from .sizer import estimate_buy_outlay, resolve_orders

__all__ = ["TradingRules", "Broker", "limit_locked"]


@dataclass(frozen=True)
class TradingRules:
    """撮合约束开关。默认值对应 A 股主板 + 境内股票型 ETF 的常规规则。"""

    #: 总开关。关闭它 T+0 策略会被 T+1 卡死，仅用于敏感性分析。
    t_plus_1: bool = True
    #: 一字涨跌停拒单。关掉会高估策略在极端行情下的可执行性，不建议。
    reject_on_limit: bool = True
    #: 零成交量（停牌）拒单。
    reject_zero_volume: bool = True
    #: 买入是否强制整手。
    enforce_lots: bool = True
    #: 资金不足时缩减股数（True）还是整单拒绝（False）。
    allow_partial_fill: bool = True

    def freezes_on_buy(self, instrument: Instrument) -> bool:
        """买入该标的后股数是否冻结到次日（T+1）。"""
        if not self.t_plus_1:
            return False
        return instrument.t_plus_1

    def limit_pct_of(self, instrument: Instrument) -> float:
        return instrument.limit_pct


#: 默认的标的解析器。引擎会注入一个带缓存的版本。
def _default_instrument_of(code: str) -> Instrument:
    return Instrument.from_code(code)


@dataclass(frozen=True)
class _Ticket:
    number: int
    submitted: pd.Timestamp
    order: Order

    def record(self, date, status, filled=0, detail="") -> dict:
        order = self.order
        return dict(order_id=self.number, submitted=self.submitted, date=date,
                    code=order.code, side=order.side.value, requested=order.shares,
                    filled=filled, status=status, reason=order.reason, detail=detail)


class Broker:
    """撮合器。

    生命周期是"两拍"：`submit()` 在 T 日收盘后接单并定形股数，
    `execute_pending()` 在 T+1 日按开盘价成交。这正是 `fill='next_open'`
    语义，也消除了旧代码"用收盘价算信号、按开盘价成交"的前视偏差。
    """

    def __init__(
        self,
        portfolio: Portfolio,
        *,
        cost: CostModel | None = None,
        rules: TradingRules | None = None,
        fill_field: str = "open",
        instrument_of: Callable[[str], Instrument] = _default_instrument_of,
    ) -> None:
        self.portfolio = portfolio
        self.cost = cost or CostModel()
        self.rules = rules or TradingRules()
        self.fill_field = fill_field
        self.instrument_of = instrument_of
        self._pending: list[_Ticket] = []
        self.order_log: list[dict] = []
        self._next_id = 1
        #: 全部历史成交/拒单，供绩效与归因使用。
        self.fills: list[Fill] = []
        self.rejections: list[Rejection] = []

    # ------------------------------------------------------------ 挂单

    @property
    def pending_orders(self) -> tuple[Order, ...]:
        return tuple(ticket.order for ticket in self._pending)

    def submit(
        self,
        orders: Sequence[Order],
        date: pd.Timestamp,
        prices: Mapping[str, float],
        *, next_session: bool = False,
    ) -> list[Order]:
        """接单并定形为股数，挂到下一交易日成交。返回实际挂出的订单。"""
        if not orders:
            return []

        resolved = resolve_orders(
            orders, portfolio=self.portfolio, prices=prices, cost=self.cost,
            next_session=next_session,
        )
        for order in resolved:
            self._pending.append(_Ticket(self._next_id, date, order))
            self._next_id += 1

        # 为买单预留现金，防止同一笔钱被后续订单重复使用。
        for order in resolved:
            if order.side is Side.BUY and order.shares > 0:
                value = order.shares * float(prices.get(order.code, 0.0))
                self.portfolio.reserve(estimate_buy_outlay(value, self.cost))
        return resolved

    def cancel_all(self, date: pd.Timestamp | None = None) -> None:
        """撤掉全部挂单并释放预留资金。回测结束时调用。"""
        for ticket in self._pending:
            self.order_log.append(ticket.record(date, "已撤销", detail="取消未成交委托"))
        self._pending.clear()
        self.portfolio.clear_reservations()

    # ------------------------------------------------------------ 撮合

    def execute_pending(
        self,
        date: pd.Timestamp,
        bars: Mapping[str, Mapping[str, float]],
        *,
        prev_closes: Mapping[str, float] | None = None,
    ) -> ExecutionReport:
        """按 `date` 的行情撮合全部挂单。

        卖出先于买入——卖出释放的现金才能用于买入。这个顺序不是优化，
        没有它，"满仓换股"会被判成资金不足而少买。
        """
        report = ExecutionReport(date=date)

        # 预留金的任务是"防止挂单期间被别的订单重复花掉"，挂单现在进入撮合，
        # 使命结束，必须先释放回可用现金——否则 `_fill_buy` 看到的
        # available_cash 约等于零，会把每一笔买单都拒掉。
        # 释放之后现金随成交逐笔减少，多笔买单之间的预算约束依然成立。
        self.portfolio.clear_reservations()

        if not self._pending:
            return report

        prev_closes = prev_closes or {}
        pending, self._pending = self._pending, []

        ordered = sorted(pending, key=lambda t: (t.order.side is Side.BUY, t.order.code))

        for ticket in ordered:
            order = ticket.order
            fill = self._try_fill(order, date, bars, prev_closes, report)
            if fill is not None:
                report.fills.append(fill)
                self.fills.append(fill)
                status = "已成交" if fill.shares == order.shares else "部分成交，余量撤销"
                self.order_log.append(ticket.record(date, status, fill.shares))
            else:
                self.order_log.append(ticket.record(date, "已拒绝", detail=report.rejections[-1].reason))

        self.rejections.extend(report.rejections)
        return report

    # ------------------------------------------------------------ 单笔撮合

    def _try_fill(
        self,
        order: Order,
        date: pd.Timestamp,
        bars: Mapping[str, Mapping[str, float]],
        prev_closes: Mapping[str, float],
        report: ExecutionReport,
    ) -> Fill | None:
        def reject(reason: str) -> None:
            report.rejections.append(
                Rejection(date=date, code=order.code, side=order.side,
                          shares=order.shares, reason=reason)
            )

        if order.shares <= 0:
            # sizer 会把卖不出去的股数削到 0，所以这里必须回溯真正的原因，
            # 否则"T+1 冻结"会被报成"不足一手"，把最该看见的信息藏起来。
            reject(self._why_zero(order))
            return None

        bar = bars.get(order.code)
        if bar is None:
            reject("无行情：停牌或尚未上市")
            return None

        volume = _num(bar.get("volume"))
        if self.rules.reject_zero_volume and volume is not None and volume <= 0:
            reject("零成交量：停牌或无人成交")
            return None

        ref_price = _num(bar.get(self.fill_field))
        if ref_price is None or ref_price <= 0:
            reject(f"无效的成交参考价（{self.fill_field}）")
            return None

        instrument = self.instrument_of(order.code)

        if self.rules.reject_on_limit:
            locked, why = self._limit_locked(
                bar, prev_closes.get(order.code), instrument.limit_pct
            )
            # 一字涨停只拦买入，跌停只拦卖出。无前收盘价时沿用保守拒单。
            previous = prev_closes.get(order.code)
            if locked and (not previous or previous <= 0 or
                           (ref_price > previous) == order.side.is_buy):
                reject(why)
                return None

        if order.side.is_sell:
            return self._fill_sell(order, date, ref_price, instrument, reject)
        return self._fill_buy(order, date, ref_price, instrument, reject)

    def _with_slippage(self, cost: "CostBreakdown", shares: int,
                       price: float, ref_price: float) -> "CostBreakdown":
        """把滑点记进成本明细。

        滑点不产生现金流（它体现为成交价比市场价差），所以不计入
        `explicit_total`；但它是实打实的成本——**总成本 = 显性费用 + 滑点**。
        少了这一项，"成本拖累"会被系统性低估，而 `CostBreakdown.slippage`
        会永远是个恒为 0 的死字段。
        """
        from dataclasses import replace

        return replace(cost, slippage=abs(price - ref_price) * shares)

    def _why_zero(self, order: Order) -> str:
        """一笔 0 股订单的真实原因。卖出方向能给出比"不足一手"有用得多的解释。"""
        if order.side is not Side.SELL:
            return "不足一手（目标权重过小）"
        pos = self.portfolio.position(order.code)
        if pos.shares <= 0:
            return "无持仓可卖"
        if pos.available_shares <= 0:
            return "T+1 冻结：当日买入的股份次日才可卖"
        return "可卖股数不足一手"

    def _fill_sell(self, order, date, ref_price, instrument, reject) -> Fill | None:
        held = self.portfolio.positions.get(order.code)
        if held is None or held.shares <= 0:
            reject("无持仓可卖")
            return None

        available = held.available_shares
        if available <= 0:
            reject("T+1 冻结：当日买入的股份次日才可卖")
            return None

        shares = min(order.shares, available)
        if self.rules.enforce_lots and shares != held.shares:
            shares = self.cost.floor_sell_shares(shares)
        if shares <= 0:
            reject("可卖股数不足一手")
            return None

        price = self.cost.fill_price(ref_price, Side.SELL)
        gross = shares * price
        cost = self._with_slippage(
            self.cost.fees(gross, Side.SELL, instrument, date),
            shares, price, ref_price,
        )
        self.portfolio.apply_sell(order.code, shares, price, fees=cost.explicit_total)
        return Fill(date=date, code=order.code, side=Side.SELL, shares=shares,
                    price=price, ref_price=ref_price, gross=gross, cost=cost,
                    reason=order.reason)

    def _fill_buy(self, order, date, ref_price, instrument, reject) -> Fill | None:
        price = self.cost.fill_price(ref_price, Side.BUY)
        budget = self.portfolio.available_cash
        shares = order.shares

        if self.rules.enforce_lots:
            shares = self.cost.round_lots(shares)

        shares = self._shrink_to_budget(shares, price, budget, instrument, date)
        if shares <= 0:
            reject("资金不足：扣除费用后一手都买不起")
            return None

        gross = shares * price
        cost = self._with_slippage(
            self.cost.fees(gross, Side.BUY, instrument, date),
            shares, price, ref_price,
        )
        freeze = self.rules.freezes_on_buy(instrument)
        self.portfolio.apply_buy(order.code, shares, price,
                                 fees=cost.explicit_total, freeze=freeze)
        return Fill(date=date, code=order.code, side=Side.BUY, shares=shares,
                    price=price, ref_price=ref_price, gross=gross, cost=cost,
                    reason=order.reason)

    def _shrink_to_budget(self, shares, price, budget, instrument, date) -> int:
        """把买入股数收缩到现金买得起的范围。

        先用费率上界估一个起点（通常一步到位），再逐手精确校验费用。

        `allow_partial_fill=False` 的语义是"要么全买、要么不买"，
        所以只要最终股数少于请求股数就整单作废——而不是"连缩水版都买不起才作废"。
        """
        if shares <= 0 or budget <= 0:
            return 0

        requested = shares
        lot = max(1, self.cost.lot_size)
        est_rate = self.cost.commission_rate + self.cost.transfer_fee_rate
        shares = min(shares, int(budget / (price * (1.0 + est_rate))))
        if self.rules.enforce_lots:
            shares = self.cost.round_lots(shares)

        while shares > 0:
            gross = shares * price
            fees = self.cost.fees(gross, Side.BUY, instrument, date)
            if gross + fees.explicit_total <= budget + 1e-6:
                break
            shares -= lot
        shares = max(0, shares)

        if shares < requested and not self.rules.allow_partial_fill:
            return 0
        return shares

    # ------------------------------------------------------------ 涨停判定

    def _limit_locked(
        self,
        bar: Mapping[str, float],
        prev_close: float | None,
        limit_pct: float,
    ) -> tuple[bool, str]:
        """保留这个方法只为调用点读起来清楚——判据在模块级 `limit_locked`。

        数据浏览页要显示"这一天回测里到底卖不卖得掉"，用的是**同一个函数**。
        两份实现迟早会漂，而漂了以后两个页面会各说各话、都不报错。
        """
        return limit_locked(bar, prev_close, limit_pct)

    def __repr__(self) -> str:
        return (f"Broker(pending={len(self._pending)}, fills={len(self.fills)}, "
                f"rejections={len(self.rejections)})")


def limit_locked(
    bar: Mapping[str, float],
    prev_close: float | None,
    limit_pct: float,
) -> tuple[bool, str]:
    """是否为"一字板"——全天一个价位且贴在涨跌停上。

    判定需要前收盘价。拿不到时**保守拒单**：宁可漏掉一笔本可成交的，
    也不要把"跌停卖不掉"算成"卖掉了"。

    ★ `high != low` 那道闸**不是**可省的优化，它是这个判据唯一免疫"假一字板"
    的东西：`synthetic._apply_limits` 改写的是当日 OHLC，而**次日 `open` 是用
    改写前的价格路径算好的**（`synthetic.py` 里 `_apply_limits` 早于
    `_carve_gaps`，`opens` 更早）——所以跌停砸下来的那天之后，`open` 相对
    当日收盘会凭空跳出 +10%~+14%。任何**只看 `open`** 的规则（例如
    `open / prev_close - 1 >= limit_pct`）都会把它们判成涨停，实测在
    沪深300ETF 上多出 23 个，且**恰好全部落在真跌停的次日**——图上会凭空
    出现"跌停次日必反包"。要求 `high == low` 之后那些普通 bar 一律不合格。

    ★ `limit_pct` 在这里是**标的自己的**交易所规则（跨境 ETF 是 `inf` →
    永远不拒单），而合成器造板用的是它自己的 10%。这两个幅度回答两个不同
    的问题，混用会让数据浏览页跟侧栏的标的说明自相矛盾。
    """
    if limit_pct is None or math.isinf(limit_pct) or limit_pct <= 0:
        return False, ""

    high = _num(bar.get("high"))
    low = _num(bar.get("low"))
    if high is None or low is None:
        return False, ""
    if high != low:
        return False, ""              # 盘中价格有波动，说明能成交

    if prev_close is None or prev_close <= 0:
        return True, "一字板且无前收盘价，保守拒单"

    move = high / prev_close - 1.0
    if move >= limit_pct - 1e-4:
        return True, f"一字涨停 +{move:.2%}，买不进"
    if move <= -(limit_pct - 1e-4):
        return True, f"一字跌停 {move:.2%}，卖不出"
    return False, ""


def _num(value) -> float | None:
    """把行情字段转成 float；NaN / None / 非数值一律返回 None。"""
    if value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(out):
        return None
    return out
