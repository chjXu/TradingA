"""单标的 VIX 阈值择时，以及标普 500 ETF 趋势控仓。"""
from collections.abc import Mapping, Sequence

from ..backtest.order import Order
from ..data.treasury import CODE as TREASURY
from ..exceptions import DataError
from .base import MarketSlice, Strategy

CODE = "159655"
KEY = "vix_sp500"
THRESHOLD_KEY = "vix_threshold"


class VixThreshold(Strategy):
    """按最新可见的美股 VIX 日收盘决定建仓或清仓，区间内维持实际持仓。"""

    name = "VIX 阈值择时"
    buy, sell = 35, 15
    entry_on_start = False

    @classmethod
    def thresholds(cls, params: Mapping | None = None) -> dict[str, int]:
        values = dict(buy_threshold=cls.buy, sell_threshold=cls.sell)
        if params:
            if set(params) - values.keys():
                raise ValueError("VIX 择时只接受买入和卖出阈值。")
            values.update(params)
        return values

    def __init__(self, codes: Sequence[str], **params):
        if len(codes) != 1 or not codes[0]:
            raise ValueError("VIX 阈值策略每次需选择一个标的。")
        values = self.thresholds(params)
        buy_threshold, sell_threshold = values["buy_threshold"], values["sell_threshold"]
        if (type(buy_threshold) is not int or type(sell_threshold) is not int
                or not 0 < sell_threshold < buy_threshold):
            raise ValueError("VIX 阈值须为正整数，买入阈值须高于卖出阈值。")
        super().__init__(codes, **values)
        self.code = self.codes[0]
        if self.entry_on_start:
            self.opening_orders = (Order.target_weight(self.code, 1., reason="起始日开盘建仓"),)

    def on_bar(self, ctx: MarketSlice) -> list[Order]:
        bar = ctx.bar(self.code)
        if bar is None or bar.volume <= 0:
            return []
        close = bar.get("vix_close", 0)
        if not 0 < close < float("inf") or not 0 < bar.get("vix_date", 0) < float("inf"):
            raise DataError("缺少有效的 VIX 收盘值或日期。")
        reason = f"美东 {int(bar.vix_date)} VIX 收盘 {close:.2f}"
        return self._signal(ctx, close, reason, self.params["buy_threshold"], self.params["sell_threshold"])

    def _signal(self, ctx, close, reason, buy, sell):
        if not ctx.is_held(self.code) and close >= buy:
            return [Order.target_weight(self.code, 1., reason=f"{reason} ≥ {buy} · 建仓")]
        if ctx.is_held(self.code) and close <= sell:
            return [Order.clear(self.code, reason=f"{reason} ≤ {sell} · 清仓")]
        return []


class ExtremePanicVix(VixThreshold):
    name = "极端恐慌型"
    buy, sell = 36, 14
    entry_on_start = True

    def __init__(self, codes, **params):
        super().__init__(codes, **params)
        if self.params.get("idle_bond"):
            if self.code == TREASURY:
                raise ValueError("主标的与空仓期的十年国债 ETF 不能相同。")
            self.codes = (self.code, TREASURY)
            self.cash_dividend_codes = (TREASURY,)

    @classmethod
    def thresholds(cls, params=None):
        values = dict(params or {})
        keep = values.pop("keep_half", False)
        bond = values.pop("idle_bond", False)
        if type(keep) is not bool or type(bond) is not bool:
            raise ValueError("保留半仓与转入国债的开关须为布尔值。")
        if keep and bond:
            raise ValueError("保留半仓与清仓转国债只能选择一种。")
        thresholds = super().thresholds(values)
        if keep:
            thresholds["keep_half"] = True
        if bond:
            thresholds["idle_bond"] = True
        return thresholds

    def on_start(self, ctx):
        self._in_core = False
        self._pending = None
        self._awaiting_bond = False

    def _signal(self, ctx, close, reason, buy, sell):
        if not self.params.get("keep_half"):
            orders = super()._signal(ctx, close, reason, buy, sell)
            if not self.params.get("idle_bond"):
                return orders
            if not orders:
                if self._awaiting_bond and not ctx.is_held(self.code) and ctx.bar(TREASURY) is not None:
                    self._awaiting_bond = False
                    return [Order.target_weight(TREASURY, 1., reason="空仓期首次取得国债报价 · 转入十年国债")]
                return []
            # 只切换 VIX 卖出信号释放的仓位。两笔委托同时提交，撮合时先卖后买。
            self._awaiting_bond = False
            if not orders[0].target_weight:
                if ctx.bar(TREASURY) is None:
                    self._awaiting_bond = True
                    return orders
                return [*orders, Order.target_weight(TREASURY, 1., reason=f"{reason} ≤ {sell} · 转入十年国债")]
            if ctx.is_held(TREASURY):
                return [Order.clear(TREASURY, reason=f"{reason} ≥ {buy} · 卖出十年国债"), *orders]
            return orders
        # 只在实际成交后切换状态。仓位随市值漂移，连续低位不反复减半。
        shares = ctx.shares(self.code)
        if self._pending is not None:
            before, reducing = self._pending
            if (shares < before if reducing else shares > before):
                self._in_core = reducing
            self._pending = None
        if close >= buy and (self._in_core or not shares):
            self._pending = (shares, False)
            return [Order.target_weight(self.code, 1., reason=f"{reason} ≥ {buy} · 恢复满仓")]
        if close <= sell and shares and not self._in_core:
            if ctx.weight(self.code) <= .5:
                self._in_core = True
                return []
            self._pending = (shares, True)
            return [Order.target_weight(self.code, .5, reason=f"{reason} ≤ {sell} · 保留半仓")]
        return []


class BalancedVix(VixThreshold):
    name = "均衡型"
    buy, sell = 30, 15


VIX_PROFILES = {"vix_extreme": ExtremePanicVix, "vix_balanced": BalancedVix}
VIX_THRESHOLD_STRATEGIES = (*VIX_PROFILES, THRESHOLD_KEY)
VIX_STRATEGIES = (*VIX_THRESHOLD_STRATEGIES, KEY)


def vix_cap(peak: float) -> float:
    if peak >= 30:
        return .20
    if peak >= 25:
        return .40
    if peak >= 20:
        return .70
    return 1.


class VixSP500(Strategy):
    name = "标普 500 · VIX 控仓"

    def __init__(self, codes: Sequence[str], *, trend_days: int = 120,
                 weak_cap_pct: int = 40, vix_budget_pct: int = 10, peak_guard: bool = False):
        if tuple(codes) != (CODE,):
            raise ValueError("标普 500 策略仅使用标普500ETF华夏。")
        if type(trend_days) is not int or not 20 <= trend_days <= 250:
            raise ValueError("趋势均线周期应为 20 至 250 个交易日。")
        if type(weak_cap_pct) is not int or not 0 <= weak_cap_pct <= 100:
            raise ValueError("均线下方的仓位上限应为 0 至 100 的整数百分比。")
        if type(vix_budget_pct) is not int or not 0 <= vix_budget_pct <= 50:
            raise ValueError("VIX 风险预算应为 0 至 50 的整数百分比。")
        if type(peak_guard) is not bool:
            raise ValueError("VIX 分档开关应为布尔值。")
        super().__init__(codes, trend_days=trend_days, weak_cap_pct=weak_cap_pct,
                         vix_budget_pct=vix_budget_pct, peak_guard=peak_guard)

    def on_bar(self, ctx: MarketSlice) -> list[Order]:
        bar = ctx.bar(CODE)
        n = self.params["trend_days"]
        prices = ctx.close(CODE, n=n)
        if bar is None or bar.volume <= 0 or len(prices) < n:
            return []
        above = bar.close > prices.mean()
        target = 1. if above else self.params["weak_cap_pct"] / 100
        reason = f"{n} 日均线" + ("上方" if above else "下方或持平")
        budget = self.params["vix_budget_pct"]
        if budget or self.params["peak_guard"]:
            if any(not 0 < bar.get(key, 0) < float("inf") for key in
                   ("vix_close", "vix_peak3", "vix_mean20", "vix_date")):
                raise DataError("缺少有效的 VIX 行情。")
            reason += f" · 美东 {int(bar.vix_date)} VIX {bar.vix_close:.2f}"
            if budget:
                target = min(target, budget / bar.vix_mean20)
                reason += f" · 20 日均值 {bar.vix_mean20:.2f}"
            if self.params["peak_guard"]:
                target = min(target, vix_cap(bar.vix_peak3))
                reason += f" · 三日高值 {bar.vix_peak3:.2f}"
        # 使用实际仓位，成交被拒后仍可重试。温和漂移不产生碎单。
        if target == 0:
            return [Order.clear(CODE, reason=reason)] if ctx.is_held(CODE) else []
        if ctx.is_held(CODE) and abs(ctx.weight(CODE) - target) < .05:
            return []
        return [Order.target_weight(CODE, target, reason=f"{reason} · 目标 {target:.0%}")]
