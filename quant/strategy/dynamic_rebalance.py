"""固定五只 ETF 的动态再平衡。基础比例不随行情或历史排名调整。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..backtest.order import Order
from ..exceptions import ConfigError, DataError
from .allocation import check_weights, guard, premium_limit
from .base import Strategy
from .periodic_rebalance import RebalanceRule


class DynamicRebalance(Strategy):
    name = "五只 ETF 动态再平衡"
    target_vol = .20
    band = .02

    def __init__(self, codes, weights, base):
        self.initial = check_weights(codes, weights)
        self.base = check_weights(codes, base)
        if len(codes) != 5 or min(self.base) <= 0 or not np.isclose(sum(self.base), 1.):
            raise ConfigError("五只 ETF 的基础比例须为正数，且合计 100%。")
        super().__init__(codes, initial=self.initial, base=self.base, band=self.band,
                         target_vol=self.target_vol, cycle="weekly")
        self.week = RebalanceRule("weekly")

    def on_start(self, ctx):
        self.peak = 0.
        self.first = True
        self.paused = False
        self.decisions = []

    def on_bar(self, ctx):
        equity = ctx.portfolio.equity
        self.peak = max(self.peak, equity)
        if ctx.prev_date is None:
            return [Order.target_weight(c, w, reason="还原期初组合")
                    for c, w in zip(self.codes, self.initial) if w]
        drawdown = 1 - equity / self.peak
        ref = ctx.bar(self.codes[0])
        if ref is None or not np.isfinite(ref.vix_close) or ref.vix_close <= 0:
            raise DataError("缺少已披露的 VIX，停止计算。")
        limit = guard(drawdown, ref.vix_close)
        self.paused |= limit == 0
        if self.paused:
            limit = 0.
        held = np.array([ctx.weight(c) for c in self.codes])
        weekly = self.first or self.week.due(ctx.date, ctx.prev_date, ctx.calendar)
        self.first = False
        strong, vol = None, None
        if weekly and limit:
            bars = [ctx.bar(c) for c in self.codes]
            prices = pd.DataFrame({c: ctx.close(c, n=81) for c in self.codes}).dropna().tail(61)
            if len(prices) < 61 or any(b is None or not b.volume > 0 for b in bars):
                # 停牌或共同历史不足时不调高风险，仍执行账户级降仓。
                weekly = False
            else:
                strong = int((prices.iloc[-1] > prices.tail(60).mean()).sum())
                vol = float((prices.pct_change(fill_method=None).dropna() @ np.array(self.base)).std()
                            * np.sqrt(252))
                limit = min(limit, .4 if strong <= 2 else .75 if strong == 3 else 1.,
                            self.target_vol / max(vol, 1e-9))
                targets = np.array([premium_limit(w * limit, h, b.premium, b.premium_rank)
                                    for w, h, b in zip(self.base, held, bars)])
                if (held.sum() <= limit + .005 and
                        np.max(np.abs(targets - held)) < self.band - 1e-10):
                    return []
        if not weekly or not limit:
            if held.sum() <= limit + (0.005 if limit else 0.):
                return []
            targets = held * (limit / held.sum())
        reason = "动态再平衡" if weekly and limit else "风险降仓"
        self.decisions.append(dict(date=ctx.date, reason=reason, drawdown=drawdown,
                                   vix=ref.vix_close, cap=limit, strong=strong, vol=vol,
                                   **dict(zip(self.codes, targets))))
        return [Order.target_weight(c, float(t), reason=reason)
                for c, t, h in zip(self.codes, targets, held) if abs(t-h) > 1e-9]
