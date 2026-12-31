"""多 ETF 仓位管理。每周重选，遇到风险上限收紧则提前降低仓位。"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from ..backtest.order import Order
from ..exceptions import ConfigError, DataError
from .base import MarketSlice, Strategy
from .periodic_rebalance import RebalanceRule

US = frozenset(("159655", "159659", "159509"))


@dataclass(frozen=True, order=True)
class Policy:
    days: int
    count: int
    vol_pct: int

    def __post_init__(self):
        if (any(type(i) is not int for i in (self.days, self.count, self.vol_pct))
                or not 5 <= self.days <= 100 or not 2 <= self.count <= 5
                or not 1 <= self.vol_pct <= 40):
            raise ConfigError("请检查动量天数、标的数量及目标波动率。")


def check_weights(codes, weights):
    values = np.asarray(weights, dtype=float)
    if (len(set(codes)) != len(codes) or values.shape != (len(codes),)
            or not np.isfinite(values).all() or (values < 0).any() or values.sum() > 1 + 1e-10):
        raise ConfigError("每只 ETF 需要一个非负的账户占比，合计不得超过 100%。")
    return tuple(float(w) for w in values)


def risk_parity(cov: np.ndarray) -> np.ndarray:
    """坐标下降解 x_i (Σx)_i = 1，正定协方差下归一化为等风险贡献权重。"""
    x = 1 / np.sqrt(np.diag(cov))
    for _ in range(80):
        previous = x.copy()
        for i, row in enumerate(cov):
            a = row[i]
            b = row @ x - a * x[i]
            x[i] = (np.sqrt(b * b + 4 * a) - b) / (2 * a)
        if np.max(np.abs(x - previous)) < 1e-8:
            break
    return x / x.sum()


def breadth_limit(strong: int, total: int) -> float:
    breadth = strong / total
    return .40 if breadth <= .5 else .75 if breadth < .8 else 1.


def vix_limit(vix: float) -> float:
    return .30 if vix >= 35 else .60 if vix >= 25 else 1.


def guard(drawdown: float, vix: float) -> float:
    # 回撤按正数传入。轻中度回撤随净值恢复逐档解除，最后一档停止新开仓。
    cap = (0. if drawdown >= .095 else .15 if drawdown >= .085 else
           .35 if drawdown >= .07 else .65 if drawdown >= .05 else 1.)
    return min(cap, vix_limit(vix))


def premium_tier(premium, rank) -> int:
    if not np.isfinite(premium) or not 0 <= rank <= 1:
        raise DataError("缺少有效的历史溢价分位。")
    if premium <= 0:
        return 0
    if rank >= .95 or premium >= .30:
        return 2
    return int(rank >= .80 or premium >= .20)


def premium_limit(target, held, premium, rank):
    tier = premium_tier(premium, rank)
    return min(held, target * (.5 if tier == 2 else 1.)) if tier else target


def allocate(ctx: MarketSlice, policy: Policy, ceiling: float, held: dict[str, float],
             *, before_premium: dict[str, float] | None = None):
    """仅使用截至本次收盘的行情。受限份额留作现金。"""
    prices, scores, bars = {}, {}, {}
    strong = 0
    for code in ctx.codes:
        bar = ctx.bar(code)
        if bar is None or not bar.volume > 0:
            continue
        close = ctx.close(code, n=max(61, policy.days + 1))
        if len(close) < max(61, policy.days + 1):
            continue
        strong += int(close.iloc[-1] > close.iloc[-60:].mean())
        momentum = close.iloc[-1] / close.iloc[-1 - policy.days] - 1
        # 训练早段部分新基金尚未积累 252 对净值，暂不参与排名。
        if momentum > 0 and np.isfinite(bar.premium_rank):
            prices[code] = close.iloc[-61:]
            scores[code] = momentum
            bars[code] = bar

    ceiling = min(ceiling, breadth_limit(strong, len(ctx.codes)))
    selected = sorted(scores, key=scores.get, reverse=True)[:policy.count]
    targets = dict.fromkeys(ctx.codes, 0.)
    if not selected or ceiling == 0:
        return targets, strong
    # 先取共同收盘日再计算收益，避免某只停牌时将跨日收益和单日收益配对。
    frame = pd.DataFrame({code: prices[code] for code in selected}).dropna()
    if len(frame) < 41:
        return targets, strong
    returns = frame.pct_change(fill_method=None).iloc[1:]
    cov = returns.cov().to_numpy() * 252
    if not np.isfinite(cov).all() or np.min(np.diag(cov)) <= 0:
        return targets, strong
    base = risk_parity(.9 * cov + .1 * np.diag(np.diag(cov)))
    sigma = float(np.sqrt(max(0., base @ cov @ base)))
    exposure = min(ceiling, policy.vol_pct / 100 / max(sigma, 1e-9))
    raw = np.minimum(.40, base * exposure)
    us = np.array([code in US for code in selected])
    if raw[us].sum() > .65:
        raw[us] *= .65 / raw[us].sum()
    for code, weight in zip(selected, raw):
        bar = bars[code]
        if before_premium is not None:
            before_premium[code] = float(weight)
        targets[code] = float(premium_limit(weight, held[code], bar.premium, bar.premium_rank))
    return targets, strong


def review_targets(ctx, policy, held, cap, previous, review, *, before_premium=None):
    """回测和收盘跟踪共用周度复核与周中降仓规则。None 表示本日没有调仓指令。"""
    if not policy:
        return dict.fromkeys(held, 0.), None
    if review:
        return allocate(ctx, policy, cap, held, before_premium=before_premium)
    total = sum(held.values())
    if cap < 1 and (cap < previous or total > cap + .005) and total > cap:
        return {c: w * cap / total for c, w in held.items()}, None
    return None, None


class MultiAllocation(Strategy):
    name = "多 ETF 动态配置"

    def __init__(self, codes, weights, schedule: dict[str, Policy | None]):
        self.initial = check_weights(codes, weights)
        self.schedule = dict(schedule)
        super().__init__(codes, weights=self.initial,
                         schedule={dt: asdict(p) if p else None for dt, p in schedule.items()})
        self.week = RebalanceRule("weekly")

    def on_start(self, ctx):
        self.high = 0.
        self.decisions = []
        self.last_guard = 1.
        self.policy = None
        self.first_review = True

    def on_bar(self, ctx):
        key = ctx.date.date().isoformat()
        changed = key in self.schedule
        if changed:
            self.policy = self.schedule[key]
        equity = ctx.portfolio.equity
        self.high = max(self.high, equity)
        dd = max(0., 1 - equity / self.high)
        if ctx.prev_date is None:
            if not changed:
                raise ConfigError("缺少首个交易日的训练结果。")
            # 只在整个账户的第一天重建快照，不在每个验证窗重新注资。
            return [Order.target_weight(c, w, reason="还原期初组合") for c, w in
                    zip(self.codes, self.initial) if w]

        bar = ctx.bar(self.codes[0])
        if bar is None or not np.isfinite(bar.vix_close) or bar.vix_close <= 0:
            raise DataError("缺少决策日的 VIX。")
        vix = float(bar.vix_close)
        cap = guard(dd, vix)
        review = self.first_review or changed or self.week.due(ctx.date, ctx.prev_date, ctx.calendar)
        self.first_review = False
        held = {c: ctx.weight(c) for c in self.codes}
        previous, self.last_guard = self.last_guard, cap
        targets, strong = review_targets(ctx, self.policy, held, cap, previous, review)
        if targets is None:
            return []
        reason = "周度配置" if review else "风险降仓"
        self.decisions.append(dict(date=ctx.date, reason=reason, drawdown=dd,
                                   vix=vix, cap=cap, strong=strong, **targets))
        return [Order.target_weight(c, w, reason=reason) for c, w in targets.items()
                if abs(held[c] - w) > 1e-9]
