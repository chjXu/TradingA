"""五只 ETF 的连续配置。现金不计收益，目标中未用的额度保留为现金。"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import math

import numpy as np

from ..data.calendar import TradingCalendar
from ..exceptions import ConfigError, DataError
from ..strategy.allocation import US, guard, premium_limit
from .assets import risk

HOLD, BASE, EQUAL, BUDGET, MINIMUM, CUSTOM = "维持持仓", "基础配比", "等权配置", "风险预算", "最小方差", "自定比例"
EPS = 1e-10


@dataclass(frozen=True)
class Limits:
    window: int = 60
    cash: float = .10
    single: float = .35
    us: float = .55
    volatility: float = .15
    band: float = .02
    market: bool = True

    def __post_init__(self):
        if (self.window not in (20, 60, 120) or not isinstance(self.market, bool)
                or not all(0 <= x <= 1 for x in (self.cash, self.us, self.band))
                or not 0 < self.single <= 1 or not 0 < self.volatility <= 1):
            raise ConfigError("请检查历史窗口、现金比例、仓位和波动上限。")


def estimates(prices, holdings, window):
    # 不能跳过缺失交易日再算日收益，也不以零波动代替未知风险。
    days = TradingCalendar().sessions(prices.index[0], prices.index[-1])[-window-1:]
    if not days.equals(prices.index[-window-1:]):
        raise DataError(f"最近 {window} 日行情不连续，不能计算配置。")
    observed = risk(prices, holdings, window=window)
    cov = observed.returns.cov().to_numpy() * 252
    if not np.isfinite(cov).all() or np.min(np.diag(cov)) <= 1e-14:
        raise DataError("样本存在零波动或无效收益，请检查价格和历史窗口。")
    # 与收盘策略使用同一收缩系数。展示和限额检查仍使用原始协方差。
    model = .9 * cov + .1 * np.diag(np.diag(cov))
    return observed.returns, cov, model


def volatility(weights, cov):
    return math.sqrt(max(0., float(weights @ cov @ weights)))


def contributions(weights, cov):
    parts = weights * (cov @ weights)
    return parts / parts.sum() if parts.sum() > 1e-16 else np.full(len(parts), np.nan)


def budget_weights(cov, budget):
    """正预算的坐标下降。归一化后各项方差贡献与预算成比例。"""
    b = np.asarray(budget, dtype=float)
    if b.shape != (len(cov),) or not np.isfinite(b).all() or min(b) <= 0:
        raise ConfigError("每只 ETF 的风险预算份数须为正数。")
    b = b / b.sum()
    x = np.sqrt(b / np.diag(cov))
    for _ in range(500):
        for i, row in enumerate(cov):
            a = row[i]
            h = row @ x - a*x[i]
            root = math.sqrt(h*h + 4*a*b[i])
            x[i] = 2*b[i]/(root+h) if h > 0 else (root-h)/(2*a)
        if np.max(np.abs(x*(cov @ x)-b)) < 1e-9:
            return x/x.sum()
    raise DataError("风险预算未收敛，请更换窗口或检查输入。")


def minimum_variance(cov, total, single, us, cap):
    """枚举五只基金的零仓、自由、上限三个状态，求各个可行面上的最小方差。"""
    if total <= EPS:
        return np.zeros(len(cov))
    best, score = None, math.inf
    for active in product((-1, 0, 1), repeat=len(cov)):
        free = np.array(active) == 0
        fixed = np.where(np.array(active) == 1, single, 0.)
        left, group = total - fixed.sum(), cap - fixed[us].sum()
        if left < -EPS or group < -EPS or left > single*free.sum()+EPS:
            continue
        if not free.any():
            if abs(left) <= EPS and fixed @ cov @ fixed < score:
                best, score = fixed, fixed @ cov @ fixed
            continue
        # 组上限未触及或恰好触及。自由变量全在同一组时，总额已经决定组权重。
        flags = us[free].astype(float)
        for bind in (False, True):
            if bind and (flags.min() == flags.max() or group > left + EPS):
                continue
            eq = np.ones((1, len(flags)))
            if bind:
                eq = np.vstack([eq, flags])
            k = len(eq)
            system = np.block([[cov[np.ix_(free, free)], eq.T], [eq, np.zeros((k, k))]])
            rhs = np.r_[-(cov @ fixed)[free], [left, group][:k]]
            w = fixed.copy()
            w[free] = np.linalg.solve(system, rhs)[:-k]
            if w.min() < -EPS or w.max() > single+EPS or w[us].sum() > cap+EPS:
                continue
            variance = w @ cov @ w
            if variance < score:
                score, best = variance, w.clip(0, single)
    if best is None:
        raise ConfigError("当前约束下未能得到可行的最小方差组合。")
    return best


def _values(mapping, codes, *, full=False):
    if set(mapping) != set(codes):
        raise ConfigError("目标比例须与五只 ETF 一一对应。")
    values = np.array([mapping[c] for c in codes], dtype=float)
    if (not np.isfinite(values).all() or min(values) < 0 or values.sum() > 1+EPS
            or (full and abs(values.sum()-1) > EPS)):
        raise ConfigError("目标比例须非负，合计不能超过 100%。基础配比须合计 100%。")
    return values


def targets(holdings, env, day, drawdown, cov, model, limits, base, budgets, custom):
    codes = holdings.index
    us = np.array([c in US for c in codes])
    held = holdings.weight.to_numpy()
    m = env.daily.loc[day]
    caps = {"最低现金要求": 1-limits.cash}
    if limits.market:
        caps.update({"市场强弱": float(m.breadth_cap), "VIX": float(m.vix_cap),
                     "账户回撤": guard(-drawdown, 0.)})
        if not math.isclose(min(m.breadth_cap, m.vix_cap), m.ceiling, abs_tol=EPS):
            raise DataError("市场仓位上限与强弱、VIX 限制不一致。")
    ceiling = min(caps.values())
    total = min(ceiling, (~us).sum()*limits.single + min(limits.us, us.sum()*limits.single))
    if set(budgets) != set(codes):
        raise ConfigError("风险预算须与五只 ETF 一一对应。")
    unconstrained = {
        BASE: _values(base, codes, full=True)*ceiling,
        EQUAL: np.full(len(codes), ceiling/len(codes)),
        BUDGET: budget_weights(model, [budgets[c] for c in codes])*ceiling,
        MINIMUM: minimum_variance(model, total, limits.single, us, limits.us),
    }
    if custom is not None:
        unconstrained[CUSTOM] = _values(custom, codes)
    plans = {}
    for name, wish in unconstrained.items():
        w = wish.copy()
        if w.sum() > ceiling:
            w *= ceiling/w.sum()
        w = np.minimum(w, limits.single)
        if w[us].sum() > limits.us:
            w[us] *= limits.us/w[us].sum()
        before = w.copy()
        if limits.market:
            for i, code in enumerate(codes):
                f = env.funds.loc[(day, code)]
                w[i] = premium_limit(w[i], held[i], f.premium, f.premium_rank)
        scale = min(1., limits.volatility/max(volatility(w, cov), EPS))
        plans[name] = dict(wish=wish, capped=before, filtered=w, target=w*scale, scale=scale)
    return caps, plans
