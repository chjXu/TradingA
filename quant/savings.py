"""共享入金日历的 ETF 定投回放。每只基金独立结转零钱与暂缓资金，不卖出或借款。"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np
import pandas as pd

from .analytics.wealth import money_rate
from .data.calendar import TradingCalendar
from .data.instrument import Instrument
from .entry import buy_lots
from .exceptions import ConfigError, DataError
from .portfolio.cost import CostModel

FIXED, WAIT, VALUE = "固定定投", "受限暂缓", "分档定投"
METHODS = (FIXED, WAIT, VALUE)


@dataclass
class Study:
    settings: dict
    summary: list[dict]
    daily: pd.DataFrame
    records: list[dict]
    holdings: list[dict]


def _schedule(days, first, day, months):
    """每个自然月最多一次，休市顺延。第一期必须有前一交易日可供观察。"""
    scheduled = []
    for month in pd.period_range(days[0], days[-1], freq="M"):
        target = month.start_time+pd.Timedelta(days=day-1)
        if target <= first:
            continue
        i = days.searchsorted(target)
        if 0 < i < len(days):
            scheduled.append((days[i], target))
    if not scheduled:
        raise DataError("没有完整定投期，请调整每月入金日或补充行情。")
    return dict(scheduled[-months:] if months else scheduled)


def _release(method, payment, reserve, tier, premium, rank):
    """返回本期释放额和理由。之前已释放但不足一手的零钱另计。"""
    if method == FIXED:
        return payment, "按月投入"
    if not np.isfinite(tier) or not np.isfinite(premium) or not np.isfinite(rank):
        return 0., "观测不足，暂缓"
    if method == WAIT:
        if tier:
            return 0., "受限，暂缓"
        return payment+reserve, "解除后补投" if reserve > 0 else "按月投入"
    if tier == 2:
        return 0., "最高限制，暂缓"
    if tier == 1:
        return payment*.5, "一般限制，释放一半"
    if (premium < 0 or rank <= .2) and reserve > 0:
        return payment+min(payment*.5, reserve), "折价或低分位，补投"
    return payment, "按月投入"


def _simulate(method, frames, weights, prices, schedule, monthly, cost):
    shares = dict.fromkeys(weights, 0)
    pending = dict.fromkeys(weights, 0.)
    loose = dict.fromkeys(weights, 0.)
    events, changes, contributions = [], [], []
    calendar = TradingCalendar()
    for day, target in schedule.items():
        signal = calendar.prev_session(day)
        contributions.append((day, monthly))
        for code, fraction in weights.items():
            f = frames[code]
            row = f.loc[signal]
            payment = monthly*fraction
            release, reason = _release(method, payment, pending[code], row.tier, row.premium, row.premium_rank)
            pending[code] = max(0., pending[code]+payment-release)
            loose[code] += release
            price = float(f.at[day, "open"])
            order = None
            if release > 0:
                if (not np.isfinite(price) or price <= 0 or not np.isfinite(f.at[day, "volume"])
                        or f.at[day, "volume"] <= 0):
                    reason = "开盘无有效成交，结转"
                else:
                    order = buy_lots(price, loose[code], cost, Instrument.from_code(code), day)
                    if order is None:
                        reason = "不足一手，结转"
            if order:
                loose[code] -= order["paid"]
                if loose[code] < -1e-7:
                    raise DataError("定投成交支出超过可用余额。")
                loose[code] = max(0., loose[code])
                shares[code] += order["shares"]
            events.append(dict(method=method, code=code, scheduled=str(target.date()), date=str(day.date()),
                               signal=str(signal.date()), observed=(str(pd.to_datetime(str(int(row.premium_date)),
                               format="%Y%m%d").date()) if pd.notna(row.premium_date) else None),
                               premium=float(row.premium) if pd.notna(row.premium) else None,
                               rank=float(row.premium_rank) if pd.notna(row.premium_rank) else None,
                               tier=int(row.tier) if pd.notna(row.tier) else None, reason=reason,
                               payment=payment, release=release, pending=pending[code], loose=loose[code],
                               quantity=order["shares"] if order else 0, shares=shares[code],
                               fill=order["fill"] if order else None, paid=order["paid"] if order else 0.,
                               fees=order["fees"] if order else 0., slip=order["slip"] if order else 0.))
        changes.append(dict(date=day, cash=sum(loose.values())+sum(pending.values()), **shares))

    positions = pd.DataFrame(changes).set_index("date").reindex(prices.index).ffill()
    invested = (positions[list(weights)]*prices).sum(axis=1)
    equity = positions.cash+invested
    inflows = pd.Series(dict(contributions)).reindex(prices.index, fill_value=0.)
    nav = (equity/(equity.shift(fill_value=0.)+inflows)).cumprod()
    drawdown = nav/nav.cummax().clip(lower=1.)-1.
    paid = sum(o["paid"] for o in events)
    deposits = monthly*len(schedule)
    if not math.isclose(deposits-paid, positions.cash.iloc[-1], abs_tol=1e-6):
        raise DataError("累计入金、买入支出和期末现金未对平。")
    daily = pd.DataFrame(dict(equity=equity, cash=positions.cash, invested=invested,
                              nav=nav, drawdown=drawdown, deposits=inflows.cumsum()))
    holdings = [dict(method=method, code=c, shares=shares[c], price=float(prices[c].iloc[-1]),
                     value=float(prices[c].iloc[-1]*shares[c]), pending=pending[c], loose=loose[c])
                for c in weights]
    total = float(equity.iloc[-1])
    result = dict(method=method, deposits=deposits, final=total, profit=total-deposits,
                  cost=sum(o["fees"]+o["slip"] for o in events), fills=sum(o["quantity"] > 0 for o in events),
                  cash=float(positions.cash.iloc[-1]), pending=sum(pending.values()),
                  exposure=float((invested/equity).mean()), drawdown=float(drawdown.min()),
                  twr=float(nav.iloc[-1]-1), xirr=money_rate(contributions, prices.index[-1], total))
    return result, daily, events, holdings


def compare(market, weights, *, monthly=3000., day=10, months=0, slip=2.):
    if (type(day) is not int or not 1 <= day <= 28 or type(months) is not int or months not in (0, 6, 12)
            or not 0 < monthly <= 1e7 or not 0 <= slip <= 100 or not weights
            or not set(weights) <= set(market.funds) or not all(0 < w <= 1 for w in weights.values())
            or not math.isclose(sum(weights.values()), 1., abs_tol=1e-10, rel_tol=0)):
        raise ConfigError("请检查月供、入金日期、历史范围、基金比例和滑点。")
    frames = {c: market.funds[c].frame for c in weights}
    first = [f.tier.first_valid_index() for f in frames.values()]
    end = pd.Timestamp(market.meta["day"])
    if any(d is None for d in first) or any(f.index[-1] != end for f in frames.values()):
        raise DataError("基金估值日期或定投信号不完整。")
    days = TradingCalendar().sessions(max(first), end)
    if any(not days.isin(f.index).all() or not f.index.is_unique for f in frames.values()):
        raise DataError("缺少境内交易日，暂停定投回放。")
    schedule = _schedule(days, max(first), day, months)
    start = next(iter(schedule))
    prices = pd.DataFrame({c: f.close.reindex(days) for c, f in frames.items()}).loc[start:]
    if not np.isfinite(prices.to_numpy()).all() or (prices <= 0).any().any():
        raise DataError("区间收盘价不完整，无法逐日核算定投权益。")
    cost = CostModel(slippage_bps=slip)
    settings = dict(market=market.meta, weights=weights, monthly=monthly, day=day, months=months,
                    start=str(start.date()), end=str(end.date()), periods=len(schedule), costs=asdict(cost),
                    names={c: market.funds[c].overview["name"] for c in weights})
    summary, curves, records, holdings = [], {}, [], []
    for method in METHODS:
        result, daily, events, positions = _simulate(method, frames, weights, prices, schedule, monthly, cost)
        summary.append(result)
        curves[method] = daily
        records.extend(events)
        holdings.extend(positions)
    return Study(settings, summary, pd.concat(curves, axis=1), records, holdings)
