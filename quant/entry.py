"""独立的 ETF 建仓起点对照。预算按开盘价与费用折为整手，期末按收盘价估值。"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np
import pandas as pd

from .backtest.order import Side
from .data.instrument import Instrument
from .exceptions import ConfigError, DataError
from .portfolio.cost import CostModel

NOW, SPLIT, WAIT = "次日一次买入", "分四批买入", "等待解除限制"
METHODS = (NOW, SPLIT, WAIT)
FILTERS = ("全部起点", "起点受限", "起点未受限", "起点最高限制")
HORIZONS = (20, 40, 60)


@dataclass
class Study:
    settings: dict
    cases: list[dict]
    summary: list[dict]


def buy_lots(price, budget, cost, instrument, day):
    fill = cost.fill_price(price, Side.BUY)
    # 显性费用为过户费加比例佣金或最低佣金，两种预算上界取较低值。
    cap = budget/(1+cost.transfer_fee_rate+cost.commission_rate)
    if cost.commission_rate > 0:
        cap = min(cap, (budget-cost.commission_min)/(1+cost.transfer_fee_rate))
    qty = cost.round_lots(max(0., cap/fill+1e-9))
    while qty > 0:
        fees = cost.fees(fill*qty, Side.BUY, instrument, date=day).explicit_total
        paid = fill*qty+fees
        if paid <= budget+1e-8:
            return dict(date=str(day.date()), price=price, fill=fill, shares=qty, fees=fees,
                        slip=(fill-price)*qty, paid=paid)
        qty -= cost.lot_size
    return None


def _run(method, start, dates, opens, closes, tiers, cash, cost, instrument, horizon):
    if method == SPLIT:
        schedules = [(1+5*i, cash*(i+1)/4) for i in range(4)]
    elif method == NOW:
        schedules = [(1, cash)]
    else:
        # 最多观察十次收盘。缺失时不视为解禁，未解除时全程持有现金。
        offset = next((i+1 for i in range(10) if tiers[start+i] == 0), None)
        schedules = [(offset, cash)] if offset else []
    shares, paid, expenses, allocation = 0, 0., 0., 0.
    orders = []
    for offset, total in schedules:
        i = start+offset
        ticket = buy_lots(float(opens[i]), total-paid, cost, instrument, dates[i])
        if ticket:
            paid += ticket["paid"]
            shares += ticket["shares"]
            expenses += ticket["fees"]+ticket["slip"]
            allocation += ticket["paid"]*(horizon-offset+1)/horizon
            ticket.update(offset=offset, signal=str(dates[i-1].date()), balance=max(0., cash-paid))
            orders.append(ticket)
    if paid > cash+1e-8:
        raise DataError("建仓支出超过可用预算。")
    balance = max(0., cash-paid)
    final = balance+shares*float(closes[start+horizon])
    return dict(method=method, shares=shares, cash=balance, final=final, net=final/cash-1,
                deployed=allocation/cash, cost=expenses, orders=orders,
                reason="" if shares else "观察期内未解除限制" if not schedules else "预算不足一手")


def _summary(cases):
    rows = []
    for method in METHODS:
        trials = [case["runs"][method] for case in cases]
        results = np.array([t["net"] for t in trials])
        diff = results-np.array([case["runs"][NOW]["net"] for case in cases])
        rows.append(dict(method=method, mean=float(results.mean()), median=float(np.median(results)),
                         worst=float(results.min()), delta=float(diff.mean()),
                         better=int((diff > 1e-10).sum()), worse=int((diff < -1e-10).sum()),
                         idle=sum(t["shares"] == 0 for t in trials),
                         cost=float(np.mean([t["cost"] for t in trials])),
                         deployed=float(np.mean([t["deployed"] for t in trials]))))
    return rows


def independent(study):
    """按时间选择互不重叠的收益区间，不以收益排序或挑选起点。"""
    rows = []
    for case in study.cases:
        if not rows or case["start"] >= rows[-1]["end"]:
            rows.append(case)
    return len(rows), _summary(rows) if rows else []


def compare(fund, *, cash=100_000., horizon=20, condition=FILTERS[0], overlap=True, slip=2.):
    if (type(horizon) is not int or horizon not in HORIZONS or condition not in FILTERS
            or not math.isfinite(cash) or not 0 < cash <= 100_000_000 or not 0 <= slip <= 100
            or not isinstance(overlap, bool)):
        raise ConfigError("请核对建仓预算、期限、样本筛选和滑点。")
    frame = fund.frame
    cost = CostModel(slippage_bps=slip)
    instrument = Instrument.from_code(fund.code)
    days, opens, closes = frame.index, frame.open.to_numpy(), frame.close.to_numpy()
    tiers = frame.tier.to_numpy()
    valid = (np.isfinite(frame[["open", "close", "volume"]]) & frame[["open", "close", "volume"]].gt(0)).all(axis=1)
    full = valid.rolling(horizon+1).sum().eq(horizon+1).to_numpy()
    cases = []
    missing = gaps = filtered = skipped = 0
    next_start = 0
    for i in range(len(frame)-horizon):
        if not np.isfinite(tiers[i]):
            missing += 1
            continue
        if not full[i+horizon]:
            gaps += 1
            continue
        tier = int(tiers[i])
        if not (True, tier > 0, tier == 0, tier == 2)[FILTERS.index(condition)]:
            filtered += 1
            continue
        if not overlap and i < next_start:
            skipped += 1
            continue
        runs = {name: _run(name, i, days, opens, closes, tiers, cash, cost, instrument, horizon)
                for name in METHODS}
        row = frame.iloc[i]
        cases.append(dict(start=str(days[i].date()), end=str(days[i+horizon].date()),
                          observed=str(pd.to_datetime(str(int(row.premium_date)), format="%Y%m%d").date()),
                          premium=float(row.premium), rank=float(row.premium_rank), tier=tier, runs=runs))
        next_start = i+horizon
    settings = dict(code=fund.code, cash=cash, horizon=horizon, condition=condition, overlap=overlap,
                    slip=slip, costs=asdict(cost), missing=missing, gaps=gaps, filtered=filtered,
                    skipped=skipped, samples=len(cases))
    return Study(settings, cases, _summary(cases) if cases else [])


def path(fund, study, case):
    """逐日按当日实际持有份额计价，不能把后来批次的份额提前到起点。"""
    prices = fund.frame.loc[case["start"]:case["end"], "close"]
    cash = study.settings["cash"]
    if len(prices) != study.settings["horizon"]+1 or fund.code != study.settings["code"]:
        raise DataError("所选基金或区间与建仓实验不一致。")
    result = pd.DataFrame(index=prices.index)
    for name, run in case["runs"].items():
        qty, balance = 0, cash
        fills = {o["offset"]: o for o in run["orders"]}
        values = []
        for i, price in enumerate(prices):
            if i in fills:
                qty += fills[i]["shares"]
                balance -= fills[i]["paid"]
            values.append((balance+qty*price)/cash-1)
        if not math.isclose(values[-1], run["net"], abs_tol=1e-10):
            raise DataError("建仓路径与期末权益未对平。")
        result[name] = values
    return result
