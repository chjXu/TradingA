"""五 ETF 账户核算。个人记录和封存的模拟成交使用相同的现金流口径。"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from ..exceptions import ConfigError, DataError
from ..portfolio.position import Position
from ..strategy.allocation import US


@dataclass(frozen=True)
class Statement:
    daily: pd.DataFrame
    holdings: pd.DataFrame
    attribution: pd.DataFrame
    transactions: pd.DataFrame


def _amount(value, *, positive=False):
    if (type(value) not in (float, int) or not math.isfinite(value)
            or value < 0 or (positive and value == 0)):
        raise ConfigError("金额、价格和费用必须有效，交易价格和流水金额须大于零。")
    return float(value)


def _quantity(value, *, positive=False):
    if type(value) is not int or value < int(positive):
        raise ConfigError("份额必须为整数，持仓不能为负，买卖份额须大于零。")
    return value


def _check_prices(prices):
    if (prices.empty or not isinstance(prices.index, pd.DatetimeIndex)
            or not prices.index.is_unique or not prices.index.is_monotonic_increasing
            or prices.index.hasnans or not prices.columns.is_unique
            or not np.isfinite(prices.values).all() or (prices <= 0).any().any()):
        raise DataError("估值日线缺失、重复或价格无效。")


def _post(item, positions):
    kind, code = item["kind"], item.get("code")
    movement = dict(cash=0., flow=0., realized=0., dividend=0., fee=0., slippage=0.)
    if kind in ("deposit", "withdraw"):
        if code is not None:
            raise ConfigError("出入金不能指定证券。")
        value = _amount(item["amount"], positive=True) * (1 if kind == "deposit" else -1)
        movement.update(cash=value, flow=value)
        return movement
    if code not in positions:
        raise ConfigError("流水包含未知 ETF。")
    if kind == "dividend":
        value = _amount(item["amount"], positive=True)
        movement.update(cash=value, dividend=value)
        return movement
    if kind not in ("buy", "sell"):
        raise ConfigError("无法识别流水类型。")
    qty = _quantity(item["shares"], positive=True)
    price = _amount(item["price"], positive=True)
    fee = _amount(item.get("fee", 0.))
    movement.update(fee=fee, slippage=_amount(item.get("slippage", 0.)))
    pos = positions[code]
    if kind == "buy":
        pos.add(qty, price, fee)
        movement["cash"] = -qty * price - fee
    else:
        if qty > pos.shares:
            raise ConfigError(f"{item['date']} 的 {code} 卖出份额超过持仓。")
        movement.update(cash=qty * price - fee, realized=pos.reduce(qty, price, fee))
    return movement


def _match(actual, expected, label):
    if not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-6):
        raise DataError(f"{label}核对失败，差额 {actual-expected:,.6f}。")


def statement(prices: pd.DataFrame, opening: dict, entries, *, since=None, checkpoints=None):
    """从起始收盘持仓重算。区间从 since 收盘开始，起点当日流水已经包含在期初中。"""
    prices = prices.loc[pd.Timestamp(opening["date"]):]
    _check_prices(prices)
    dates = prices.index.strftime("%Y-%m-%d").tolist()
    if dates[0] != opening["date"]:
        raise DataError("缺少开户日收盘价。")
    start = dates[0] if since is None else str(pd.Timestamp(since).date())
    if start not in dates:
        raise ConfigError("所选起点没有估值记录。")
    codes = list(prices.columns)
    shares, costs = opening["shares"], opening.get("costs", {})
    if (set(shares) | set(costs)) - set(codes):
        raise ConfigError("初始持仓包含未知标的。")
    positions = {}
    for c in codes:
        qty = _quantity(shares.get(c, 0))
        cost = _amount(costs.get(c, float(prices[c].iloc[0])))
        positions[c] = Position(c, qty, cost if qty else 0.)
    cash = _amount(opening["cash"])
    grouped = {day: [] for day in dates[1:]}
    for item in entries:
        if item["date"] not in grouped:
            raise ConfigError("流水日期须在初始收盘之后，且必须有有效日线。")
        grouped[item["date"]].append(item)

    daily, ledger = [], []
    totals = pd.DataFrame(0., index=codes, columns=["realized", "dividend", "fee", "slippage", "trade_cash"])
    for day, values in zip(dates, prices.to_numpy()):
        deposits = withdrawals = 0.
        # 入金视作日初，出金视作日末。交易和分红保持同日原始记账顺序。
        events = sorted(grouped.get(day, ()), key=lambda e: {"deposit": -1, "withdraw": 1}.get(e["kind"], 0))
        for event in events:
            movement = _post(event, positions)
            cash += movement["cash"]
            if cash < -1e-6:
                raise ConfigError(f"{day} 的可用现金不足，请核对金额、手续费及同日流水顺序。")
            deposits += max(0., movement["flow"])
            withdrawals += max(0., -movement["flow"])
            if day > start:
                ledger.append({**event, **movement, "balance": cash})
                if event.get("code"):
                    code = event["code"]
                    for field in ("realized", "dividend", "fee", "slippage"):
                        totals.at[code, field] += movement[field]
                    totals.at[code, "trade_cash"] += movement["cash"] - movement["dividend"]
        for c, price in zip(codes, values):
            positions[c].mark(float(price))
        market = sum(pos.market_value for pos in positions.values())
        equity = cash + market
        if checkpoints is not None:
            check = checkpoints[day]
            _match(cash, check["account"]["cash"], f"{day} 现金")
            _match(equity, check["equity"], f"{day} 权益")
            for c, pos in positions.items():
                expected = check["account"]["positions"].get(c, {})
                _match(pos.shares, expected.get("shares", 0), f"{day} {c} 份额")
                _match(pos.cost_basis, expected.get("cost_basis", 0), f"{day} {c} 成本")
        if day < start:
            continue
        if day == start:
            first_values = {c: pos.market_value for c, pos in positions.items()}
            first_float = {c: pos.market_value - pos.cost_value for c, pos in positions.items()}
            first_qty = {c: pos.shares for c, pos in positions.items()}
            deposits = withdrawals = 0.
        prior = daily[-1]["equity"] if daily else equity
        if not daily and equity <= 0:
            raise ConfigError("期初总资产必须大于零。")
        pnl = equity - prior - deposits + withdrawals
        capital = prior + deposits
        if capital <= 0 and abs(pnl) > 1e-6:
            raise ConfigError(f"{day} 无期初资金，无法计算区间收益率。")
        daily.append(dict(date=day, equity=equity, cash=cash, market=market,
                          deposits=deposits, withdrawals=withdrawals, pnl=pnl,
                          change=pnl / capital if capital > 0 else 0.))
    frame = pd.DataFrame(daily).set_index("date")
    frame.index = pd.to_datetime(frame.index)
    frame["nav"] = (1 + frame.change).cumprod()
    frame["drawdown"] = frame.nav / frame.nav.cummax() - 1
    initial = frame.equity.iloc[0]
    if not (frame.deposits + frame.withdrawals).any():
        frame["hold"] = (prices.loc[frame.index] @ pd.Series(first_qty) + frame.cash.iloc[0]) / initial
    holdings = pd.DataFrame([
        dict(code=c, shares=p.shares, cost=p.cost_basis, close=p.last_price,
             value=p.market_value, floating=p.market_value - p.cost_value,
             weight=p.market_value / equity if equity > 0 else 0.)
        for c, p in positions.items()
    ]).set_index("code")
    totals["float_change"] = holdings.floating - pd.Series(first_float)
    totals["net"] = holdings.value - pd.Series(first_values) + totals.trade_cash + totals.dividend
    # 成交价内含滑点，买入费用已进入成本，卖出费用已冲减已实现收益。
    totals["gross"] = totals.net + totals.fee + totals.slippage
    for c, r in totals.iterrows():
        _match(r.net, r.realized + r.float_change + r.dividend, f"{c} 损益")
    _match(totals.net.sum(), frame.pnl.sum(), "区间归因")
    return Statement(frame, holdings, totals, pd.DataFrame(ledger))


def tracked(records, *, since=None):
    """只用已封存的价格和实际模拟成交。没有记录的日期不插值。"""
    if not records:
        raise ConfigError("没有收盘跟踪记录。")
    ordered = sorted(records, key=lambda r: r["date"])
    checkpoints, transactions = {}, []
    previous = None
    for record in ordered:
        day = record["date"]
        if day in checkpoints or record["parent"] != previous:
            raise DataError("跟踪记录重复或不连续。")
        for fill in record["executions"]:
            if not previous or not previous < fill["date"] <= day:
                raise DataError("成交日期与封存区间不符。")
            if fill["filled"] > 0:
                transactions.append(dict(date=day, execution=fill["date"], kind=fill["side"],
                                         code=fill["code"], shares=fill["filled"], price=fill["price"],
                                         fee=fill["fees"], slippage=fill["slippage"]))
        checkpoints[day] = record
        previous = day
    prices = pd.DataFrame([r["prices"] for r in ordered], index=pd.to_datetime(list(checkpoints)))
    opening = dict(ordered[0]["seed"], date=ordered[0]["date"])
    return statement(prices, opening, transactions, since=since, checkpoints=checkpoints)


@dataclass(frozen=True)
class Risk:
    returns: pd.DataFrame
    volatility: float
    contribution: pd.Series
    us_weight: float
    largest: float


def risk(prices: pd.DataFrame, holdings, *, window=60):
    """按期末固定权重估计历史波动，现金回报为零。贡献保留正负号。"""
    sample = prices.loc[:, holdings.index].tail(window + 1)
    _check_prices(sample)
    if window < 2 or len(sample) < window + 1:
        raise DataError(f"需要至少 {window+1} 个共同收盘价。")
    if not np.allclose(sample.iloc[-1], holdings.close, rtol=1e-9, atol=1e-9):
        raise DataError("风险日线与账户收盘价不一致。")
    returns = sample.pct_change(fill_method=None).iloc[1:]
    covariance = returns.cov() * 252
    w = holdings.weight
    parts = w * (covariance @ w)
    variance = max(0., float(parts.sum()))
    return Risk(returns, math.sqrt(variance), parts / variance if variance > 1e-16 else parts * np.nan,
                float(w[w.index.isin(US)].sum()), float(w.max()))


def stress(holdings, shocks):
    if set(shocks) != set(holdings.index) or any(not math.isfinite(s) or s < -1 for s in shocks.values()):
        raise ConfigError("应为每只 ETF 指定有效涨跌幅，跌幅不能超过 100%。")
    return holdings.value * pd.Series(shocks)
