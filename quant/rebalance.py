"""个人持仓的离线再平衡试算，不接入 Broker，不修改原始账户。"""
from __future__ import annotations

from dataclasses import asdict
import math

import numpy as np

from .analytics import allocation as alloc
from .analytics.environment import PREMIUM
from .backtest.order import Side
from .data.instrument import Instrument
from .exceptions import ConfigError, DataError
from .portfolio.cost import CostModel
from .strategy.allocation import US


def _validate(holdings, equity, cash, cost):
    if (len(holdings) != 5 or not holdings.index.is_unique or not US.issubset(holdings.index)
            or not math.isfinite(equity) or equity <= 0 or not math.isfinite(cash) or cash < -1e-6):
        raise ConfigError("需要五只 ETF 和正的账户权益，请检查持仓、现金与账本。")
    qty = holdings.shares
    value = qty*holdings.close
    if (not np.isfinite(holdings[["close", "shares", "weight"]].values).all()
            or (holdings.close <= 0).any() or (qty < 0).any() or (qty % 1 != 0).any()
            or not np.allclose(holdings.weight, value/equity, rtol=0, atol=1e-9)
            or not math.isclose(value.sum()+cash, equity, abs_tol=1e-6)):
        raise DataError("持仓份额、收盘价和资金无法对账。")
    if (type(cost.lot_size) is not int or cost.lot_size <= 0
            or not 0 <= cost.slippage_bps < 10000 or not 0 <= cost.commission_rate < 1
            or not 0 <= cost.transfer_fee_rate < 1 or not math.isfinite(cost.commission_min)
            or cost.commission_min < 0):
        raise ConfigError("请检查手数、佣金、过户费和滑点设置。")


def _trade(code, price, delta, cost, day):
    side = Side.BUY if delta > 0 else Side.SELL
    fill = cost.fill_price(price, side)
    gross = abs(delta)*fill
    fees = cost.fees(gross, side, Instrument.from_code(code), date=day)
    return dict(code=code, side=side.value, shares=abs(delta), close=price, fill=fill, gross=gross,
                commission=fees.commission, transfer=fees.transfer_fee, stamp=fees.stamp_duty,
                fees=fees.explicit_total, slippage=abs(fill-price)*abs(delta),
                change=-delta*fill-fees.explicit_total)


def _breaches(w, us, cov, limits, ceiling):
    issues = []
    if w.sum() > ceiling + alloc.EPS:
        issues.append("总仓位或现金")
    if w.max() > limits.single + alloc.EPS:
        issues.append("单只上限")
    if w[us].sum() > limits.us + alloc.EPS:
        issues.append("美股组合上限")
    if alloc.volatility(w, cov) > limits.volatility + alloc.EPS:
        issues.append("波动上限")
    return issues


def _simulate(h, cash, equity, target, cov, limits, ceiling, cost, day, hold):
    """先以偏离带减少换手。若违反硬约束，再取消偏离带并按扣费后权益收缩。"""
    codes = h.index
    prices = h.close.to_numpy(dtype=float)
    held = h.shares.to_numpy(dtype=int)
    weights = h.weight.to_numpy()
    us = codes.isin(US)
    capital = equity
    for attempt in range(12):
        final, notes, tickets = held.copy(), [], []
        for i, code in enumerate(codes):
            qty, price = int(held[i]), float(prices[i])
            gap = target[i]*capital/price - qty
            if hold or (not attempt and target[i] > 0 and abs(target[i]-weights[i]) < limits.band):
                notes.append("原持仓" if hold else "偏离带内")
                continue
            if gap > 0:
                delta = cost.round_lots(gap+1e-8)
            elif target[i] == 0:
                delta = -qty
            elif attempt:
                delta = -min(qty, math.ceil((-gap-1e-8)/cost.lot_size)*cost.lot_size)
            else:
                delta = -cost.round_lots(-gap+1e-8)
            if not delta:
                notes.append("不足一手" if abs(gap) > 1e-7 else "已达目标")
                continue
            ticket = _trade(code, price, delta, cost, day)
            if delta < 0 and ticket["change"] <= 0:
                notes.append("卖出金额不足付费")
                continue
            tickets.append(ticket)
            final[i] += delta
            notes.append(("增配" if delta > 0 else "减配") if final[i] else "全部卖出")
        tickets.sort(key=lambda t: (t["side"] == "buy", t["code"]))
        balance = cash
        for t in tickets:
            balance += t["change"]
            if abs(balance) < 1e-8:
                balance = 0.
            t["balance"] = balance
        total_cost = sum(t["fees"]+t["slippage"] for t in tickets)
        end = balance + prices @ final
        if end <= 0:
            break
        if not math.isclose(equity - total_cost, end, abs_tol=1e-6) or (final < 0).any():
            raise DataError("试算资金与交易成本不一致。")
        w = prices*final/end
        issues = _breaches(w, us, cov, limits, ceiling)
        if hold or (not issues and balance >= -1e-8):
            return final, w, tickets, notes, balance, issues, attempt
        # 触发硬约束时允许卖出向上取整，最多清掉全部持仓。新一轮从原始持仓重新估算。
        capital = min(capital, end)
        if attempt:
            capital *= min(.999999, limits.volatility/max(alloc.volatility(w, cov), alloc.EPS))
    # 小账户可能无法支付最低佣金。保留原状，不能将负现金或不满足限额的篮子作为方案。
    return (held, weights, [], ["未形成可行方案"]*len(codes), cash,
            ["整手与成本约束下未找到可行组合"], -1)


def _plan(name, spec, h, cash, equity, cov, limits, ceiling, cost, day):
    target = spec["target"]
    qty, w, orders, notes, balance, issues, retry = _simulate(
        h, cash, equity, target, cov, limits, ceiling, cost, day, name == alloc.HOLD)
    rc = alloc.contributions(w, cov)
    positions = []
    for i, c in enumerate(h.index):
        layers = []
        if spec["capped"][i] < spec["wish"][i] - alloc.EPS:
            layers.append("仓位上限")
        if spec["filtered"][i] < spec["capped"][i] - alloc.EPS:
            layers.append("溢价限制")
        if spec["filtered"][i] > target[i]+alloc.EPS:
            layers.append("波动上限")
        positions.append(dict(code=c, initial=int(h.shares.iloc[i]), final=int(qty[i]),
                              held=float(h.weight.iloc[i]), wish=float(spec["wish"][i]),
                              target=float(target[i]), weight=float(w[i]), value=float(h.close.iloc[i]*qty[i]),
                              contribution=float(rc[i]) if np.isfinite(rc[i]) else None,
                              reason=" · ".join([*layers, notes[i]])))
    fees = sum(t["fees"] for t in orders)
    slip = sum(t["slippage"] for t in orders)
    return dict(name=name, positions=positions, orders=orders, cash=float(balance), cost=fees+slip,
                fees=fees, slippage=slip, equity=equity-fees-slip, issues=issues, retry=retry,
                turnover=sum(o["gross"] for o in orders)/equity, volatility=alloc.volatility(w, cov),
                invested_vol=alloc.volatility(w/w.sum(), cov) if w.sum() > alloc.EPS else None,
                exposure=float(w.sum()), us=float(w[h.index.isin(US)].sum()), largest=float(w.max()),
                drift=float(max(abs(w-target))), original_drift=float(max(abs(h.weight.to_numpy()-target))),
                target_vol=alloc.volatility(target, cov), target_exposure=float(target.sum()))


def compare(statement, prices, env, *, base, limits=alloc.Limits(), budgets=None, custom=None, cost=CostModel()):
    """同一份账户、收盘价和协方差下的横向方案。输出可直接序列化为 JSON。"""
    h = statement.holdings
    end = statement.daily.iloc[-1]
    day = statement.daily.index[-1]
    equity, cash = float(end.equity), float(end.cash)
    _validate(h, equity, cash, cost)
    if (prices.empty or prices.index[-1] != day or env.daily.empty or env.daily.index[-1] != day
            or not math.isfinite(end.drawdown) or not -1 <= end.drawdown <= 0):
        raise DataError("估值、市场状态日期或账户回撤异常。")
    m = env.daily.loc[day]
    if not 0 <= m.ceiling <= 1 or not math.isfinite(m.vix) or m.vix <= 0:
        raise DataError("市场上限或 VIX 数据无效。")
    for code in h.index:
        if not math.isclose(env.funds.loc[(day, code), "close"], h.at[code, "close"], abs_tol=1e-9):
            raise DataError("估值与市场快照收盘价不一致。")
    returns, cov, model = alloc.estimates(prices, h, limits.window)
    budgets = dict.fromkeys(h.index, 1.) if budgets is None else budgets
    caps, specs = alloc.targets(h, env, day, end.drawdown, cov, model, limits, base, budgets, custom)
    ceiling = min(caps.values())
    held = dict.fromkeys(("wish", "capped", "filtered", "target"), h.weight.to_numpy())
    plans = [_plan(name, spec, h, cash, equity, cov, limits, ceiling, cost, day)
             for name, spec in {alloc.HOLD: held, **specs}.items()]
    funds = []
    for i, code in enumerate(h.index):
        f = env.funds.loc[(day, code)]
        funds.append(dict(code=code, close=float(f.close), premium=float(f.premium),
                          restriction=PREMIUM[int(f.tier)], volatility=math.sqrt(cov[i, i]),
                          budget=float(budgets[code]/sum(budgets.values()))))
    return dict(date=str(day.date()), start=str(prices.index[-limits.window-1].date()),
                equity=equity, cash=cash, drawdown=float(end.drawdown), state=m.state,
                vix=float(m.vix), vix_date=str(m.vix_date.date()), market_limit=float(m.ceiling),
                premium_date=str(m.premium_date.date()), ceiling=ceiling, caps=caps, limits=asdict(limits),
                costs=asdict(cost), funds=funds, correlation=returns.corr().to_numpy().tolist(), plans=plans)


def stress(plan, shocks):
    """成本先从原权益扣除，再把场内价格冲击作用到模拟调仓后的持仓。"""
    if ({p["code"] for p in plan["positions"]} != set(shocks)
            or any(not math.isfinite(v) or v < -1 for v in shocks.values())):
        raise ConfigError("需为五只 ETF 指定有效的价格冲击。")
    impact = sum(p["value"]*shocks[p["code"]] for p in plan["positions"])
    return dict(impact=impact, net=impact-plan["cost"], equity=plan["equity"]+impact)
