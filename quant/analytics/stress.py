"""把当前整手持仓投到相同的历史价格路径上。所有金额以调仓前权益为起点。"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from . import allocation, macro
from ..data.calendar import TradingCalendar
from ..exceptions import ConfigError, DataError


ALL = "全部区间"
STATES = ("常态", "关注", "高压")
HORIZONS = (1, 5, 10, 20)
BASE = allocation.HOLD


@dataclass
class Study:
    portfolio: dict
    horizon: int
    prices: pd.DataFrame
    amounts: pd.DataFrame
    costs: pd.Series
    timeline: pd.DataFrame
    windows: pd.DataFrame
    profits: pd.DataFrame
    filters: pd.DataFrame
    skipped: int
    fetched: str | None
    note: str


def _portfolio(doc, snap):
    if doc["snapshot"] != snap.key or doc["date"] != str(snap.day.date()):
        raise DataError("估值与历史行情版本不一致。")
    codes = [f["code"] for f in doc["funds"]]
    if len(set(codes)) != len(codes) or set(codes) != set(snap.panel):
        raise DataError("估值与行情基金清单不一致。")
    if not math.isfinite(doc["equity"]) or doc["equity"] <= 0:
        raise DataError("组合权益必须为正数。")
    prices, good = {}, {}
    for f in doc["funds"]:
        c = f["code"]
        bars = snap.panel[c]
        idx = bars.index
        if (not len(idx) or not idx.is_unique or not idx.is_monotonic_increasing
                or idx[-1] != snap.day or not idx.equals(idx.normalize())
                or not math.isclose(bars.close.iloc[-1], f["close"], abs_tol=1e-9)):
            raise DataError(f"{c} 行情日期或估值收盘价不一致。")
        prices[c] = bars.close
        good[c] = (np.isfinite(bars.volume) & (bars.volume > 0)
                   & np.isfinite(bars.close) & (bars.close > 0))
    days = TradingCalendar().sessions(max(s.index[0] for s in prices.values()), snap.day)
    valid = pd.DataFrame(good).reindex(days).eq(True).all(axis=1)
    frame = pd.DataFrame(prices).reindex(days).where(valid)
    if frame.empty or not valid.iloc[-1]:
        raise DataError("估值日缺少有效成交或收盘价格。")
    amounts, costs = {}, {}
    for plan in doc["plans"]:
        name = plan["name"]
        if plan["retry"] < 0:
            continue
        items = plan["positions"]
        values = {p["code"]: p["value"] for p in items}
        if (name in amounts or len(items) != len(codes) or set(values) != set(codes)
                or any(not math.isfinite(x) or x < 0 for x in [*values.values(), plan["cost"], plan["cash"]])
                or any(type(p["final"]) is not int or p["final"] < 0
                       or not math.isclose(p["value"], p["final"]*frame[p["code"]].iloc[-1], abs_tol=1e-6)
                       for p in items)
                or not math.isclose(sum(values.values())+plan["cash"], plan["equity"], abs_tol=1e-6)
                or not math.isclose(plan["equity"]+plan["cost"], doc["equity"], abs_tol=1e-6)):
            raise DataError(f"{name} 的份额、现金与成本未对平。")
        amounts[name], costs[name] = values, plan["cost"]
    if BASE not in amounts or costs[BASE] != 0:
        raise DataError("缺少零成本的当前持仓对照。")
    return frame, pd.DataFrame(amounts).reindex(codes), pd.Series(costs, dtype=float)


def scan(doc, snap, context=None, *, horizon=5, note=""):
    if type(horizon) is not int or horizon not in HORIZONS:
        raise ConfigError("冲击区间须为 1、5、10 或 20 个交易日。")
    prices, amounts, costs = _portfolio(doc, snap)
    if len(prices) <= horizon:
        raise DataError("行情过短，请缩短冲击区间。")
    # 区间含起点和终点。中间缺报价或停牌的窗口整体剔除，不能跨缺口。
    full = prices.notna().all(axis=1).rolling(horizon+1).sum().shift(-horizon).eq(horizon+1)
    starts = prices.index[full]
    if not len(starts):
        raise DataError("没有连续、成交有效的价格区间。")
    changes = (prices.shift(-horizon)/prices-1).loc[starts]
    profits = changes.dot(amounts).subtract(costs, axis=1)
    timeline = pd.DataFrame(dict(state=macro.UNAVAILABLE, triggers=""), index=prices.index)
    filters = pd.DataFrame({ALL: True}, index=starts)
    if context is not None:
        if context.day != snap.day:
            raise DataError("宏观快照和 ETF 估值日不同。")
        # 即使冲击发生在中途，也只能用起点收盘已知的信息分组。
        signals = macro.monitor(context, prices.index)
        timeline["state"] = signals.daily.state
        timeline["triggers"] = ["、".join(row.index[row.eq(1)]) for _, row in signals.flags.iterrows()]
        for state in STATES:
            filters[state] = signals.daily.state.loc[starts].eq(state)
        for label, flag in signals.flags.items():
            filters[label] = flag.loc[starts].eq(1)
    windows = timeline.loc[starts].copy()
    windows["end"] = prices.index.to_series().shift(-horizon).loc[starts]
    return Study(doc, horizon, prices, amounts, costs, timeline, windows, profits, filters,
                 len(prices)-horizon-len(starts), context.fetched if context else None, note)


def ordered(study, condition=ALL, by=BASE):
    if condition not in study.filters or by not in study.profits:
        raise ConfigError("当前行情没有所选宏观条件或配置方案。")
    return study.profits.loc[study.filters[condition], by].sort_values(kind="stable").index


def distinct(study, starts, count=5):
    """按损益顺序选取互不重叠的收益区间。相邻区间可以共用边界收盘价。"""
    picked = []
    for start in starts:
        end = study.windows.at[start, "end"]
        if all(start >= study.windows.at[d, "end"] or end <= d for d in picked):
            picked.append(start)
            if len(picked) == count:
                break
    return picked


def _groups(study, selected, threshold):
    """固定整个有效样本。状态互斥，单项信号可以同时触发。"""
    if not study.fetched:
        return []
    filters = study.filters.copy()
    filters.insert(1+len(STATES), macro.UNAVAILABLE, study.windows.state.eq(macro.UNAVAILABLE))
    rows = []
    for label, mask in filters.items():
        base = study.profits.loc[mask, BASE]
        active = study.profits.loc[mask, selected]
        rows.append(dict(label=label, samples=len(base),
                         base_count=int((base <= -threshold+1e-8).sum()),
                         active_count=int((active <= -threshold+1e-8).sum()),
                         base_worst=float(base.min()) if len(base) else None,
                         active_worst=float(active.min()) if len(active) else None))
    return rows


def _sampling(day, values, selected):
    base = values[BASE]
    active = values[selected]
    if base.nunique() == 1 and active.nunique() == 1:
        return "所有区间损益相同"
    if base.nunique() > 1 and base[day] == base.min():
        return "当前持仓最差区间"
    if active.nunique() > 1 and active[day] == active.min():
        return "所选方案最差区间"
    return "指定区间"


def detail(study, selected, *, condition=ALL, start=None, limit=.05):
    if selected not in study.profits or not 0 < limit <= 1:
        raise ConfigError("请选择可用的方案与有效的亏损线。")
    order = ordered(study, condition)
    if order.empty:
        raise DataError("该条件下没有完整样本，请选择其他条件。")
    day = order[0] if start is None else pd.Timestamp(start)
    if day not in order:
        raise DataError("所选区间不在当前样本内。")
    end = study.windows.at[day, "end"]
    portfolio = study.portfolio
    equity = portfolio["equity"]
    threshold = equity*limit
    pnl = study.profits.loc[order]
    plans = []
    tail = math.ceil(len(order)/20) if len(order) >= 20 else 0
    for name, values in pnl.items():
        plans.append(dict(name=name, selected=float(values[day]), delta=float(values[day]-pnl.at[day, BASE]),
                          worst=float(values.min()), worst_start=str(values.idxmin().date()),
                          tail=float(values.nsmallest(tail).mean()) if tail else None,
                          breaches=int((values <= -threshold+1e-8).sum()), cost=float(study.costs[name]),
                          invested=float(study.amounts[name].sum())))
    moves = study.prices.loc[day:end]/study.prices.loc[day]-1
    paths = moves.dot(study.amounts).subtract(study.costs, axis=1)
    impacts = study.amounts.mul(moves.iloc[-1], axis=0)
    before, after = study.amounts[BASE].sum(), study.amounts[selected].sum()
    # 沿用当前持仓的内部配比，仅改变投入金额。起点全现金时把新增敞口全部归为仓位变化。
    reference = impacts[BASE].sum()/before if before else 0.
    size = (after-before)*reference if before else impacts[selected].sum()
    mix = impacts[selected].sum()-impacts[BASE].sum()-size
    cost = study.costs[selected]
    delta = pnl.at[day, selected]-pnl.at[day, BASE]
    if (not np.allclose(paths.iloc[-1], pnl.loc[day], rtol=1e-10, atol=1e-6)
            or not math.isclose(size+mix-cost, delta, abs_tol=1e-6)):
        raise DataError("区间路径、归因和期末损益未对平。")
    funds = [dict(code=f["code"], name=f["name"], move=float(moves.at[end, f["code"]]),
                  held=float(impacts.at[f["code"], BASE]), active=float(impacts.at[f["code"], selected]))
             for f in portfolio["funds"]]
    result = dict(source=portfolio["source"], date=portfolio["date"], market=portfolio["market"],
                  asof=portfolio["asof"], limits=portfolio["limits"], costs=portfolio["costs"],
                  sampling=_sampling(day, pnl, selected),
                  snapshot=portfolio["snapshot"], fetched=portfolio["fetched"], entry=portfolio["entry"],
                  revision=portfolio["revision"], equity=equity, horizon=study.horizon,
                  sample_start=str(study.prices.index[0].date()), samples=len(order), total=len(study.windows),
                  skipped=study.skipped, context=study.fetched, note=study.note, condition=condition,
                  unknown=int(study.windows.state.eq(macro.UNAVAILABLE).sum()), tail=tail,
                  limit=limit, threshold=threshold, selected=selected, start=str(day.date()), end=str(end.date()),
                  state=study.windows.at[day, "state"], triggers=study.windows.at[day, "triggers"],
                  plans=plans, funds=funds, groups=_groups(study, selected, threshold),
                  size=float(size), mix=float(mix), cost=float(cost),
                  delta=float(delta), held=float(pnl.at[day, BASE]), active=float(pnl.at[day, selected]),
                  omitted=[p["name"] for p in portfolio["plans"] if p["retry"] < 0])
    return result, paths
