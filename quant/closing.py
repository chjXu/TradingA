"""独立的五 ETF 收盘跟踪。只模拟已冻结的计划，不连接券商。"""
from __future__ import annotations

from contextlib import closing
from dataclasses import asdict
import json
import math
from pathlib import Path
import sqlite3

import pandas as pd

from .backtest.broker import Broker
from .backtest.order import Order
from .backtest.sizer import resolve_orders
from .data.calendar import TradingCalendar
from .data.closing import ClosingSnapshot, closing_session
from .data.portal import DataPortal
from .data.sources.memory import MemorySource
from .exceptions import ConfigError, DataError
from .portfolio.portfolio import Portfolio
from .portfolio.position import Position
from .strategy.allocation import Policy, guard, review_targets
from .strategy.base import MarketSlice

VERSION = "etf-close-raw-v1"
POLICY = Policy(80, 3, 20)


def _seed(cash, shares, prices):
    if set(shares) - set(prices) or any(type(q) is not int or q < 0 for q in shares.values()):
        raise ConfigError("初始份额须为五只 ETF 的非负整数。")
    equity = cash + sum(q * prices[c] for c, q in shares.items())
    if not math.isfinite(equity) or cash < 0 or equity <= 0:
        raise ConfigError("现金须非负，初始总资产须大于零。")
    portfolio = Portfolio(equity)
    for code, qty in shares.items():
        if qty:
            portfolio.apply_buy(code, qty, prices[code], freeze=False)
    return portfolio


def _advance(snapshot, previous, calendar):
    """只执行上次封存的具体份额。缺席日期逐日估值，不事后补造决策。"""
    if previous["version"] != VERSION or previous["policy"] != asdict(POLICY):
        raise ConfigError("跟踪版本或参数已变更，无法直接续接。")
    submitted = pd.Timestamp(previous["date"])
    first = calendar.next_session(submitted)
    days = calendar.sessions(first, snapshot.day)
    if not len(days) or any(not days.isin(f.index).all() for f in snapshot.panel.values()):
        raise DataError("缺少上一份计划之后的连续日线，无法推进模拟账户。")
    state = previous["account"]
    portfolio = Portfolio(state["initial_cash"])
    portfolio.cash = state["cash"]
    portfolio.net_cash_flow = state["net_cash_flow"]
    portfolio.realized_pnl = state["realized_pnl"]
    portfolio.total_fees = state["total_fees"]
    portfolio.positions = {code: Position(**pos) for code, pos in state["positions"].items()}
    portfolio.check_invariant()
    portfolio.settle()
    broker = Broker(portfolio, fill_field="open")
    orders = [(Order.buy if o["side"] == "buy" else Order.sell)(
        o["code"], o["shares"], previous["reason"]) for o in previous["orders"]]
    if broker.submit(orders, submitted, previous["prices"], next_session=True) != orders:
        raise ConfigError("上一份计划的份额与资金不符，已停止模拟。")
    bars = {c: f.loc[first].to_dict() for c, f in snapshot.panel.items()}
    report = broker.execute_pending(first, bars, prev_closes=previous["prices"])
    fills = {f.code: f for f in report.fills}
    executions = []
    for log in broker.order_log:
        fill = fills.get(log["code"])
        executions.append(dict(code=log["code"], date=str(first.date()), side=log["side"],
                               requested=log["requested"], filled=log["filled"], status=log["status"],
                               detail=log["detail"], price=fill.price if fill else None,
                               fees=fill.cost.explicit_total if fill else 0.,
                               slippage=fill.cost.slippage if fill else 0.))
    peak = previous["peak"]
    for day in days:
        if day != first:
            portfolio.settle()
        portfolio.mark({c: float(f.at[day, "close"]) for c, f in snapshot.panel.items()})
        peak = max(peak, portfolio.equity)
    return portfolio, peak, executions, len(days) - 1


def plan(snapshot: ClosingSnapshot, *, cash=0., shares=None, peak=0., previous=None):
    """预览本次收盘，纯内存计算。首日按输入持仓复核，之后每周首日复核。"""
    day, panel = snapshot.day, snapshot.panel
    calendar = TradingCalendar()
    codes = tuple(panel)
    prices = {c: float(f.at[day, "close"]) for c, f in panel.items()}
    seed = None
    if previous is None:
        seed = dict(cash=float(cash), shares=dict(shares or {}), peak=peak)
        portfolio = _seed(float(cash), shares or {}, prices)
        if not math.isfinite(peak) or (peak != 0 and peak < portfolio.equity - 1e-6):
            raise ConfigError("历史资产峰值不能低于当前总资产。填 0 可从本次收盘开始计峰值。")
        peak = max(portfolio.equity, peak)
        executions, missed = [], 0
    else:
        if day <= pd.Timestamp(previous["date"]) or set(previous["prices"]) != set(codes):
            raise ConfigError("已记录本日计划，或当前数据无法续接该账户。")
        portfolio, peak, executions, missed = _advance(snapshot, previous, calendar)
    portfolio.check_invariant()
    view = portfolio.view()
    portal = DataPortal(MemorySource({c: f.tail(81) for c, f in panel.items()}),
                        codes, calendar, calendar.prev_session(day, 80), day)
    ctx = MarketSlice(day, calendar.prev_session(day), portal.advance(day), view, codes, calendar)
    held = {c: view.weight(c) for c in codes}
    ref = ctx.bar(codes[0])
    dd = max(0., 1 - view.equity / peak)
    cap = guard(dd, float(ref.vix_close))
    review = previous is None or calendar.period_start(day, "W") == day
    raw = {}
    targets, strong = review_targets(ctx, POLICY, held, cap, previous["cap"] if previous else 1.,
                                     review, before_premium=raw)
    if targets is None:
        targets, reason = held, "维持持仓"
    elif cap == 0:
        reason = "回撤熔断"
    elif not review:
        reason = "风险降仓"
    elif not raw:
        positive = any(prices[c] > ctx.close(c, POLICY.days + 1).iloc[0] for c in codes)
        reason = "风险估计不足" if positive else "无正动量"
    elif not sum(targets.values()):
        reason = "全部候选受溢价限制"
    else:
        reason = "首次配置" if previous is None else "周度配置"
    intents = [Order.target_weight(c, w, reason) for c, w in targets.items() if abs(w-held[c]) > 1e-9]
    resolved = resolve_orders(intents, portfolio=portfolio, prices=prices, next_session=True)
    orders = [dict(code=o.code, side=o.side.value, shares=o.shares) for o in resolved]
    rows = []
    for code in codes:
        bar = ctx.bar(code)
        momentum = prices[code] / float(ctx.close(code, POLICY.days + 1).iloc[0]) - 1
        if not review or cap == 0:
            status = reason
        elif momentum <= 0:
            status = "动量非正"
        elif code not in raw:
            status = "排名靠后" if raw else "风险估计不足"
        elif targets[code] < raw[code] - 1e-9:
            status = "溢价限制"
        else:
            status = "入选"
        rows.append(dict(code=code, shares=view.shares(code), close=prices[code],
                         momentum=momentum, premium=float(bar.premium), rank=float(bar.premium_rank),
                         held=held[code], before=raw.get(code), target=targets[code], status=status))
    return dict(version=VERSION, policy=asdict(POLICY), date=str(day.date()), seed=seed,
                parent=previous["date"] if previous else None, snapshot=snapshot.key,
                next_date=str(calendar.next_session(day).date()), prices=prices,
                account=asdict(portfolio), equity=view.equity, peak=peak, drawdown=dd,
                cap=cap, strong=strong, vix=float(ref.vix_close), vix_date=int(ref.vix_date),
                premium_date=int(ref.premium_date), reason=reason, missed=missed,
                rows=rows, orders=orders, executions=executions)


def history(db: Path) -> list[dict]:
    if not db.is_file():
        return []
    with closing(sqlite3.connect(db)) as conn:
        return [json.loads(r[0]) for r in conn.execute("SELECT payload FROM plans ORDER BY day DESC")]


def can_freeze(day, now=None):
    stamp = pd.Timestamp.now("Asia/Shanghai") if now is None else pd.Timestamp(now)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("Asia/Shanghai").tz_localize(None)
    day = pd.Timestamp(day)
    return (day == closing_session(stamp)
            and stamp < TradingCalendar().next_session(day) + pd.Timedelta(hours=9, minutes=30))


def freeze(db: Path, record: dict, *, now=None):
    """事务内核对前一交易记录，同时运行两次也不能覆盖或重复记账。"""
    stamp = pd.Timestamp.now("Asia/Shanghai") if now is None else pd.Timestamp(now)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("Asia/Shanghai")
    if not can_freeze(record["date"], stamp):
        raise ConfigError("快照已过期或下一交易日已开盘，只可查看，不能封存。")
    payload = json.dumps(dict(record, sealed_at=stamp.isoformat(timespec="seconds")),
                         ensure_ascii=False, allow_nan=False)
    db.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("CREATE TABLE IF NOT EXISTS plans (day TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        conn.execute("BEGIN IMMEDIATE")
        latest = conn.execute("SELECT MAX(day) FROM plans").fetchone()[0]
        if latest != record["parent"] or (latest and latest >= record["date"]):
            raise ConfigError("模拟账本已更新，请重新读取。")
        conn.execute("INSERT INTO plans VALUES (?, ?)", (record["date"], payload))
