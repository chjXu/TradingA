"""同日起步的三组前向模拟。每次只执行前一份已封存订单，不用新数据改写历史。"""
from __future__ import annotations

from contextlib import closing as connect_scope
from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path
import sqlite3

import pandas as pd

from . import closing, optimization as opt
from .backtest.broker import Broker
from .backtest.order import Order
from .backtest.sizer import resolve_orders
from .data import forward as feeds, treasury
from .data.calendar import TradingCalendar
from .data.portal import DataPortal
from .exceptions import ConfigError, DataError
from .portfolio.portfolio import Portfolio
from .portfolio.position import Position
from .strategy.base import MarketSlice

VERSION = "forward-v1"
DEFENCE = "固定国债防御"
GROUPS = (opt.BASE, DEFENCE, opt.ROLLING)
TRAIN, INTERVAL = 120, 30


def _restore(state):
    p = Portfolio(state["initial_cash"])
    for field in ("cash", "net_cash_flow", "realized_pnl", "total_fees", "receivable"):
        setattr(p, field, state[field])
    p.positions = {c: Position(**pos) for c, pos in state["positions"].items()}
    p.check_invariant()
    return p


def _settle(p, last, submitted, prices, frames, days, pending):
    p.settle()
    broker = Broker(p, fill_field="open")
    orders = [(Order.buy if o["side"] == "buy" else Order.sell)(
        o["code"], o["shares"], last["reason"]) for o in last["orders"]]
    if broker.submit(orders, submitted, prices, next_session=True) != orders:
        raise DataError("已封存份额与账户资金不符。")
    peak, fills, daily = last["peak"], [], []
    for date in days:
        day = str(date.date())
        bars = {c: f.loc[date].to_dict() for c, f in frames.items()}
        bond = bars[treasury.CODE]
        dividend = 0.
        if bond["cash_dividend"] > 0:
            pay = str(pd.to_datetime(int(bond["dividend_pay_date"]), format="%Y%m%d").date())
            dividend = p.accrue_dividend(treasury.CODE, bond["cash_dividend"])
            if dividend:
                pending[pay] = pending.get(pay, 0.) + dividend
        paid = pending.pop(day, 0.)
        if paid:
            p.pay_dividend(paid)
        cost = 0.
        if date == days[0]:
            report = broker.execute_pending(date, bars, prev_closes=prices)
            executed = {f.code: f for f in report.fills}
            for entry in broker.order_log:
                fill = executed.get(entry["code"])
                fees = fill.cost.explicit_total if fill else 0.
                slippage = fill.cost.slippage if fill else 0.
                fills.append(dict(date=day, code=entry["code"], side=entry["side"],
                                  requested=entry["requested"], filled=entry["filled"],
                                  status=entry["status"], detail=entry["detail"],
                                  price=fill.price if fill else None, fees=fees, slippage=slippage))
                cost += fees + slippage
        p.mark({c: bar["close"] for c, bar in bars.items()})
        peak = max(peak, p.equity)
        p.check_invariant()
        daily.append(dict(date=day, equity=p.equity, cash=p.cash, receivable=p.receivable,
                          drawdown=p.equity/peak-1, cost=cost, dividend=dividend, paid=paid,
                          bond_weight=p.view().weight(treasury.CODE), decision=date == days[-1]))
        if date != days[-1]:
            p.settle()
    return peak, fills, daily


def _account(sample, parameter, cash, previous, group, ctx_data):
    day, cal, frames, history, prices, days = ctx_data
    submitted = None
    if previous:
        submitted = pd.Timestamp(previous["date"])
        last = previous["accounts"][group]
        p = _restore(last["portfolio"])
        pending = dict(last["pending"])
        peak, executions, daily = _settle(p, last, submitted, previous["prices"], frames, days, pending)
    else:
        p = Portfolio(cash)
        peak, executions, pending = cash, [], {}
        daily = [dict(date=str(day.date()), equity=cash, cash=cash, receivable=0.,
                      drawdown=0., cost=0., dividend=0., paid=0., bond_weight=0., decision=True)]
    if not math.isclose(p.receivable, sum(pending.values()), abs_tol=1e-7):
        raise DataError("国债应收红利与待到账记录不符。")
    model = opt.ScheduledReplay(sample, {day: parameter})
    model.active, model.peak, model.signals = parameter, peak, {}
    model.previous = last["guard"] if previous else 1.
    ctx = MarketSlice(day, submitted, history, p.view(), model.codes, cal)
    intents = model.on_bar(ctx)
    signal = model.signals.get(day)
    resolved = resolve_orders(intents, portfolio=p, prices=prices, next_session=True)
    orders = [dict(code=o.code, side=o.side.value, shares=o.shares) for o in resolved]
    return dict(parameter=asdict(parameter), peak=peak, guard=model.previous,
                reason=signal["reason"] if signal else "维持持仓",
                targets={c: signal[c] for c in model.codes} if signal else None,
                weights={c: ctx.weight(c) for c in model.codes}, orders=orders,
                executions=executions, daily=daily, pending=pending, portfolio=asdict(p))


def plan(sample: opt.Sample, previous=None, *, cash=100_000.):
    cal = TradingCalendar()
    day = sample.days[-1]
    if not sample.bonds:
        raise DataError("缺少国债快照。")
    if previous:
        if previous["version"] != VERSION or previous["experiment"] != opt.VERSION:
            raise ConfigError("前向策略版本不一致，无法续接。")
        parent = pd.Timestamp(previous["date"])
        if day <= parent or set(previous["prices"]) != {*sample.codes, treasury.CODE}:
            raise ConfigError("快照日期或标的无法续接前向记录。")
        cash = previous["cash"]
        days = cal.sessions(cal.next_session(parent), day)
        due = len(cal.sessions(previous["trained"], day)) - 1 >= INTERVAL
    else:
        if not math.isfinite(cash) or cash <= 0:
            raise ConfigError("各组期初现金须为正且有限。")
        days, due = pd.DatetimeIndex([day]), True
    scores = []
    if due:
        if len(sample.days) < TRAIN:
            raise DataError(f"本轮训练需要 {TRAIN} 个连续观察日，仅有 {len(sample.days)} 日。请核对本地预热缓存。")
        winner, trials = opt.fit_window(sample, sample.days[-TRAIN:], cash)
        for candidate, row in trials.items():
            scores.append(dict(**asdict(candidate), chosen=winner == candidate,
                               **{k: v for k, v in row.items() if k != "run_id"}))
        trained = str(day.date())
    else:
        trained = previous["trained"]
        winner = opt.Candidate(**previous["accounts"][opt.ROLLING]["parameter"])
    codes = (*sample.codes, treasury.CODE)
    frames = sample.source.get_panel(codes, start=days[0], end=day)
    if any(not f.index.equals(days) or (f.volume <= 0).any() for f in frames.values()):
        raise DataError("封存间隔内缺少有效日线，不能推进账户。")
    prices = {c: float(f.close.iloc[-1]) for c, f in frames.items()}
    portal = DataPortal(sample.source, codes, cal, cal.prev_session(day, closing.POLICY.days), day)
    ctx_data = (day, cal, frames, portal.advance(day), prices, days)
    parameters = (opt.ORIGINAL, opt.Candidate(0, 100), winner)
    accounts = {name: _account(sample, param, cash, previous, name, ctx_data)
                for name, param in zip(GROUPS, parameters)}
    return dict(version=VERSION, experiment=opt.VERSION, date=str(day.date()), snapshot=sample.snapshot,
                parent=previous["date"] if previous else None, next_date=str(cal.next_session(day).date()),
                cash=cash, missed=len(days)-1, prices=prices, trained=trained, trials=scores, accounts=accounts)


def history(db: Path):
    if not db.is_file():
        return []
    with connect_scope(sqlite3.connect(db)) as conn:
        return [json.loads(row[0]) for row in conn.execute("SELECT payload FROM rounds ORDER BY day")]


def evidence(db: Path, day: str, codes):
    """按指定封存日截断历史，核对该期原始凭证并复算。无需外部行情缓存。"""
    if not db.is_file():
        raise DataError("尚未启动前向模拟。")
    with connect_scope(sqlite3.connect(db)) as conn:
        records = []
        for date, payload in conn.execute(
                "SELECT day,payload FROM rounds WHERE day<=? ORDER BY day", (day,)):
            row = json.loads(payload)
            if (date != row["date"] or row["parent"] != (records[-1]["date"] if records else None)
                    or not closing.can_freeze(date, row["sealed_at"])):
                raise DataError(f"{date} 前向封存日期或顺序不一致。")
            records.append(row)
        if not records or records[-1]["date"] != day:
            raise DataError(f"{day} 没有封存记录，不能生成当日日报。")
        raw = conn.execute("SELECT data FROM rounds WHERE day=?", (day,)).fetchone()[0]
    sample, env, meta = feeds.unpack(raw, codes)
    _check(day, records[-1], raw, sample, records[-2] if len(records) > 1 else None)
    return records, env, meta, sample


def seal(db, content, codes, *, parent, cash=100_000., now=None):
    """交易日和父记录双重锁定。三账户与其行情只生成一条原子记录。"""
    rows = history(db)
    previous = rows[-1] if rows else None
    if parent != (previous["date"] if previous else None):
        raise ConfigError("前向记录已更新，请刷新。")
    sample = feeds.read(content, codes)
    if not closing.can_freeze(sample.days[-1], now):
        raise ConfigError("只允许在本次收盘后、下一交易日开盘前封存。")
    result = plan(sample, previous, cash=cash)
    stamp = pd.Timestamp.now("Asia/Shanghai") if now is None else pd.Timestamp(now)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("Asia/Shanghai")
    if not closing.can_freeze(result["date"], stamp):
        raise ConfigError("计算期间已过封存时限。")
    result.update(sealed_at=stamp.isoformat(timespec="seconds"), digest=sha256(content).hexdigest())
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False)
    db.parent.mkdir(parents=True, exist_ok=True)
    with connect_scope(sqlite3.connect(db)) as conn, conn:
        conn.execute("CREATE TABLE IF NOT EXISTS rounds (day TEXT PRIMARY KEY, payload TEXT, data BLOB)")
        conn.execute("BEGIN IMMEDIATE")
        if conn.execute("SELECT MAX(day) FROM rounds").fetchone()[0] != parent:
            raise ConfigError("其他会话已封存，请刷新。")
        conn.execute("INSERT INTO rounds VALUES (?, ?, ?)", (result["date"], payload, content))
    return result


def _check(day, row, data, sample, previous):
    result = plan(sample, previous, cash=row["cash"])
    result.update(sealed_at=row["sealed_at"], digest=sha256(data).hexdigest())
    if row != result:
        raise DataError(f"{day} 行情或前向复算结果不一致。")


def verify(db, codes):
    if not db.is_file():
        return 0
    count, previous = 0, None
    with connect_scope(sqlite3.connect(db)) as conn:
        for day, payload, data in conn.execute("SELECT day,payload,data FROM rounds ORDER BY day"):
            row = json.loads(payload)
            if day != row["date"] or not closing.can_freeze(day, row["sealed_at"]):
                raise DataError(f"{day} 封存日期或时间异常。")
            _check(day, row, data, feeds.read(data, codes), previous)
            count += 1
            previous = row
    return count
