"""从截至当期的封存凭证构造研究日报。任何提示都不改变收盘策略。"""
from __future__ import annotations

import math

from .. import forward
from ..data import treasury
from ..data.calendar import TradingCalendar
from ..exceptions import DataError
from .environment import PREMIUM
from . import lifecycle
from .lifecycle import WINDOW, UNDERPERFORM, LOSS, DRAWDOWN

PRICE_MOVE = .08
FORMAT = 1


def _accounts(records, alert):
    last = records[-1]
    groups, orders, executions = [], [], []
    for name in forward.GROUPS:
        a = last["accounts"][name]
        path = [d for r in records for d in r["accounts"][name]["daily"]]
        current = path[-1]
        equity = current["equity"]
        daily = equity/path[-2]["equity"] - 1 if len(path) > 1 else None
        if not math.isclose(sum(a["weights"].values())*equity + current["cash"] +
                            current["receivable"], equity, abs_tol=1e-5):
            raise DataError(f"{name} 市值、现金和应收无法与权益对账。")
        recent = None
        # 区间首日的持仓取决于前一收盘的决策，起点也须有封存。
        if len(path) > WINDOW and all(d["decision"] for d in path[-WINDOW-1:]):
            recent = equity/path[-WINDOW-1]["equity"] - 1
        if daily is not None and daily <= -LOSS + 1e-12:
            alert("预警", name, f"当日收益 {daily:+.2%}，达到单日亏损观察线。")
        if current["drawdown"] <= -DRAWDOWN + 1e-12:
            alert("预警", name, f"当前回撤 {current['drawdown']:.2%}，请核对降仓规则。")
        if a["guard"] == 0:
            alert("预警", name, "已触发回撤熔断，目标退回现金。")
        short = [o for o in a["executions"] if o["filled"] < o["requested"]]
        if short:
            alert("关注", name, f"{len(short)} 笔有申报份额的订单未完全成交，请核对实际持仓。")
        groups.append(dict(name=name, equity=equity, daily=daily, total=equity/last["cash"]-1,
                           recent=recent, drawdown=current["drawdown"], cash=current["cash"],
                           receivable=current["receivable"], cost=current["cost"],
                           equity_weight=sum(a["weights"].values())-current["bond_weight"],
                           bond_weight=current["bond_weight"], reason=a["reason"],
                           paid=current["paid"], dividend=current["dividend"],
                           actions=sum(o["shares"] > 0 for o in a["orders"])))
        for order in a["orders"]:
            code = order["code"]
            orders.append(dict(group=name, **order, held=a["weights"][code],
                               target=a["targets"][code], close=last["prices"][code]))
        executions.extend(dict(group=name, **o) for o in a["executions"])
    comparisons = []
    for i, j in ((1, 0), (2, 0), (2, 1)):
        a, b = groups[i], groups[j]
        diff = None
        if a["recent"] is not None and b["recent"] is not None:
            diff = a["recent"] - b["recent"]
            if diff <= -UNDERPERFORM + 1e-12:
                alert("预警", a["name"], f"近 {WINDOW} 日落后{b['name']} {-100*diff:.2f} 个百分点。")
        comparisons.append(dict(group=a["name"], control=b["name"], recent=diff,
                                cumulative=a["total"] - b["total"]))
    return groups, orders, executions, comparisons


def build(records, env, meta, sample, names):
    last = records[-1]
    day = sample.days[-1]
    if not (str(day.date()) == last["date"] == meta["day"] and meta["key"] == last["snapshot"]):
        raise DataError("日报与前向凭证日期或来源不一致。")
    warnings = []

    def alert(level, subject, detail):
        warnings.append(dict(level=level, subject=subject, detail=detail))

    if last["missed"]:
        alert("预警", "决策缺口", f"漏封 {last['missed']} 个交易日。缺席日只结算和估值，未补做决策。")
    market = env.daily.loc[day]
    if market.vix_cap < 1:
        alert("关注", "波动风险", f"VIX {market.vix:.2f}，权益上限收紧至 {market.vix_cap:.0%}。")
    calendar = TradingCalendar()
    prev = calendar.prev_session(day)
    funds = []
    for code in (*sample.codes, treasury.CODE):
        f = sample.source.get_bars(code)
        px = float(f.at[day, "close"])
        if not math.isclose(px, last["prices"][code], abs_tol=1e-9):
            raise DataError(f"{code} 封存价与快照不一致。")
        change = px / float(f.at[prev, "close"]) - 1
        if abs(change) >= PRICE_MOVE - 1e-12:
            alert("关注", code, f"不复权日涨跌 {change:+.2%}，请核对行情或除息。")
        if len(records) > 1:
            prior = records[-2]
            if prior["date"] in f.index and not math.isclose(
                    f.at[prior["date"], "close"], prior["prices"][code], abs_tol=1e-8):
                alert("关注", code, f"行情源修订了 {prior['date']} 收盘价，前次封存仍保留原值。")
        item = dict(code=code, name=names.get(code, code), close=px, change=change)
        if code != treasury.CODE:
            row = env.funds.loc[(day, code)]
            item.update(momentum=float(row.momentum), premium=float(row.premium),
                        rank=float(row.premium_rank), limit=PREMIUM[int(row.tier)],
                        candidate=bool(row.candidate))
            if row.blocked:
                alert("关注", f"{code} 溢价限制", f"动量入围，{market.premium_date:%m-%d} 溢价 "
                      f"{row.premium:.2%}，历史分位 {row.premium_rank:.1%}。原规则为{item['limit']}。")
        funds.append(item)
    accounts, orders, executions, comparisons = _accounts(records, alert)
    watch = sum(a["level"] == "预警" for a in warnings)
    return dict(format=FORMAT, date=last["date"], next_date=last["next_date"],
                snapshot=last["snapshot"], digest=last["digest"], fetched=meta["fetched"],
                sealed_at=last["sealed_at"], inception=records[0]["date"], cash=last["cash"],
                sessions=sum(len(r["accounts"][forward.GROUPS[0]]["daily"]) for r in records)-1,
                missed=last["missed"], trained=last["trained"], retrained=bool(last["trials"]),
                parameter=last["accounts"][forward.GROUPS[2]]["parameter"],
                market=dict(state=market.state, strong=int(market.strong), vix=float(market.vix),
                            vix_date=str(market.vix_date.date()), premium_date=str(market.premium_date.date()),
                            ceiling=float(market.ceiling), candidates=int(market.candidates),
                            blocked=int(market.blocked)), funds=funds, accounts=accounts,
                comparisons=comparisons, orders=orders, executions=executions,
                lifecycle=lifecycle.assess(records),
                alerts=sorted(warnings, key=lambda w: w["level"] != "预警"), warning_count=watch,
                rules=dict(window=WINDOW, underperform=UNDERPERFORM, loss=LOSS,
                           drawdown=DRAWDOWN, price_move=PRICE_MOVE))
