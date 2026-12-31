"""工作台只读视图。日报、人工复核和个人账本分别加载，失效来源不得静默回退。"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import streamlit as st

from .. import assets, closing, forward, lifecycle
from ..analytics import lifecycle as rules
from ..analytics.environment import PREMIUM
from ..data import closing as quotes
from ..report import daily
from . import archive, assets_data, close_day, closing_panel, daily_run, forward_day, runner


def database():
    return archive.ROOT.parent / "lifecycle" / "reviews.sqlite3"


@dataclass
class Board:
    target: str
    doc: dict | None = None
    records: list = field(default_factory=list)
    events: list = field(default_factory=list)
    statuses: dict = field(default_factory=dict)
    notices: list = field(default_factory=list)
    last_run: dict | None = None
    person: dict | None = None

    @property
    def current(self):
        return self.doc is not None and self.doc["date"] == self.target

    @property
    def pending(self):
        return {n: s["task"] for n, s in self.statuses.items() if s["task"]} if self.current else {}


@st.cache_data(max_entries=4, show_spinner=False)
def _valuation(book, root, path, modified, size):
    snapshot = closing_panel._read_snapshot(path, modified, size)
    prices = assets.prices_for(snapshot, root, start=book.opening["date"])
    report = book.report(prices)
    end = report.daily.iloc[-1]
    return dict(day=str(snapshot.day.date()), equity=end.equity, cash=end.cash,
                drawdown=end.drawdown, weights=report.holdings.weight.to_dict(),
                shares=report.holdings.shares.to_dict(),
                closes=report.holdings.close.to_dict(), changes=report.daily.nav.tail(60).tolist())


def reprice(person, doc):
    """对上次已登记份额作静态重估，不推算期间流水、收益率或新的账本净值。"""
    if not doc or person["day"] >= doc["date"]:
        return None
    prices = {f["code"]: f["close"] for f in doc["funds"]}
    items = []
    for code, shares in person["shares"].items():
        if not shares:
            continue
        px = prices.get(code)
        if px is None or not math.isfinite(px) or px <= 0:
            return None
        items.append({"代码": code, "登记份额": shares, "原收盘": person["closes"][code],
                      "日报收盘": px, "估算市值": shares * px})
    if not items:
        return None
    return dict(day=doc["date"], total=person["cash"] + sum(i["估算市值"] for i in items), items=items)


def _personal(board):
    book = assets.load(assets_data.database())
    if not book.opening:
        return
    root = runner.DEFAULT_CACHE_ROOT
    paths = quotes.available(root)
    if not paths:
        board.notices.append("个人账本缺少五只 ETF 的估值快照，请在收盘决策更新。")
        return
    info = paths[0].stat()
    p = board.person = _valuation(book, root, paths[0], info.st_mtime_ns, info.st_size)
    if p["day"] != board.target:
        board.notices.append(f"个人估值截至 {p['day']}，与应到日不同。请在收盘决策更新，暂不对照持仓。")
    elif board.current:
        board.notices.extend(personal_alerts(p, board.doc))


def personal_alerts(person, doc):
    """只比较同日、同价格的已登记持仓，不计算个人委托。"""
    if person["day"] != doc["date"]:
        return []
    funds = {item["code"]: item for item in doc["funds"]}
    if any(not math.isclose(funds[c]["close"], price, abs_tol=1e-8)
           for c, price in person["closes"].items()):
        return ["个人与模拟快照收盘价不一致，暂停对照并保留各自估值。"]
    notices = []
    if person["drawdown"] <= -rules.DRAWDOWN + rules.EPS:
        notices.append(f"个人账本回撤 {person['drawdown']:.2%}，请核对资金流水与持仓风险。")
    for code, weight in person["weights"].items():
        if weight > 0 and funds[code]["limit"] != PREMIUM[0]:
            notices.append(f"个人持仓 {code} 占 {weight:.1%}，该基金触发模拟策略的溢价限制。")
    return notices


def read(*, personal=False):
    board = Board(str(closing.closing_session().date()))
    try:
        log = next((r for r in daily_run.history() if r["trigger"] != "离线重建"), None)
        board.last_run = log
        if log and log["status"] == daily_run.FAILED:
            board.notices.append(f"上次日报任务失败于「{log['stage']}」，请查看运行记录。")
    except close_day.ERRORS as exc:
        board.notices.append(f"运行日志不可用。{exc}")
    try:
        rows = forward.history(forward_day.ledger())
        if rows:
            day = rows[-1]["date"]
            if day > board.target:
                board.notices.append("最新封存日期晚于应到日，请检查本机时间。")
            elif not (daily_run.root() / day / "manifest.json").exists():
                board.notices.append(f"{day} 已封存，尚未发布完整日报，请在日报页重建。")
            else:
                doc = daily.load(daily_run.root() / day)
                anchors = lifecycle.validate(doc, rows)
                board.doc, board.records = doc, rows
                if day != board.target:
                    board.notices.append(f"日报截至 {day}，以下为历史结果。更新至 {board.target} 后才能提交复核。")
                events = lifecycle.history(database(), doc["lifecycle"]["origin"])
                lifecycle.validate_reviews(events, anchors)
                board.statuses = lifecycle.statuses(doc, events)
                board.events = events
        else:
            board.notices.append("三组模拟尚未启动。先在研究页确认共同起点，再生成日报。")
    except close_day.ERRORS as exc:
        board.notices.append(f"复核资料读取失败。{exc}")
    if personal:
        try:
            _personal(board)
        except close_day.ERRORS as exc:
            board.notices.append(f"个人估值不可用。{exc}")
    return board


def matrix(doc):
    """比较同一标的的整手模拟委托。无委托与零份额分开表示。"""
    groups = forward.GROUPS
    orders = {(o["group"], o["code"]): o for o in doc["orders"]}
    result = []
    for fund in doc["funds"]:
        code = fund["code"]
        row = {"基金": fund["name"], "代码": code}
        moves = []
        for name in groups:
            order = orders.get((name, code))
            shares = order["shares"] if order else 0
            direction = (1 if order["side"] == "buy" else -1) if shares else 0
            moves.append(direction)
            row[name] = (f"{'买' if direction > 0 else '卖'} {shares:,} 份" if direction
                         else "不足整手" if order else "—")
        if any(moves) or any((name, code) in orders for name in groups):
            row["方向"] = ("无整手" if not any(moves) else "一致" if len(set(moves)) == 1 else "有差异")
            result.append(row)
    return result
