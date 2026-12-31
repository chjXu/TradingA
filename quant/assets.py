"""个人流水只追加。回测、收盘跟踪和手动模拟均不读写此账本。"""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3

import pandas as pd

from .analytics.assets import statement
from .data.calendar import TradingCalendar
from .exceptions import ConfigError, DataError


@dataclass(frozen=True)
class Book:
    revision: int = 0
    opening: dict | None = None
    entries: tuple[dict, ...] = ()

    def report(self, prices, *, since=None):
        if not self.opening:
            raise ConfigError("请先设置个人账本的期初资产。")
        calendar = TradingCalendar()
        dates = calendar.sessions(self.opening["date"], prices.index[-1])
        if not dates.equals(prices.loc[self.opening["date"]:].index):
            raise DataError("开户以来的估值日线不完整，请恢复不复权行情。")
        return statement(prices, self.opening, self.entries, since=since)


def prices_for(snapshot, root: Path, *, start=None):
    """近期只使用指定快照。更早的个人估值取自同步的不复权缓存。"""
    series = {}
    for code, frame in snapshot.panel.items():
        curve = frame.close
        if start and pd.Timestamp(start) < curve.index[0]:
            path = root / "d_fqt0" / f"{code}.csv"
            if not path.is_file():
                raise DataError(f"{code} 缺少早期估值所需的不复权日线。")
            older = pd.read_csv(path, index_col="date", parse_dates=["date"], usecols=["date", "close"])
            curve = pd.concat([older.close.loc[older.index < curve.index[0]], curve])
        series[code] = curve
    prices = pd.DataFrame(series).sort_index()
    return prices.loc[:snapshot.day]


def _read(conn):
    active = []
    revision = 0
    for revision, raw in conn.execute("SELECT id, payload FROM journal ORDER BY id"):
        item = json.loads(raw)
        if item["kind"] == "undo":
            if not active:
                raise DataError("个人流水的撤销顺序异常。")
            active.pop()
        else:
            active.append(item)
    if not active:
        return Book(revision)
    if active[0]["kind"] != "opening":
        raise DataError("个人账本缺少期初记录。")
    return Book(revision, active[0], tuple(active[1:]))


def load(db: Path) -> Book:
    if not db.is_file():
        return Book()
    with closing(sqlite3.connect(db)) as conn:
        return _read(conn)


def append(db: Path, revision: int, event: dict, prices: pd.DataFrame):
    """以界面读取的版本为条件，整本重算通过才提交。撤销保留审计记录。"""
    db.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("CREATE TABLE IF NOT EXISTS journal (id INTEGER PRIMARY KEY, "
                     "created_utc TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, payload TEXT NOT NULL)")
        conn.execute("BEGIN IMMEDIATE")
        before = _read(conn)
        if before.revision != revision:
            raise ConfigError("账本刚刚已被更新，请刷新页面后再记账。")
        if before.opening is None and event["kind"] != "opening":
            raise ConfigError("请先设置期初持仓。")
        if before.opening and event["kind"] == "opening":
            raise ConfigError("已存在期初持仓。")
        if event["kind"] == "opening":
            if event["date"] not in prices.index.strftime("%Y-%m-%d"):
                raise ConfigError("请选择有收盘行情的起始日期。")
            # 未填写的持仓成本在此刻固定，后续行情修订不能改写初始成本。
            event = dict(event, costs={
                c: event.get("costs", {}).get(c, float(prices.at[pd.Timestamp(event["date"]), c]))
                for c in prices.columns if event["shares"].get(c, 0)
            })
        conn.execute("INSERT INTO journal(payload) VALUES (?)",
                     (json.dumps(event, allow_nan=False, ensure_ascii=False),))
        after = _read(conn)
        if after.opening:
            after.report(prices)
        return after
