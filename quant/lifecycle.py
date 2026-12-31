"""策略研究复核记录。独立于前向模拟，人工状态永不参与计算与下单。"""
from __future__ import annotations

from contextlib import closing as managed
import json
from pathlib import Path
import sqlite3

import pandas as pd

from . import closing, forward
from .analytics import lifecycle as rules
from .data.calendar import A_SHARE_HOLIDAYS, TradingCalendar
from .exceptions import ConfigError, DataError

ACTIVE, WATCH, RESEARCH, ARCHIVED = "跟踪中", "重点观察", "重新研究", "已归档"
PERIODS = (5, 10, 20)
CALENDAR_END = max(A_SHARE_HOLIDAYS).year


def options(state):
    return (WATCH,) if state == ARCHIVED else (ACTIVE, WATCH, RESEARCH, ARCHIVED)


def next_date(day, intervals):
    date = TradingCalendar().next_session(day, intervals)
    return str(date.date()) if date.year <= CALENDAR_END else None


def earliest(doc):
    missing = rules.WINDOW - doc["lifecycle"]["clean"]
    return next_date(doc["date"], missing) if missing > 0 else doc["date"]


def validate(doc, rows):
    life = doc.get("lifecycle")
    if not life or life["version"] != rules.VERSION:
        raise DataError("本期日报缺少当前版本的生命周期记录，请在日报页离线重建。")
    anchors = dict(rules.checkpoints(rows))
    if (not rows or doc["date"] != rows[-1]["date"] or doc["digest"] != rows[-1]["digest"]
            or life["chain"] != anchors[doc["date"]] or life["origin"] != anchors[rows[0]["date"]]):
        raise DataError("本期日报与最新三组封存记录不一致，请复核前向账本并重新生成日报。")
    return anchors


def validate_reviews(events, anchors):
    states = dict.fromkeys(forward.GROUPS, ACTIVE)
    for event in reversed(events):
        name = event["name"]
        if (name not in states or event["before"] != states[name]
                or event["state"] not in options(states[name])
                or event["chain"] != anchors.get(event["date"])):
            raise DataError("历史复核与封存依据或前一状态不一致，请先核对研究档案。")
        states[name] = event["state"]


def _events(conn, origin):
    return [dict(json.loads(raw), id=number) for number, raw in conn.execute(
        "SELECT id,payload FROM reviews WHERE origin=? ORDER BY id DESC", (origin,))]


def history(db: Path, origin):
    if not db.is_file():
        return []
    with managed(sqlite3.connect(db)) as conn:
        return _events(conn, origin)


def statuses(doc, events):
    """按当前报告截止日计算待办，不将当前人工意见写入历史日报。"""
    result = {}
    opening = earliest(doc)
    for name, item in doc["lifecycle"]["groups"].items():
        last = next((e for e in events if e["name"] == name and e["date"] <= doc["date"]), None)
        state = last["state"] if last else ACTIVE
        due = last["due"] if last else None
        newer = not last or last["date"] < item["since"] or last["signal"]["phase"] != item["phase"]
        if state == ARCHIVED:
            task = None
        elif newer and item["phase"] in (rules.WATCH, rules.REVISIT):
            task = f"新提示 · {item['phase']}"
        elif due and due <= doc["date"]:
            task = "复核到期"
        elif not last and item["phase"] == rules.NORMAL:
            task = "首轮复核"
        else:
            task = None
        projected = opening if not last and item["phase"] == rules.BUILD else None
        result[name] = dict(state=state, task=task, due=due, projected=projected, revision=last["id"] if last else 0)
    return result


def record(db: Path, ledger: Path, doc, name, *, revision, state, note, period=5, now=None):
    """用提交前看到的版本追加一条意见。读取前向凭证时不改动其内容。"""
    if name not in forward.GROUPS or period not in PERIODS:
        raise ConfigError("策略或复核间隔无效。")
    if not isinstance(note, str) or not 1 <= len(note.strip()) <= 500:
        raise ConfigError("请填写 1 至 500 字复核理由。")
    if not ledger.is_file():
        raise DataError("找不到前向账本。")
    db.parent.mkdir(parents=True, exist_ok=True)
    with managed(sqlite3.connect(db)) as conn, conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS reviews(
            id INTEGER PRIMARY KEY, origin TEXT NOT NULL, name TEXT NOT NULL, payload TEXT NOT NULL)""")
        conn.execute("BEGIN IMMEDIATE")
        # 并发生成下一期时，拒绝提交旧表单。只读连接不会给前向账本建表或建文件。
        with managed(sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True)) as source:
            source.execute("BEGIN")
            rows = [json.loads(r[0]) for r in source.execute("SELECT payload FROM rounds ORDER BY day")]
            anchors = validate(doc, rows)
            day = doc["date"]
            if day != str(closing.closing_session(now).date()):
                raise ConfigError("只允许基于最近应到的收盘日报提交复核。")
            life = doc["lifecycle"]
            if rules.assess(rows) != life:
                raise DataError("策略评估与封存复算不符，请重新生成日报。")
            events = _events(conn, life["origin"])
            validate_reviews(events, anchors)
            status = statuses(doc, events)[name]
            if status["revision"] != revision:
                raise ConfigError("复核记录已更新，请刷新后再提交。")
            before = status["state"]
            if state not in options(before):
                raise ConfigError("已归档策略须先恢复到重点观察。")
            due = None
            if state != ARCHIVED:
                due = next_date(day, period)
                if not due:
                    raise ConfigError("复核日超出本地交易日历，请缩短间隔或更新日历。")
            stamp = pd.Timestamp.now("Asia/Shanghai") if now is None else pd.Timestamp(now)
            event = dict(name=name, date=day, created=stamp.isoformat(timespec="seconds"),
                         before=before, state=state, note=note.strip(), due=due, signal=life["groups"][name],
                         snapshot=doc["snapshot"], chain=life["chain"], version=life["version"])
            conn.execute("INSERT INTO reviews(origin,name,payload) VALUES(?,?,?)",
                         (life["origin"], name, json.dumps(event, ensure_ascii=False, allow_nan=False)))
            conn.commit()
            return event
