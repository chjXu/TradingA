"""独立的宏观监测任务，复用每日任务的触发时点，不参与账户封存和交易。"""
from __future__ import annotations

import argparse
from contextlib import closing as managed
import json
import sqlite3

import pandas as pd

from .. import macro as lab
from ..analytics import macro as analysis
from ..data import closing, macro
from ..data.calendar import TradingCalendar
from . import archive, close_day, rebalance_data, runner


def root():
    return archive.ROOT.parent / "macro"


def read(path):
    snap = macro.unpack(path.read_bytes())
    if not path.name.startswith(f"{snap.day:%Y-%m-%d}_"):
        raise ValueError("宏观快照文件名与内容日期不符。")
    return snap


def brief(day):
    path = macro.latest(runner.DEFAULT_CACHE_ROOT, day)
    if not path:
        return None
    s = read(path)
    return analysis.summary(s, analysis.monitor(s, pd.DatetimeIndex([s.day])))


def links(snap, etf, window=60):
    end = min(snap.day, etf.day)
    days = TradingCalendar().sessions(end-pd.Timedelta(days=300), end)
    aligned = analysis.monitor(snap, days)
    for code, frame in etf.panel.items():
        if not frame.volume.reindex(days[-window-1:]).gt(0).all():
            raise ValueError(f"{code} 在所选区间内缺少有效成交，请检查行情或缩短窗口。")
    prices = pd.DataFrame({code: f.close for code, f in etf.panel.items()})
    return dict(snapshot=etf.key, **analysis.linkage(aligned, prices, window))


def research(snap, selected, window=60):
    etf, env = rebalance_data.load_market(selected)
    study = links(snap, etf, window)
    result, nav = lab.study(snap, etf, env)
    return dict(meta=result, nav=nav, **study)


def selected_source(snap):
    options = rebalance_data.sources(through=str(snap.day.date()))
    return max(options.values(), key=lambda s: (s.day, s.kind == rebalance_data.SEALED), default=None)


def publish(path, *, include_study=False):
    from ..report import macro as report
    snap = read(path)
    result = analysis.monitor(snap)
    doc = analysis.summary(snap, result)
    experiment = None
    if include_study:
        choice = selected_source(snap)
        if not choice:
            raise ValueError("缺少宏观快照当日或更早的 ETF 行情。")
        experiment = research(snap, choice)
    page, bundle = report.files(doc, result, experiment)
    folder = root()/doc["day"]
    stem = report.title(experiment)
    closing._publish(folder/(stem+".html"), page)
    closing._publish(folder/(stem+".zip"), bundle)
    return folder/(stem+".html"), doc


def status():
    path = root()/"last.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def complete(info):
    items = {**info["levels"], **info["background"]}
    return (not info["errors"] and not info["missing"] and items.keys() == macro.NAMES.keys()
            and all(v["valid"] for v in items.values()))


def update(*, scheduled=False, now=None):
    folder = root()
    folder.mkdir(parents=True, exist_ok=True)
    cache = runner.DEFAULT_CACHE_ROOT
    day = closing.closing_session(now)
    with managed(sqlite3.connect(folder/"worker.sqlite3", timeout=0)) as conn:
        try:
            conn.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            if exc.sqlite_errorcode != sqlite3.SQLITE_BUSY:
                raise
            return dict(status="运行中", detail="另一进程正在更新宏观数据。")
        try:
            existing = macro.latest(cache, day)
            ready = False
            if scheduled and existing:
                try:
                    ready = complete(brief(day))
                except close_day.ERRORS:
                    pass
            path = existing if ready else macro.refresh(cache, now=now)
            html, info = publish(path)
            state = ("已复核" if ready else "已更新") if complete(info) else "部分可用"
            detail = f"{info['day']} · {info['state']} · {len(info['errors'])} 个来源异常。"
        except Exception as exc:
            state, detail = "失败", f"{type(exc).__name__} · {exc}"[:800]
        log = dict(day=str(day.date()), status=state, detail=detail,
                   at=pd.Timestamp.now("Asia/Shanghai").isoformat(timespec="seconds"),
                   trigger="计划任务" if scheduled else "手动")
        closing._publish(folder/"last.json", json.dumps(log, ensure_ascii=False).encode())
        return log


def main():
    parser = argparse.ArgumentParser(description="本机宏观监测，默认只读最新快照")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--update", action="store_true", help="下载公开数据并生成简报")
    mode.add_argument("--study", action="store_true", help="离线导出 ETF 联动和风控对照")
    args = parser.parse_args()
    if args.update:
        log = update()
        print(log["status"], log["detail"])
        return int(log["status"] == "失败")
    path = macro.latest(runner.DEFAULT_CACHE_ROOT)
    if not path:
        parser.exit(1, "尚无快照，请先运行 --update。\n")
    if args.study:
        print(publish(path, include_study=True)[0])
    else:
        s = read(path)
        print(s.day.date(), s.fetched, analysis.monitor(s).daily.tail(1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
