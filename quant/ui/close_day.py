"""收盘批处理入口。python -m quant.ui.close_day --daily"""
from __future__ import annotations

import argparse
import sqlite3
from zipfile import BadZipFile

from .. import closing
from ..data import closing as quotes
from ..exceptions import DataError, QuantError
from . import archive, presets, runner

CODES = presets.ASSET_DEFAULT_CODES["ETF"]
ERRORS = (QuantError, OSError, ValueError, KeyError, TypeError, IndexError,
          AttributeError, OverflowError, BadZipFile, sqlite3.Error)


def ledger():
    return archive.ROOT.parent / "closing" / "track.sqlite3"


def update():
    return quotes.refresh(runner.DEFAULT_CACHE_ROOT, CODES)


def latest():
    paths = quotes.available(runner.DEFAULT_CACHE_ROOT)
    return quotes.load(paths[0], CODES) if paths else None


def auto_step():
    """已完成时不重复下载。次日开盘后不再补封前日计划。"""
    day = quotes.closing_session()
    if not closing.can_freeze(day):
        return False
    records = closing.history(ledger())
    if records and records[0]["date"] == str(day.date()):
        return False
    snapshot = latest()
    if snapshot and snapshot.day == day:
        if not records:
            return False
    else:
        snapshot = update()
    if records:
        closing.freeze(ledger(), closing.plan(snapshot, previous=records[0]))
    return True


def verify():
    """从首日原始输入开始重放，全程禁用下载，不接受替换快照。"""
    paths = {p.stem: p for p in quotes.available(runner.DEFAULT_CACHE_ROOT)}
    records = closing.history(ledger())
    previous = None
    for record in reversed(records):
        key = record["snapshot"]
        day = record["date"]
        if key not in paths:
            raise DataError(f"{day} 原快照缺失，无法复核。")
        if not closing.can_freeze(day, record["sealed_at"]):
            raise DataError(f"{day} 封存时间异常。")
        snapshot = quotes.load(paths[key], CODES)
        computed = closing.plan(snapshot, previous=previous, **(record["seed"] or {}))
        if {**computed, "sealed_at": record["sealed_at"]} != record:
            raise DataError(f"{day} 复核结果不一致，已停止。请检查快照、跟踪版本和账本。")
        previous = computed
    return len(records)


def run(*, daily=False, refresh=False):
    if daily:
        auto_step()
    snapshot = update() if refresh else latest()
    if snapshot is None:
        print("尚无收盘快照。运行 --update 或在「总览 → 收盘决策」更新。")
        return
    print(f"收盘 {snapshot.day.date()} · 不复权 · {snapshot.key}")
    for c, frame in snapshot.panel.items():
        print(f"{c}  {snapshot.sources[c]}  {len(frame)} 根  "
              f"溢价观测 {int(frame.premium_date.iloc[-1])}  VIX {int(frame.vix_date.iloc[-1])}")
    records = closing.history(ledger())
    if not records:
        print("尚未启动独立模拟跟踪。可在工作台录入初始持仓。")
        return
    previous = records[0]
    print(f"最近封存 {previous['date']} · {previous['reason']} · "
          f"{len(previous['orders'])} 笔模拟委托 · 跳过 {previous['missed']} 个决策日")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="默认只读本地收盘状态。")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--update", action="store_true", help="只更新行情，不推进模拟账户")
    mode.add_argument("--daily", action="store_true", help="更新行情并推进已经启动的独立跟踪")
    mode.add_argument("--verify", action="store_true", help="按原始快照离线复核全部跟踪记录")
    args = parser.parse_args()
    try:
        if args.verify:
            count = verify()
            print(f"已复核 {count} 份计划，结果一致。" if count else "尚无已封存计划。")
        else:
            run(daily=args.daily, refresh=args.update)
    except ERRORS as exc:
        parser.exit(1, f"收盘处理未完成。{exc}\n")
