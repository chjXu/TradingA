"""收盘自动任务。python -m quant.ui.daily_run，工作台、计划任务使用同一入口。"""
from __future__ import annotations

import argparse
from contextlib import closing as managed
from datetime import date
import sqlite3

import pandas as pd

from .. import closing, forward
from ..analytics import daily
from ..exceptions import DataError
from ..report import daily as report
from . import archive, close_day, forward_day, presets

RUNNING, DONE, EXISTS, FAILED = "运行中", "已生成", "已完成", "失败"
BUSY, IDLE, MISSING = "正在执行", "等待收盘", "未启动"


def root():
    return archive.ROOT.parent / "daily"


def _stamp():
    return pd.Timestamp.now("Asia/Shanghai").isoformat(timespec="seconds")


def history(limit=60):
    path = root() / "runs.sqlite3"
    if not path.is_file():
        return []
    with managed(sqlite3.connect(path)) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(row) for row in conn.execute("SELECT * FROM runs ORDER BY id DESC LIMIT ?", (limit,))]


def dates():
    return sorted((p.parent.name for p in root().glob("????-??-??/manifest.json")), reverse=True)


def _execute(day, *, rebuild, now, stage):
    db = forward_day.ledger()
    rows = forward.history(db)
    if not rows:
        return MISSING, "请先在「研究 → 前向验证」确认三组模拟起点。定时任务不会创建账户。"
    advanced = False
    if not rebuild and rows[-1]["date"] != day:
        if rows[-1]["date"] > day:
            raise DataError("当前时钟早于最新封存日期，请检查本机时间。")
        if not closing.can_freeze(day, now):
            return IDLE, "上一期封存时限已过。等待下次收盘，不补造历史决策。"
        stage("复核上期")
        forward.evidence(db, rows[-1]["date"], close_day.CODES)
        stage("更新六只 ETF 与封存")
        # 页面和计划任务可能同时推进，父记录检查是最后一道互斥保护。
        try:
            advanced = forward_day.step(now=now)
        except close_day.ERRORS:
            if forward.history(db)[-1]["date"] != day:
                raise
    stage("复核本期")
    records, env, meta, sample = forward.evidence(db, day, close_day.CODES)
    stage("生成日报")
    doc = daily.build(records, env, meta, sample, presets.ASSET_DEFAULT_NAMES)
    if not rebuild:
        try:
            if report.load(root() / day) == doc:
                return EXISTS, "已复核当期封存和日报，无需重复生成。"
        except (OSError, ValueError, KeyError, TypeError):
            pass
    report.publish(root(), doc)
    if report.load(root() / day) != doc:
        raise DataError("日报发布后重新读取不一致。")
    action = "已推进三组模拟" if advanced else "使用已封存凭证"
    return DONE, f"{action}。{doc['warning_count']} 项预警，{len(doc['alerts'])-doc['warning_count']} 项关注。"


def run(*, trigger="命令行", report_day=None, now=None):
    """跨进程独占，进程退出自动解锁。单独的日志库允许页面读取进度。"""
    folder = root()
    folder.mkdir(parents=True, exist_ok=True)
    with managed(sqlite3.connect(folder / "worker.sqlite3", timeout=0)) as lock:
        try:
            lock.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            if exc.sqlite_errorcode != sqlite3.SQLITE_BUSY:
                raise
            return dict(status=BUSY, detail="另一进程正在处理日报，请稍后查看运行记录。")
        with managed(sqlite3.connect(folder / "runs.sqlite3", isolation_level=None)) as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS runs(
                id INTEGER PRIMARY KEY, started TEXT, ended TEXT, trigger TEXT, day TEXT,
                status TEXT, stage TEXT, detail TEXT)""")
            conn.execute("UPDATE runs SET ended=?, status=?, detail=? WHERE status=?",
                         (_stamp(), FAILED, "上次进程中断，未报告完成。", RUNNING))
            job = conn.execute("INSERT INTO runs(started,trigger,status,stage) VALUES(?,?,?,?)",
                               (_stamp(), trigger, RUNNING, "检查交易日")).lastrowid

            def stage(label):
                conn.execute("UPDATE runs SET stage=? WHERE id=?", (label, job))

            try:
                day = (date.fromisoformat(report_day).isoformat() if report_day is not None
                       else str(closing.closing_session(now).date()))
                conn.execute("UPDATE runs SET day=? WHERE id=?", (day, job))
                status, detail = _execute(day, rebuild=report_day is not None, now=now, stage=stage)
            except Exception as exc:
                # 调度进程没有前台控制台。失败必须持久化且返回非零退出码。
                status, detail = FAILED, f"{type(exc).__name__} · {exc}"[:1500]
            conn.execute("UPDATE runs SET ended=?,status=?,detail=? WHERE id=?",
                         (_stamp(), status, detail, job))
            conn.row_factory = sqlite3.Row
            return dict(conn.execute("SELECT * FROM runs WHERE id=?", (job,)).fetchone())


def main():
    parser = argparse.ArgumentParser(description="基于三组前向封存生成投资研究日报")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--scheduled", action="store_true", help="由本机计划任务调用")
    mode.add_argument("--report", metavar="YYYY-MM-DD", help="只用指定日期的封存离线重建日报")
    mode.add_argument("--status", action="store_true", help="只读最近运行记录")
    args = parser.parse_args()
    if args.status:
        for row in history(10):
            print(row["started"], row["day"], row["trigger"], row["status"], row["stage"], row["detail"])
        return 0
    result = run(trigger="计划任务" if args.scheduled else "离线重建" if args.report else "命令行",
                 report_day=args.report)
    if args.scheduled and result["status"] != BUSY:
        # 先完成主账本和日报，独立的数据源故障不应影响封存或重试时重复成交。
        from . import macro_day
        macro_day.update(scheduled=True)
    if not args.scheduled:
        print(result["status"], result["detail"])
        if result["status"] in (DONE, EXISTS):
            print(root() / result["day"] / "投资研究日报.html")
    return int(result["status"] in (FAILED, MISSING))


if __name__ == "__main__":
    raise SystemExit(main())
