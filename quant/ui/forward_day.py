"""前向模拟批处理。仅显式启动，日常命令不自动创建新账户。"""
from __future__ import annotations

import argparse
from datetime import datetime

from .. import closing, forward
from ..data import forward as feeds
from ..exceptions import ConfigError
from ..report import forward as report
from . import archive, close_day, runner


def ledger():
    return archive.ROOT.parent / "forward" / "rounds.sqlite3"


def update():
    return feeds.refresh(runner.DEFAULT_CACHE_ROOT, close_day.CODES)


def step(*, start=False, cash=100_000., now=None):
    day = closing.closing_session(now)
    rows = forward.history(ledger())
    if start and rows:
        raise ConfigError("已启动前向模拟，不能覆盖起点。")
    if not start and not rows:
        raise ConfigError("尚未启动。请先在前向验证页确认起点。")
    if rows and rows[-1]["date"] == str(day.date()):
        return False
    if not closing.can_freeze(day, now):
        raise ConfigError("不在收盘封存时段内，不能补造历史决策。")
    path = feeds.latest(runner.DEFAULT_CACHE_ROOT)
    content = None
    if path and path.name.startswith(f"{day:%Y-%m-%d}_"):
        try:
            cached = path.read_bytes()
            if feeds.read(cached, close_day.CODES).days[-1] == day:
                content = cached
        except close_day.ERRORS:
            # 仅替换未封存的坏缓存。已封存日期在前面返回，永不重新取数。
            content = None
    if content is None:
        content = update().read_bytes()
    forward.seal(ledger(), content, close_day.CODES,
                 parent=rows[-1]["date"] if rows else None, cash=cash, now=now)
    return True


def status():
    rows = forward.history(ledger())
    if not rows:
        print("尚无前向封存记录。")
        return
    last = rows[-1]
    print(f"前向模拟自 {rows[0]['date']} 至 {last['date']}，已封存 {len(rows)} 次。")
    for name, state in last["accounts"].items():
        print(f"{name}　权益 {state['daily'][-1]['equity']:,.2f} 元　"
              f"次日模拟委托 {len(state['orders'])} 笔")


def export():
    rows = forward.history(ledger())
    if not rows:
        raise ConfigError("没有可导出的前向记录。")
    folder = ledger().parent / f"{rows[-1]['date']}_{datetime.now():%Y%m%d%H%M%S%f}"
    package = report.bundle(rows)
    folder.mkdir(exist_ok=False)
    (folder / "前向记录.zip").write_bytes(package)
    (folder / "前向简报.md").write_text(report.brief(rows), encoding="utf-8")
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="原策略、固定国债和滚动选参共用起点的本地模拟")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--update", action="store_true", help="只更新独立快照")
    modes.add_argument("--start", type=float, metavar="CASH", help="按每组指定本金启动并封存")
    modes.add_argument("--daily", action="store_true", help="更新并封存已启动的模拟，同日幂等")
    modes.add_argument("--verify", action="store_true", help="用封存时的行情离线逐日复算")
    modes.add_argument("--export", action="store_true", help="导出前向简报和明细")
    args = parser.parse_args()
    try:
        if args.update:
            print(update())
        elif args.export:
            print(export())
        elif args.verify:
            print(f"已离线复核 {forward.verify(ledger(), close_day.CODES)} 份封存。")
        elif args.start is not None:
            step(start=True, cash=args.start)
        elif args.daily:
            step()
        status()
    except close_day.ERRORS as exc:
        parser.exit(1, f"前向模拟未完成。{exc}\n")
