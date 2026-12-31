"""读取本地行情和账户，独立导出历史压力报告。无网络请求和交易写入。"""
from __future__ import annotations

import argparse

from .. import assets
from ..analytics import allocation, macro as signals, stress
from ..data import closing, macro
from ..exceptions import DataError
from ..report import stress as report
from . import archive, assets_data, close_day, macro_day, rebalance_data as data, runner


def companion(day):
    path = macro.latest(runner.DEFAULT_CACHE_ROOT, day)
    if path:
        info = path.stat()
        return path, info.st_size, info.st_mtime_ns
    return None


def study(doc, snapshot, source, horizon):
    context = None
    note = ""
    if source is None:
        note = "没有估值日对应的宏观快照，仅展示 ETF 历史压力。"
    else:
        try:
            context = macro_day.read(source[0])
            if context.day != snapshot.day:
                raise DataError("快照交易日不一致。")
            if context.errors:
                note = "部分宏观指标沿用缓存或缺失，可在宏观页核对来源。"
        except close_day.ERRORS as exc:
            context = None
            note = f"宏观快照不可用，保留 ETF 历史压力。{exc}"
    return stress.scan(doc, snapshot, context, horizon=horizon, note=note)


def publish(*, personal=False, horizon=5, selected=allocation.BUDGET, condition=stress.ALL, limit=.05):
    options = data.sources()
    if not options:
        raise DataError("缺少本地 ETF 日线。请先更新五只 ETF 行情。")
    choice = max(options.values(), key=lambda item: (item.day, item.kind == data.LOCAL))
    snapshot, env = data.load_market(choice)
    book = assets.load(assets_data.database()) if personal else None
    account, prices = data.portfolio(snapshot, book, runner.DEFAULT_CACHE_ROOT)
    doc = data.calculate(choice, snapshot, env, book, account, prices)
    sample = study(doc, snapshot, companion(doc["date"]), horizon)
    result, paths = stress.detail(sample, selected, condition=condition, limit=limit)
    page, package = report.export(sample, result, paths)
    folder = archive.ROOT.parent/"stress"/doc["date"]
    stem = f"{doc['source']}_{selected}_{horizon}日_{condition}_{limit*100:g}pct"
    closing._publish(folder/(stem+".html"), page)
    closing._publish(folder/(stem+".zip"), package)
    return folder/(stem+".html"), result


def main():
    parser = argparse.ArgumentParser(description="按再平衡默认参数，离线导出历史压力测试")
    parser.add_argument("--personal", action="store_true", help="使用个人账本，默认使用示例组合")
    parser.add_argument("--horizon", type=int, choices=stress.HORIZONS, default=5)
    parser.add_argument("--plan", choices=(allocation.BASE, allocation.EQUAL, allocation.BUDGET, allocation.MINIMUM),
                        default=allocation.BUDGET)
    parser.add_argument("--condition", choices=(stress.ALL, *stress.STATES, *signals.RULES), default=stress.ALL)
    parser.add_argument("--loss-pct", type=float, default=5., help="期末亏损线，单位为百分比")
    args = parser.parse_args()
    try:
        path, result = publish(personal=args.personal, horizon=args.horizon, selected=args.plan,
                               condition=args.condition, limit=args.loss_pct/100)
    except close_day.ERRORS as exc:
        parser.exit(1, f"未能导出历史压力报告。{exc}\n")
    print(report.headline(result))
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
