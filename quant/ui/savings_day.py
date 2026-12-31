"""离线定投研究与规划导出。默认从零资产演示，不读取个人账本。"""
from __future__ import annotations

import argparse

from .. import savings
from ..analytics import wealth
from ..data import closing
from ..report import savings as report
from . import archive, close_day, presets, valuation_day


def _publish(folder, name, content):
    page, package = content
    closing._publish(folder/(name+".html"), page)
    closing._publish(folder/(name+".zip"), package)
    return folder/(name+".html")


def goal(plan):
    return _publish(archive.ROOT.parent/"savings"/"planning", "长期财富规划",
                    report.goal_export(wealth.project(plan)))


def history(*, fund=None, **params):
    market = valuation_day.latest()
    weights = {fund: 1.} if fund else presets.ASSET_DEFAULT_WEIGHTS
    study = savings.compare(market, weights, **params)
    folder = archive.ROOT.parent/"savings"/market.meta["day"]
    return _publish(folder, (fund or "五只ETF")+"_定投对照", report.history_export(study))


def main():
    parser = argparse.ArgumentParser(description="离线导出 ETF 定投回放与长期规划")
    parser.add_argument("--monthly", type=float, default=3000., help="初始月供（元）")
    parser.add_argument("--initial", type=float, default=0., help="仅用于目标测算的初始资产（元）")
    parser.add_argument("--goal", type=float, default=1e6, help="今天的购买力（元）")
    parser.add_argument("--years", type=int, default=15)
    parser.add_argument("--annual", type=float, default=5., help="年收益假设（百分比）")
    parser.add_argument("--inflation", type=float, default=2., help="年通胀（百分比）")
    parser.add_argument("--step", type=float, default=0., help="月供年增幅（百分比）")
    parser.add_argument("--shock", type=float, default=25., help="一次下跌幅度（百分比）")
    parser.add_argument("--fund", choices=close_day.CODES, help="单只基金，默认五只 ETF")
    parser.add_argument("--day", type=int, default=10, help="每月计划入金日，1 至 28")
    parser.add_argument("--months", type=int, choices=(0, 6, 12), default=0, help="回放期数，0 为全部")
    parser.add_argument("--slip", type=float, default=2., help="定投滑点（基点）")
    parser.add_argument("--goal-only", action="store_true", help="不加载任何行情")
    args = parser.parse_args()
    try:
        plan = wealth.Plan(args.monthly, args.initial, args.years, args.goal, args.annual/100,
                           args.inflation/100, args.step/100, args.shock/100)
        print(goal(plan))
        if not args.goal_only:
            print(history(fund=args.fund, monthly=args.monthly, day=args.day, months=args.months, slip=args.slip))
    except close_day.ERRORS as exc:
        parser.exit(1, f"未完成本次定投研究。{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
