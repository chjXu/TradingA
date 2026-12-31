"""只读本地 ETF 估值和建仓研究。复用收盘快照，不推进任何账户。"""
from __future__ import annotations

import argparse
from dataclasses import dataclass

import pandas as pd

from .. import entry
from ..analytics import valuation
from ..data import closing, macro
from ..exceptions import DataError
from . import archive, close_day, macro_day, presets, rebalance_data as data, runner


@dataclass
class Market:
    meta: dict
    funds: dict[str, valuation.Fund]


def inputs(choice):
    root = runner.DEFAULT_CACHE_ROOT
    paths = [root.parent/"premium"/f"{c}.csv" for c in close_day.CODES]
    paths.append(macro.latest(root, choice.day))
    return tuple((p, p.stat().st_mtime_ns, p.stat().st_size) if p and p.is_file() else None for p in paths)


def load(choice, files):
    snap, _ = data.load_market(choice)
    fx, fetched, note = None, None, "没有同一估值日的美元兑人民币快照，跳过历史汇率拆分。"
    if files[-1]:
        try:
            context = macro_day.read(files[-1][0])
            if context.day == snap.day and "cny" in context.series:
                fx = context.series["cny"]
                fetched = context.updated["cny"]
                note = "汇率沿用旧缓存。" if "cny" in context.errors else ""
        except close_day.ERRORS as exc:
            note = f"汇率快照校验失败。{exc}"
    funds = {}
    for code, item in zip(close_day.CODES, files[:-1], strict=True):
        history, reason = None, "没有提前预热的历史缓存，仅使用快照内数据。"
        if item:
            try:
                history = pd.read_csv(item[0], index_col="date", parse_dates=["date"], float_precision="round_trip")
                reason = ""
            except close_day.ERRORS as exc:
                reason = f"无法读取旧缓存。{exc}"
        fund = valuation.evaluate(code, snap.panel[code], snap.day, history=history, fx=fx, note=reason)
        fund.overview["name"] = presets.ASSET_DEFAULT_NAMES[code]
        funds[code] = fund
    if inputs(choice) != files:
        raise DataError("本地数据已变化，请重新载入。")
    meta = dict(source=choice.kind, key=snap.key, day=choice.day, fetched=snap.fetched,
                asof=str(closing.closing_session().date()), fx_fetched=fetched, fx_note=note)
    return Market(meta, funds)


def latest():
    options = data.sources()
    if not options:
        raise DataError("请先在收盘决策页更新五只 ETF 行情。")
    choice = max(options.values(), key=lambda item: (item.day, item.kind == data.LOCAL))
    return load(choice, inputs(choice))


def _save(market, code, study):
    from ..report import valuation as report
    fund = market.funds[code]
    page, package = report.export(market, fund, study, valuation.scenarios(fund))
    settings = study.settings
    mode = "滚动" if settings["overlap"] else "不重叠"
    folder = archive.ROOT.parent/"valuation"/market.meta["day"]
    stem = f"{code}_估值与建仓_{settings['horizon']}日_{settings['condition']}_{mode}"
    closing._publish(folder/(stem+".html"), page)
    closing._publish(folder/(stem+".zip"), package)
    return folder/(stem+".html")


def publish(market, code, **options):
    return _save(market, code, entry.compare(market.funds[code], **options))


def publish_all(market, **options):
    from ..report import valuation as report
    studies = {code: entry.compare(fund, **options) for code, fund in market.funds.items()}
    pages = {code: _save(market, code, study) for code, study in studies.items()}
    page, package = report.collection(market, studies, pages)
    first = next(iter(pages.values()))
    path = first.with_name("五只ETF_"+first.name.split("_", 1)[1])
    closing._publish(path, page)
    closing._publish(path.with_suffix(".zip"), package)
    return path


def main():
    parser = argparse.ArgumentParser(description="用本地快照生成 ETF 估值与建仓时机报告")
    parser.add_argument("--fund", choices=close_day.CODES, help="默认导出五只 ETF")
    parser.add_argument("--cash", type=float, default=100_000.)
    parser.add_argument("--horizon", type=int, choices=entry.HORIZONS, default=20)
    parser.add_argument("--condition", choices=entry.FILTERS, default=entry.FILTERS[0])
    parser.add_argument("--independent", action="store_true", help="按日期选取互不重叠的收益区间")
    parser.add_argument("--slip", type=float, default=2., help="买入滑点，单位为基点")
    args = parser.parse_args()
    try:
        market = latest()
        options = dict(cash=args.cash, horizon=args.horizon, condition=args.condition,
                       overlap=not args.independent, slip=args.slip)
        print(publish(market, args.fund, **options) if args.fund else publish_all(market, **options))
    except close_day.ERRORS as exc:
        parser.exit(1, f"估值研究未完成。{exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
