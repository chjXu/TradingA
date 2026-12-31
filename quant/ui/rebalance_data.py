"""再平衡试算只读入口。来源由页面明确选择，不拼接两份快照或复制前向持仓。"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import assets, forward, rebalance
from ..analytics import allocation, environment
from ..data import closing as quotes
from ..exceptions import DataError
from . import assets_data, close_day, forward_day, presets, runner

LOCAL, SEALED = "五只 ETF 行情", "前向封存行情"


@dataclass(frozen=True)
class Source:
    kind: str
    day: str
    path: Path
    stamp: tuple


def source(kind, day, path):
    info = path.stat()
    return Source(kind, day, path, (info.st_mtime_ns, info.st_size))


def sources(*, through=None):
    result = {}
    paths = [p for p in quotes.available(runner.DEFAULT_CACHE_ROOT)
             if through is None or p.name[:10] <= through]
    if paths:
        result[LOCAL] = source(LOCAL, paths[0].name[:10], paths[0])
    ledger = forward_day.ledger()
    rows = [r for r in forward.history(ledger) if through is None or r["date"] <= through]
    if rows:
        result[SEALED] = source(SEALED, rows[-1]["date"], ledger)
    return result


def load_market(selected):
    if selected.kind == SEALED:
        _, env, meta, sample = forward.evidence(selected.path, selected.day, close_day.CODES)
        snapshot = quotes.ClosingSnapshot(sample.days[-1], meta["key"],
            {c: sample.source.get_bars(c) for c in close_day.CODES}, meta["sources"], meta["fetched"])
    else:
        snapshot = quotes.load(selected.path, close_day.CODES)
        env = environment.observe(snapshot)
    if (str(snapshot.day.date()) != selected.day or snapshot.day > quotes.closing_session()
            or source(selected.kind, selected.day, selected.path) != selected):
        raise DataError("行情日期超出收盘时点或凭证已更新，请刷新后重新核对。")
    return snapshot, env


def portfolio(snapshot, book, root):
    if book is not None and not book.opening:
        raise DataError("请先在资产页登记个人持仓，或选择示例组合。")
    prices = assets.prices_for(snapshot, root, start=book.opening["date"] if book else None)
    if book is not None:
        if (book.entries or [book.opening])[-1]["date"] > str(snapshot.day.date()):
            raise DataError("所选行情早于个人账本最近记录，请更新行情。")
    else:
        book = assets_data.demo(prices)
    return book.report(prices), prices


def calculate(selected, snapshot, env, book, statement, prices, **options):
    window = options.get("limits", allocation.Limits()).window
    dates = prices.index[-window-1:]
    for code, bars in snapshot.panel.items():
        volume = bars.volume.reindex(dates)
        if not np.isfinite(volume).all() or (volume <= 0).any():
            raise DataError(f"{code} 在所选风险窗口内缺少有效成交，请检查行情或缩短窗口。")
    doc = rebalance.compare(statement, prices, env, base=presets.ASSET_DEFAULT_WEIGHTS, **options)
    if book is not None and assets.load(assets_data.database()).revision != book.revision:
        raise DataError("个人账本已更新，请刷新后重新试算。")
    if selected != source(selected.kind, selected.day, selected.path):
        raise DataError("行情已更新，请刷新后重新试算。")
    doc.update(source=assets_data.PERSONAL if book else assets_data.DEMO, market=selected.kind,
               snapshot=snapshot.key, fetched=snapshot.fetched,
               entry=(book.entries or [book.opening])[-1]["date"] if book else None,
               revision=book.revision if book else None, asof=str(quotes.closing_session().date()))
    for fund in doc["funds"]:
        fund["name"] = assets_data.NAMES[fund["code"]]
    return doc
