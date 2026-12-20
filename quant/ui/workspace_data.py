"""工作台只读数据。用同一份实验生成资金、持仓和成交，分开处理模拟账户。"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from zipfile import ZipFile
import re

import numpy as np
import pandas as pd

from ..analytics.research import attribution, daily_report
from ..data.cache import DEFAULT_CACHE_ROOT
from ..data.calendar import latest_closed_session
from ..data.sources.csv_source import CsvSource
from ..exceptions import ConfigError
from .archive import Record
from .runner import RunOutcome, RunSpec


@dataclass(frozen=True)
class Snapshot:
    spec: RunSpec
    run_id: str
    validation: bool
    daily: pd.DataFrame
    weights: pd.Series
    orders: pd.DataFrame
    fills: pd.DataFrame
    events: pd.DataFrame
    pnl: pd.Series
    names: dict[str, str]
    checks: tuple[str, ...]

    @property
    def last(self) -> pd.Series:
        return self.daily.iloc[-1]

    def holdings(self) -> pd.DataFrame:
        frame = self.weights[self.weights > 0].rename("weight").to_frame()
        frame["market_value"] = frame.weight * self.last.equity
        frame["pnl"] = self.pnl.reindex(frame.index)
        if not self.fills.empty:
            signed = self.fills.shares * self.fills.side.map({"buy": 1, "sell": -1})
            frame["shares"] = signed.groupby(self.fills.code).sum().reindex(frame.index)
        else:
            frame["shares"] = np.nan
        return frame.sort_values("weight", ascending=False).rename_axis("code").reset_index()


def from_outcome(outcome: RunOutcome) -> Snapshot:
    r = outcome.result
    pnl = attribution(r).get("pnl", pd.Series(dtype=float))
    return Snapshot(outcome.spec, r.manifest.run_id, bool(outcome.plan), daily_report(r),
                    r.weights.iloc[-1], r.orders, r.fills, r.risk_events, pnl, {},
                    tuple(c.name for c in outcome.checks if c.ok is False))


def from_record(record: Record) -> Snapshot:
    stat = record.path.stat()
    return _load(record.path, stat.st_mtime_ns, stat.st_size, record.info["run_id"])


@lru_cache(maxsize=12)
def _load(path: Path, modified: int, size: int, run_id: str) -> Snapshot:
    import json

    with ZipFile(path) as source:
        def table(name):
            with source.open(f"{name}.csv") as file:
                return pd.read_csv(file, encoding="utf-8-sig", dtype={"code": str},
                                   float_precision="round_trip")

        info = json.loads(source.read("experiment.json"))
        if info["run_id"] != run_id:
            raise ConfigError("实验档案已更改，请重新选择。")
        spec = RunSpec.from_payload(info["spec"])
        daily = table("daily").set_index("date")
        daily.index = pd.to_datetime(daily.index)
        weights = table("weights").set_index("date")
        weights.index = pd.to_datetime(weights.index)
        required = ["nav", "equity", "cash", "market_value", "exposure", "drawdown"]
        if (daily.empty or not daily.index.is_monotonic_increasing or daily.index.has_duplicates
                or not daily.index.equals(weights.index) or not np.isfinite(daily[required]).all().all()
                or (daily.nav <= 0).any()):
            raise ConfigError("实验的净值或持仓日期不完整。")
        fills, orders, events = (table(n) for n in ("fills", "orders", "risk"))
        pnl = pd.Series(dtype=float)
        if not fills.empty:
            pnl = table("attribution").set_index("code").pnl
        return Snapshot(spec, run_id, bool(info["plan"]), daily, weights.iloc[-1],
                        orders, fills, events, pnl, info.get("names", {}),
                        tuple(info["checks_failed"]))


RANGES = {"近一月": 1, "近三月": 3, "近一年": 12, "全部": None}


def returns_frame(daily: pd.DataFrame, window: str) -> pd.DataFrame:
    """全期以初始净值 1 为起点，短区间以区间首个收盘重新定基，保留基准缺口。"""
    columns = ["nav"]
    if "benchmark" in daily and daily.benchmark.notna().any():
        columns.append("benchmark")
    values = daily[columns]
    months = RANGES[window]
    if months:
        values = values.loc[values.index[-1] - pd.DateOffset(months=months):]
        values = values.div(values.iloc[0].where(values.iloc[0] > 0))
    return values - 1


def local_files(fqt: int, root: Path | None = None) -> dict[str, Path]:
    """只有名称合规的本地文件才能成为选项。交易仅使用不复权序列。"""
    files = {}
    for path in sorted(((root or DEFAULT_CACHE_ROOT) / f"d_fqt{fqt}").glob("*.csv")):
        if not re.fullmatch(r"(?:(?:sh|sz|bj)?\d{6}|us[A-Z]+)", path.stem):
            continue
        code = path.stem
        if code.startswith(("sh", "sz", "bj")) and not code.startswith(("sh000", "sz399")):
            code = code[2:]
        if code not in files or path.stem == code:
            files[code] = path
    return files


def local_bars(path: Path) -> pd.DataFrame:
    bars = CsvSource(path.parent).get_bars(path.stem, end=latest_closed_session())
    if bars.empty:
        raise ConfigError("本地没有已收盘行情。")
    return bars


def paper_quote(path: Path) -> tuple[pd.Timestamp, dict, float | None]:
    """绝不拿前复权研究价或尚未收盘的日线撮合。"""
    if path.parent.name != "d_fqt0" or not re.fullmatch(r"(?:sh|sz|bj)?\d{6}", path.stem):
        raise ConfigError("模拟委托需要不复权的证券日线。")
    bars = local_bars(path)
    bar = bars.iloc[-1]
    prices = bar[["open", "high", "low", "close"]]
    if (not np.isfinite(prices).all() or (prices <= 0).any() or not np.isfinite(bar.volume)
            or bar.volume <= 0 or prices.high < prices.max() or prices.low > prices.min()):
        raise ConfigError("最近一根日线无有效成交或价格异常。")
    prev = float(bars.close.iloc[-2]) if len(bars) > 1 else None
    return bars.index[-1], bar.to_dict(), prev
