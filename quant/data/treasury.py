"""十年国债 ETF 的本地不复权日线和场内分红，供 VIX 策略与防御对照共用。"""
from pathlib import Path

import numpy as np
import pandas as pd

from ..exceptions import DataError
from .snapshot import DailySnapshot, Sample
from .sources.csv_source import CsvSource
from .vix import MAX_AGE

CODE = "511260"
NAME = "十年国债ETF国泰"
LISTED = "2017-08-24"
DIVIDENDS_THROUGH = "2026-12-23"
# 腾讯和东方财富的日线均未给出该日成交。保留主标的交易日，不为国债构造价格。
NO_QUOTE = pd.DatetimeIndex(["2018-08-17"])
# 国泰基金分红公告。除息日、场内现金发放日、每份红利（公告按 10 份报价）。
# 延长行情区间时也需要核对新公告，不能将除息缺口误算为亏损。
DISTRIBUTIONS = (
    ("2025-09-23", 20250926, 1.3600),
    ("2025-12-26", 20251231, 0.8330),
    ("2026-03-25", 20260330, 0.6711),
    ("2026-06-25", 20260630, 1.2686),
    ("2026-09-18", 20260923, 1.2747),
    ("2026-12-22", 20261225, 2.0381),
)


def local_bars(root: Path) -> pd.DataFrame:
    folder = root / "d_fqt0"
    if not (folder / f"{CODE}.csv").is_file():
        raise DataError(f"缺少十年国债 ETF 不复权日线，请补充 {folder / (CODE + '.csv')}。")
    return CsvSource(folder).get_bars(CODE, LISTED, DIVIDENDS_THROUGH)


def effective_dates(primary: pd.DataFrame, bond: pd.DatetimeIndex, *, common_start: bool):
    """只收窄覆盖边界，区间内的停牌和行情缺口留给撮合及数据校验。"""
    last_us = pd.to_datetime(primary.vix_date, format="%Y%m%d", errors="coerce")
    available = primary.index[(primary.index - last_us).dt.days.between(1, MAX_AGE)]
    shared = available.intersection(bond)
    if shared.empty:
        raise DataError(f"主标的、VIX 和十年国债 ETF 没有共同可用的交易日。"
                        f"本地国债区间为 {bond[0]:%Y-%m-%d} 至 {bond[-1]:%Y-%m-%d}。")
    start = shared[0] if common_start else available[0]
    end = shared[-1]
    if start >= end:
        raise DataError("主标的、VIX 和十年国债 ETF 的有效区间少于两个交易日。请扩大日期范围。")
    return start, end


def with_distributions(raw: pd.DataFrame) -> pd.DataFrame:
    """只提供已核对分红公告日期范围内的不复权行情。"""
    return attach_distributions(raw.loc[:DIVIDENDS_THROUGH])


def attach_distributions(raw: pd.DataFrame) -> pd.DataFrame:
    """按已核对的场内公告记账。调用方必须先检查覆盖日期。"""
    frame = raw.copy()
    frame["cash_dividend"] = 0.
    frame["dividend_pay_date"] = 0
    for date, payment, amount in DISTRIBUTIONS:
        if pd.Timestamp(date) in frame.index:
            frame.loc[date, "cash_dividend"] = amount
            frame.loc[date, "dividend_pay_date"] = payment
    return frame


def with_treasury(sample: Sample, codes, root: Path, *, common_start: bool) -> Sample:
    days = sample.sessions
    panel = sample.source.get_panel(codes)
    raw = local_bars(root)
    first, last = effective_dates(panel[codes[0]].loc[days], raw.index, common_start=common_start)
    frame = with_distributions(raw.loc[first:last])
    panel[CODE] = frame
    notes = list(sample.notes)
    if first != days[0] or last != days[-1]:
        notes.append(f"按主标的、国债和 VIX 的数据覆盖，本次实际回测 {first:%Y-%m-%d} 至 {last:%Y-%m-%d}。")
    if first < frame.index[0]:
        notes.append(f"十年国债 ETF 于 {LISTED} 上市。上市前按原信号交易主标的，空仓时保留现金。")
    # 主标的停牌时国债仍需盯市、计息。与引擎的交易日日历一致。
    sessions = days[(days >= first) & (days <= last)].union(frame.index)
    missing = sessions.intersection(NO_QUOTE).difference(frame.index)
    for date in missing:
        notes.append(f"{date:%Y-%m-%d} 十年国债 ETF 无报价，当日无法成交，已有持仓沿用前收盘估值。")
    return Sample(DailySnapshot(sample.source, panel), sessions, tuple(notes))


def validate_treasury(sample: Sample) -> None:
    """扫描和档案回放同样核对，缺行情时不退回现金或用前值代填。"""
    days = sample.sessions
    frame = sample.source.get_bars(CODE, days[0], days[-1])
    columns = ["open", "high", "low", "close", "volume", "cash_dividend", "dividend_pay_date"]
    missing = days[days >= pd.Timestamp(LISTED)].difference(frame.index).difference(NO_QUOTE)
    if len(missing):
        raise DataError(f"十年国债 ETF 与主标的交易日不一致，{missing[0]:%Y-%m-%d} 缺少国债报价。请检查本地缓存。")
    if not frame.index.isin(days).all() or not set(columns).issubset(frame):
        raise DataError("十年国债 ETF 与主标的交易日不一致，或行情缺少分红信息。请检查本地缓存。")
    valid = (np.isfinite(frame[columns]).all(axis=1) & (frame[columns[:5]] > 0).all(axis=1)
             & (frame.high >= frame[["open", "close"]].max(axis=1))
             & (frame.low <= frame[["open", "close"]].min(axis=1))
             & (frame.cash_dividend >= 0))
    if not valid.all():
        raise DataError(f"十年国债 ETF 在 {frame.index[~valid][0]:%Y-%m-%d} 的行情或分红有误。")
    ex = frame.loc[frame.cash_dividend > 0]
    paid = pd.to_datetime(ex.dividend_pay_date, format="%Y%m%d", errors="coerce")
    if not ((paid >= ex.index) & ((paid > days[-1]) | paid.isin(days))).all():
        raise DataError("十年国债 ETF 的红利发放日无效或缺失。")
