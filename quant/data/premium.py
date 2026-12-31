"""同日不复权收盘价 / 单位净值的历史溢价。仅使用延迟后的观测。"""
from pathlib import Path

import numpy as np
import pandas as pd

from ..exceptions import DataError
from .snapshot import DailySnapshot, Sample

WINDOW = 252
LAG = 3
COLUMNS = ["premium_date", "premium_price", "premium_nav", "premium", "premium_rank"]


def premium_features(history: pd.DataFrame, *, lag: int = LAG,
                     sessions: pd.DatetimeIndex | None = None) -> pd.DataFrame:
    """以此前 252 对有效观测为参考，打平值计半票。无预热或缺报价时不填充。"""
    if type(lag) is not int or lag < LAG:
        raise ValueError(f"溢价观测至少滞后 {LAG} 个交易日。")
    if (not isinstance(history.index, pd.DatetimeIndex) or history.index.hasnans
            or not history.index.is_unique or not history.index.is_monotonic_increasing
            or not {"raw_close", "nav"}.issubset(history.columns)):
        raise DataError("溢价历史须包含不重复的升序交易日、不复权收盘价和单位净值。")
    pair = history[["raw_close", "nav"]].astype(float)
    if not np.isfinite(pair).all(axis=None) or (pair <= 0).any(axis=None):
        raise DataError("溢价历史中的不复权收盘价和单位净值必须为正且有限。")
    premium = pair.raw_close / pair.nav - 1
    # 窗内末值的平均名次减一，恰为严格小于它的历史条数加相等条数的一半。
    rank = (premium.rolling(WINDOW + 1).rank(method="average") - 1) / WINDOW
    features = pd.DataFrame({
        "premium_date": pair.index.strftime("%Y%m%d").astype(int),
        "premium_price": pair.raw_close, "premium_nav": pair.nav,
        "premium": premium, "premium_rank": rank,
    }, index=pair.index)
    # 收盘跟踪时最近几日的净值可能尚未披露。先放回行情日历，再按交易日滞后。
    if sessions is not None:
        features = features.reindex(sessions)
    return features.shift(lag)


def with_premium(sample: Sample, codes, benchmark: str | None, root: Path, *, lag: int = LAG) -> Sample:
    panel = sample.source.get_panel([*codes, *([benchmark] if benchmark else [])])
    for code in codes:
        path = root / f"{code}.csv"
        if not path.is_file():
            raise DataError(f"{code} 缺少溢价历史，请准备本地不复权收盘价和单位净值。")
        frame = pd.read_csv(path, parse_dates=["date"], index_col="date")
        panel[code] = panel[code].join(premium_features(frame, lag=lag))
    return Sample(DailySnapshot(sample.source, panel), sample.sessions, sample.notes)


def validate_premium(sample: Sample, codes, start) -> None:
    """只检查实际应用因子的区间。训练期沿用未加因子的动量选参。"""
    for code in codes:
        bars = sample.source.get_bars(code)
        if not set(COLUMNS).issubset(bars):
            raise DataError(f"{code} 行情快照缺少溢价分位数据，请重新载入。")
        days = bars.loc[start:sample.sessions[-1], COLUMNS]
        if days.empty:
            raise DataError(f"{code} 没有可用的溢价观测。")
        dates = pd.to_datetime(days.premium_date, format="%Y%m%d", errors="coerce")
        cutoff = bars.index.to_series().shift(LAG).reindex(days.index)
        valid = (np.isfinite(days).all(axis=1) & days.premium_rank.between(0, 1)
                 & (days.premium_nav > 0) & (days.premium_price > 0)
                 & np.isclose(days.premium, days.premium_price / days.premium_nav - 1)
                 & (dates < days.index) & (cutoff.isna() | (dates <= cutoff)))
        if not valid.all():
            day = days.index[~valid][0]
            raise DataError(f"{code} 在 {day:%Y-%m-%d} 缺少有效的滞后溢价分位。"
                            "请检查 252 日历史、披露延迟和本地覆盖范围。")
