"""按境内决策日对齐 Cboe 日线。VIX 只作为已知的外部特征，不能交易。"""
from pathlib import Path

import numpy as np
import pandas as pd

from ..exceptions import DataError
from .snapshot import DailySnapshot, Sample

CBOE_URL = "https://cdn-api.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
MAX_AGE = 5


def load_vix(path: Path, *, min_rows: int = 20) -> pd.Series:
    if not path.is_file():
        raise DataError("未找到 Cboe 日线。请将 VIX_History.csv 保存到 data/cache 后重试。")
    try:
        frame = pd.read_csv(path, usecols=["DATE", "CLOSE"])
        dates = pd.to_datetime(frame.DATE, format="%m/%d/%Y", errors="raise")
        prices = pd.to_numeric(frame.CLOSE, errors="raise").astype(float)
    except (ValueError, UnicodeError) as exc:
        raise DataError("VIX 文件无法解析，请使用 Cboe 原始 DATE、CLOSE 列。") from exc
    if (len(frame) < min_rows or dates.isna().any() or dates.duplicated().any()
            or not np.isfinite(prices).all() or (prices <= 0).any()):
        raise DataError(f"VIX 至少需要 {min_rows} 条有效日线，日期不能重复，收盘价须为正数。")
    return pd.Series(prices.to_numpy(), index=dates, name="vix_close").sort_index()


def align_vix(sessions: pd.DatetimeIndex, closes: pd.Series) -> pd.DataFrame:
    # 先在美股日历上计算，再映射到境内。两地长假错开时也不会遗漏美股日线，
    # 同一个美国收盘价不会因境内连续开市被重复计入窗口。
    us = closes.rename("vix_close").to_frame()
    us["vix_peak3"] = closes.rolling(3).max()
    us["vix_mean20"] = closes.rolling(20).mean()
    us["vix_date"] = us.index.strftime("%Y%m%d").astype(int)
    us["vix_oldest"] = us.vix_date.shift(19)
    # 美东 D 日收盘在中国 D+1 日清晨，同一日期的美国收盘一律不可见。
    prior = us.index.searchsorted(sessions.normalize(), side="left") - 1
    result = us.iloc[prior.clip(min=0)].copy()
    result.index = sessions
    result.loc[prior < 0, :] = np.nan
    return result


def validate_vix(frame: pd.DataFrame, *, close_only: bool = False) -> None:
    required = ["vix_close", "vix_date"]
    if not close_only:
        required.extend(["vix_peak3", "vix_mean20", "vix_oldest"])
    if frame.empty or not set(required).issubset(frame.columns):
        raise DataError("行情快照缺少 VIX 数据，请重新载入标普 500 策略。")
    last = pd.to_datetime(frame.vix_date, format="%Y%m%d", errors="coerce")
    valid = (np.isfinite(frame[required]).all(axis=1) & (frame.vix_close > 0)
             & ((frame.index - last).dt.days.between(1, MAX_AGE)))
    if not close_only:
        oldest = pd.to_datetime(frame.vix_oldest, format="%Y%m%d", errors="coerce")
        valid &= ((frame.vix_peak3 >= frame.vix_close) & (frame.vix_mean20 > 0)
                  & (last - oldest).dt.days.between(19, 35))
    if not valid.all():
        bad = frame.index[~valid][0]
        raise DataError(f"{bad:%Y-%m-%d} 的 VIX 不完整、时间错位或过期，请更新缓存或缩短区间。")


def with_vix(sample: Sample, code: str, benchmark: str | None, path: Path, *,
             close_only: bool = False) -> Sample:
    panel = sample.source.get_panel([code] + ([benchmark] if benchmark else []))
    bars = panel[code]
    features = align_vix(bars.index, load_vix(path, min_rows=1 if close_only else 20))
    panel[code] = bars.join(features)
    return Sample(DailySnapshot(sample.source, panel), sample.sessions, sample.notes)
