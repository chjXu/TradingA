"""只在研究副本中用本地更早的净值配对与 VIX 预热，禁止改写原快照。"""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from ..exceptions import DataError
from .closing import ClosingSnapshot
from .premium import COLUMNS, premium_features
from .vix import align_vix, load_vix


def _extend(frame, path, vix):
    cached = pd.read_csv(path, index_col="date", parse_dates=["date"],
                         float_precision="round_trip")[["raw_close", "nav"]]
    if not cached.index.is_unique or not cached.index.is_monotonic_increasing:
        raise DataError("历史配对日期须递增且唯一。")
    pairs = (frame.loc[frame.volume > 0, ["close", "nav"]].dropna()
             .rename(columns={"close": "raw_close"}))
    common = cached.index.intersection(pairs.index)
    if common.empty or not np.allclose(cached.loc[common], pairs.loc[common], rtol=0, atol=1e-10):
        raise DataError("收盘价或单位净值缺少重叠日期或与快照冲突。")
    pairs = pd.concat([cached.loc[cached.index < frame.index[0]], pairs])
    features = premium_features(pairs, sessions=frame.index)
    result = frame.copy()
    # 原始净值缺口继续保留。历史文件只补预热，不替换已有日期。
    result[COLUMNS] = features
    older = align_vix(frame.index, vix)
    first = frame.vix_close.first_valid_index()
    shared = frame.index[(frame.index >= first) & (frame.index <= vix.index[-1])]
    if (shared.empty or not np.allclose(older.loc[shared, ["vix_date", "vix_close"]],
                                         frame.loc[shared, ["vix_date", "vix_close"]],
                                         rtol=0, atol=1e-10)):
        raise DataError("历史 VIX 没有重叠观测或与快照冲突。")
    # 跨时区按日对齐后才拼接，绝不以缓存末值覆盖快照中的更新数据。
    before = frame.index < first
    result.loc[before, older.columns] = older.loc[before]
    return result


def extend_history(snapshot: ClosingSnapshot, root: Path):
    """五只标的全部通过重叠区核对才采用扩展版，缺缓存时仍可做短窗研究。"""
    folder = root.parent
    try:
        vix = load_vix(folder / "VIX_History.csv")
        panel = {code: _extend(frame, folder / "premium" / f"{code}.csv", vix)
                 for code, frame in snapshot.panel.items()}
    except (OSError, DataError, ValueError, KeyError, TypeError, IndexError) as exc:
        return snapshot, f"仅用快照。历史预热未启用，{exc}"
    return replace(snapshot, panel=panel), "已核对重叠行情。早期分位与 VIX 使用本地历史缓存预热。"
