"""ETF 收盘价与单位净值配对。已披露历史与固定延迟的研究信号分别保存。"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from ..data.calendar import TradingCalendar
from ..data.premium import LAG, WINDOW, premium_features
from ..exceptions import ConfigError, DataError
from ..strategy.allocation import US, premium_tier
from .environment import PREMIUM


@dataclass
class Fund:
    code: str
    frame: pd.DataFrame
    overview: dict
    changes: list[dict]
    seed: pd.DataFrame


def _pairs(bars):
    valid = bars.volume.gt(0) & bars.nav.notna()
    return bars.loc[valid, ["close", "nav"]].rename(columns={"close": "raw_close"})


def warmup(bars, history):
    """只引入快照之前的配对。重叠段有任何冲突时拒绝拼接。"""
    if (not {"raw_close", "nav"} <= set(history) or not isinstance(history.index, pd.DatetimeIndex)
            or history.index.hasnans or not history.index.is_monotonic_increasing or not history.index.is_unique):
        raise DataError("旧缓存字段或日期不完整。")
    history = history.loc[:bars.index[-1], ["raw_close", "nav"]].astype(float)
    paired = _pairs(bars)
    common = history.index.intersection(paired.index)
    if len(common) < 20 or not np.allclose(history.loc[common], paired.loc[common], atol=1e-8, rtol=0):
        raise DataError("重叠配对不足 20 条或价格、净值有差异。")
    seed = history.loc[history.index < bars.index[0]].tail(WINDOW)
    if not seed.empty:
        calendar = TradingCalendar().sessions(seed.index[0], bars.index[0])
        if not seed.index.isin(calendar).all() or seed.index[-1] != calendar[-2]:
            raise DataError("预热数据不在交易日历内或与快照断开。")
        premium_features(seed)
    return seed, len(common)


def _changes(frame, code, fx):
    """价格变化精确拆为净值变化和折溢价变化（含交互项）。汇率仅用同日外部报价。"""
    result = []
    end = frame.index[-1-LAG]
    for n in (5, 20, 60):
        if len(frame) < n+LAG+1:
            continue
        start = frame.index[-1-LAG-n]
        rows = frame.loc[[start, end]]
        if rows.pair.isna().any():
            continue
        a, b = rows.iloc[0], rows.iloc[1]
        price = b.close/a.close-1
        nav = b.nav/a.nav-1
        impact = (1+nav)*((1+b.pair)/(1+a.pair)-1)
        if not math.isclose(price, nav+impact, abs_tol=1e-10):
            raise DataError("净值与折溢价贡献未对平。")
        rate = residual = fx_start = fx_end = None
        if code in US and fx is not None:
            values = fx.reindex([start, end])
            if np.isfinite(values).all() and (values > 0).all():
                fx_start, fx_end = map(float, values)
                rate = float(values.iloc[1]/values.iloc[0]-1)
                residual = float((1+nav)/(1+rate)-1)
        result.append(dict(days=n, start=str(start.date()), end=str(end.date()), price=float(price),
                           nav=float(nav), impact=float(impact), fx=rate, residual=residual,
                           fx_start=fx_start, fx_end=fx_end))
    return result


def evaluate(code, bars, day, *, history=None, fx=None, note=""):
    if (bars.empty or bars.index[-1] != day or not bars.index.is_monotonic_increasing
            or not bars.index.is_unique or not {"open", "close", "volume", "nav"} <= set(bars)):
        raise DataError(f"{code} 收盘价、净值或交易日期异常。")
    days = TradingCalendar().sessions(bars.index[0], day)
    if len(days) <= LAG or not bars.index.isin(days).all():
        raise DataError(f"{code} 缺少足够的境内交易日。")
    f = bars[["open", "close", "volume", "nav"]].reindex(days).astype(float)
    if not np.isfinite(f.close.iloc[-1]) or f.close.iloc[-1] <= 0 or not f.volume.iloc[-1] > 0:
        raise DataError(f"{code} 最近收盘价或成交量无效。")
    pairs = _pairs(f)
    seed, overlap = pairs.iloc[:0], 0
    if history is not None:
        try:
            seed, overlap = warmup(bars, history)
        except (DataError, ValueError, TypeError, IndexError) as exc:
            note = f"未使用旧缓存。{exc}"
    history = pd.concat([seed, pairs])
    features = premium_features(history, sessions=days)
    spread = history.raw_close/history.nav-1
    reference = spread.shift().rolling(WINDOW)
    # 快照尾端尚未公布的净值留空。该列只用于事后核对，建仓实验只读取滞后列。
    f["pair"] = spread.reindex(days)
    f = f.join(features)
    for field, q in (("low", .1), ("median", .5), ("high", .9)):
        f[field] = reference.quantile(q).reindex(days).shift(LAG)
    f["tier"] = [premium_tier(p, r) if np.isfinite(r) else np.nan
                 for p, r in zip(f.premium, f.premium_rank, strict=True)]
    last = f.iloc[-1]
    if not np.isfinite(last.tier) or int(last.premium_date) != int(days[-1-LAG].strftime("%Y%m%d")):
        raise DataError(f"{code} 缺少指定日期净值或此前 {WINDOW} 对有效配对。")
    for col in ("premium", "premium_rank", "premium_date"):
        if col in bars and not math.isclose(float(bars[col].iloc[-1]), last[col], rel_tol=0, abs_tol=1e-9):
            raise DataError(f"{code} 的重算结果与收盘快照 {col} 不一致。")
    latest = f.pair.last_valid_index()
    overview = dict(code=code, day=str(day.date()), close=float(last.close), latest=str(latest.date()),
                    latest_price=float(f.at[latest, "close"]), latest_nav=float(f.at[latest, "nav"]),
                    latest_premium=float(f.at[latest, "pair"]), observed=str(days[-1-LAG].date()),
                    price=float(last.premium_price), nav=float(last.premium_nav), premium=float(last.premium),
                    rank=float(last.premium_rank), tier=int(last.tier), rule=PREMIUM[int(last.tier)],
                    low=float(last.low), median=float(last["median"]), high=float(last.high),
                    reversion=float((1+last["median"])/(1+last.premium)-1),
                    parity=float(1/(1+last.premium)-1), warmup=len(seed), overlap=overlap,
                    signals=int(f.tier.count()), note=note)
    return Fund(code, f, overview, _changes(f, code, fx), seed)


def scenarios(fund, move=0., fx=0., target=0.):
    """以信号观测日的人民币单位净值为锚。美元敞口只是指定的假设，不推断真实持仓。"""
    if not all(math.isfinite(v) and -.5 <= v <= .5 for v in (move, fx, target)):
        raise ConfigError("情景参数须介于 -50% 和 50% 之间。")
    if fund.code not in US and fx:
        raise ConfigError("非美股组只支持人民币净值变化假设。")
    d = fund.overview
    nav = d["nav"]*(1+move)*(1+fx)
    rows = []
    for label, premium in (("维持观测溢价", d["premium"]), ("回到历史中位", d["median"]),
                           ("回到净值", 0.), ("自定折溢价", target)):
        price = nav*(1+premium)
        rows.append(dict(label=label, nav=nav, premium=premium, price=price, move=move, fx=fx,
                         change=price/d["price"]-1, per_lot=(price-d["price"])*100))
    return rows
