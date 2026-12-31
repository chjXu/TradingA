"""用境内收盘日之前的境外日线构造压力指标。月度背景数据不进入历史信号。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..data.calendar import TradingCalendar
from ..data.macro import CONTEXT, MARKETS
from ..exceptions import DataError

MAX_AGE = 5
RATES = ("us2", "us10")
UNAVAILABLE = "资料不足"
RULES = {
    "美股回落": (("sp", "nas"), "标普 500 近 20 期跌幅达到 5%，或纳指综指跌幅达到 7%"),
    "波动升高": (("vix",), "VIX 达到 25"),
    "长端利率上行": (("us10",), "10 年期美债收益率近 20 期上升至少 30 个基点"),
    "美元走强": (("dxy", "cny"), "美元指数近 20 期上涨至少 2%，或美元兑人民币上涨至少 1.5%"),
    "油价上行": (("oil",), "WTI 原油期货近 20 期上涨至少 12%"),
    "海外普跌": (("hsi", "n225", "euro"), "恒指、日经 225、欧洲斯托克 50 中至少两项近 20 期跌幅达到 5%"),
}


@dataclass
class Monitor:
    daily: pd.DataFrame
    flags: pd.DataFrame
    aligned: dict[str, pd.DataFrame]


def align(values, days, *, rate=False):
    """先在来源自身序列计算变化。只引用当地日期严格早于境内决策日的最近观测。"""
    if (values.empty or values.index.hasnans or not values.index.is_monotonic_increasing
            or not values.index.is_unique or not np.isfinite(values).all()):
        raise DataError("宏观序列缺失或日期异常。")
    frame = pd.DataFrame(dict(value=values, observed=values.index))
    for n in (1, 5, 20):
        change = values.diff(n)*100 if rate else values.pct_change(n, fill_method=None)
        # 断档后的第一个观测不可当作单期变动。长窗口也要有足够连续的观测。
        span = values.index.to_series().diff(n).dt.days
        frame[f"move{n}"] = change.where(span <= {1: 7, 5: 15, 20: 45}[n])
    loc = values.index.searchsorted(days, side="left")-1
    result = frame.iloc[loc.clip(min=0)].copy()
    result.index = days
    result.loc[loc < 0, :] = np.nan
    result["age"] = (days-result.observed).dt.days
    result["valid"] = result.age.between(1, MAX_AGE)
    return result


def monitor(snap, days=None):
    if days is None:
        days = TradingCalendar().sessions(snap.day - pd.Timedelta(days=550), snap.day)
    if (not len(days) or days[-1] > snap.day or not days.is_monotonic_increasing
            or not days.is_unique or not days.equals(days.normalize())):
        raise DataError("监测区间超出快照或日期不连续有序。")
    aligned = {k: align(snap.series[k], days, rate=k in RATES) for k in MARKETS if k in snap.series}
    changes = {}
    for k in MARKETS:
        if k not in aligned:
            changes[k] = pd.Series(np.nan, index=days)
            continue
        f = aligned[k]
        changes[k] = f["value" if k == "vix" else "move20"].where(f.valid)
    x = pd.DataFrame(changes)
    eps = 1e-10
    tests = [
        (x.sp <= -.05+eps) | (x.nas <= -.07+eps), x.vix >= 25, x.us10 >= 30-eps,
        (x.dxy >= .02-eps) | (x.cny >= .015-eps), x.oil >= .12-eps,
        x[["hsi", "n225", "euro"]].le(-.05+eps).sum(axis=1) >= 2,
    ]
    flags = pd.DataFrame(index=days)
    for (label, (required, _)), trigger in zip(RULES.items(), tests, strict=True):
        flags[label] = trigger.astype(float).where(x[list(required)].notna().all(axis=1))
    count = flags.sum(axis=1, min_count=len(RULES))
    state = pd.Series(np.select([count.isna(), count >= 3, count >= 2],
                                 [UNAVAILABLE, "高压", "关注"], default="常态"), index=days)
    cap = state.map({"高压": .30, "关注": .60, "常态": 1.})
    daily = pd.DataFrame(dict(count=count, state=state, cap=cap, available=flags.count(axis=1)))
    return Monitor(daily, flags, aligned)


def _number(value):
    return float(value) if pd.notna(value) else None


def summary(snap, result):
    day = result.daily.index[-1]
    if day != snap.day:
        raise DataError("监测末日与快照不一致。")
    last = result.daily.iloc[-1]
    levels = {}
    for key in MARKETS:
        if key not in result.aligned:
            continue
        row = result.aligned[key].iloc[-1]
        if pd.isna(row.observed):
            continue
        levels[key] = dict(value=float(row.value), observed=str(row.observed.date()), age=int(row.age),
                           valid=bool(row.valid), **{f"move{n}": _number(row[f"move{n}"]) for n in (1, 5, 20)})
    spread = None
    if all(k in levels and levels[k]["valid"] for k in RATES) and levels["us2"]["observed"] == levels["us10"]["observed"]:
        spread = 100*(levels["us10"]["value"]-levels["us2"]["value"])
    background = {}
    for k in CONTEXT:
        if k in snap.series:
            s = snap.series[k]
            dt = s.index[-1]
            background[k] = dict(value=float(s.iloc[-1]), observed=str(dt.date()),
                                 valid=bool((day-dt).days <= (7 if k == "effr" else 75)))
    flags = {name: _number(v) for name, v in result.flags.iloc[-1].items()}
    return dict(day=str(day.date()), fetched=snap.fetched, updated=snap.updated, errors=snap.errors,
                state=last.state, score=_number(last["count"]), cap=_number(last.cap),
                flags=flags, spread=spread, levels=levels, background=background,
                triggers=[k for k, v in flags.items() if v == 1],
                missing=[k for k, v in flags.items() if v is None])


def linkage(result, prices, window=60):
    """同一区间做同期相关，另按区间起点的条件分组，观察下一交易日的 ETF 收益。"""
    if window not in (20, 60, 120):
        raise DataError("请选择 20、60 或 120 日窗口。")
    days = result.daily.index[-window-1:]
    if len(days) < window+1 or not TradingCalendar().sessions(days[0], days[-1]).equals(days):
        raise DataError("共同交易日不足或存在缺口。")
    p = prices.reindex(days)
    if not np.isfinite(p.values).all() or (p <= 0).any().any():
        raise DataError("境内行情缺失，不能跨缺口估算联动。")
    y = p.pct_change(fill_method=None)
    matrix, counts = {}, {}
    for key, frame in result.aligned.items():
        f = frame.loc[days]
        v = f.value.where(f.valid)
        changes = v.diff()*100 if key in RATES else v.pct_change(fill_method=None)
        changes = changes.where(f.observed.ne(f.observed.shift()))
        n = changes.count()
        counts[key] = n
        if n >= max(12, window//2) and changes.std() > 1e-12:
            paired = y.loc[changes.notna()]
            moving = paired.loc[:, paired.std() > 1e-12]
            matrix[key] = moving.corrwith(changes.dropna()).reindex(y.columns)
        else:
            matrix[key] = pd.Series(np.nan, index=y.columns)
    # 信号只取区间起点。最后一个收盘日还没有后续收益，不能计入任一组。
    flags = result.flags.loc[days[:-1]]
    following = y.shift(-1).iloc[:-1]
    impacts = []
    for label, flag in flags.items():
        on, off = following[flag == 1], following[flag == 0]
        for code in following:
            impacts.append(dict(code=code, label=label, active=len(on), inactive=len(off),
                                mean=_number(on[code].mean()) if len(on) >= 5 else None,
                                losses=_number((on[code] < 0).mean()) if len(on) >= 5 else None,
                                other=_number(off[code].mean()) if len(off) >= 5 else None))
    return dict(corr=pd.DataFrame(matrix).T, counts=counts, impacts=impacts, window=window,
                start=str(days[0].date()), end=str(days[-1].date()))
