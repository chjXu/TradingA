"""从同一份收盘快照重建逐日可观测状态。只描述跟踪池，不外推全市场。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..closing import POLICY
from ..data.base import validate_bars
from ..data.calendar import TradingCalendar
from ..data.closing import ClosingSnapshot
from ..data.premium import COLUMNS, LAG
from ..data.vix import MAX_AGE
from ..exceptions import DataError
from ..strategy.allocation import breadth_limit, premium_tier, vix_limit

BREADTH = {.40: "偏弱", .75: "分化", 1.: "偏强"}
RISK = {1.: "常态", .60: "升高", .30: "高压"}
PREMIUM = ("正常", "禁止加仓", "禁加且目标减半")


@dataclass(frozen=True)
class Environment:
    daily: pd.DataFrame
    funds: pd.DataFrame
    note: str

    def window(self, end=None, length=None):
        daily = self.daily if end is None else self.daily.loc[:end]
        if daily.empty or (end is not None and daily.index[-1] != pd.Timestamp(end)):
            raise DataError("截止日须为具有完整市场观测的交易日。")
        if length is not None:
            if type(length) is not int or not 1 <= length <= len(daily):
                raise DataError("所选窗口超出了连续可用的交易日。")
            daily = daily.tail(length)
        return Environment(daily, self.funds.loc[daily.index[0]:daily.index[-1]], self.note)


def _premium_valid(frame, expected):
    return (np.isfinite(frame[COLUMNS]).all(axis=1) & frame.premium_rank.between(0, 1)
            & (frame.premium_nav > 0) & (frame.premium_price > 0)
            & np.isclose(frame.premium, frame.premium_price / frame.premium_nav - 1)
            & frame.premium_date.eq(expected))


def observe(snapshot: ClosingSnapshot) -> Environment:
    if not snapshot.panel or any(f.empty for f in snapshot.panel.values()):
        raise DataError("收盘快照缺少 ETF 日线。")
    if not TradingCalendar().is_session(snapshot.day):
        raise DataError("观察截止日并非交易日。")
    start = max(f.index[0] for f in snapshot.panel.values())
    days = TradingCalendar().sessions(start, snapshot.day)
    if len(days) <= POLICY.days:
        raise DataError(f"动量预热至少需要 {POLICY.days + 1} 个交易日。")
    expected = pd.Series(days.strftime("%Y%m%d").astype(int), index=days).shift(LAG)
    ref = next(iter(snapshot.panel.values())).reindex(days)
    vix_date = pd.to_datetime(ref.vix_date, format="%Y%m%d", errors="coerce")
    valid = ((days - vix_date).dt.days.between(1, MAX_AGE)
             & np.isfinite(ref.vix_close) & (ref.vix_close > 0))
    reasons = pd.Series("", index=days)
    reasons.loc[~valid] = "VIX 缺失、过期或日期错位"
    details = {}
    for code, raw in snapshot.panel.items():
        validate_bars(raw)
        f = raw.reindex(days)
        traded = f.volume.gt(0).rolling(POLICY.days + 1).sum().eq(POLICY.days + 1)
        reasons.loc[~traded] = f"{code} 缺少连续行情或动量预热"
        reasons.loc[~_premium_valid(f, expected)] = f"{code} 滞后溢价或分位不可用"
        inconsistent = f.vix_date.ne(ref.vix_date) | f.vix_close.ne(ref.vix_close)
        reasons.loc[valid & inconsistent] = f"{code} 的 VIX 与其他标的不一致"
        details[code] = f[["close", *COLUMNS]].assign(
            ma60=f.close.rolling(60).mean(),
            momentum=f.close.pct_change(POLICY.days, fill_method=None),
            change20=f.close.pct_change(20, fill_method=None),
        )
    # 中间断档时只保留断点以后的连续交易日，防止把跨缺口收益当成单日收益。
    bad = reasons[reasons != ""]
    if not bad.empty and bad.index[-1] == snapshot.day:
        raise DataError(f"{snapshot.day:%Y-%m-%d} {bad.iloc[-1]}。")
    note = "" if bad.empty else f"{bad.index[-1]:%Y-%m-%d} {bad.iloc[-1]}，从下一个交易日起统计。"
    if not bad.empty:
        days = days[days > bad.index[-1]]
    funds = pd.concat({c: f.loc[days] for c, f in details.items()}, names=["code", "date"])
    funds = funds.swaplevel().sort_index(level="date", sort_remaining=False)
    funds["above"] = funds.close > funds.ma60
    funds["tier"] = [premium_tier(p, q) for p, q in zip(funds.premium, funds.premium_rank)]
    ranks = funds.momentum.groupby(level="date").rank(method="first", ascending=False)
    funds["candidate"] = (funds.momentum > 0) & ranks.le(POLICY.count)
    funds["blocked"] = (funds.tier > 0) & funds.candidate
    daily = funds.groupby(level="date").agg(
        strong=("above", "sum"), candidates=("candidate", "sum"), blocked=("blocked", "sum"),
        restricted=("tier", lambda s: int((s > 0).sum())), premium_date=("premium_date", "first"),
    )
    daily["breadth_cap"] = daily.strong.map(lambda n: breadth_limit(n, len(details)))
    daily["breadth"] = daily.breadth_cap.map(BREADTH)
    daily["vix"] = ref.vix_close
    daily["vix_date"] = vix_date
    daily["vix_cap"] = daily.vix.map(vix_limit)
    daily["risk"] = daily.vix_cap.map(RISK)
    daily["ceiling"] = daily[["vix_cap", "breadth_cap"]].min(axis=1)
    daily["state"] = daily.breadth + " · " + daily.risk
    daily["premium_date"] = pd.to_datetime(daily.premium_date, format="%Y%m%d")
    return Environment(daily, funds, note)
