"""跨市场附加限制的历史对照。只改变复核时的仓位上限，继续使用原撮合、费用和再平衡节奏。"""
from __future__ import annotations

import pandas as pd

from . import research
from .analytics import macro
from .closing import POLICY
from .data.calendar import TradingCalendar
from .exceptions import DataError
from .portfolio.cost import CostModel

OVERLAY = "附加跨市场上限"
BASE = "原收盘策略"


class Replay(research.Replay):
    def __init__(self, codes, caps):
        super().__init__(codes, OVERLAY)
        self.caps = caps

    def risk_cap(self, day, cap):
        extra = self.caps.at[day]
        return cap if pd.isna(extra) else min(cap, extra)


def _stats(run):
    return dict(total=float(run.total_return), drawdown=float((run.nav/run.nav.cummax()-1).min()),
                exposure=float(run.weights.sum(axis=1).mean()), cost=float(run.total_costs),
                trades=int(run.n_fills), turnover=float(run.total_turnover))


def study(snap, etf, env):
    if etf.day != env.daily.index[-1]:
        raise DataError("ETF 快照与市场状态日期不一致。")
    days = env.daily.loc[:snap.day].index
    if len(days) < 61:
        raise DataError("至少需要 61 个共同交易日，当前只展示宏观观测。")
    first = TradingCalendar().prev_session(days[0], POLICY.days)
    panel = {c: f.loc[first:days[-1]] for c, f in etf.panel.items()}
    source = research.RawDaily(panel)
    codes = tuple(panel)
    aligned = macro.monitor(snap, days)
    caps = aligned.daily.cap
    eligible = caps.iloc[:-1]
    if eligible.notna().mean() < .8:
        raise DataError("压力条件覆盖率未达 80%，暂停策略对照。")
    summary, curves = [], {}
    for slip in (2, 10):
        for name in (BASE, OVERLAY):
            model = research.Replay(codes, research.BASE) if name == BASE else Replay(codes, caps)
            run = research.run_replay(source, model, days, 100_000., cost=CostModel(slippage_bps=slip))
            summary.append(dict(name=name, slip=slip, **_stats(run)))
            if slip == 2:
                curves[name] = run.nav
    nav = pd.DataFrame(curves)
    # 连续持仓分段观察，不重新初始化或对后段调参。相邻两段只共用边界净值。
    periods = []
    for label, segment in (("前半段", nav.iloc[:len(nav)//2+1]), ("后半段", nav.iloc[len(nav)//2:])):
        for name, values in segment.items():
            periods.append(dict(label=label, name=name, start=str(values.index[0].date()),
                                end=str(values.index[-1].date()), total=float(values.iloc[-1]/values.iloc[0]-1),
                                drawdown=float((values/values.cummax()-1).min())))
    # 每行的状态在当日收盘已知。末日没有下一次成交和收益。
    next_returns = nav.pct_change(fill_method=None).shift(-1).iloc[:-1]
    grouped = []
    for state, frame in next_returns.groupby(aligned.daily.state.iloc[:-1]):
        grouped.append(dict(state=state, count=len(frame), base=float(frame[BASE].mean()),
                            overlay=float(frame[OVERLAY].mean()), worst=float(frame[BASE].min())))
    meta = dict(snapshot=etf.key, start=str(days[0].date()), end=str(days[-1].date()),
                intervals=len(eligible), missing=int(eligible.isna().sum()),
                tightened=int(eligible.lt(1).sum()), summary=summary, periods=periods, grouped=grouped)
    return meta, nav
