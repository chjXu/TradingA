"""基于收盘快照的离线对照实验。使用独立账户和工作台的次日开盘撮合。"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math

import pandas as pd

from .analytics.environment import Environment, observe
from .backtest import BacktestEngine
from .backtest.order import Order
from .backtest.recorder import BacktestResult
from .closing import POLICY, VERSION
from .data import treasury
from .data.calendar import TradingCalendar
from .data.closing import ClosingSnapshot
from .data.snapshot import DailySnapshot, Sample
from .data.sources.memory import MemorySource
from .exceptions import ConfigError, DataError
from .strategy.allocation import guard, review_targets
from .strategy.base import Strategy
from .strategy.diversification import Diversification

BASE = "收盘策略"
HOLD = "原权重持有"
NO_VIX = "取消 VIX 限制"
NO_PREMIUM = "取消溢价限制"
CASH = "保留现金"
EMPTY = "空仓配国债"
SPARE = "余款配国债"
GROUPS = {"state": "强弱与 VIX", "breadth": "池内强弱", "risk": "VIX 状态"}


class RawDaily(MemorySource):
    name = "收盘快照"
    freq = "d"
    fqt = 0


def _orders(ctx, targets, reason):
    return [Order.target_weight(c, w, reason=reason) for c, w in targets.items()
            if abs(ctx.weight(c) - w) > 1e-9]


class Replay(Strategy):
    def __init__(self, codes, variant):
        self.variant = variant
        self.equities = tuple(codes)
        super().__init__(codes, variant=variant, version=VERSION, policy=asdict(POLICY))

    def on_start(self, ctx):
        self.peak = 0.
        self.previous = 1.
        self.signals = {}

    def adjust(self, ctx, targets, raw, held, cap):
        if targets is not None and self.variant == NO_PREMIUM:
            # 只取消入选后的溢价限制，保留正动量筛选、风险平价与各级仓位上限。
            targets.update(raw)
        return targets

    def risk_cap(self, day, cap):
        return cap

    def on_bar(self, ctx):
        equity = ctx.portfolio.equity
        self.peak = max(self.peak, equity)
        drawdown = max(0., 1 - equity / self.peak)
        vix = float(ctx.bar(self.codes[0]).vix_close)
        cap = self.risk_cap(ctx.date, guard(drawdown, 0. if self.variant == NO_VIX else vix))
        review = ctx.prev_date is None or ctx.calendar.period_start(ctx.date, "W") == ctx.date
        held = {c: ctx.weight(c) for c in self.equities}
        raw = {}
        # 防御标的参与账户估值与回撤，不能加入权益排名或市场强弱计算。
        market = ctx if self.equities == ctx.codes else replace(ctx, codes=self.equities)
        targets, _ = review_targets(market, POLICY, held, cap, self.previous, review,
                                    before_premium=raw)
        self.previous = cap
        targets = self.adjust(ctx, targets, raw, held, cap)
        if targets is None:
            return []
        reason = ("回撤熔断" if cap == 0 else "首次配置" if ctx.prev_date is None else
                  "周度复核" if review else "风险降仓")
        self.signals[ctx.date] = dict(reason=reason, drawdown=drawdown, guard=cap,
                                      exposure=sum(targets[c] for c in self.equities), **targets)
        return _orders(ctx, targets, reason)


class _Defence(Strategy):
    cash_dividend_codes = (treasury.CODE,)

    def __init__(self, codes, variant, signals):
        super().__init__([*codes, treasury.CODE], variant=variant, version=VERSION,
                         policy=asdict(POLICY))
        self.variant = variant
        self.signals = signals

    def on_bar(self, ctx):
        # 固定现金组当日收盘的权益目标，不让债券盈亏反过来改变权益信号。
        signal = self.signals.get(ctx.date)
        if signal is None:
            return []
        targets = {c: signal[c] for c in self.codes[:-1]}
        bond = 0.
        if signal["guard"] > 0 and (self.variant == SPARE or signal["exposure"] == 0):
            bond = max(0., 1 - signal["exposure"])
        targets[treasury.CODE] = bond
        return _orders(ctx, targets, self.variant)


@dataclass(frozen=True)
class Comparison:
    runs: dict[str, BacktestResult]
    signals: pd.DataFrame

    @property
    def nav(self):
        return pd.DataFrame({name: r.nav for name, r in self.runs.items()})

    @property
    def summary(self):
        return pd.DataFrame.from_dict({
            name: dict(total=r.total_return, drawdown=(r.nav / r.nav.cummax() - 1).min(),
                       exposure=r.weights.sum(axis=1).mean(), cost=r.total_costs,
                       fills=r.n_fills, rejected=r.n_rejections, turnover=r.total_turnover,
                       receivable=r.receivable.iloc[-1])
            for name, r in self.runs.items()
        }, orient="index").rename_axis("variant")


@dataclass(frozen=True)
class Study:
    snapshot: str
    weights: dict[str, float]
    environment: Environment
    strategy: Comparison
    defence: Comparison | None
    defence_note: str

    def outcomes(self):
        # 行索引为观察日。末日还没有下一笔收益，不能记成零。
        nav = self.strategy.nav
        returns = nav.pct_change(fill_method=None).shift(-1)
        held = self.strategy.runs[BASE].market_value.gt(0)
        # 任一端有持仓即有价格敞口，含次日开盘卖出之前的隔夜风险。
        exposed = held | held.shift(-1, fill_value=False)
        return (self.environment.daily[list(GROUPS)].join(returns)
                .assign(next_date=nav.index.to_series().shift(-1), exposed=exposed).iloc[:-1])

    def grouped(self, by="state", control=HOLD):
        if by not in GROUPS or control == BASE or control not in self.strategy.runs:
            raise ConfigError("请选择有效的市场分组和对照策略。")
        rows = self.outcomes()
        rows["excess"] = rows[BASE] - rows[control]
        rows["beat"] = rows.excess.gt(1e-12)
        rows["tie"] = rows.excess.abs().le(1e-12)
        return rows.groupby(by).agg(
            samples=("excess", "size"), exposed=("exposed", "sum"),
            strategy=(BASE, "mean"), control=(control, "mean"),
            excess=("excess", "mean"), beat=("beat", "mean"), ties=("tie", "sum"),
            worst=(BASE, "min"),
        ).sort_values("samples", ascending=False)


def run_replay(source, strategy, days, cash, *, cost=None):
    result = BacktestEngine(source, strategy, initial_cash=cash, fill="next_open", cost=cost,
                            calendar=TradingCalendar(), warmup=POLICY.days).run(days[0], days[-1])
    if not result.equity.index.equals(days):
        raise DataError("策略净值与研究窗口的交易日不一致。")
    return result


def _signals(strategy):
    return pd.DataFrame.from_dict(strategy.signals, orient="index").rename_axis("date")


def bond_window(raw, days):
    """按共同报价收窄两端，区间内严格验证，保留分红和应收日期。"""
    bond = treasury.with_distributions(raw.loc[days[0]:days[-1]])
    shared = days.intersection(bond.index)
    if len(shared) < 2:
        raise DataError("国债行情与已核对分红的共同区间不足两个交易日。")
    days = days[(days >= shared[0]) & (days <= shared[-1])]
    if not days.equals(bond.index):
        raise DataError("国债 ETF 区间内缺少报价或存在额外日期，暂停防御对照。")
    frames = {treasury.CODE: bond}
    treasury.validate_treasury(Sample(DailySnapshot(RawDaily(frames), frames), days, ()))
    return bond


def _defence(panel, raw, days, cash):
    bond = bond_window(raw, days)
    days = bond.index
    codes = tuple(panel)
    source = RawDaily({**panel, treasury.CODE: bond})
    baseline = Replay(codes, BASE)
    runs = {CASH: run_replay(RawDaily(panel), baseline, days, cash)}
    for name in (EMPTY, SPARE):
        runs[name] = run_replay(source, _Defence(codes, name, baseline.signals), days, cash)
    return Comparison(runs, _signals(baseline))


def study(snapshot: ClosingSnapshot, weights: dict[str, float], *, cash=100_000.,
          end=None, length=None, bond: pd.DataFrame | None = None) -> Study:
    if not math.isfinite(cash) or cash <= 0:
        raise ConfigError("实验本金须为正且有限。")
    if set(weights) != set(snapshot.panel) or treasury.CODE in weights:
        raise ConfigError("基准权重与快照标的不一致。")
    if end is not None:
        cutoff = pd.Timestamp(end)
        if pd.isna(cutoff) or cutoff > snapshot.day:
            raise DataError("观察截止日超出当前快照。")
        snapshot = replace(snapshot, day=cutoff,
                           panel={c: f.loc[:cutoff] for c, f in snapshot.panel.items()})
    env = observe(snapshot).window(length=length)
    days = env.daily.index
    if len(days) < 2:
        raise DataError("至少需要两个连续交易日才能比较。")
    first = TradingCalendar().prev_session(days[0], POLICY.days)
    panel = {c: f.loc[first:days[-1]] for c, f in snapshot.panel.items()}
    codes = tuple(panel)
    source = RawDaily(panel)
    replay = Replay(codes, BASE)
    runs = {BASE: run_replay(source, replay, days, cash),
            HOLD: run_replay(source, Diversification(codes, [weights[c] for c in codes], cycle=None),
                             days, cash)}
    for name in (NO_VIX, NO_PREMIUM):
        runs[name] = run_replay(source, Replay(codes, name), days, cash)
    comparison = Comparison(runs, _signals(replay))
    defence = None
    note = "缺少本地国债 ETF 行情，仅展示策略对照。"
    if bond is not None:
        try:
            defence = _defence(panel, bond, days, cash)
            note = ""
        except (DataError, ValueError, KeyError, IndexError, TypeError) as exc:
            note = f"国债对照不可用。{exc}"
    return Study(snapshot.key, dict(weights), env, comparison, defence, note)
