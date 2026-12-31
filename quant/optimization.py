"""固定候选、逐窗训练、连续样本外账户和高滑点复核。全程沿用收盘策略的交易规则。"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math

import numpy as np
import pandas as pd

from . import research
from .analytics.environment import observe
from .analytics.research import attribution
from .backtest.recorder import BacktestResult
from .closing import POLICY
from .data import treasury
from .data.calendar import TradingCalendar
from .data.closing import ClosingSnapshot
from .exceptions import ConfigError, DataError
from .portfolio.cost import CostModel
from .strategy.allocation import premium_tier

VERSION = "etf-walk-forward-v1"
ROLLING = "滚动选参"
BASE = "原收盘策略"
SLIPPAGE = (2, 5, 10)
MIN_GAIN = .0025
DD_ALLOWANCE = .01
MIN_WINDOWS = 4


@dataclass(frozen=True, order=True)
class Candidate:
    release: int = 0
    bond: int = 0

    @property
    def label(self):
        if self == ORIGINAL:
            return BASE
        return f"放行 {self.release}% · 国债 {self.bond}%"


ORIGINAL = Candidate()


def candidates(bonds):
    return tuple(Candidate(r, b) for r in (0, 25, 50) for b in ((0, 50, 100) if bonds else (0,)))


@dataclass(frozen=True)
class Settings:
    train: int = 120
    test: int = 30
    cash: float = 100_000.

    def __post_init__(self):
        if type(self.train) is not int or self.train < 40 or type(self.test) is not int or self.test < 10:
            raise ConfigError("训练期至少 40 个交易日，验证期至少 10 个交易日。")
        if not math.isfinite(self.cash) or self.cash <= 0:
            raise ConfigError("期初现金必须为正且有限。")


@dataclass(frozen=True)
class Sample:
    snapshot: str
    codes: tuple[str, ...]
    days: pd.DatetimeIndex
    source: research.RawDaily
    bonds: bool
    notes: tuple[str, ...]


def prepare(snapshot: ClosingSnapshot, *, bond=None, end=None, notes=()) -> Sample:
    if end is not None:
        cutoff = pd.Timestamp(end)
        if pd.isna(cutoff) or cutoff > snapshot.day:
            raise DataError("截止日超出快照。")
        snapshot = replace(snapshot, day=cutoff, panel={c: f.loc[:cutoff] for c, f in snapshot.panel.items()})
    env = observe(snapshot)
    days = env.daily.index
    notes = list(notes)
    if env.note:
        notes.append(env.note)
    if bond is not None:
        bond = research.bond_window(bond, days)
        if not days.equals(bond.index):
            notes.append(f"国债行情和已核对分红共同覆盖 {bond.index[0]:%Y-%m-%d} 至 "
                         f"{bond.index[-1]:%Y-%m-%d}，全部方案使用这段区间。")
        days = bond.index
    first = TradingCalendar().prev_session(days[0], POLICY.days)
    frames = {c: f.loc[first:days[-1]] for c, f in snapshot.panel.items()}
    if bond is not None:
        frames[treasury.CODE] = bond
    return Sample(snapshot.key, tuple(snapshot.panel), days, research.RawDaily(frames),
                  bond is not None, tuple(notes))


def relaxed_target(target, normal, held, premium, rank, release):
    """只放行中度分位限制挡下的部分新增权重，不动已有的卖出与极端溢价限制。"""
    if (release and premium < .20 and target > held
            and premium_tier(premium, rank) == 1):
        return normal + (target - held) * release / 100
    return normal


class ScheduledReplay(research.Replay):
    """在训练末日收盘获知新参数。切换本身不额外调仓。"""

    def __init__(self, sample, schedule):
        super().__init__(sample.codes, ROLLING)
        if sample.bonds:
            self.codes = (*self.codes, treasury.CODE)
        self.cash_dividend_codes = (treasury.CODE,) if sample.bonds else ()
        self.schedule = dict(schedule)
        self.params.update(experiment=VERSION, schedule={
            str(day.date()): asdict(p) for day, p in self.schedule.items()
        })

    def on_start(self, ctx):
        super().on_start(ctx)
        self.active = self.schedule[ctx.start]

    def adjust(self, ctx, targets, raw, held, cap):
        self.active = self.schedule.get(ctx.date, self.active)
        if targets is None:
            if cap == 0 and self.cash_dividend_codes and ctx.weight(treasury.CODE) > 0:
                return dict.fromkeys(self.codes, 0.)
            return None
        for code, target in raw.items():
            bar = ctx.bar(code)
            targets[code] = relaxed_target(target, targets[code], held[code], bar.premium,
                                            bar.premium_rank, self.active.release)
        if self.cash_dividend_codes:
            spare = max(0., 1. - sum(targets.values()))
            targets[treasury.CODE] = spare * self.active.bond / 100 if cap > 0 else 0.
        return targets


def _run(sample, days, schedule, cash, bps=SLIPPAGE[0]):
    strategy = ScheduledReplay(sample, schedule)
    result = research.run_replay(sample.source, strategy, days, cash, cost=CostModel(slippage_bps=bps))
    return result, strategy.signals


def _drawdown(nav):
    return float((nav / nav.cummax() - 1).min())


def _metrics(run):
    bond = run.weights.get(treasury.CODE, pd.Series(0., index=run.equity.index))
    total = run.weights.sum(axis=1)
    return dict(total=run.total_return, drawdown=_drawdown(run.nav), cost=run.total_costs,
                turnover=run.total_turnover, fills=run.n_fills, rejected=run.n_rejections,
                equity_weight=(total-bond).iloc[1:].mean(), bond_weight=bond.iloc[1:].mean(),
                cash_weight=(run.cash / run.equity).iloc[1:].mean(),
                receivable=run.receivable.iloc[-1], run_id=run.manifest.run_id)


def choose(scores):
    """分数为净收益减最大回撤幅度。先执行约束，再按分数、换手和较小参数排序。"""
    base = scores[ORIGINAL]
    for p, row in scores.items():
        row["score"] = row["total"] + row["drawdown"]
        if p == ORIGINAL:
            note = "默认对照"
        elif not row["fills"]:
            note = "无成交"
        elif row["total"] <= 0:
            note = "净收益非正"
        elif row["drawdown"] < base["drawdown"] - DD_ALLOWANCE:
            note = "回撤超限"
        elif row["score"] < base["total"] + base["drawdown"] + MIN_GAIN:
            note = "得分改善不足"
        else:
            note = "合格"
        row["reason"] = note
    qualified = [p for p, r in scores.items() if r["reason"] == "合格"]
    return min(qualified, key=lambda p: (-scores[p]["score"], scores[p]["turnover"], p),
               default=ORIGINAL)


@dataclass(frozen=True)
class Result:
    settings: Settings
    snapshot: str
    notes: tuple[str, ...]
    trials: pd.DataFrame
    folds: pd.DataFrame
    grid: pd.DataFrame
    stress: pd.DataFrame
    runs: dict[str, BacktestResult]
    signals: pd.DataFrame

    @property
    def nav(self):
        return pd.DataFrame({k: r.nav for k, r in self.runs.items()})

    @property
    def summary(self):
        return pd.DataFrame.from_dict({k: _metrics(r) for k, r in self.runs.items()},
                                      orient="index").rename_axis("strategy")

    @property
    def contributions(self):
        """同本金下逐只拆分两组收益差，分红只计入一次。"""
        amounts = {}
        for name, run in self.runs.items():
            frame = attribution(run)
            amounts[name] = frame.get("pnl", pd.Series(dtype=float))
        result = pd.DataFrame(amounts).fillna(0.).rename_axis("code")
        result["difference"] = result[ROLLING] - result[BASE]
        result["contribution"] = result.difference / self.settings.cash
        return result

    @property
    def complete(self):
        return self.folds[self.folds.sessions == self.settings.test]

    @property
    def without_best(self):
        full = self.complete
        if len(full) < 2:
            return np.nan
        rest = full.drop(full.excess.idxmax())
        return (1 + rest.rolling_return).prod() - (1 + rest.base_return).prod()

    @property
    def checks(self):
        full = self.complete
        main = self.stress.iloc[0]
        return {
            "至少 4 个完整验证窗": len(full) >= MIN_WINDOWS,
            "超过半数完整窗口跑赢": int((full.excess > 1e-12).sum()) > len(full) / 2,
            "剔除最佳完整窗口后仍跑赢": bool(self.without_best > 1e-12),
            "各档滑点下均跑赢": bool(self.stress.excess.gt(1e-12).all()),
            "默认成本下回撤加深不超过 1 个百分点":
                bool(main.rolling_drawdown >= main.base_drawdown - DD_ALLOWANCE),
        }

    @property
    def verdict(self):
        if len(self.complete) < MIN_WINDOWS:
            return "完整窗口不足"
        return "通过观察条件" if all(self.checks.values()) else "未通过稳健性检查"


def _window_stats(folds, result, prefix):
    for fold in folds:
        # 前一收盘作基数，包含跨窗隔夜变化和新窗口首笔开盘成交费用。
        path = result.nav.loc[fold["decision"]:fold["test_end"]]
        fold[prefix + "_return"] = path.iloc[-1] / path.iloc[0] - 1
        fold[prefix + "_drawdown"] = _drawdown(path)


def fit_window(sample, dates, cash, *, simulate=None):
    """只评估截至决策日的同一段历史，供滚动回测与逐日封存共用。"""
    scores = {}
    for candidate in candidates(sample.bonds):
        schedule = {dates[0]: candidate}
        fitted, _ = (simulate(dates, schedule) if simulate else _run(sample, dates, schedule, cash))
        scores[candidate] = _metrics(fitted)
    return choose(scores), scores


def validate(sample: Sample, settings=Settings(), *, progress=None) -> Result:
    days = sample.days
    train, test, cash = settings.train, settings.test, settings.cash
    if len(days) < train + test:
        raise DataError(f"连续数据只有 {len(days)} 日，当前训练和验证至少需要 {train + test} 日。")
    windows = range(train, len(days), test)
    grid = candidates(sample.bonds)
    total = len(windows) * len(grid) + len(grid) + 1 + (len(SLIPPAGE)-1)*2
    count = 0

    def simulate(dates, schedule, bps=SLIPPAGE[0]):
        nonlocal count
        result = _run(sample, dates, schedule, cash, bps)
        count += 1
        if progress:
            progress(count, total)
        return result

    schedule, trials, folds = {}, [], []
    for fold, i in enumerate(windows, start=1):
        fit, out = days[i-train:i], days[i:i+test]
        winner, scores = fit_window(sample, fit, cash, simulate=simulate)
        schedule[fit[-1]] = winner
        for p, row in scores.items():
            trials.append(dict(fold=fold, candidate=p.label, **asdict(p), **row, chosen=p == winner))
        folds.append(dict(fold=fold, train_start=fit[0], decision=fit[-1], test_start=out[0],
                          test_end=out[-1], sessions=len(out), selected=winner.label,
                          train_return=scores[winner]["total"], train_drawdown=scores[winner]["drawdown"],
                          qualified=sum(r["reason"] == "合格" for r in scores.values())))

    # 冻结全部逐窗选择后才评估样本外路径。每条路径只有一个连续账户。
    dates = days[train-1:]
    rolling, signals = simulate(dates, schedule)
    fixed = []
    for p in grid:
        run, _ = simulate(dates, {dates[0]: p})
        if p == ORIGINAL:
            base = run
        fixed.append(dict(candidate=p.label, **asdict(p), **_metrics(run)))
    _window_stats(folds, rolling, "rolling")
    _window_stats(folds, base, "base")
    frame = pd.DataFrame(folds)
    frame["excess"] = frame.rolling_return - frame.base_return

    stress = []
    for bps in SLIPPAGE:
        if bps == SLIPPAGE[0]:
            active, control = rolling, base
        else:
            active, _ = simulate(dates, schedule, bps)
            control, _ = simulate(dates, {dates[0]: ORIGINAL}, bps)
        stress.append(dict(bps=bps, rolling_return=active.total_return, base_return=control.total_return,
                           excess=active.total_return - control.total_return,
                           rolling_drawdown=_drawdown(active.nav), base_drawdown=_drawdown(control.nav),
                           rolling_cost=active.total_costs, base_cost=control.total_costs,
                           rolling_id=active.manifest.run_id, base_id=control.manifest.run_id))
    log = pd.DataFrame.from_dict(signals, orient="index").rename_axis("date")
    active = pd.Series({day: p.label for day, p in schedule.items()})
    log.insert(0, "candidate", active.reindex(log.index, method="ffill"))
    return Result(settings, sample.snapshot, sample.notes, pd.DataFrame(trials), frame,
                  pd.DataFrame(fixed), pd.DataFrame(stress), {ROLLING: rolling, BASE: base}, log)
